// Independent SMEM and TMEM responders. Sample the grant and every
// arithmetic result before the edge that consumes it.
#include "Vtb_vec.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using U = uint32_t;
using Column = std::array<U,8>;
using File = std::array<Column,2048>;
struct Step {
    Column value, flags, maximum;
};
struct Command {
    U id, op, mode, slot, wid, x, y, z, smem, scale, floor, stalls;
    U coeff[64]{};
    Column a[64]{}, b[64]{};
    Step step[128]{};
    bool pair() const { return op == 4 && mode == 0; }
    U count() const { return pair() ? 128 : 64; }
    U lines() const { return op == 2 ? 4 : op == 3 && mode ? 0 : 1; }
    U writes() const { return op == 2 ? 17 : op == 3 ? (mode ? 8 : 4) : 16; }
    U dest() const { return op == 4 ? x : y; }
    bool read(std::istream &in) {
        if (!(in >> std::hex >> id)) return false;
        in >> op >> mode >> slot >> wid >> x >> y >> z >> smem >> scale >> floor >> stalls;
        U n = op == 2 ? 64 : op == 3 ? (mode ? 0 : 16) : 8;
        for (U i = 0; i < n; ++i) in >> coeff[i];
        for (auto &col : a) for (auto &v : col) in >> v;
        if (pair()) for (auto &col : b) for (auto &v : col) in >> v;
        for (U j = 0; j < count(); ++j) {
            for (auto &v : step[j].value) in >> v;
            for (auto &v : step[j].flags) in >> v;
            for (auto &v : step[j].maximum) in >> v;
        }
        if (!in) std::abort();
        return true;
    }
    U read_ref(U n) const {
        if (!pair()) return x + n*4;
        return ((n & 4) ? y : x) + n/8*16 + (n%4)*4;
    }
    U write_ref(U n) const { return n == 16 ? z : dest() + 4*n; }
};

struct Tick {
    bool sm = false, wb = false;
    U sline, stag, step;
    U rd = 0, wr = 0, rtag[16]{}, wtag[16]{}, data[16][4]{};
};

// Synthetic TC reservations for both four-column bank sets. The first
// vector read offer is time zero. Rotary always reads C. Ordinary K32
// reads C only during the second panel of its full 512-clock period.
struct Contention {
    U phase = 0, group = 0, samples = 0, shortest = 2048, longest = 0;
    U denied_a = 0, denied_c = 0, denied_d = 0, within_budget = 0;
    bool rotary = false;

    void drive(Vtb_vec &d, U tick) const {
        U k = phase + tick;
        U selected = ((k/16) ^ group) & 1 ? 0xff00 : 0x00ff;
        if (!(k%128)) d.rd_ready = 0;
        if ((rotary || k%512 >= 256) && k%16 == 3) d.rd_ready &= ~selected;
        if (k%16 == 7) d.wr_ready &= ~selected;
    }
    void observe(const Vtb_vec &d, U tick) {
        U rd = __builtin_popcount(d.rd_valid & ~d.rd_ready);
        if (!((tick + phase)%128)) denied_a += rd;
        else denied_c += rd;
        denied_d += __builtin_popcount(d.wr_valid & ~d.wr_ready);
    }
    void finish(U reuse) {
        ++samples;
        shortest = std::min(shortest, reuse);
        longest = std::max(longest, reuse);
        within_budget += reuse <= 160;
    }
};

struct Test {
    Vtb_vec d;
    std::mt19937 rng{0xa112};
    U live = 0, owner[2]{}, epoch = 0, now = 0, id = 0;
    U checks = 0, denied = 0, write_denied = 0, reset_probes = 0;
    U update = 0, blocked_update = 0;
    void check(bool ok, const char *what, U got=0, U want=0, U tag=0, U lane=0) {
        if (ok) return;
        std::fprintf(stderr, "case=%u edge=%u %s got=%08x want=%08x step=%u lane=%u\n",
                     id, now, what, got, want, tag, lane);
        std::exit(1);
    }
    void rise() { d.clk = 1; d.eval(); d.clk = 0; d.eval(); }
    void reset(bool cta) {
        d.valid = 0;
        d.rst_n = cta;
        d.cta_clear = cta;
        d.sm_reply = d.rd_reply = d.wr_reply = 0;
        d.eval();
        check(!d.done && !d.launch && !d.sm_valid && !d.rd_valid && !d.wr_valid, "reset side effect");
        rise();
        d.rst_n = 1;
        d.cta_clear = 0;
        d.eval();
        check(!d.live && !d.busy && !d.done && d.ready && !d.wb, "reset drain");
        live = epoch = 0;
    }
    void run(const Command &c, U abort_at=0, Contention *pressure=nullptr) {
        id = c.id;
        d.wid = c.wid; d.op = c.op; d.mode = c.mode; d.slot = c.slot;
        d.x = c.x; d.y = c.y; d.z = c.z; d.smem = c.smem; d.scale_idx = c.scale;
        d.floor_bits = c.floor;
        File tm, expected;
        std::array<uint8_t,65536> sm;
        std::memset(sm.data(), 0xa5, sm.size());
        for (auto &col : tm) for (auto &v : col) v = rng();
        for (U j = 0; j < 64; ++j) {
            tm[c.x+j] = c.a[j];
            if (c.pair()) tm[c.y+j] = c.b[j];
            if (c.op == 2) sm[c.smem + 8*j + c.scale] = U(c.coeff[j]);
        }
        if (c.op != 2 && c.lines())
            std::memcpy(sm.data()+c.smem, c.coeff, c.op == 3 ? 64 : 32);
        expected = tm;
        U flags = 0;
        for (U j = 0; j < c.count(); ++j)
            for (auto f : c.step[j].flags) flags |= f;
        for (U j = 0; j < 64; ++j) {
            auto value = c.step[c.pair() ? (j/16)*32 + 16 + (j%16) : j].value;
            if (c.op == 3) {
                auto n = c.mode ? 2 : 4;
                auto &col = expected[c.dest()+j/n];
                if (!(j%n)) col.fill(0);
                for (U r = 0; r < 8; ++r) col[r] |= value[r] << (32/n*(j%n));
            } else expected[c.dest()+j] = value;
        }
        if (c.op == 2) expected[c.z] = c.step[63].maximum;
        epoch ^= 1;
        U loads[32]{}, stores[17]{};
        U sent_sm = 0, launches = 0, returns = 0, acks = 0, reads = 0;
        const U limit = pressure ? 256 : 2048;
        std::vector<Tick> ticks(limit+12);
        for (now = 0; now < limit; ++now) {
            if (abort_at && now == abort_at) {
                ++reset_probes;
                reset(false);
                return;
            }
            auto &t = ticks[now];
            bool jitter = c.stalls == 2;
            bool block = c.stalls == 1 && now >= 33 && now < 97;
            d.valid = now == 0;
            d.sm_ready = !jitter || rng() % 3;
            d.rd_ready = jitter ? (rng() | rng()) : 0xffff;
            d.wr_ready = block ? 0 : jitter ? (rng() | rng()) : 0xffff;
            if (pressure && now) pressure->drive(d, now-1);
            d.sm_reply = t.sm;
            if (t.sm) {
                d.sm_rtag = t.stag;
                std::memcpy(&d.sm_data[0], sm.data()+t.sline*128, 128);
            }
            d.rd_reply = t.rd;
            d.wr_reply = t.wr;
            for (U b = 0; b < 16; ++b) {
                d.rd_rtag[b] = t.rtag[b];
                d.wr_rtag[b] = t.wtag[b];
                for (U k = 0; k < 4; ++k) d.rd_data[b][k] = t.data[b][k];
                if ((t.wr >> b) & 1) ++acks;
                if ((t.rd >> b) & 1) ++reads;
                // Poisoned responses from the preceding generation
                // cannot satisfy reservations in this one.
                if (jitter && !(t.rd & (1u << b)) && !(rng() % 17)) {
                    d.rd_reply |= 1u << b;
                    d.rd_rtag[b] = ((epoch ^ 1) << 5) | (rng() % 32);
                }
                if (jitter && !(t.wr & (1u << b)) && !(rng() % 17)) {
                    d.wr_reply |= 1u << b;
                    d.wr_rtag[b] = ((epoch ^ 1) << 5) | (rng() % 17);
                }
            }
            d.eval();
            if (pressure && now) pressure->observe(d, now-1);
            check(d.ready == !now && d.busy == !!now, "command ownership");
            check(d.live == live, "early slot change", d.live, live);
            for (U j = 0; j < 2; ++j)
                if (live & (1u << j)) check(d.owner[j] == owner[j], "slot owner");
            check(d.sm_take && d.rd_take == 0xffff && d.wr_take == 0xffff, "return stall");
            if (d.sm_valid && d.sm_ready) {
                check(d.sm_line == c.smem/128 + sent_sm && sent_sm < c.lines(), "SMEM address", d.sm_line);
                auto &s = ticks[now+1];
                s.sm = true; s.sline = d.sm_line; s.stag = d.sm_tag;
                ++sent_sm;
            }
            if (d.launch) {
                check(launches < c.count(), "extra issue");
                auto &due = ticks[now+(c.op == 3 && c.mode ? 1 : 12)];
                due.wb = true;
                due.step = launches++;
            }
            check(d.wb == t.wb, "writeback timing", d.wb, t.wb);
            if (t.wb) {
                U j = t.step;
                check(d.wb_step == j && j == returns++, "writeback ordinal", d.wb_step, j);
                for (U r = 0; r < 8; ++r) {
                    const auto &s = c.step[j];
                    check(d.value[r] == s.value[r], "value", d.value[r], s.value[r], j, r);
                    check(d.lane_flags[r] == s.flags[r], "flags", d.lane_flags[r], s.flags[r], j, r);
                    if (c.op == 2)
                        check(d.maximum[r] == s.maximum[r], "maximum", d.maximum[r], s.maximum[r], j, r);
                    ++checks;
                }
            }
            if (d.rd_valid & ~d.rd_ready) ++denied;
            if (d.wr_valid & ~d.wr_ready) ++write_denied;
            for (U b = 0; b < 16; ++b) {
                const U mask = 1u << b, r = b % 8, row = 1u << r;
                auto location = [&](U ref) {
                    return (ref / 512)*64 + ((ref % 512)/8);
                };
                auto bank = [&](U ref) {
                    return ((ref/512) ^ (ref/4)) & 1;
                };
                if (d.rd_valid & d.rd_ready & mask) {
                    U j = d.rd_tag[b] % 32;
                    check(d.rd_tag[b]/32 == epoch && j < c.count()/4 && !(loads[j]&row), "read tag");
                    loads[j] |= row;
                    U ref = c.read_ref(j);
                    check(d.rd_addr[b] == location(ref) && b/8 == bank(ref), "read address");
                    auto &reply = ticks[now+2];
                    reply.rd |= mask; reply.rtag[b] = d.rd_tag[b];
                    for (U k = 0; k < 4; ++k) reply.data[b][k] = tm[ref+k][r];
                }
                if (d.wr_valid & d.wr_ready & mask) {
                    U j = d.wr_tag[b] % 32;
                    check(d.wr_tag[b]/32 == epoch && j < c.writes() && !(stores[j]&row), "write tag");
                    stores[j] |= row;
                    U ref = c.write_ref(j);
                    check(d.wr_addr[b] == location(ref) && b/8 == bank(ref), "write address");
                    check(d.wr_mask[b] == (j == 16 ? 1 : 15), "write mask");
                    auto &reply = ticks[now+3];
                    reply.wr |= mask; reply.wtag[b] = d.wr_tag[b];
                    for (U k = 0; k < (j == 16 ? 1u : 4u); ++k) {
                        tm[ref+k][r] = d.wr_data[b][k];
                        check(tm[ref+k][r] == expected[ref+k][r], "word", tm[ref+k][r], expected[ref+k][r], ref+k, r);
                    }
                }
            }
            check(d.done == (acks == c.writes()*8), "last ACK", acks, c.writes()*8);
            if (d.done) {
                check(reads == c.count()*2 && sent_sm == c.lines(), "read coverage");
                check(returns == c.count() && tm == expected, "memory guard");
                check(d.flags == flags, "accrued flags", d.flags, flags);
                if (pressure) pressure->finish(now);
                if (!pressure && !c.stalls) check(now <= (c.pair() ? 160u : 96u), "uncontended service", now);
                if (!pressure && c.pair() && c.stalls == 0) {
                    update = now;
                    check(now == 147, "first UPDATE reuse from read epoch", now, 147);
                }
                if (c.pair() && c.stalls == 1) blocked_update = now;
                if (c.op == 3 && !c.mode) { live |= 1u << c.slot; owner[c.slot] = c.wid; }
                if (c.pair()) live &= ~(1u << c.slot);
                rise();
                check(!d.busy && !d.done && d.ready && d.live == live, "publication");
                return;
            }
            rise();
        }
        check(false, "timeout");
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    bool sweep = argc == 3 && std::strcmp(argv[2], "--sweep") == 0;
    if (argc != 2 && !sweep) return 2;
    std::ifstream in(argv[1]);
    Test t;
    t.reset(false);
    U count = 0;
    Command c, pack, update;
    while (c.read(in)) {
        t.check(c.id == count++, "fixture order");
        if (c.id == 0)
            for (U age : {1, 2, 3, 5, 15, 24, 36, 65, 82}) t.run(c, age);
        if (c.op == 3 && !c.mode && !c.slot && !t.live && !c.stalls) {
            pack = c;
            t.run(c, 30);
            t.run(c);
            t.reset(true);
        }
        if (c.pair() && !c.stalls) update = c;
        t.run(c);
    }
    t.check(in.eof() && count > 150 && !t.live && t.denied && t.write_denied && t.update &&
            t.blocked_update > t.update && t.reset_probes == 10, "coverage");
    if (sweep) {
        for (bool rotary : {false, true}) {
            Contention pressure;
            pressure.rotary = rotary;
            for (U scratch : {0u, 3u}) {
                U numerator = scratch ^ 1;
                pressure.group = rotary ? numerator : scratch;
                for (U g = rotary ? 6 : 0; g < 7; ++g) {
                    pack.slot = update.slot = g % 2;
                    pack.x = scratch*512 + 128;
                    pack.y = scratch*512 + 192 + 32*(g%2);
                    update.x = numerator*512 + 64*g;
                    update.y = scratch*512 + 256 + 64*(g%2);
                    for (pressure.phase = 0; pressure.phase < (rotary ? 128 : 512); ++pressure.phase) {
                        // Reload the actual slot before each use. UPDATE's
                        // timing starts only after this PACK has drained.
                        t.run(pack);
                        t.run(update, 0, &pressure);
                    }
                }
            }
            t.check(pressure.samples == (rotary ? 256u : 7168u) && pressure.denied_a &&
                    pressure.denied_c && pressure.denied_d && !t.live, "contention coverage");
            std::printf("PASS pressure=%s samples=%u reuse_min=%u reuse_max=%u within_160=%u "
                        "denied_a=%u denied_c=%u denied_d=%u\n",
                        rotary ? "rotary" : "ordinary", pressure.samples, pressure.shortest,
                        pressure.longest, pressure.within_budget, pressure.denied_a,
                        pressure.denied_c, pressure.denied_d);
        }
    }
    t.d.final();
    std::printf("PASS vector commands=%u lane_checks=%u resets=%u denied_read=%u denied_write=%u "
                "update_free=%u update_write_denial=%u\n",
                count, t.checks, t.reset_probes, t.denied, t.write_denied, t.update, t.blocked_update);
}
