// Real folded tile with an adversarial L2 client interface. No host result
// is returned on the read port. All scores and IDs are checked before use.
#include "Vtb_fold_engine.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

using Line = std::array<uint32_t, 16>;
constexpr uint64_t Q = 0x100000080ull, K = 0x101000040ull, OUT = 0x108000080ull;
enum class Mode { Normal, Ties, LateFill, ReadAbort, UnpackAbort, BadScale, LastAbort };

uint32_t bits(float value) {
    uint32_t b;
    std::memcpy(&b, &value, sizeof b);
    return b;
}

// A 32-bit sign vector and a power-of-two scale per slice. A dot is
// exactly representable in FP32 at both K64 boundaries for these inputs.
struct Vec {
    uint32_t signs[4];
    int exponent[4];
    float weight;
    void init(std::mt19937 &rng, bool ties) {
        for (int i = 0; i < 4; ++i) {
            signs[i] = rng();
            exponent[i] = int(rng() % 4) - 1;
        }
        weight = ties ? 0.0f : float(int(rng() % 63) - 31) * 0.037f;
    }
    float dot(const Vec &key) const {
        float result = 0;
        for (unsigned i = 0; i < 4; ++i) {
            int value = 32 - 2 * __builtin_popcount(signs[i] ^ key.signs[i]);
            result += std::ldexp(float(value), exponent[i] + key.exponent[i]);
        }
        return std::max(result, 0.0f);
    }
};

uint32_t score(const Vec *q, const Vec &key, unsigned heads) {
    float sums[4] = {};
    for (unsigned h = 0; h < heads; h += 2) {
        float odd = q[h+1].dot(key) * q[h+1].weight;
        sums[h / 2 % 4] += std::fma(q[h].dot(key), q[h].weight, odd);
    }
    const float value = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    return value < 0 ? ~bits(value) : (bits(value == 0 ? 0 : value) ^ 0x80000000u);
}

struct Read {
    uint64_t addr;
    Line data;
    unsigned writes, row, block, line;
};

struct Tile {
    const unsigned heads, k, rows, v[2], groups;
    const Mode mode;
    std::vector<Read> reads;
    unsigned q_lines;
    std::array<std::vector<uint32_t>, 2> ranks;
    std::vector<uint32_t> ids;
    Line desc{};

    void pack(const Vec *source, uint64_t base, unsigned row, unsigned block) {
        const bool query = base != K;
        const unsigned n = query ? 18 : 17;
        std::array<Line, 18> lines{};
        for (unsigned i = 0; i < 16; ++i) {
            const auto &vec = source[i];
            for (unsigned d = 0; d < 128; ++d) {
                const uint32_t nibble = (vec.signs[d/32] >> (d%32) & 1u) ? 10 : 2;
                const unsigned byte = 512 * (d/64) + 32 * i + (d%64) / 2;
                lines[byte / 64][byte / 4 % 16] |= nibble << ((d % 8) * 4);
            }
            for (unsigned s = 0; s < 4; ++s)
                lines[16][i] |= uint32_t(127 + vec.exponent[s]) << (8 * s);
            const unsigned id = block * 16 + i;
            if (!query && (id >= std::max(v[0], v[1]) ||
                           (mode == Mode::BadScale && id == 3)))
                lines[16][i] = 0xffffffffu;
            lines[17][i] = bits(vec.weight);
        }
        for (unsigned j = 0; j < n; ++j) {
            const auto addr = base + 64 * (block * n + j);
            reads.push_back({addr, lines[j], query ? (j < 16 ? 4u : 16u) : 0u, row, block, j});
        }
    }

    Tile(unsigned h, unsigned budget, unsigned a, unsigned b, unsigned real,
         Mode m, std::mt19937 &rng)
        : heads(h), k(budget), rows(real), v{a,b}, groups((std::max(a,b)+15)/16), mode(m) {
        auto addr = [&](unsigned word, uint64_t value) {
            desc[word] = uint32_t(value);
            desc[word+1] = value >> 32;
        };
        addr(0, groups ? Q : 0);
        addr(2, groups ? K : 0);
        addr(4, OUT);
        desc[6] = groups;
        desc[7] = (k == 2048) | ((h == 64) << 1) | (real << 2);
        desc[8] = a;
        desc[9] = b;
        Vec q[2][64];
        for (unsigned r = 0; r < rows; ++r) if (v[r]) {
            for (unsigned i = 0; i < h; ++i) q[r][i].init(rng, mode == Mode::Ties);
            for (unsigned j = 0; j < h / 16; ++j)
                pack(q[r] + 16 * j, Q + 72 * h * r, r, j);
        }
        q_lines = reads.size();
        std::vector<Vec> keys(groups * 16);
        for (Vec &key : keys) key.init(rng, false);
        for (unsigned j = 0; j < groups; ++j) pack(keys.data() + 16*j, K, 0, j);
        for (unsigned r = 0; r < rows; ++r) {
            std::vector<std::pair<uint32_t, uint32_t>> records;
            for (unsigned id = 0; id < v[r]; ++id) {
                ranks[r].push_back(score(q[r], keys[id], h));
                records.emplace_back(ranks[r].back(), id);
            }
            std::sort(records.begin(), records.end(), std::greater<decltype(records)::value_type>());
            for (unsigned i = 0; i < std::min(k, v[r]); ++i) ids.push_back(records[i].second);
            std::sort(ids.begin() + r * k, ids.end());
            ids.resize((r+1) * k, 0xffffffffu);
        }
    }
};

struct Test {
    Vtb_fold_engine d;
    std::mt19937 rng{0xb1ed1a5u};
    uint64_t tick = 0, tiles = 0, total_reads = 0, total_writes = 0, total_scores = 0;

    void require(bool ok, const char *name) const {
        if (ok) return;
        std::fprintf(stderr, "FAIL tile %llu edge %llu %s\n",
                     (unsigned long long)tiles, (unsigned long long)tick, name);
        std::exit(1);
    }
    void rise() {
        d.clk = 1;
        d.eval();
        d.clk = 0;
        ++tick;
    }
    void run(unsigned h, unsigned k, unsigned a, unsigned b, unsigned rows, Mode mode,
             unsigned line_spacing = 0) {
        ++tiles;
        Tile job(h, k, a, b, rows, mode, rng);
        // Optional E11 sweep. Fill the complete 512-key seed in two rows.
        // There are no merge pauses, so each bubble is directly observable.
        const uint64_t submitted = tick;
        std::vector<uint64_t> ready_at(job.groups);
        uint64_t first = 0, previous = 0, lost = 0, min_gap = UINT64_MAX, max_gap = 0;
        std::array<unsigned, 3> occupancy{};

        d.start_i = 1;
        d.rsp_valid_i = d.wr_retire_i = 0;
        std::copy(job.desc.begin(), job.desc.end(), &d.desc_i[0]);
        d.eval();
        require(!d.busy_o && !d.rd_valid_o && !d.wr_valid_o, "earliest reuse");
        rise();
        d.start_i = 0;
        std::fill_n(&d.desc_i[0], 16, 0xccccccccu);
        const unsigned period = 2 * h, service = 16 * period + 56;
        const unsigned lines = k * rows / 16;
        unsigned reads = 0, writes = 0, pending = 0, stalls = 0, completed = 0, merge = 0;
        unsigned issued = 0, live = 0, ranked[2] = {};
        uint64_t due = 0, earliest = tick, drain = 0, group_start = 0;
        std::vector<uint64_t> reuse(job.groups + 2, UINT64_MAX);
        reuse[0] = reuse[1] = 0;
        const Read *req = nullptr;
        bool aborted = false;
        const uint64_t deadline = tick + 100000 + 2 * job.groups * service;
        for (; tick < deadline; rise()) {
            d.rd_ready_i = line_spacing || rng() % 5 != 0;
            d.rsp_valid_i = due == tick;
            if (d.rsp_valid_i) std::copy(req->data.begin(), req->data.end(), &d.rsp_data[0]);

            // Hold B0 until every younger store has retired. Beginning with
            // the third store, retire its predecessor on the admission edge.
            d.wr_ready_i = stalls == 2;
            d.wr_retire_i = (d.wr_ready_i && pending >= 2) || (writes == lines && tick >= drain);
            d.eval();
            require(d.busy_o && d.pending == pending, "tile owns every outstanding store");

            // Abort on the second 128-bit write of a partially unpacked line.
            // Block 1 is live at both head counts. Exercise both half-planes.
            const bool abort_unpack = mode == Mode::UnpackAbort && req && req->writes == 4 &&
                req->block == 1 && req->line == (h == 32 ? 0u : 15u) && tick == due + 2;
            if (abort_unpack || (mode == Mode::ReadAbort && req && due > tick) ||
                (mode == Mode::LastAbort && writes == lines && pending == 1 && d.wr_retire_i) ||
                (mode == Mode::BadScale && d.fault_o)) {
                if (mode == Mode::BadScale)
                    require(d.fault_id_o == 3 && !d.fault_row_o && d.fault_head_o == 1, "fault owner");
                d.clear_i = 1;
                d.eval();
                require(bool(d.fault_o) == (mode == Mode::BadScale), "raw fault during flush");
                if (abort_unpack) {
                    require(d.q_wr && d.q_slice == 2 * (req->line / 8) + 1 &&
                            d.q_addr == 64 * req->row + 16 * req->block + 2 * (req->line % 8),
                            "programming beat on synchronous clear");
                    for (unsigned j = 0; j < 4; ++j)
                        require(d.q_data[j] == req->data[4+j], "aborted beat payload");
                    require(!d.rd_valid_o && !d.rsp_valid_i && !d.group_start && !d.issue &&
                            !d.wr_valid_o, "exclusive unpack ownership");
                }
                rise();
                d.clear_i = 0;
                aborted = true;
                break;
            }
            require(!d.fault_o, "unexpected live numeric error");
            if (d.rsp_valid_i) require(d.rsp_ready_o, "reserved read response");
            bool unpack = req && tick > due && tick < earliest;
            require((d.q_wr || d.scale_wr || d.weight_wr) == unpack, "exact unpack cycle");
            if (unpack) {
                const unsigned i = tick - due - 1;
                const unsigned head = 16 * req->block +
                    (req->line < 16 ? 2 * (req->line % 8) + i / 2 : i);
                require(d.q_addr == 64 * req->row + head, "Q head");
                if (req->line < 16) {
                    require(d.q_wr && d.q_slice == 2 * (req->line / 8) + i % 2, "Q slice");
                    for (unsigned j = 0; j < 4; ++j)
                        require(d.q_data[j] == req->data[4*i+j], "Q payload");
                } else {
                    require((req->line == 16 ? d.scale_wr : d.weight_wr) &&
                            d.q_data[0] == req->data[i], "Q metadata");
                }
            }
            const Read *next = reads < job.reads.size() ? &job.reads[reads] : nullptr;
            const bool offer = next && tick >= earliest && (next->writes || tick >= reuse[next->block]);
            require(bool(d.rd_valid_o) == offer, "read offer, slot reuse or unpack hazard");
            if (offer) {
                require(d.rd_addr == next->addr, "stable ordered 64-byte read");
                if (d.rd_ready_i) {
                    req = next;
                    ++reads;
                    ++total_reads;
                    // K commit consumes one edge. With an available slot,
                    // the next request therefore appears at t + line_spacing.
                    due = tick + (line_spacing ? (req->writes ? 8 : line_spacing - 1)
                                              : 1 + rng() % 8);
                    if (mode == Mode::LateFill && !req->writes && req->block == 1 && req->line == 16)
                        due += 2 * service;
                    if (!req->writes && req->line == 16)
                        ready_at.at(req->block) = due + 1;
                    earliest = due + 1 + req->writes;
                }
            }

            if (line_spacing) ++occupancy.at(__builtin_popcount(d.full_slots));
            if (d.group_start) {
                if (line_spacing) {
                    const uint64_t ready = ready_at.at(completed);
                    require(ready && tick == std::max(ready, previous + (completed ? service : 0)),
                            "first legal K consumer edge");
                    if (!completed) first = tick;
                    else {
                        const uint64_t interval = tick - previous;
                        if (mode == Mode::Normal)
                            require(interval == std::max(service, 17 * line_spacing), "refill interval");
                        min_gap = std::min(min_gap, interval);
                        max_gap = std::max(max_gap, interval);
                        lost += interval - service;
                    }
                    previous = tick;
                }
                require(!group_start && reads >= job.q_lines + 17 * (completed+1), "group readiness");
                if (reads == job.q_lines + 17 * (completed+1))
                    require(tick > due, "last K reply before use");
                group_start = tick;
            }
            if (d.merge) ++merge;
            if (group_start) {
                const unsigned age = tick - group_start;
                require(bool(d.issue) == (age >= 2 && age < 2 + 16 * period), "issue cadence");
                if (d.issue) {
                    ++issued;
                    const unsigned phase = (age - 2) / period;
                    const unsigned slot = (age - 2) % period;
                    const unsigned key = 16 * completed + 2 * (phase / 2) +
                                         ((slot % 4 == 1 || slot % 4 == 2) ? 1 : 0);
                    require(bool(d.live) == (key < job.v[phase % 2]), "issue mask");
                    live += d.live;
                }
                require(bool(d.release_key) == (age == 14 * period + 7), "slot release");
                if (d.release_key) reuse[completed+2] = tick + 1;
                if (d.rank_valid) {
                    const unsigned r = d.rank_row, id = d.rank_id;
                    require(id == ranked[r] && id < job.v[r], "live score owner");
                    require(d.rank_value == job.ranks[r][id], "ordered FP32 rank");
                    ++ranked[r];
                    ++total_scores;
                }
                require(bool(d.group_done) == (age + 1 == service), "group service");
                if (d.group_done) {
                    ++completed;
                    group_start = 0;
                }
            } else require(!d.issue && !d.rank_valid && !d.group_done, "group drain");
            if (d.wr_valid_o) {
                require(completed == job.groups && writes < lines, "input drain before export");
                require(d.wr_addr_o == OUT + 64 * writes, "stable output address");
                for (unsigned i = 0; i < 16; ++i)
                    require(d.wr_data_o[i] == job.ids.at(16 * writes + i), "stable output ID");
                if (d.wr_ready_i) {
                    stalls = 0;
                    ++writes;
                    ++total_writes;
                    ++pending;
                    if (writes == lines) drain = tick + 17;
                } else ++stalls;
            } else require(!stalls, "held output offer");
            if (d.wr_retire_i) --pending;
            if (writes == lines && pending == 0) {
                rise();
                break;
            }
        }
        require(tick < deadline, "timeout");
        d.wr_retire_i = d.rsp_valid_i = 0;
        d.eval();
        require(!d.busy_o && !d.rd_valid_o && !d.wr_valid_o && !d.pending, "retirement");
        require(aborted == (mode == Mode::ReadAbort || mode == Mode::UnpackAbort ||
                            mode == Mode::BadScale || mode == Mode::LastAbort),
                "expected abort");
        if (mode == Mode::UnpackAbort)
            require(!d.q_wr && !d.scale_wr && !d.weight_wr && !d.full_slots && !d.group_start &&
                    !d.issue && !d.rank_valid && !d.fault_o, "clear discarded partial image ownership");
        if (!aborted) {
            require(reads == job.reads.size() && completed == job.groups && writes == lines, "line counts");
            require(issued == job.groups * 16 * 2 * h && live == (a+b)*h, "issue counts");
            require(ranked[0] == a && ranked[1] == b, "score counts");
            if (mode == Mode::Ties) require(merge == 2 * (6272 + 3234), "tie merges");
            if (line_spacing) {
                require(!merge && completed == 32 && first && previous > first, "service sweep");
                require(occupancy[0]+occupancy[1]+occupancy[2] == tick-submitted-1, "slot samples");
                require(previous-first == 31*service+lost, "balanced intervals");
                std::printf("SERVICE H=%u spacing=%u late=%u first=%llu interval_min=%llu "
                            "interval_max=%llu blocked=%llu slots=%u,%u,%u drain=%llu tile=%llu\n",
                            h, line_spacing, unsigned(mode == Mode::LateFill),
                            (unsigned long long)(first-submitted), (unsigned long long)min_gap,
                            (unsigned long long)max_gap, (unsigned long long)lost,
                            occupancy[0], occupancy[1], occupancy[2],
                            (unsigned long long)(tick-previous-service), (unsigned long long)(tick-submitted));
            }
        }
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Test t;
    t.d.rst_n = 0;
    t.d.eval();
    t.rise();
    t.d.rst_n = 1;
    if (argc == 2 && !std::strcmp(argv[1], "--service")) {
        for (unsigned h : {32u, 64u}) {
            for (unsigned spacing : {63u, 64u, 68u, 123u, 124u, 128u}) {
                t.rng.seed(0x4b17u);
                t.run(h, 512, 512, 512, 2, Mode::Normal, spacing);
            }
            t.rng.seed(0x4b17u);
            t.run(h, 512, 512, 512, 2, Mode::LateFill, 64);
        }
        std::puts("PASS folded K service sweep");
        return 0;
    }
    t.run(64, 512, 17, 0, 2, Mode::ReadAbort);
    t.run(32, 512, 33, 0, 1, Mode::Normal);
    t.run(64, 512, 17, 0, 2, Mode::BadScale);
    t.run(64, 512, 0, 17, 2, Mode::LateFill);
    t.run(32, 2048, 0, 0, 1, Mode::LastAbort);
    t.run(32, 2048, 0, 0, 2, Mode::Normal);
    t.run(64, 512, 17, 0, 2, Mode::Normal);
    for (unsigned tail = 0; tail < 16; ++tail)
        t.run(tail & 1 ? 64 : 32, tail & 2 ? 2048 : 512, 16+tail, 15-tail, 2, Mode::Normal);
    t.run(32, 512, 1025, 1025, 2, Mode::Ties);
    t.run(64, 2048, 2567, 2299, 2, Mode::Normal);
    t.run(64, 512, 1048, 1050, 2, Mode::Normal);
    // No idle edge or reset. Reload the same live addresses with a fresh
    // tile and check every programmed word, rank and ID at the new shape.
    for (unsigned h : {32u, 64u}) {
        t.run(h, 512, 17, 0, 2, Mode::UnpackAbort);
        t.run(h == 32 ? 64 : 32, 2048, 31, 17, 2, Mode::Normal);
    }
    std::printf("PASS engine tiles=%llu reads=%llu stores=%llu scores=%llu cycles=%llu\n",
                (unsigned long long)t.tiles, (unsigned long long)t.total_reads,
                (unsigned long long)t.total_writes, (unsigned long long)t.total_scores,
                (unsigned long long)t.tick);
}
