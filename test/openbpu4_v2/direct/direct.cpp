#include "Vtb_direct.h"
#include "reference.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static std::mt19937 rng(0xc3f84b10);
static unsigned commands, grants, copies, denied, blocked, both_full, stale;
static unsigned edge, accepted, drained;

static void check(bool ok, const char *what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s at edge %u, accepted %u, drained %u\n",
                 what, edge, accepted, drained);
    std::exit(1);
}
static void tick(Vtb_direct &d) {
    d.clk = 1;
    d.eval();
    d.clk = 0;
    d.eval();
}

enum Service { Free, Stress, Simultaneous };
static void run(Vtb_direct &d, const Smem &mem, const std::vector<Panel> &panels,
                Service service, unsigned abort_edge = 0, bool reset = false) {
    bool offer = false, pending = false;
    unsigned live = 0, gens = 0, line = 0, tag = 0;
    unsigned fetching = 0, read = 0, slice = 0, reserved = 0;
    unsigned req_stall = 0, copy_stall = 0;
    // A buffer is owned from its first grant through its fourth copy.
    std::vector<std::array<unsigned,2>> visible(panels.size());
    auto generation = [=](unsigned n) { return ((n / 4) & 1) ^ unsigned(abort_edge != 0); };
    accepted = drained = 0;
    for (edge = 0; edge < 1000 + panels.size()*500; ++edge) {
        d.rst_n = 1;
        d.cta_clear = 0;
        if (!offer && accepted < panels.size() && !(live & (1u << (accepted%4)))) {
            const Panel &p = panels[accepted];
            d.cmd_rec = accepted%4;
            d.cmd_gen = generation(accepted);
            d.layout = p.layout;
            d.pitch = p.pitch;
            d.base = p.base;
            d.footer_line = p.footer;
            d.scale_idx = p.index;
            live |= 1u << d.cmd_rec;
            gens = (gens & ~(1u << d.cmd_rec)) | (d.cmd_gen << d.cmd_rec);
            offer = true;
        }
        d.cmd_valid = offer;
        d.live_records = live;
        d.live_gen = gens;
        if (service == Stress && !req_stall && rng()%83 == 0) req_stall = rng()%21;
        if (service == Stress && !copy_stall && rng()%97 == 0) copy_stall = 64;
        d.req_ready = !req_stall && (service != Stress || rng()%5);
        d.slice_ready = !copy_stall && (service != Stress || rng()%3) &&
                        (service != Simultaneous || edge >= 71);
        if (req_stall) req_stall--;
        if (copy_stall) copy_stall--;
        // Deliver every grant on g+1. Extra unsolicited returns on idle
        // edges carry a stale generation and unrelated, poisoned data.
        d.rsp_valid = pending || (service == Stress && rng()%2) || edge == 0;
        d.rsp_tag = pending ? tag : ((tag ^ 2) | 5);
        stale += d.rsp_valid && !pending;
        for (unsigned i = 0; i < 32; ++i) {
            uint32_t word = 0;
            for (unsigned j = 0; j < 4; ++j)
                word |= uint32_t(mem.at(128*line + 4*i + j)) << (8*j);
            d.rsp_data[i] = pending ? word : 0x7fc0ff00u ^ (i + edge);
        }
        if (abort_edge && edge == abort_edge) {
            d.rst_n = !reset;
            d.cta_clear = !reset;
            d.eval();
            check(!d.slice_valid && !d.req_valid && !d.cmd_ready, "offer during flush");
            tick(d);
            check(!d.busy, "busy after flush");
            return;
        }
        d.eval();
        check(d.rsp_ready, "response backpressure");
        check(bool(d.busy) == (accepted != drained), "busy conservation");
        if (drained == panels.size()) {
            check(!pending && !reserved && !d.req_valid && !d.slice_valid, "drain");
            check(fetching == accepted && !live, "request count");
            commands += drained;
            tick(d);
            return;
        }

        bool admit = offer && d.cmd_ready;
        pending = d.req_valid && d.req_ready;
        if (d.req_valid) {
            check(fetching < accepted, "read before admission");
            const Panel &p = panels.at(fetching);
            unsigned row = read % p.reads(), stripe = read / p.reads();
            line = p.line(row);
            tag = ((fetching%4) << 3) | (generation(fetching) << 1) | 5;
            check(d.req_tag == tag && d.req_line == line, "request owner or address");
            if (!row) check(reserved < 2, "buffer reuse before release");
            if (pending) {
                if (!row) reserved++;
                if (row+1 == p.reads()) visible[fetching][stripe] = edge + (p.layout <= 3 ? 7 : 6);
                if (++read == p.reads()*p.stripes()) {
                    fetching++;
                    read = 0;
                }
                grants++;
            } else denied++;
        }
        const Panel &p = panels.at(drained);
        unsigned due = visible[drained][slice/4];
        if (due && edge >= due) check(d.slice_valid, "missing completed stripe");
        if (d.slice_valid) {
            check(due && edge >= due, "early stripe");
            check(d.slice_rec == drained%4 && d.slice_gen == generation(drained) &&
                  d.slice_idx == slice, "copy order or generation");
            for (unsigned i = 0; i < 128; ++i) {
                unsigned got = (d.slice_data[i/4] >> (8*(i%4))) & 255;
                unsigned expected = p.byte(mem, 4*slice + i/32, i%32);
                if (got != expected) {
                    std::fprintf(stderr, "layout %u base %#x slice %u byte %u got %x expected %x\n",
                                 p.layout, p.base, slice, i, got, expected);
                    check(false, "packed panel");
                }
            }
            if (d.slice_ready) {
                copies++;
                if (++slice%4 == 0) {
                    check(reserved != 0, "unreserved copy");
                    reserved--;
                }
                if (slice == 4*p.stripes()) {
                    live &= ~(1u << (drained%4));
                    drained++;
                    slice = 0;
                }
            } else blocked++;
        }
        if (reserved == 2 && d.slice_valid && !d.slice_ready) both_full++;
        if (admit) {
            offer = false;
            accepted++;
        }
        tick(d);
    }
    check(false, "timeout");
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vtb_direct d;
    d.rst_n = 0;
    d.clk = d.cta_clear = d.cmd_valid = d.rsp_valid = 0;
    tick(d);

    Smem mem;
    for (auto &b : mem) b = rng();
    std::vector<Panel> exhaustive;
    // Sixteen raw-byte columns crossed with sixteen scale rows per command.
    for (unsigned group = 0; group < 16; ++group) {
        unsigned base = 2048*(group/8) + 16*(group%8);
        for (unsigned n = 0; n < 16; ++n) {
            mem[128*(32+group) + 8*n + group%7] = 16*group + n;
            for (unsigned k = 0; k < 16; ++k) mem[base + 128*n + k] = 16*group + k;
        }
        for (unsigned s = 0; s < 16; ++s) exhaustive.push_back({1, base, 1, 32+s, s%7});
    }
    run(d, mem, exhaustive, Stress);
    for (auto &b : mem) b = rng();
    constexpr unsigned widths[] = {0,16,32,32,64,32};
    std::vector<Panel> panels;
    for (unsigned n = 0; n < 640; ++n) {
        unsigned l = n%5+1, w = widths[l], last_row = l == 5 ? 31 : 15;
        unsigned pitch = n < 5 ? 5 : 1 + rng()%(511/last_row);
        unsigned limit = 65536 - last_row*128*pitch;
        unsigned base = n < 5 ? limit-w : w*(rng()%(limit/w));
        unsigned foot = l == 1 ? rng()%512 : 0, index = l == 1 ? rng()%7 : 0;
        Panel p{l,base,pitch,foot,index};
        if (n < 5) {
            run(d, mem, {p}, Free);
            for (unsigned cut : {2u,3u,4u,5u,6u,33u,38u,40u}) {
                run(d, mem, {p,p}, Simultaneous, cut, cut%2);
                run(d, mem, {p}, Free);
            }
        }
        panels.push_back(p);
    }
    // First stripe copies at 71..74. The second finishes on edge 74.
    run(d, mem, {panels[4], panels[0]}, Simultaneous);
    run(d, mem, panels, Stress);
    check(denied && blocked && both_full && stale, "incomplete stall coverage");
    std::printf("PASS direct layouts 1..5, 65536 FP8/scale pairs, %u commands, "
                "%u grants, %u copies, %u denied, %u blocked, %u stale\n",
                commands, grants, copies, denied, blocked, stale);
    d.final();
}
