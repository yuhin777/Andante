// Check the synchronous record port separately from the split logic.
#include "Vopenbpu4_cim_topk_bank.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static uint64_t record(unsigned addr) {
    // Walking ones and zeros cover each rank bit with unrelated ID bits.
    uint32_t rank = 1u << (addr % 32);
    if (addr & 32) rank = ~rank;
    return (uint64_t(rank) << 19) | (0x7ffffu ^ addr);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vopenbpu4_cim_topk_bank d;
    auto check = [&](bool ok, const char *what) {
        if (ok) return;
        std::fprintf(stderr, "FAIL bank %s addr=%u bit=%u branch=%u masks=%u count=%u\n",
                     what, unsigned(d.addr_i), unsigned(d.bit_i), unsigned(d.branch_i),
                     unsigned(d.masks_i), unsigned(d.count_i));
        std::exit(1);
    };
    uint64_t held = 0;
    bool valid = false;
    auto step = [&](unsigned addr, bool rd, bool wr, uint64_t word) {
        d.addr_i = addr;
        d.read_i = rd;
        d.write_i = wr;
        d.data_i = wr ? word : 0;
        d.clk = 0;
        d.eval();
        if (valid) check(d.data_o == held, "changed before edge");
        d.clk = 1;
        d.eval();
        if (rd) {
            held = word;
            valid = true;
        }
        if (valid) check(d.data_o == held, "read or hold");
    };
    for (unsigned i = 0; i < 640; ++i) step(i, false, true, record(i));
    for (unsigned i = 640; i-- > 0;) {
        step(i, true, false, record(i));
        if (i >= 64) continue;
        d.index_i = 2559;
        // First pass ignores stale masks, including on the first unused
        // lane. Later passes use the chosen branch of the preceding split.
        for (unsigned bit = 0; bit < 32; ++bit) {
            d.bit_i = bit;
            const bool one = (held >> (19 + bit)) & 1;
            for (unsigned mask = 0; mask < 4; ++mask)
                for (unsigned branch = 0; branch < 2; ++branch)
                    for (unsigned live = (bit != 31); live < 2; ++live) {
                        d.masks_i = mask;
                        d.branch_i = branch;
                        d.count_i = 2559 + live;
                        d.eval();
                        const bool active = bit == 31 ? live : (mask >> branch) & 1;
                        check(d.high_o == (active && one) && d.low_o == (active && !one), "split");
                    }
        }
    }
    step(0, false, true, 0);
    step(639, false, false, 0);
    step(0, true, false, 0);
    step(639, true, false, record(639));
    std::puts("PASS Top-K bank 640 records, 32 rank bits, masks, tail and holds");
}
