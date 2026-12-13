// Compare the two unscaled partials returned by q_slice against signed integer dots.
#include "Vq_slice.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using Block = std::array<std::uint32_t, 4>;
using Sums = std::array<int, 3>;  // Two sums and a nonzero-product flag.
enum Op { idle, program, compute };

Sums reference(const Block& q, const Block& k) {
    constexpr int twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    Sums sums{};
    for (int i = 0; i < 32; ++i) {
        int shift = 4 * (i % 8);
        int product = twice[(q[i / 8] >> shift) & 15] * twice[(k[i / 8] >> shift) & 15];
        sums[i / 16] += product;
        sums[2] |= (product != 0);
    }
    return sums;
}

int signed13(unsigned bits) {
    return int(bits & 0xfff) - int(bits & 0x1000);
}

Block repeat(unsigned nibble) {
    Block x;
    x.fill(nibble * 0x11111111u);
    return x;
}

struct Test {
    Vq_slice dut;
    std::array<Block, 32> rows{};
    int edges = 0, dots = 0;
    Sums sums{};
    bool valid = false;

    void tick(Op op, unsigned addr, const Block& x, bool step = true, bool reset = false) {
        dut.clk = 0;
        dut.rst = reset;
        dut.step = step;
        dut.program_row = op == program;
        dut.compute = op == compute;
        dut.addr = addr;
        for (int w = 0; w < 4; ++w) {
            dut.q_in[w] = op == program ? x[w] : ~x[w];
            dut.key[w] = op == compute ? x[w] : ~x[w];
        }
        dut.eval();
        dut.clk = 1;
        dut.eval();
        ++edges;
        if (reset) {
            valid = false;
            sums = {};
        } else if (step) {
            if (op == program) rows[addr] = x;
            valid = op == compute;
            if (valid) {
                ++dots;
                sums = reference(rows[addr], x);
            }
        }
        const Sums actual = {signed13(dut.sum_lo), signed13(dut.sum_hi), dut.any_product};
        if (dut.valid != valid || actual != sums) {
            std::cerr << "edge=" << edges << " addr=" << addr << " valid=" << int(dut.valid)
                      << " partials=" << actual[0] << ',' << actual[1] << " expected valid=" << valid
                      << " partials=" << sums[0] << ',' << sums[1] << '\n';
            throw std::runtime_error("SRAM-CIM block mismatch");
        }
    }
};
}  // namespace

int main() {
    Test t;
    t.tick(idle, 0, {}, false, true);
    // Every code pair, including both zeros and +/-2304 at each output.
    for (unsigned q = 0; q < 16; ++q) {
        t.tick(program, 31, repeat(q));
        for (unsigned k = 0; k < 16; ++k) t.tick(compute, 31, repeat(k));
    }
    // Equal and opposite extrema must survive separately until alignment.
    t.tick(compute, 31, {0x77777777u, 0x77777777u, 0xffffffffu, 0xffffffffu});
    // Cancellation and disjoint nonzero lanes both give two zero sums.
    t.tick(program, 31, {0x22u, 0, 0, 0});
    t.tick(compute, 31, {0xa2u, 0, 0, 0});
    t.tick(compute, 31, {0x200u, 0, 0, 0});
    // Freeze a valid response through a write and a different key. Reset takes
    // priority over step and neither clears nor programs the resident row.
    t.tick(program, 31, repeat(0), false);
    t.tick(compute, 31, repeat(1), false);
    t.tick(compute, 31, repeat(7));
    t.tick(idle, 0, {}, false, true);
    t.tick(compute, 31, repeat(7));
    t.tick(program, 31, repeat(0), true, true);
    t.tick(compute, 31, repeat(7));
    t.tick(idle, 0, {});

    std::mt19937 rng(66032);
    auto block = [&]() {
        Block x;
        for (auto& word : x) word = std::uint32_t(rng());
        return x;
    };
    for (int i = 0; i < 32; ++i) t.tick(program, i, block());
    // Probe each lane individually to distinguish wiring and address errors.
    for (int i = 0; i < 32; ++i) {
        Block k{};
        k[i / 8] = 7u << (4 * (i % 8));
        for (int row = 0; row < 32; ++row) t.tick(compute, row, k);
    }
    for (int n = 0; n < 10000; ++n) {
        const unsigned op = rng() % 8, addr = rng() % 32;
        const bool step = rng() % 4 != 0, reset = rng() % 211 == 0;
        t.tick(op < 5 ? compute : op < 7 ? program : idle, addr, block(), step, reset);
    }
    t.dut.final();
    std::cout << "q_slice edges=" << t.edges << " dots=" << t.dots << " passed\n";
}
