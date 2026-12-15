// Compare both seven-stage scorer leaf streams with RISC-V Berkeley SoftFloat.
#include "Vtb_score_fp.h"
#include "verilated.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
extern "C" {
#include "softfloat.h"
}

struct Inputs {
    uint32_t a, b, c;
};

struct Expected {
    unsigned valid = 0, tag = 0;
    uint64_t data = 0;
};

uint64_t pack(uint32_t lo, uint32_t hi) {
    return (uint64_t(hi) << 32) | lo;
}

struct Test {
    Vtb_score_fp dut;
    unsigned edge = 0;
    std::array<Expected, 7> pending{};
    Expected registered{};
    unsigned checked[3] = {};

    void compare(const char *stage, Expected want, unsigned valid, unsigned tag, uint64_t data) {
        for (unsigned lane = 0; lane < 2; ++lane) {
            unsigned v = (valid >> lane) & 1, w = (want.valid >> lane) & 1;
            unsigned t = (tag >> (6 * lane)) & 63, u = (want.tag >> (6 * lane)) & 63;
            uint32_t x = data >> (32 * lane), y = want.data >> (32 * lane);
            if (v != w || (w && (t != u || x != y))) {
                std::fprintf(stderr, "edge %u %s lane %u: valid/tag/data %u/%u/%08x expected %u/%u/%08x\n",
                             edge, stage, lane, v, t, x, w, u, y);
                std::exit(1);
            }
        }
    }

    void step(unsigned launch = 0, bool madd = false, Inputs pair = {}, Inputs add = {}, bool reset = false) {
        dut.clk = 0;
        dut.reset = reset;
        dut.launch = launch;
        dut.tag = ((edge * 13 % 64) << 6) | (madd << 4) | (edge % 16);
        dut.a = pack(pair.a, add.a);
        dut.b = pack(pair.b, add.b);
        dut.c = pair.c;
        dut.eval();

        // Sample before the rising edge. The ring entry still holds s-7.
        // Reset permits raw fault detection but cancels the destination write.
        auto &due = pending[edge % pending.size()];
        if (edge != 0) {
            compare("capture", due, dut.due, dut.due_tag, dut.result);
            compare("read", registered, dut.rd_valid, dut.rd_tag, dut.rd_data);
        }
        if (reset) {
            pending = {};
            registered = {};
        } else {
            registered = due;
            if (due.valid & 1) ++checked[(due.tag >> 4) & 1];
            if (due.valid & 2) ++checked[2];
            float32_t a{pair.a}, b{pair.b}, c{pair.c};
            uint32_t product = madd ? f32_mulAdd(a, b, c).v : f32_mul(a, b).v;
            due = {launch, dut.tag, pack(product, f32_add({add.a}, {add.b}).v)};
        }
        dut.clk = 1;
        dut.eval();
        ++edge;
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    softfloat_roundingMode = softfloat_round_near_even;
    softfloat_detectTininess = softfloat_tininess_afterRounding;
    Test test;
    test.step(0, false, {}, {}, true);
    constexpr uint32_t neg = 0x80000000, one = 0x3f800000, half = 0x3f000000;
    constexpr uint32_t min_normal = 0x00800000, max_finite = 0x7f7fffff;
    constexpr Inputs overflow{max_finite, max_finite, 0};
    constexpr Inputs cancel{one + 1, one - 2, neg | one}; // fused residual is -2^-46
    constexpr Inputs boundary{min_normal, neg | 1, 0};
    const Inputs cases[] = {
        {0, neg | one, 0}, {neg, neg, neg}, {neg, one, neg}, {one, neg | one, one},
        {1, half, 0}, {3, half, 0}, {neg | 1, half, neg}, {min_normal, half, 1},
        {min_normal - 1, 1, min_normal}, boundary,
        {min_normal, one - 1, 0}, // product halfway between subnormal and normal
        {one, 0x33800000, one}, {one + 1, 0x33800000, one + 1}, // ADD halfway ties
        {one, 0x33800000, one + 1}, // MADD tie rounds up to even
        cancel, overflow, {max_finite, 0x40000000, neg | max_finite},
        {neg | max_finite, 0x40000000, 0}, {0x7f800000, 0, 0}, {0x7fc00001, one, 0}
    };
    for (auto x : cases) {
        test.step(3, false, x, x);
        test.step(3, true, x, x);
    }

    std::mt19937 rng(0x71f00d);
    auto random = [&]() { return Inputs{uint32_t(rng()), uint32_t(rng()), uint32_t(rng())}; };
    // First sustain II=1 on both units, then mask them independently.
    for (unsigned i = 0; i < 65536; ++i) {
        auto pair = random();
        auto add = random();
        unsigned mask = i < 32768 ? 3 : rng() & 3;
        test.step(mask, i & 1, pair, add);
    }
    for (int i = 0; i < 9; ++i) test.step();

    // Cancel a launch at every age including its capture edge. Refill on
    // the very next edge and leave bubbles where stale tags would appear.
    for (int age = 1; age <= 7; ++age) {
        test.step(3, age & 1, overflow, overflow);
        for (int i = 1; i < age; ++i) test.step();
        test.step(3, true, {}, {}, true);
        test.step(3, true, cancel, boundary);
        for (int i = 0; i < 9; ++i) test.step();
    }
    test.dut.final();
    std::printf("PASS scorer FP32 RNE latency=7 II=1 MUL=%u MADD=%u ADD=%u\n",
                test.checked[0], test.checked[1], test.checked[2]);
}
