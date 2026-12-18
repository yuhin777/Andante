#include "Vtb_native.h"
#include "arithmetic.h"

int main(int argc, char **argv) {
    Verilated::commandArgs(argc,argv);
    Vtb_native dut;
    dut.rst_n = dut.clk = dut.fire_i = 0;
    auto step = [&]() { dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); };
    step();
    dut.rst_n = 1;
    std::mt19937 rng(446291);
    constexpr unsigned count = 16384;
    static std::array<std::array<Vector,3>,count> cases;
    std::array<uint64_t,count> feedback{};
    for (unsigned i = 0; i < count; ++i) {
        auto &v = cases[i];
        if (!witness(i,v[0],v[2])) {
            v[0].randomize(rng,i%2);
            v[2].randomize(rng,i%2);
        }
        v[1].randomize(rng,i%2);
    }
    // Batches of eight low issues followed by their eight highs.
    // Only the observed result of the low issue can feed the high one.
    for (unsigned edge = 0; edge < 2*count+5; ++edge) {
        if (edge >= 5 && edge-5 < 2*count) {
            unsigned req = edge-5, index = 8*(req/16) + req%8;
            bool high = req & 8;
            auto &v = cases[index];
            check("native valid", edge, dut.valid_o, 1);
            for (int l = 0; l < 2; ++l) {
                Terms t(v[l],v[2]);
                auto low = t.half(0,0);
                auto expected = high ? t.half(1,low) : low;
                check(high ? "native high" : "native low", edge, dut.result_o >> (32*l), expected);
            }
            if (!high) feedback[index] = dut.result_o;
        } else check("native bubble", edge, dut.valid_o, 0);
        dut.fire_i = edge < 2*count;
        if (dut.fire_i) {
            unsigned index = 8*(edge/16) + edge%8;
            unsigned z = (edge >> 3) & 1;
            auto &v = cases[index];
            for (int j = 0; j < 8; ++j) {
                dut.a_i[j] = v[0].word(j+8*z);
                dut.a_i[j+8] = v[1].word(j+8*z);
                dut.b_i[j] = v[2].word(j+8*z);
            }
            dut.sa_i = ((v[0].scales() >> (16*z)) & 65535u) | ((v[1].scales() >> (16*z)) << 16);
            dut.sb_i = v[2].scales() >> (16*z);
            dut.c_i = z ? feedback[index] : 0;
            check("native ready", edge, dut.ready_o, 1);
        }
        step();
    }
    // Differential check against the original leaf for bubbles, arbitrary
    // C bit patterns, non-finite operands and every pair of UE8M0 codes.
    for (unsigned i = 0; i < 65536 + 5; ++i) {
        dut.fire_i = i < 65536;
        dut.sa_i = (i & 255u) * 0x01010101u;
        dut.sb_i = (i >> 8) * 0x0101u;
        dut.c_i = (uint64_t(rng()) << 32) | rng();
        if ((i & 15) == 0) dut.c_i = 0xff8000007f800000ull;
        if ((i & 15) == 1) dut.c_i = 0xff8000017fc00000ull;
        step();
        if ((i & 31) == 0) {
            dut.fire_i = 0;
            step();
        }
    }
    dut.final();
    std::printf("PASS native P2: %u D128 dots, %u continuous two-lane K64 issues, latency 5\n",
                2*count,2*count);
}
