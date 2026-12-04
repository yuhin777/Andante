#include <stdint.h>
#include <math.h>
#include "common.h"
#include "stable_exp.h"
#include "openbpu4.h"

namespace {
constexpr uintptr_t panel_address = 0x10000000;
constexpr uintptr_t weight_address = 0x1002a100;
constexpr uintptr_t result_address = 0x1002a200;

uint16_t bf16(float x) {
    const auto bits = ob4_float_as_word(x);
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
unsigned lane_id() {
    unsigned lane;
    asm volatile(".insn r 0x33,0,0x60,%0,x0,x0" : "=r"(lane));
    return lane;
}
void fence() { asm volatile("fence rw,rw" ::: "memory"); }
void store_scalar(volatile void* addr, uint32_t value) {
    // A control CSR masks the following normal LSU store to the issuer.
    asm volatile("csrw 0x00a, %2\n sw %0,0(%1)\n csrw 0x00a, %3"
                 :: "r"(value),"r"(addr),"r"(1u),"r"(~0u) : "memory");
}
void store_result(volatile uint16_t* addr, uint32_t value) {
    asm volatile("csrw 0x00a,%2\n sh %0,0(%1)\n csrw 0x00a,%3"
                 :: "r"(value),"r"(addr),"r"(0xffffu),"r"(~0u) : "memory");
}
float reduce(float value, bool sum) {
    for (int offset = 16; offset; offset >>= 1) {
        const uint32_t bits = ob4_shfl_bfly(ob4_float_as_word(value), offset, 31, 0);
        const float peer = ob4_word_as_float(bits);
        value = sum ? value + peer : fmaxf(value, peer);
    }
    return value;
}
constexpr unsigned copy_barrier = 1, mma_barrier = 2;

uint32_t copy(unsigned destination, unsigned panel) {
    const uint32_t expect_err = ob4_phase_expect(copy_barrier, 1);
    const uint32_t phase = ob4_phase_arrive(copy_barrier, 1);
    const uint32_t issue_err = ob4_dxa_issue_1d(0, copy_barrier, destination,
                                                panel * (panel_bytes / 4));
    const uint32_t wait_err = ob4_phase_wait(copy_barrier, phase) != 1;
    return expect_err | issue_err | wait_err;
}
uint32_t multiply(unsigned base, bool mx, bool accum) {
    const uint32_t expect_err = ob4_phase_expect(mma_barrier, 1);
    const uint32_t phase = ob4_phase_arrive(mma_barrier, 1);
    const uint32_t bind_err = ob4_phase_bind(mma_barrier);
    uint32_t issue_err;
    if (mx)
        issue_err = ob4_issue_mxfp4(base, base + a_bytes, 0, 496, 497, accum);
    else if (accum)
        issue_err = ob4_mma_accum_bf16(base, base + a_bytes);
    else
        issue_err = ob4_mma_bf16(base, base + a_bytes);
    const uint32_t wait_err = ob4_phase_wait(mma_barrier, phase) != 1;
    return expect_err | bind_err | issue_err | wait_err;
}
// Arm both slots first so descriptor preparation cannot consume the overlap interval.
__attribute__((noinline)) uint32_t overlap_scores(unsigned upper_panel) {
    const auto copy_expect = ob4_phase_expect(copy_barrier, 1);
    const auto copy_phase = ob4_phase_arrive(copy_barrier, 1);
    const auto mma_expect = ob4_phase_expect(mma_barrier, 1);
    const auto mma_phase = ob4_phase_arrive(mma_barrier, 1);
    const auto copied = ob4_dxa_issue_1d(0, copy_barrier, panel_bytes,
                                         upper_panel * (panel_bytes / 4));
    const auto mma_bind = ob4_phase_bind(mma_barrier);
    const auto issued = ob4_issue_mxfp4(0, a_bytes, 0, 496, 497, 0);
    const auto mma_ready = ob4_phase_wait(mma_barrier, mma_phase);
    const auto copy_ready = ob4_phase_wait(copy_barrier, copy_phase);
    return copy_expect | mma_expect | copied | mma_bind | issued |
           (mma_ready != 1) | (copy_ready != 1);
}
struct loaded_word {
    float value;
    uint32_t error;
};
__attribute__((always_inline)) inline loaded_word read_tile_word(unsigned base, unsigned lane) {
    uint32_t e0, e1;
    const uint32_t lo_word = ob4_tmem_ld_word(base, lane & 15, &e0);
    const uint32_t hi_word = ob4_tmem_ld_word(base + 16, lane & 15, &e1);
    return {ob4_word_as_float(ob4_select_word(lane < 16, lo_word, hi_word)), e0 | e1};
}
__attribute__((always_inline)) inline uint32_t token_pair(float* pair, unsigned lane) {
    const auto even = read_tile_word(0, lane);
    const auto odd = read_tile_word(32, lane);
    pair[0] = even.value;
    pair[1] = odd.value;
    return even.error | odd.error;
}
}

extern "C" void kernel_main(unsigned case_id) {
    const unsigned lane = lane_id();
    auto* weights = reinterpret_cast<volatile uint16_t*>(weight_address);
    auto& out = reinterpret_cast<volatile result*>(result_address)[case_id];
    auto mark = [&](stage s) {
        // The passive LSU monitor timestamps this stage store on its acceptance edge.
        store_scalar(&out.cycles[s], uint32_t(s));
    };
    mark(begin);
    uint32_t errors = ob4_dxa_program_1d(0, panel_address,
                                         panel_count * (panel_bytes / 4),
                                         panel_bytes / 4, 4);
    ob4_window_t scales{};
    scales.words[0] = 0x807eu;
    scales.words[1] = 0x7f7fu;
    scales.words[2] = 0x7f7fu;
    errors |= ob4_tmem_st(496, &scales);
    mark(scales_ready);
    unsigned winner = 0;
    float best = -INFINITY;
    for (unsigned block = 0; block < blocks; ++block) {
        float max_token = -INFINITY;
        for (unsigned tile = 0; tile < tokens / cols; ++tile) {
            const auto first = case_id * score_panels + (block * 2 + tile) * 2;
            errors |= copy(0, first);
            errors |= overlap_scores(first + 1);
            errors |= multiply(panel_bytes, true, true);
            asm("" : "+r"(errors));
            float pair[2];
            errors |= token_pair(pair, lane);
            max_token = fmaxf(max_token, fmaxf(pair[0], pair[1]));
        }
        const float score = reduce(max_token, false);
        store_scalar(&out.scores[block], ob4_float_as_word(score));
        if (block < blocks - 1 && score > best) {
            best = score;
            winner = block;
        }
    }
    store_scalar(&out.ids[0], winner);
    store_scalar(&out.ids[1], blocks - 1);
    mark(selected);

    float partial[kept], peaks[kept], sums[kept];
    for (unsigned i = 0; i < kept; ++i) {
        const unsigned id = i ? blocks - 1 : winner;
        float logits[4];
        #pragma GCC unroll 2
        for (unsigned tile = 0; tile < 2; ++tile) {
            errors |= copy(0, key_base + id * 2 + tile);
            errors |= multiply(0, false, false);
            asm("" : "+r"(errors));
            float pair[2];
            errors |= token_pair(pair, lane);
            logits[2 * tile] = pair[0];
            logits[2 * tile + 1] = pair[1];
        }
        mark(i ? keys1_ready : keys0_ready);
        float peak = -INFINITY;
        #pragma GCC unroll 4
        for (auto& x : logits) {
            x *= 0.08838834764831845f;
            peak = fmaxf(peak, x);
        }
        peak = reduce(peak, false);
        float sum = 0;
        auto* const lane_weights = weights + lane;
        #pragma GCC unroll 4
        for (unsigned j = 0; j < 4; ++j) {
            logits[j] = stable_exp(logits[j] - peak);
            sum += logits[j];
            lane_weights[32 * j] = bf16(logits[j]);
        }
        fence();
        sum = reduce(sum, true);
        mark(i ? weights1_ready : weights0_ready);

        for (unsigned part = 0; part < tokens / 16; ++part) {
            errors |= copy(0, value_base + id * (tokens / 16) + part);
            // Each 128-byte line contains four identical 16-element rows.
            const unsigned k = 2 * (lane & 7);
            const uint32_t packed = uint32_t(weights[part * 16 + k]) |
                                    (uint32_t(weights[part * 16 + k + 1]) << 16);
            for (unsigned row = 0; row < rows; row += 4)
                errors |= ob4_store_line(row * 32, packed);
            errors |= multiply(0, false, part != 0);
        }
        uint32_t pv_err;
        const float pv = ob4_word_as_float(ob4_tmem_ld_word(0, lane & 15, &pv_err));
        errors |= pv_err;
        partial[i] = ob4_word_as_float(uint32_t(bf16(pv / sum)) << 16);
        sums[i] = sum;
        peaks[i] = peak;
        mark(i ? partial1_ready : partial0_ready);
    }
    const float peak = fmaxf(peaks[0], peaks[1]);
    const float w0 = sums[0] * stable_exp(peaks[0] - peak);
    const float w1 = sums[1] * stable_exp(peaks[1] - peak);
    store_result(out.output + (lane & 15), bf16((w0 * partial[0] + w1 * partial[1]) / (w0 + w1)));
    fence();
    store_scalar(&out.errors, errors);
    mark(output_done);
}
