#include <math.h>
#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include "vx_blackwell.h"
#include "common.h"
#include "stable_exp.h"

namespace {

void mark(result& out, stage s) {
    if (vx_thread_id() == 0) out.cycles[s] = csr_read(VX_CSR_MCYCLE);
}

__attribute__((noinline)) void issue_copy(uint8_t* local, unsigned panel, unsigned bar) {
    if (vx_thread_id() == 0)
        vx_dxa_issue_1d_wg(0, bar, local, panel * (panel_bytes / 4));
}

void stage_panel(uint8_t* local, unsigned panel) {
    vortex::barrier copied(1);
    copied.expect_tx(1);
    const auto phase = copied.arrive();
    issue_copy(local, panel, copied.id());
    copied.wait(phase);
}

__attribute__((noinline)) void issue_mma(unsigned a, unsigned flags, unsigned bar, result& out) {
    if (vx_thread_id() == 0) {
        if (vx_blackwell_mma(a, a + a_bytes, 0, flags, 496, 497, bar) != 0)
            out.errors |= 1;
    }
}

void multiply(uint8_t* local, unsigned flags, result& out) {
    const auto a = uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
    vortex::barrier done(2);
    done.expect_tx(1);
    const auto phase = done.arrive();
    issue_mma(a, flags, done.id(), out);
    done.wait(phase);
}

// The query is broadcast over the tile rows. Each lane takes two distinct tokens.
void read_token_pair(float* pair) {
    const unsigned lane = vx_thread_id();
    for (unsigned i = 0; i < 2; ++i) {
        vx_blackwell_window_t lo, hi;
        vx_blackwell_tmem_ld(32 * i, &lo);
        vx_blackwell_tmem_ld(32 * i + 16, &hi);
        const uint32_t word = lane < 16 ? lo.words[lane & 15] : hi.words[lane & 15];
        pair[i] = vx_blackwell_word_as_float(word);
    }
}

float warp_reduce(float value, bool sum) {
    for (int offset = 16; offset; offset >>= 1) {
        const auto bits = vx_shfl_bfly(vx_blackwell_float_as_word(value), offset, 31, 0);
        const float peer = vx_blackwell_word_as_float(bits);
        value = sum ? value + peer : fmaxf(value, peer);
    }
    return value;
}

uint16_t bf16(float value) {
    const auto bits = vx_blackwell_float_as_word(value);
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

} // namespace

__kernel void kernel_main(kernel_args* __UNIFORM__ args) {
    auto local = static_cast<uint8_t*>(__local_mem());
    auto weights = reinterpret_cast<uint16_t*>(local + 2 * panel_bytes);
    auto& out = reinterpret_cast<result*>(uintptr_t(args->results))[blockIdx.x];
    const unsigned lane = vx_thread_id();
    mark(out, begin);
    if (lane == 0) out.errors = 0;

    // E8M0 exponents for the two K32 groups in each K64 command.
    vx_blackwell_window_t scales{};
    scales.words[0] = 0x807e; // Q: 0.5, 2
    scales.words[1] = 0x7f7f; // K: 1, 1 (first 32 columns)
    scales.words[2] = 0x7f7f; // K: 1, 1 (last 32 columns)
    const auto status = vx_blackwell_tmem_st(496, &scales);
    if (lane == 0 && status) out.errors |= 2;
    mark(out, scales_ready);

    float best = -INFINITY;
    unsigned winner = 0;
    for (unsigned block = 0; block < blocks; ++block) {
        float max_token = -INFINITY;
        for (unsigned tile = 0; tile < tokens / cols; ++tile) {
            const auto first = blockIdx.x * score_panels + (block * 2 + tile) * 2;
            stage_panel(local, first);
            // The upper K64 panel has a different SMEM destination. Its DXA
            // transfer can overlap the lower K64 multiplication.
            vortex::barrier upper_copy(1);
            upper_copy.expect_tx(1);
            const auto phase = upper_copy.arrive();
            issue_copy(local + panel_bytes, first + 1, upper_copy.id());
            multiply(local, VX_BLACKWELL_MXFP4, out);
            upper_copy.wait(phase);
            multiply(local + panel_bytes, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_ACCUMULATE, out);
            float pair[2];
            read_token_pair(pair);
            max_token = fmaxf(max_token, fmaxf(pair[0], pair[1]));
        }
        const float score = warp_reduce(max_token, false);
        if (lane == 0) out.scores[block] = score;
        if (block < blocks - 1 && score > best) {
            best = score;
            winner = block;
        }
    }
    const unsigned ids[] = {winner, blocks - 1};
    if (lane == 0) for (unsigned i = 0; i < kept; ++i) out.ids[i] = ids[i];
    mark(out, selected);

    float partial[kept], peaks[kept], sums[kept];
    for (unsigned i = 0; i < kept; ++i) {
        float logits[4];
        for (unsigned tile = 0; tile < 2; ++tile) {
            stage_panel(local, key_base + ids[i] * 2 + tile);
            multiply(local, VX_BLACKWELL_BF16, out);
            read_token_pair(logits + 2 * tile);
        }
        mark(out, i == 0 ? keys0_ready : keys1_ready);
        float peak = -INFINITY;
        for (auto& logit : logits) {
            logit *= 0.08838834764831845f; // 1/sqrt(128), omitted features are zero
            peak = fmaxf(peak, logit);
        }
        peak = warp_reduce(peak, false);
        float sum = 0;
        for (auto& logit : logits) {
            logit = stable_exp(logit - peak);
            sum += logit;
        }
        sum = warp_reduce(sum, true);
        for (unsigned i = 0; i < 4; ++i)
            weights[32 * i + lane] = bf16(logits[i]);
        vx_fence();
        mark(out, i == 0 ? weights0_ready : weights1_ready);

        for (unsigned part = 0; part < tokens / 16; ++part) {
            stage_panel(local, value_base + ids[i] * (tokens / 16) + part);
            auto row_a = reinterpret_cast<uint16_t*>(local) + lane * 16;
            for (unsigned k = 0; k < 16; ++k) row_a[k] = weights[part * 16 + k];
            vx_fence();
            multiply(local, VX_BLACKWELL_BF16 | (part ? VX_BLACKWELL_ACCUMULATE : 0), out);
        }
        vx_blackwell_window_t output;
        vx_blackwell_tmem_ld(0, &output);
        const auto word = output.words[lane & 15];
        partial[i] = vx_blackwell_word_as_float(uint32_t(bf16(vx_blackwell_word_as_float(word) / sum)) << 16);
        peaks[i] = peak;
        sums[i] = sum;
        mark(out, i == 0 ? partial0_ready : partial1_ready);
    }
    // exp(LSE_i - m) = sum_i * exp(peak_i - m).
    const float peak = fmaxf(peaks[0], peaks[1]);
    const float w0 = sums[0] * stable_exp(peaks[0] - peak);
    const float w1 = sums[1] * stable_exp(peaks[1] - peak);
    if (lane < dim) out.output[lane] = bf16((w0 * partial[0] + w1 * partial[1]) / (w0 + w1));
    vx_fence();
    mark(out, output_done);
}
