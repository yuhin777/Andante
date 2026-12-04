#include <stdint.h>
#include <math.h>
#include "common.h"
#include "stable_exp.h"
#include "openbpu4.h"

namespace {
constexpr uintptr_t panel_address = 0x10000000;
constexpr uintptr_t exchange_address = 0x1002a000;
constexpr uintptr_t weight_address = exchange_address + 256;
constexpr uintptr_t result_address = exchange_address + 512;

uint32_t word(float x) { uint32_t w; __builtin_memcpy(&w, &x, sizeof(w)); return w; }
uint32_t choose(uint32_t condition, uint32_t yes, uint32_t no) {
    // Keep both lane groups on the same control-flow path when selecting a half window.
    uint32_t mask, difference;
    asm("sub %0,zero,%2\n xor %1,%3,%4\n and %1,%1,%0\n xor %1,%1,%4"
        : "=&r"(mask), "=&r"(difference) : "r"(condition), "r"(yes), "r"(no));
    return difference;
}
float fp32(uint32_t w) { float x; __builtin_memcpy(&x, &w, sizeof(x)); return x; }
uint16_t bf16(float x) {
    const auto bits = word(x);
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
float reduce(float value, unsigned lane, bool sum) {
    auto* tmp = reinterpret_cast<volatile float*>(exchange_address);
    for (unsigned stride = 16; stride; stride >>= 1) {
        tmp[lane] = value;
        fence();
        const float peer = tmp[lane ^ stride];
        fence();
        value = sum ? value + peer : fmaxf(value, peer);
    }
    return value;
}
constexpr unsigned copy_barrier = 1, mma_barrier = 2;

unsigned register_event(unsigned slot, uint32_t& errors) {
    errors |= ob4_phase_expect(slot, 1);
    const unsigned phase = ob4_phase_arrive(slot, 1);
    errors |= ob4_phase_bind(slot);
    return phase;
}
void copy(unsigned destination, unsigned panel, uint32_t& errors) {
    const auto phase = register_event(copy_barrier, errors);
    errors |= ob4_copy_panel(panel_address + panel * panel_bytes, destination);
    errors |= ob4_phase_wait(copy_barrier, phase) != 1;
}
void multiply(unsigned base, bool mx, bool accum, uint32_t& errors) {
    const auto phase = register_event(mma_barrier, errors);
    if (mx)
        errors |= ob4_issue_mxfp4(base, base + a_bytes, 0, 496, 497, accum);
    else if (accum)
        errors |= ob4_mma_accum_bf16(base, base + a_bytes);
    else
        errors |= ob4_mma_bf16(base, base + a_bytes);
    errors |= ob4_phase_wait(mma_barrier, phase) != 1;
}
// Arm both slots first so descriptor preparation cannot consume the overlap interval.
__attribute__((noinline)) void overlap_scores(unsigned upper_panel, uint32_t& errors) {
    const auto copy_expect = ob4_phase_expect(copy_barrier, 1);
    const auto copy_phase = ob4_phase_arrive(copy_barrier, 1);
    const auto mma_expect = ob4_phase_expect(mma_barrier, 1);
    const auto mma_phase = ob4_phase_arrive(mma_barrier, 1);
    const auto copy_bind = ob4_phase_bind(copy_barrier);
    const auto copied = ob4_copy_panel(panel_address + upper_panel * panel_bytes, panel_bytes);
    const auto mma_bind = ob4_phase_bind(mma_barrier);
    const auto issued = ob4_issue_mxfp4(0, a_bytes, 0, 496, 497, 0);
    const auto mma_ready = ob4_phase_wait(mma_barrier, mma_phase);
    const auto copy_ready = ob4_phase_wait(copy_barrier, copy_phase);
    errors |= copy_expect | mma_expect | copy_bind | copied | mma_bind | issued |
              (mma_ready != 1) | (copy_ready != 1);
}
void token_pair(float* pair, unsigned lane) {
    for (unsigned i = 0; i < 2; ++i) {
        ob4_load16(32 * i);
        const auto lo = ob4_window_get(lane & 15);
        ob4_load16(32 * i + 16);
        const auto hi = ob4_window_get(lane & 15);
        pair[i] = fp32(choose(lane < 16, lo, hi));
    }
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
    for (unsigned i = 0; i < 16; ++i)
        ob4_window_set(i, i == 0 ? 0x807eu : (i < 3 ? 0x7f7fu : 0u));
    uint32_t errors = ob4_store16(496);
    mark(scales_ready);
    unsigned winner = 0;
    float best = -INFINITY;
    for (unsigned block = 0; block < blocks; ++block) {
        float max_token = -INFINITY;
        for (unsigned tile = 0; tile < tokens / cols; ++tile) {
            const auto first = case_id * score_panels + (block * 2 + tile) * 2;
            copy(0, first, errors);
            overlap_scores(first + 1, errors);
            multiply(panel_bytes, true, true, errors);
            float pair[2];
            token_pair(pair, lane);
            max_token = fmaxf(max_token, fmaxf(pair[0], pair[1]));
        }
        const float score = reduce(max_token, lane, false);
        store_scalar(&out.scores[block], word(score));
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
        for (unsigned tile = 0; tile < 2; ++tile) {
            copy(0, key_base + id * 2 + tile, errors);
            multiply(0, false, false, errors);
            token_pair(logits + 2 * tile, lane);
        }
        mark(i ? keys1_ready : keys0_ready);
        float peak = -INFINITY;
        for (auto& x : logits) {
            x *= 0.08838834764831845f;
            peak = fmaxf(peak, x);
        }
        peak = reduce(peak, lane, false);
        float sum = 0;
        for (unsigned j = 0; j < 4; ++j) {
            logits[j] = stable_exp(logits[j] - peak);
            sum += logits[j];
            weights[32 * j + lane] = bf16(logits[j]);
        }
        fence();
        sum = reduce(sum, lane, true);
        mark(i ? weights1_ready : weights0_ready);

        for (unsigned part = 0; part < tokens / 16; ++part) {
            copy(0, value_base + id * (tokens / 16) + part, errors);
            // Each 128-byte line contains four identical 16-element rows.
            const unsigned k = 2 * (lane & 7);
            const uint32_t packed = uint32_t(weights[part * 16 + k]) |
                                    (uint32_t(weights[part * 16 + k + 1]) << 16);
            for (unsigned row = 0; row < rows; row += 4)
                ob4_store_line(row * 32, packed);
            multiply(0, false, part != 0, errors);
        }
        ob4_load16(0);
        const float pv = fp32(ob4_window_get(lane & 15));
        partial[i] = fp32(uint32_t(bf16(pv / sum)) << 16);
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
