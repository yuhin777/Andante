#include "layout.h"
// The register-window encoding and word conversions carry over from M32.
#include "openbpu4.h"

namespace {
using namespace m3;
constexpr unsigned copy_slot = 0, compute_slot = 1;
constexpr unsigned staged = 0x1000, weights = 0x4000;
constexpr unsigned smem = 0x08000000;
#ifdef M3_IDX
constexpr unsigned idx_slot = 2, query_lines = 2;
constexpr uintptr_t descriptor = smem + 0xff80, idx_result = smem + 0xe000;
#else
constexpr unsigned query_lines = query_bytes / 128;
#endif

// CUSTOM-2 operation number is (funct7 << 3) | funct3.
enum operation {
    mma_cmd = 0, mma_commit = 1, dxa_desc = 4, dxa_issue = 5,
    bar_init = 8, arrive_expect_tx = 10, phase_wait = 12,
    fence_async_smem = 14, fence_gmem = 15, shfl_bfly = 18, idx_submit = OB4_IDX_SUBMIT_OP
};

template<operation op>
inline unsigned command(uint64_t a, uint64_t b) {
    if constexpr (op == idx_submit) return ob4_idx_submit(a, b);
    uint64_t status;
    asm volatile(".insn r 0x5b, %3, %4, %0, %1, %2"
                 : "=r"(status) : "r"(a), "r"(b), "i"(op & 7), "i"(op >> 3) : "memory");
    return status;
}

void store_scalar(volatile void* addr, uint32_t value) {
    asm volatile("csrw 0x00a, %2\n sw %0,0(%1)\n csrw 0x00a, %3"
                 :: "r"(value), "r"(addr), "r"(1u), "r"(255u) : "memory");
}

enum product { index_k64, qk_k16, pv_k16 };

struct pipeline {
    unsigned errors = 0, phase = 0;

    void init(uintptr_t pool) {
        errors |= command<bar_init>(copy_slot, 1);
        errors |= command<bar_init>(compute_slot, 1);
#ifdef M3_IDX
        errors |= command<bar_init>(idx_slot, 1);
#endif
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned lines = i == 0 ? query_lines : i == 1 ? 8 : 4;
            errors |= command<dxa_desc>(pool, i | (lines << 6) | ((pool_bytes/64) << 16));
        }
    }

    // One byte budget covers the whole batch. Descriptors use byte coordinates.
    void copy(unsigned desc, unsigned src, unsigned dst, unsigned size, unsigned count) {
        const unsigned old = command<arrive_expect_tx>(copy_slot, size * count);
        for (unsigned i = 0; i < count; ++i) {
            const unsigned req = (dst + size*i) | (desc << 16) | (copy_slot << 19) | (1 << 23);
            errors |= command<dxa_issue>(req, src + size*i);
        }
        errors |= command<phase_wait>(copy_slot, old) != 1;
    }

    void mma(unsigned a, unsigned b, unsigned d, product kind, bool accum) {
        const bool mx = kind == index_k64, pv = kind == pv_k16;
        const uint64_t lhs = a | (uint64_t(d) << 24) | (mx ? 496ull << 40 : 0);
        const uint64_t rhs = b | ((pv ? 1u : 2u) << 16) | (unsigned(accum) << 21)
                           | (mx ? (497ull << 40) | (2u << 18) : 0);
        errors |= command<mma_cmd>(lhs, rhs);
    }

    void commit() { errors |= command<mma_commit>(compute_slot, 0); }
    void wait() {
        errors |= command<phase_wait>(compute_slot, phase) != 1;
        phase ^= 1;
    }

    // All eight query rows match. Lane i consumes columns i and i+8.
    void read(unsigned base, unsigned lane, float* pair) {
        ob4_window_t w;
        errors |= ob4_tmem_ld(base, &w);
        pair[0] = ob4_word_as_float(w.words[lane]);
        pair[1] = ob4_word_as_float(w.words[lane + 8]);
    }
};

uint16_t bf16(float x) {
    const unsigned bits = ob4_float_as_word(x);
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

float maximum(float a, float b) {
    float x;
    asm("fmax.s %0,%1,%2" : "=f"(x) : "f"(a), "f"(b));
    return x;
}

float reduce(float x, bool sum) {
    for (unsigned delta = 4; delta; delta >>= 1) {
        const float y = ob4_word_as_float(command<shfl_bfly>(ob4_float_as_word(x), (7 << 6) | delta));
        x = sum ? x + y : maximum(x, y);
    }
    return x;
}

// Materialize constants with integer immediates. I-RAM has no LSU port.
unsigned literal_bits(unsigned bits) {
    asm("" : "+r"(bits));
    return bits;
}

float literal(float x) {
    return ob4_word_as_float(literal_bits(ob4_float_as_word(x)));
}

// Same range reduction and polynomial as stable_exp.h. The fixture's QK
// differences are in [-18,0] before scaling, so 2^n is always normal.
float exp_weight(float x) {
    const int n = int(x * literal(1.4426950408889634f) - literal(0.5f));
    float r = __builtin_fmaf(float(n), literal(-0.693145751953125f), x);
    r = __builtin_fmaf(float(n), literal(-1.428606765330187e-6f), r);
    float y = literal(1.0f / 5040.0f);
    y = __builtin_fmaf(y, r, literal(1.0f / 720.0f));
    y = __builtin_fmaf(y, r, literal(1.0f / 120.0f));
    y = __builtin_fmaf(y, r, literal(1.0f / 24.0f));
    y = __builtin_fmaf(y, r, literal(1.0f / 6.0f));
    y = __builtin_fmaf(y, r, literal(0.5f));
    y = __builtin_fmaf(y, r, literal(1.0f));
    return __builtin_fmaf(y, r, literal(1.0f)) * ob4_word_as_float(unsigned(n + 127) << 23);
}

#ifdef M3_IDX
void prepare_idx(uintptr_t pool, unsigned hart, unsigned c) {
    auto* d = reinterpret_cast<volatile uint32_t*>(descriptor);
    store_scalar(d, 1u | (2u << 16) | (1u << 24));  // Version, E14 mode, rows.
    store_scalar(d + 1, 383);
    store_scalar(d + 2, 0);
    store_scalar(d + 3, 2*hart + c);
    store_scalar(d + 4, uint32_t(pool));
    store_scalar(d + 5, pool >> 32);
    for (unsigned i = 6; i < 10; ++i) store_scalar(d + i, 0);
    const uintptr_t kval = pool + mx_keys + c*blocks*2*block_bytes;
    store_scalar(d + 10, uint32_t(kval));
    store_scalar(d + 11, kval >> 32);
    for (unsigned i = 12; i < 32; ++i) store_scalar(d + i, 0);
}

unsigned read_idx(volatile result& out, unsigned logical_case, unsigned* ids) {
    const auto* row = reinterpret_cast<volatile const uint32_t*>(idx_result);
    ids[0] = row[0];
    ids[1] = row[1];
    store_scalar(&out.ids[0], ids[0]);
    store_scalar(&out.ids[1], ids[1]);
    unsigned errors = (ids[0] != (logical_case ^ 1u)) | (ids[1] != blocks - 1);
    for (unsigned i = kept; i < 16; ++i) errors |= row[i] != UINT32_MAX;
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned bits = row[16 + b];
        store_scalar(&out.scores[b], bits);
        const unsigned expected = b == blocks - 1 ? ob4_float_as_word(-10.75f)
                                : b == logical_case ? ob4_float_as_word(17.f)
                                                    : ob4_float_as_word(48.f);
        errors |= bits != expected;
    }
    for (unsigned i = 16 + blocks; i < 32; ++i) errors |= row[i] != 0;
    return errors;
}
#else
float score(pipeline& pipe, unsigned src, unsigned lane) {
    float best = literal(-__builtin_inff());
    for (unsigned t = 0; t <= 4; ++t) {
        // Stage the next pair during the prior MMA, then read the prior D
        // during this pair's computation. Each pair owns distinct SMEM and D.
        const unsigned b = staged + t * 2048;
        if (t < 4) pipe.copy(1, src + t*2048, b, 1024, 2);
        if (t) pipe.wait();
        if (t == 0) {
            pipe.mma(0, b, 0, index_k64, false);
            pipe.mma(256, b+1024, 0, index_k64, true);
            pipe.commit();
            continue;
        }
        // Keep the next launch adjacent to the previous tile's first LD16.
        // Saving registers between the two can hide all window overlap at P=4.
        if (t != 4) {
            pipe.mma(0, b, t*32, index_k64, false);
            pipe.mma(256, b+1024, t*32, index_k64, true);
            pipe.commit();
        }
        float pair[2];
        pipe.read((t-1)*32, lane, pair);
        best = maximum(best, maximum(pair[0], pair[1]));
        pipe.read((t-1)*32 + 16, lane, pair);
        best = maximum(best, maximum(pair[0], pair[1]));
    }
    return reduce(best, false);
}
#endif
}

extern "C" void kernel_main(unsigned c, unsigned lane, unsigned hart) {
    const unsigned stride = *reinterpret_cast<volatile uint32_t*>(ddr + pool_stride_addr);
    auto& out = reinterpret_cast<volatile result*>(ddr + output_offset + hart*workspace)[c];
    auto mark = [&](stage s) { store_scalar(&out.cycles[s], s); };
    mark(begin);
    pipeline pipe;
    pipe.init(ddr + hart*stride);
#ifdef M3_IDX
    pipe.copy(0, 512, 512, 256, 1);
    prepare_idx(ddr + hart*stride, hart, c);
    mark(scales_ready);
    pipe.errors |= command<fence_async_smem>(0, 0);
    const unsigned status = command<idx_submit>(descriptor, idx_slot);
    pipe.errors |= status;
    unsigned ids[kept];
    if (!status) pipe.errors |= command<phase_wait>(idx_slot, 0) != 1;
    if (!pipe.errors) pipe.errors |= read_idx(out, c ^ (stride ? hart & 1u : 0u), ids);
    if (pipe.errors) {
        store_scalar(&out.errors, pipe.errors);
        command<fence_gmem>(0, 0);
        return;
    }
#else
    pipe.copy(0, 0, 0, query_bytes, 1);
    ob4_window_t scales{};
    // Q scales are 0.5 and 2.0. Four columns cover 32 unit-scaled keys.
    scales.words[0] = literal_bits(0x807e);
    for (unsigned j = 1; j <= 4; ++j) scales.words[j] = literal_bits(0x7f7f);
    pipe.errors |= ob4_tmem_st(496, &scales);
    mark(scales_ready);

    float scores[blocks];
    for (unsigned b = 0; b < blocks; ++b) {
        scores[b] = score(pipe, mx_keys + (c*blocks + b)*2*block_bytes, lane);
        store_scalar(&out.scores[b], ob4_float_as_word(scores[b]));
    }
    const unsigned winner = scores[1] > scores[0];
    store_scalar(&out.ids[0], winner);
    store_scalar(&out.ids[1], blocks - 1);
#endif
    mark(selected);

    float partial[kept][2], peaks[kept], sums[kept];
    for (unsigned i = 0; i < kept; ++i) {
#ifdef M3_IDX
        const unsigned id = ids[i];
#else
        const unsigned id = i ? blocks - 1 : winner;
#endif
        pipe.copy(1, keys + id*block_bytes, staged, 1024, 4);
        for (unsigned j = 0; j < 4; ++j)
            pipe.mma(512, staged + j*1024, j*32, qk_k16, false);
        pipe.commit();
        pipe.wait();
        float logits[16];
        for (unsigned j = 0; j < 8; ++j) pipe.read(16*j, lane, logits + 2*j);
        mark(i ? keys1_ready : keys0_ready);

        float peak = literal(-__builtin_inff());
        for (float& x : logits) {
            x *= literal(0.08838834764831845f);
            peak = maximum(peak, x);
        }
        peaks[i] = reduce(peak, false);
        float sum = 0;
        auto* p = reinterpret_cast<volatile uint16_t*>(smem + weights);
        for (unsigned j = 0; j < 16; ++j) {
            const float w = exp_weight(logits[j] - peaks[i]);
            sum += w;
            // Each group of 16 tokens forms one replicated M8K16 operand.
            for (unsigned r = 0; r < 8; ++r)
                p[(j/2)*128 + r*16 + (j%2)*8 + lane] = bf16(w);
        }
        pipe.errors |= command<fence_async_smem>(0, 0);
        sums[i] = reduce(sum, true);
        mark(i ? weights1_ready : weights0_ready);

        pipe.copy(2, values + id*block_bytes, staged, 512, 8);
        for (unsigned j = 0; j < 8; ++j)
            pipe.mma(weights + j*256, staged + j*512, 0, pv_k16, j != 0);
        pipe.commit();
        pipe.wait();
        pipe.read(0, lane, partial[i]);
        for (float& x : partial[i])
            x = ob4_word_as_float(unsigned(bf16(x / sums[i])) << 16);
        mark(i ? partial1_ready : partial0_ready);
    }

    const float peak = maximum(peaks[0], peaks[1]);
    const float w0 = sums[0] * exp_weight(peaks[0] - peak);
    const float w1 = sums[1] * exp_weight(peaks[1] - peak);
    for (unsigned j = 0; j < 2; ++j)
        out.output[8*j + lane] = bf16((w0*partial[0][j] + w1*partial[1][j]) / (w0 + w1));
    store_scalar(&out.errors, pipe.errors);
    mark(output_done);
    command<fence_gmem>(0, 0);
}
