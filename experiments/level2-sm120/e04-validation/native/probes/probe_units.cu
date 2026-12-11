// Compute unit latency, issue throughput (1..12 warps/partition), mixed-pair
// interference, and intra/multi-CTA partition arbitration probes for RTX 5090 (SM120).
// Reused PTX instruction encodings and validation idioms from:
//   - workspace/sm120-analytical/model/sm120-analytical/probes/independent.cu (rev cfe35f5)
//   - experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/timing/bf16-straight.cu (rev c4e36a7)
//   - experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/timing/k64-mixed.cu (rev c4e36a7)
//   - experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/mma-e4m3.cu (rev c4e36a7)

#include "common.cuh"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace sm120_probe;

enum UnitKind {
    U_FFMA = 0,
    U_IMAD = 1,
    U_MUFU_SIN = 2,
    U_MUFU_EX2 = 3,
    U_HMMA_BF16_ACC = 4,
    U_HMMA_BF16_OP = 5,
    U_MMA_FP8_ACC = 6,
};

enum MixPair {
    MIX_FFMA_HMMA = 0,
    MIX_FFMA_MUFU = 1,
    MIX_FFMA_IMAD = 2,
};

enum MixMode {
    MODE_INTERLEAVE_1_1 = 0,
    MODE_INTERLEAVE_4_1 = 1,
    MODE_SPLIT_WARPS = 2,
};

struct TimingRec {
    U64 start_c;
    U64 end_c;
    U64 start_ns;
    U64 end_ns;
    U32 sm;
};

constexpr U32 kImadMul = 1664525u;
constexpr U32 kImadAdd = 1013904223u;

inline U32 imad_advance(U32 x, U32 steps) {
    U32 a = kImadMul;
    U32 b = kImadAdd;
    for (U32 n = steps; n > 0; n >>= 1) {
        if (n & 1u) {
            x = a * x + b;
        }
        b = a * b + b;
        a *= a;
    }
    return x;
}

__device__ __forceinline__ void mma_bf16(float* d, U32 a, U32 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_bf16_same(float* d, U32 ab) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ab));
}

__device__ __forceinline__ void mma_fp8(float* d, U32 a) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a));
}

// ---------------------------------------------------------------------------
// 1. Dependent latency chain kernel (1 warp, chains=1, ops=2048)
// ---------------------------------------------------------------------------
template <int KIND>
__global__ void dep_latency_kernel(int ops, TimingRec* rec, float* f_out, U32* u_out) {
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();
    float f = 1.0f;
    U32 u = static_cast<U32>(lane + 1);
    float sin_v = 0.5f + 0.001f * static_cast<float>(lane);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (KIND == U_HMMA_BF16_OP) {
        d[0] = 1.0f;
        d[1] = 1.0f;
        d[2] = 1.0f;
        d[3] = 1.0f;
    }

    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    // Unroll 64 dependent operations per loop back-edge so branch overhead (< 0.3 cyc/op)
    // does not mask true per-instruction latency.
    const int outer = ops / 64;
    #pragma unroll 1
    for (int o = 0; o < outer; ++o) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            if constexpr (KIND == U_FFMA) {
                asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f));
            } else if constexpr (KIND == U_IMAD) {
                asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(u) : "r"(kImadMul), "r"(kImadAdd));
            } else if constexpr (KIND == U_MUFU_SIN) {
                asm volatile("sin.approx.f32 %0, %0;" : "+f"(sin_v));
            } else if constexpr (KIND == U_MUFU_EX2) {
                // 0.5 * 2^x has an attracting fixed point at x = 1.0 (stays finite/normal).
                asm volatile("ex2.approx.f32 %0, %0;" : "+f"(f));
                asm volatile("mul.rn.f32 %0, %0, 0f3f000000;" : "+f"(f));
            } else if constexpr (KIND == U_HMMA_BF16_ACC) {
                mma_bf16(d, 0x3f803f80u, 0x3f803f80u);
            } else if constexpr (KIND == U_HMMA_BF16_OP) {
                // Convert D -> BF16x2 operand A; B = 1/16 (0x3d803d80) keeps D = 1.0 fixed.
                U32 a_packed = 0;
                asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(a_packed) : "f"(d[1]), "f"(d[0]));
                d[0] = 0.0f;
                d[1] = 0.0f;
                d[2] = 0.0f;
                d[3] = 0.0f;
                mma_bf16(d, a_packed, 0x3d803d80u);
            } else if constexpr (KIND == U_MMA_FP8_ACC) {
                mma_fp8(d, 0x38383838u);
            }
        }
    }

    __syncwarp();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();

    if (lane == 0) {
        rec[0] = TimingRec{c0, c1, ns0, ns1, sm};
    }
    if constexpr (KIND == U_IMAD) {
        u_out[lane] = u;
    } else if constexpr (KIND == U_MUFU_SIN) {
        f_out[lane] = sin_v;
    } else if constexpr (KIND == U_HMMA_BF16_ACC || KIND == U_HMMA_BF16_OP || KIND == U_MMA_FP8_ACC) {
        f_out[lane] = d[0] + d[1] + d[2] + d[3];
    } else {
        f_out[lane] = f;
    }
}

// ---------------------------------------------------------------------------
// 2. Independent throughput kernels (8 ops/round across CHAINS independent chains)
//    Split 1-CTA (max 1024 threads, 1 CTA/SM) and 2-CTA (max 768 threads, 2 CTAs/SM)
//    so 1-CTA CHAINS=8 has ample registers and 2-CTA fits <= 40 regs with zero spills.
// ---------------------------------------------------------------------------
template <int KIND, int CHAINS>
__device__ __forceinline__ void indep_tput_body(int rounds, U32 mma_a, U32 mma_b,
                                                TimingRec* cta_rec, float* f_sink, U32* u_sink) {
    __shared__ U64 s_ns0;
    __shared__ U64 s_c0;

    float f[CHAINS];
    U32 u[CHAINS];
    float d[CHAINS][4];
    if constexpr (KIND == U_IMAD) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            u[c] = static_cast<U32>(lane + c + 1);
        }
    } else if constexpr (KIND == U_HMMA_BF16_ACC || KIND == U_MMA_FP8_ACC) {
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                d[c][k] = 0.0f;
            }
        }
    } else if constexpr (KIND == U_MUFU_SIN) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            f[c] = 0.25f + 0.05f * static_cast<float>(c) + 0.001f * static_cast<float>(lane);
        }
    } else if constexpr (KIND == U_MUFU_EX2) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            f[c] = 0.5f + 0.01f * static_cast<float>(c) + 0.0001f * static_cast<float>(lane);
        }
    } else {
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            f[c] = 1.0f + 0.001f * static_cast<float>(c);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        s_ns0 = global_timer_ns();
        s_c0 = clock64();
    }
    __syncthreads();

    // Unroll 4 rounds (32 ops per loop back-edge) to avoid scalar branch bottleneck on high-rate pipes.
    const int outer = rounds / 4;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ch = i % CHAINS;
                if constexpr (KIND == U_FFMA) {
                    asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[ch]));
                } else if constexpr (KIND == U_IMAD) {
                    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(u[ch]) : "r"(kImadMul), "r"(kImadAdd));
                } else if constexpr (KIND == U_MUFU_SIN) {
                    asm volatile("sin.approx.f32 %0, %0;" : "+f"(f[ch]));
                } else if constexpr (KIND == U_MUFU_EX2) {
                    asm volatile("ex2.approx.f32 %0, %0;" : "+f"(f[ch]));
                    asm volatile("mul.rn.f32 %0, %0, 0f3f000000;" : "+f"(f[ch]));
                } else if constexpr (KIND == U_HMMA_BF16_ACC) {
                    mma_bf16_same(d[ch], mma_a);
                } else if constexpr (KIND == U_MMA_FP8_ACC) {
                    mma_fp8(d[ch], mma_a);
                }
            }
        }
    }

    __syncthreads();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();
    const U32 sm = sm_id();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x == 0) {
        cta_rec[blockIdx.x] = TimingRec{s_c0, c1, s_ns0, ns1, sm};
    }

    if constexpr (KIND == U_IMAD) {
        U32 s = 0;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            s += u[c];
        }
        u_sink[tid] = s;
    } else if constexpr (KIND == U_HMMA_BF16_ACC || KIND == U_MMA_FP8_ACC) {
        float s = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            s += d[c][0] + d[c][1] + d[c][2] + d[c][3];
        }
        f_sink[tid] = s;
    } else {
        float s = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            s += f[c];
        }
        f_sink[tid] = s;
    }
}

template <int KIND, int CHAINS>
__global__ void __launch_bounds__(1024, 1)
indep_tput_1cta(int rounds, U32 mma_a, U32 mma_b, TimingRec* cta_rec, float* f_sink, U32* u_sink) {
    indep_tput_body<KIND, CHAINS>(rounds, mma_a, mma_b, cta_rec, f_sink, u_sink);
}

template <int KIND, int CHAINS>
__global__ void __launch_bounds__(768, 2)
indep_tput_2cta(int rounds, U32 mma_a, U32 mma_b, TimingRec* cta_rec, float* f_sink, U32* u_sink) {
    indep_tput_body<KIND, CHAINS>(rounds, mma_a, mma_b, cta_rec, f_sink, u_sink);
}

// ---------------------------------------------------------------------------
// 3. Mixed-pair interference kernel
// ---------------------------------------------------------------------------
template <int PAIR, int MODE>
__global__ void mixed_pair_kernel(int rounds, TimingRec* cta_rec, float* f_sink, U32* u_sink) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x / 32;
    const U32 sm = sm_id();

    float f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float m_sin[4] = {0.25f + 0.001f * lane, 0.35f + 0.001f * lane, 0.45f + 0.001f * lane, 0.55f + 0.001f * lane};
    U32 im[4] = {U32(lane + 1), U32(lane + 2), U32(lane + 3), U32(lane + 4)};
    float d[4][4] = {};

    const bool split_second = (num_warps <= 4) ? ((warp & 1) != 0) : (((warp / 4) & 1) != 0);

    if (lane == 0) {
        s_enter[warp] = 1u;
        s_exit[warp] = 0u;
    }
    const int enter_ok = __syncthreads_and(1);
    U32 enter_sum = 0u;
    if (threadIdx.x == 0) {
        for (int w = 0; w < num_warps; ++w) {
            enter_sum += s_enter[w];
        }
    }
    // Data-dependent shared load + barrier reduction prevents BAR.SYNC.DEFER_BLOCKING
    // from letting warp 0 read clock64() before slower warps arrive at the barrier.
    const U64 ns0 = (enter_ok && enter_sum == static_cast<U32>(num_warps)) ? global_timer_ns() : 0ULL;
    const U64 c0 = (enter_ok && enter_sum == static_cast<U32>(num_warps)) ? clock64() : 0ULL;

    const int outer = rounds / 4;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            if constexpr (MODE == MODE_INTERLEAVE_1_1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[i]));
                    if constexpr (PAIR == MIX_FFMA_HMMA) {
                        mma_bf16(d[i], 0x3f803f80u, 0x3f803f80u);
                    } else if constexpr (PAIR == MIX_FFMA_MUFU) {
                        asm volatile("sin.approx.f32 %0, %0;" : "+f"(m_sin[i]));
                    } else {
                        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(im[i]) : "r"(kImadMul), "r"(kImadAdd));
                    }
                }
            } else if constexpr (MODE == MODE_INTERLEAVE_4_1) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[i]));
                    }
                    if constexpr (PAIR == MIX_FFMA_HMMA) {
                        mma_bf16(d[k], 0x3f803f80u, 0x3f803f80u);
                    } else if constexpr (PAIR == MIX_FFMA_MUFU) {
                        asm volatile("sin.approx.f32 %0, %0;" : "+f"(m_sin[k]));
                    } else {
                        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(im[k]) : "r"(kImadMul), "r"(kImadAdd));
                    }
                }
            } else {  // MODE_SPLIT_WARPS
                if (!split_second) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[i & 3]));
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (PAIR == MIX_FFMA_HMMA) {
                            mma_bf16(d[i & 3], 0x3f803f80u, 0x3f803f80u);
                        } else if constexpr (PAIR == MIX_FFMA_MUFU) {
                            asm volatile("sin.approx.f32 %0, %0;" : "+f"(m_sin[i & 3]));
                        } else {
                            asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(im[i & 3]) : "r"(kImadMul), "r"(kImadAdd));
                        }
                    }
                }
            }
        }
    }

    float fs = f[0] + f[1] + f[2] + f[3] + m_sin[0] + m_sin[1] + m_sin[2] + m_sin[3];
    for (int i = 0; i < 4; ++i) {
        fs += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    }
    const U32 im_sum = im[0] + im[1] + im[2] + im[3];
    if (lane == 0) {
        s_exit[warp] = 1u;
    }
    // Force warp 0 to wait for all divergent warps via shared-memory dependency + barrier vote
    // before sampling c1/ns1 (plain __syncthreads() compiles to BAR.SYNC.DEFER_BLOCKING).
    const int exit_ok = __syncthreads_and(isfinite(fs) ? 1 : 0);
    U32 exit_sum = 0u;
    if (threadIdx.x == 0) {
        for (int w = 0; w < num_warps; ++w) {
            exit_sum += s_exit[w];
        }
        if (exit_ok && exit_sum == static_cast<U32>(num_warps)) {
            const U64 c1 = clock64();
            const U64 ns1 = global_timer_ns();
            cta_rec[blockIdx.x] = TimingRec{c0, c1, ns0, ns1, sm};
        } else {
            cta_rec[blockIdx.x] = TimingRec{0ULL, 0ULL, 0ULL, 0ULL, sm};
        }
    }

    f_sink[tid] = fs;
    u_sink[tid] = im_sum;
}

// ---------------------------------------------------------------------------
// 4. Arbitration kernel: record per-warp start/end cycles without trailing barrier
// ---------------------------------------------------------------------------
template <int KIND>
__global__ void arbitration_kernel(int ops, TimingRec* warp_rec, float* f_sink) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int warp_gid = blockIdx.x * (blockDim.x / 32) + warp;
    const U32 sm = sm_id();

    float f[4] = {0.2f + 0.001f * lane, 0.3f + 0.001f * lane, 0.4f + 0.001f * lane, 0.5f + 0.001f * lane};
    float d[4][4] = {};

    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    #pragma unroll 1
    for (int i = 0; i < ops; i += 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (KIND == U_MUFU_SIN) {
                asm volatile("sin.approx.f32 %0, %0;" : "+f"(f[k]));
            } else if constexpr (KIND == U_FFMA) {
                asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[k]));
            } else if constexpr (KIND == U_HMMA_BF16_ACC) {
                mma_bf16(d[k], 0x3f803f80u, 0x3f803f80u);
            }
        }
    }

    __syncwarp();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();

    if (lane == 0) {
        warp_rec[warp_gid] = TimingRec{c0, c1, ns0, ns1, sm};
    }
    f_sink[tid] = f[0] + f[1] + f[2] + f[3] + d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

struct Buffers {
    U64* clock_scratch;
    TimingRec* recs;
    float* f_sink;
    U32* u_sink;
};

constexpr int kWarmups = 3;
constexpr int kReps = 11;

void check_sm_placement(const std::vector<TimingRec>& recs, int expected_ctas_per_sm, int& out_distinct_sms) {
    std::map<U32, int> counts;
    for (const auto& r : recs) {
        if (r.end_c <= r.start_c || r.end_ns <= r.start_ns) {
            std::fprintf(stderr, "Invalid zero timing delta on SM %u\n", r.sm);
            std::exit(4);
        }
        counts[r.sm] += 1;
    }
    out_distinct_sms = static_cast<int>(counts.size());
    if (recs.size() >= static_cast<size_t>(kExpectedSMs * expected_ctas_per_sm)) {
        if (out_distinct_sms != kExpectedSMs) {
            std::fprintf(stderr, "Expected %d distinct SMs, got %d\n", kExpectedSMs, out_distinct_sms);
            std::exit(5);
        }
        for (const auto& kv : counts) {
            if (kv.second != expected_ctas_per_sm) {
                std::fprintf(stderr, "SM %u received %d CTAs, expected %d\n",
                             kv.first, kv.second, expected_ctas_per_sm);
                std::exit(5);
            }
        }
    }
}

template <int KIND>
void run_dep_latency(const char* cid, Buffers& b) {
    const int ops = 2048;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, dep_latency_kernel<KIND>));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Unexpected local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }
    std::vector<TimingRec> h_rec(1);
    std::vector<float> h_f(32);
    std::vector<U32> h_u(32);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        dep_latency_kernel<KIND><<<1, 32>>>(ops, b.recs, b.f_sink, b.u_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), b.recs, sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int valid = 1;
        if constexpr (KIND == U_IMAD) {
            CHECK_CUDA(cudaMemcpy(h_u.data(), b.u_sink, 32 * sizeof(U32), cudaMemcpyDeviceToHost));
            for (int l = 0; l < 32; ++l) {
                const U32 exp_u = imad_advance(static_cast<U32>(l + 1), static_cast<U32>(ops));
                if (h_u[l] != exp_u) valid = 0;
            }
        } else {
            CHECK_CUDA(cudaMemcpy(h_f.data(), b.f_sink, 32 * sizeof(float), cudaMemcpyDeviceToHost));
            for (int l = 0; l < 32; ++l) {
                if (!std::isfinite(h_f[l])) valid = 0;
                if constexpr (KIND == U_FFMA) {
                    if (h_f[l] != static_cast<float>(1 + ops)) valid = 0;
                } else if constexpr (KIND == U_HMMA_BF16_ACC) {
                    if (h_f[l] != static_cast<float>(4 * 16 * ops)) valid = 0;
                } else if constexpr (KIND == U_HMMA_BF16_OP) {
                    if (h_f[l] != 4.0f) valid = 0;
                } else if constexpr (KIND == U_MMA_FP8_ACC) {
                    if (h_f[l] != static_cast<float>(4 * 32 * ops)) valid = 0;
                }
            }
        }
        if (!valid) {
            std::fprintf(stderr, "Validation failed in %s rep %d\n", cid, rep);
            std::exit(6);
        }
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_rec[0].end_c - h_rec[0].start_c);
            const double ns = static_cast<double>(h_rec[0].end_ns - h_rec[0].start_ns);
            const double mhz = 1000.0 * cyc / ns;
            emit_row(cid, "dep_latency", rep, "cycles_per_op", "cycles",
                     cyc / ops, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

template <int KIND, int CHAINS>
void run_indep_tput(const char* cid, int warps_per_sm, int ctas_per_sm, Buffers& b) {
    const int blocks = kExpectedSMs * ctas_per_sm;
    const int warps_per_cta = warps_per_sm / ctas_per_sm;
    const int threads = warps_per_cta * 32;
    const int smem_bytes = (ctas_per_sm == 2) ? kSmemReserve40K : kSmemReserve52K;
    const int rounds = 512;

    auto fn = (ctas_per_sm == 2) ? indep_tput_2cta<KIND, CHAINS> : indep_tput_1cta<KIND, CHAINS>;
    const U32 mma_const = (KIND == U_MMA_FP8_ACC) ? 0x38383838u : 0x3f803f80u;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, smem_bytes));
    const bool allow_stack_spill =
        (ctas_per_sm == 2 && CHAINS == 8 && (KIND == U_HMMA_BF16_ACC || KIND == U_MMA_FP8_ACC));
    if (active != ctas_per_sm || (!allow_stack_spill && attr.localSizeBytes != 0)) {
        std::fprintf(stderr, "Occupancy/spill mismatch in %s: active=%d expected=%d regs=%d local=%zu\n",
                     cid, active, ctas_per_sm, attr.numRegs, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<float> h_f(static_cast<size_t>(blocks) * threads);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, smem_bytes>>>(rounds, mma_const, mma_const, b.recs, b.f_sink, b.u_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), b.recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, ctas_per_sm, distinct_sms);

        int valid = 1;
        if constexpr (KIND == U_IMAD) {
            CHECK_CUDA(cudaMemcpy(h_u.data(), b.u_sink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_u.size(); ++i) {
                const int lane = static_cast<int>(i & 31);
                U32 exp = 0;
                for (int c = 0; c < CHAINS; ++c) {
                    exp += imad_advance(static_cast<U32>(lane + c + 1),
                                        static_cast<U32>(rounds * (8 / CHAINS)));
                }
                if (h_u[i] != exp) {
                    valid = 0;
                    break;
                }
            }
        } else {
            CHECK_CUDA(cudaMemcpy(h_f.data(), b.f_sink, h_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : h_f) {
                if (!std::isfinite(v)) {
                    valid = 0;
                    break;
                }
            }
        }
        if (!valid) {
            std::fprintf(stderr, "Validation failed in %s rep %d\n", cid, rep);
            std::exit(6);
        }
        if (rep >= 0) {
            // Aggregate per-SM window across ctas_per_sm resident CTAs on each SM.
            std::map<U32, std::pair<U64, U64>> sm_window;
            std::map<U32, std::pair<U64, U64>> sm_ns_window;
            for (const auto& r : h_rec) {
                auto it = sm_window.find(r.sm);
                if (it == sm_window.end()) {
                    sm_window[r.sm] = {r.start_c, r.end_c};
                    sm_ns_window[r.sm] = {r.start_ns, r.end_ns};
                } else {
                    it->second.first = std::min(it->second.first, r.start_c);
                    it->second.second = std::max(it->second.second, r.end_c);
                    sm_ns_window[r.sm].first = std::min(sm_ns_window[r.sm].first, r.start_ns);
                    sm_ns_window[r.sm].second = std::max(sm_ns_window[r.sm].second, r.end_ns);
                }
            }
            std::vector<double> sm_cycles;
            std::vector<double> sm_mhz;
            for (const auto& kv : sm_window) {
                const double cyc = static_cast<double>(kv.second.second - kv.second.first);
                const auto& nsp = sm_ns_window[kv.first];
                const double ns = static_cast<double>(nsp.second - nsp.first);
                sm_cycles.push_back(cyc / rounds);
                sm_mhz.push_back(1000.0 * cyc / ns);
            }
            std::sort(sm_cycles.begin(), sm_cycles.end());
            std::sort(sm_mhz.begin(), sm_mhz.end());
            emit_row(cid, "indep_throughput", rep, "cycles_per_round", "cycles",
                     sm_cycles[sm_cycles.size() / 2], sm_mhz[sm_mhz.size() / 2],
                     attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

template <int KIND>
void dispatch_indep_chains(const std::string& unit_name, int w, int ch, Buffers& b) {
    const int ctas_per_sm = (w > 32) ? 2 : 1;
    char cid[64];
    std::snprintf(cid, sizeof(cid), "tput_%s_w%d_c%d", unit_name.c_str(), w, ch);
    if (ch == 1) run_indep_tput<KIND, 1>(cid, w, ctas_per_sm, b);
    else if (ch == 4) run_indep_tput<KIND, 4>(cid, w, ctas_per_sm, b);
    else if (ch == 8) run_indep_tput<KIND, 8>(cid, w, ctas_per_sm, b);
}

template <int PAIR, int MODE>
void run_mixed(const char* cid, int warps, Buffers& b) {
    const int blocks = kExpectedSMs;
    const int threads = warps * 32;
    const int rounds = 512;
    auto fn = mixed_pair_kernel<PAIR, MODE>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemReserve52K));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, kSmemReserve52K));
    if (active != 1 || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Occupancy/spill mismatch in %s: active=%d local=%zu\n",
                     cid, active, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<float> h_f(static_cast<size_t>(blocks) * threads);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, kSmemReserve52K>>>(rounds, b.recs, b.f_sink, b.u_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), b.recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_f.data(), b.f_sink, h_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_u.data(), b.u_sink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (size_t idx = 0; idx < h_f.size(); ++idx) {
            const float v = h_f[idx];
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "Non-finite result in %s\n", cid);
                std::exit(6);
            }
            if constexpr (PAIR == MIX_FFMA_HMMA && MODE == MODE_SPLIT_WARPS) {
                const int warp = static_cast<int>((idx % threads) / 32);
                const int lane = static_cast<int>(idx & 31);
                const bool split_second = (warps <= 4) ? ((warp & 1) != 0) : (((warp / 4) & 1) != 0);
                // Exact expected sums verify neither half of warps exited early.
                const float sin_init = 1.6f + 0.004f * static_cast<float>(lane);
                const float exp_f = split_second ? (4.0f + 4.0f * 16.0f * 8.0f * rounds + sin_init)
                                                 : (4.0f + 8.0f * rounds + sin_init);
                if (std::fabs(v - exp_f) > 1.0f) {
                    std::fprintf(stderr, "Mixed HMMA split checksum mismatch in %s idx=%zu got=%g exp=%g\n",
                                 cid, idx, v, exp_f);
                    std::exit(6);
                }
            }
            if constexpr (PAIR == MIX_FFMA_IMAD && MODE == MODE_SPLIT_WARPS) {
                const int warp = static_cast<int>((idx % threads) / 32);
                const int lane = static_cast<int>(idx & 31);
                const bool split_second = (warps <= 4) ? ((warp & 1) != 0) : (((warp / 4) & 1) != 0);
                U32 exp_u = 0;
                const U32 imad_steps = split_second ? static_cast<U32>(2 * rounds) : 0u;
                for (int k = 0; k < 4; ++k) {
                    exp_u += imad_advance(static_cast<U32>(lane + k + 1), imad_steps);
                }
                if (h_u[idx] != exp_u) {
                    std::fprintf(stderr, "Mixed IMAD split checksum mismatch in %s idx=%zu got=%u exp=%u\n",
                                 cid, idx, h_u[idx], exp_u);
                    std::exit(6);
                }
            }
        }
        if (rep >= 0) {
            std::vector<double> cyc, mhz;
            for (const auto& r : h_rec) {
                const double d_c = static_cast<double>(r.end_c - r.start_c);
                const double d_ns = static_cast<double>(r.end_ns - r.start_ns);
                cyc.push_back(d_c / rounds);
                mhz.push_back(1000.0 * d_c / d_ns);
            }
            std::sort(cyc.begin(), cyc.end());
            std::sort(mhz.begin(), mhz.end());
            emit_row(cid, "mixed_pairs", rep, "cycles_per_round", "cycles",
                     cyc[cyc.size() / 2], mhz[mhz.size() / 2],
                     attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

template <int KIND>
void run_arbitration(const char* cid, bool multi_cta, int blocks, int warps_per_cta, Buffers& b) {
    const int threads = warps_per_cta * 32;
    const int ctas_per_sm = multi_cta ? 2 : 1;
    const int smem_bytes = multi_cta ? kSmemReserve40K : kSmemReserve52K;
    const int ops = 4096;

    auto fn = arbitration_kernel<KIND>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, smem_bytes));
    if (active != ctas_per_sm || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Occupancy/spill mismatch in %s: active=%d expected=%d local=%zu\n",
                     cid, active, ctas_per_sm, attr.localSizeBytes);
        std::exit(4);
    }

    const int total_warps = blocks * warps_per_cta;
    std::vector<TimingRec> h_rec(total_warps);
    std::vector<float> h_f(static_cast<size_t>(blocks) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, smem_bytes>>>(ops, b.recs, b.f_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), b.recs, total_warps * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f.data(), b.f_sink, h_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : h_f) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "Non-finite output in %s\n", cid);
                std::exit(6);
            }
        }

        // Group warps by (sm, partition = warp % 4) to measure finish-time spread on the same partition.
        std::map<std::pair<U32, int>, std::vector<TimingRec>> by_part;
        std::set<U32> sms;
        for (int b_idx = 0; b_idx < blocks; ++b_idx) {
            for (int w = 0; w < warps_per_cta; ++w) {
                const TimingRec& r = h_rec[b_idx * warps_per_cta + w];
                sms.insert(r.sm);
                by_part[{r.sm, w & 3}].push_back(r);
            }
        }
        if (static_cast<int>(sms.size()) != kExpectedSMs) {
            std::fprintf(stderr, "Expected %d SMs in %s, got %zu\n", kExpectedSMs, cid, sms.size());
            std::exit(5);
        }
        if (rep >= 0) {
            std::vector<double> ratios, fast_cyc, slow_cyc, mhz;
            for (const auto& kv : by_part) {
                const auto& vec = kv.second;
                if (vec.size() != 2) {
                    std::fprintf(stderr, "Expected 2 competing warps on SM %u part %d, got %zu\n",
                                 kv.first.first, kv.first.second, vec.size());
                    std::exit(5);
                }
                const double d0 = static_cast<double>(vec[0].end_c - vec[0].start_c);
                const double d1 = static_cast<double>(vec[1].end_c - vec[1].start_c);
                const double mn = std::min(d0, d1);
                const double mx = std::max(d0, d1);
                fast_cyc.push_back(mn);
                slow_cyc.push_back(mx);
                ratios.push_back(mx / mn);
                mhz.push_back(1000.0 * d0 / static_cast<double>(vec[0].end_ns - vec[0].start_ns));
            }
            std::sort(ratios.begin(), ratios.end());
            std::sort(fast_cyc.begin(), fast_cyc.end());
            std::sort(slow_cyc.begin(), slow_cyc.end());
            std::sort(mhz.begin(), mhz.end());
            const double med_mhz = mhz[mhz.size() / 2];
            const int n_sms = static_cast<int>(sms.size());
            emit_row(cid, "arbitration", rep, "slow_to_fast_warp_ratio", "ratio",
                     ratios[ratios.size() / 2], med_mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "arbitration", rep, "fast_warp_cycles", "cycles",
                     fast_cyc[fast_cyc.size() / 2], med_mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "arbitration", rep, "slow_warp_cycles", "cycles",
                     slow_cyc[slow_cyc.size() / 2], med_mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool mixed_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mixed-only") == 0) {
            mixed_only = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--mixed-only]\n", argv[0]);
            return 1;
        }
    }
    require_rtx5090();

    Buffers b{};
    constexpr size_t max_threads_total = static_cast<size_t>(kExpectedSMs) * 48 * 32;
    CHECK_CUDA(cudaMalloc(&b.clock_scratch, 2 * sizeof(U64)));
    CHECK_CUDA(cudaMalloc(&b.recs, static_cast<size_t>(kExpectedSMs) * 48 * sizeof(TimingRec)));
    CHECK_CUDA(cudaMalloc(&b.f_sink, max_threads_total * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b.u_sink, max_threads_total * sizeof(U32)));

    print_csv_header();

    if (!mixed_only) {
        // 1. Dependent latency chains
        run_dep_latency<U_FFMA>("lat_FFMA", b);
        run_dep_latency<U_IMAD>("lat_IMAD", b);
        run_dep_latency<U_MUFU_SIN>("lat_MUFU_SIN", b);
        run_dep_latency<U_MUFU_EX2>("lat_MUFU_EX2", b);
        run_dep_latency<U_HMMA_BF16_ACC>("lat_HMMA_BF16_acc", b);
        run_dep_latency<U_HMMA_BF16_OP>("lat_HMMA_BF16_op", b);
        run_dep_latency<U_MMA_FP8_ACC>("lat_MMA_FP8_acc", b);

        // 2. Independent throughput sweeps
        auto run_unit_sweep = [&](int kind, const std::string& name, bool do_w48_c8) {
            for (int w : {1, 4, 16, 32}) {
                for (int ch : {1, 4, 8}) {
                    if (kind == U_FFMA) dispatch_indep_chains<U_FFMA>(name, w, ch, b);
                    else if (kind == U_IMAD) dispatch_indep_chains<U_IMAD>(name, w, ch, b);
                    else if (kind == U_MUFU_SIN) dispatch_indep_chains<U_MUFU_SIN>(name, w, ch, b);
                    else if (kind == U_HMMA_BF16_ACC) dispatch_indep_chains<U_HMMA_BF16_ACC>(name, w, ch, b);
                    else if (kind == U_MMA_FP8_ACC) dispatch_indep_chains<U_MMA_FP8_ACC>(name, w, ch, b);
                }
            }
            for (int w : {2, 8, 24, 48, 3, 12, 20, 40}) {
                if (kind == U_FFMA) dispatch_indep_chains<U_FFMA>(name, w, 4, b);
                else if (kind == U_IMAD) dispatch_indep_chains<U_IMAD>(name, w, 4, b);
                else if (kind == U_MUFU_SIN) dispatch_indep_chains<U_MUFU_SIN>(name, w, 4, b);
                else if (kind == U_HMMA_BF16_ACC) dispatch_indep_chains<U_HMMA_BF16_ACC>(name, w, 4, b);
                else if (kind == U_MMA_FP8_ACC) dispatch_indep_chains<U_MMA_FP8_ACC>(name, w, 4, b);
            }
            if (do_w48_c8) {
                if (kind == U_FFMA) dispatch_indep_chains<U_FFMA>(name, 48, 8, b);
                else if (kind == U_IMAD) dispatch_indep_chains<U_IMAD>(name, 48, 8, b);
                else if (kind == U_MUFU_SIN) dispatch_indep_chains<U_MUFU_SIN>(name, 48, 8, b);
                else if (kind == U_HMMA_BF16_ACC) dispatch_indep_chains<U_HMMA_BF16_ACC>(name, 48, 8, b);
            }
        };
        run_unit_sweep(U_FFMA, "FFMA", true);
        run_unit_sweep(U_IMAD, "IMAD", true);
        run_unit_sweep(U_MUFU_SIN, "MUFU_SIN", true);
        run_unit_sweep(U_HMMA_BF16_ACC, "HMMA_BF16", true);
        run_unit_sweep(U_MMA_FP8_ACC, "MMA_FP8", false);

        for (int w : {4, 16, 32}) {
            dispatch_indep_chains<U_MUFU_EX2>("MUFU_EX2", w, 4, b);
        }
    }

    // 3. Mixed pairs
    for (int w : {4, 8, 16, 32}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "mix_FFMA_HMMA_BF16_interleave_1_1_w%d", w);
        run_mixed<MIX_FFMA_HMMA, MODE_INTERLEAVE_1_1>(cid, w, b);
        std::snprintf(cid, sizeof(cid), "mix_FFMA_HMMA_BF16_interleave_4_1_w%d", w);
        run_mixed<MIX_FFMA_HMMA, MODE_INTERLEAVE_4_1>(cid, w, b);
        std::snprintf(cid, sizeof(cid), "mix_FFMA_HMMA_BF16_split_warps_w%d", w);
        run_mixed<MIX_FFMA_HMMA, MODE_SPLIT_WARPS>(cid, w, b);

        std::snprintf(cid, sizeof(cid), "mix_FFMA_MUFU_SIN_interleave_1_1_w%d", w);
        run_mixed<MIX_FFMA_MUFU, MODE_INTERLEAVE_1_1>(cid, w, b);
        std::snprintf(cid, sizeof(cid), "mix_FFMA_MUFU_SIN_interleave_4_1_w%d", w);
        run_mixed<MIX_FFMA_MUFU, MODE_INTERLEAVE_4_1>(cid, w, b);
        std::snprintf(cid, sizeof(cid), "mix_FFMA_MUFU_SIN_split_warps_w%d", w);
        run_mixed<MIX_FFMA_MUFU, MODE_SPLIT_WARPS>(cid, w, b);

        std::snprintf(cid, sizeof(cid), "mix_FFMA_IMAD_interleave_1_1_w%d", w);
        run_mixed<MIX_FFMA_IMAD, MODE_INTERLEAVE_1_1>(cid, w, b);
        std::snprintf(cid, sizeof(cid), "mix_FFMA_IMAD_split_warps_w%d", w);
        run_mixed<MIX_FFMA_IMAD, MODE_SPLIT_WARPS>(cid, w, b);
    }

    if (!mixed_only) {
        // 4. Arbitration
        run_arbitration<U_MUFU_SIN>("arb_intra_mufu", false, kExpectedSMs, 8, b);
        run_arbitration<U_FFMA>("arb_intra_ffma", false, kExpectedSMs, 8, b);
        run_arbitration<U_MUFU_SIN>("arb_multi_mufu", true, 2 * kExpectedSMs, 4, b);
        run_arbitration<U_FFMA>("arb_multi_ffma", true, 2 * kExpectedSMs, 4, b);
        run_arbitration<U_HMMA_BF16_ACC>("arb_intra_hmma", false, kExpectedSMs, 8, b);
    }

    CHECK_CUDA(cudaFree(b.u_sink));
    CHECK_CUDA(cudaFree(b.f_sink));
    CHECK_CUDA(cudaFree(b.recs));
    CHECK_CUDA(cudaFree(b.clock_scratch));
    return 0;
}
