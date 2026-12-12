// Stage 2b RTX 5090 (SM120) standalone microbenchmark probe suite.
// Covers:
//   1. Sustained SM clock regime (single-CTA compute & full-SM memory)
//   2. SMEM (LDS.32, LDS.64, LDS.128, LDSM.x4, STS.32, ATOMS.MAX.S32)
//   3. Warp shuffle (SHFL.BFLY latency, throughput, and FFMA+SHFL mixed pairs)
//   4. Pure SFU/ALU/CVT (MUFU.EX2/RCP/LG2, HADD2, HFMA2, F2FP, PRMT, IADD3, LOP3)
//      + pipe-sharing mixed-pair interference controls.
//      Note: MUFU.{EX2,RCP,LG2} and F2FP_E4M3_UNPACK dependent latency chains
//      intentionally include one single-cycle-issued lop3.b32 bit-clamp per step
//      (to prevent NaN/Inf overflow over 2048 steps); net MUFU latency subtracts
//      measured s2_lat_LOP3.
//   5. L1D cache (.ca vs .cg chase/throughput/RoPE reuse) & TMA UBLKCP (latency & throughput)

#include "common.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace sm120_probe;

constexpr int kWarmups = 3;
constexpr int kReps = 11;
constexpr size_t kKiB = 1ULL << 10;
constexpr size_t kMiB = 1ULL << 20;
constexpr U32 kImadMul = 1664525u;
constexpr U32 kImadAdd = 1013904223u;

struct TimingRec {
    U64 start_c;
    U64 end_c;
    U64 start_ns;
    U64 end_ns;
    U32 sm;
};

struct ClockSample {
    U64 cycles;
    U64 ns;
    U32 sm;
};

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

inline U32 rotl_bytes(U32 v, int count) {
    // Wait: matches prmt 0x0321 -> selects bytes (b0, b3, b2, b1) -> rotate LEFT by 1 byte:
    // byte0 <- old byte3, byte1 <- old byte0, byte2 <- old byte1, byte3 <- old byte2
    // Wait: let's check PTX prmt.b32 d, a, b, 0x2103 vs 0x0321:
    // nibble 0 (bits 3:0) selects dst byte 0, nibble 3 (bits 15:12) selects dst byte 3.
    // For selector 0x2103: dst[0]=src[3], dst[1]=src[0], dst[2]=src[1], dst[3]=src[2] == ROTL 8 bits!
    const int s = (count & 3) * 8;
    return s == 0 ? v : ((v << s) | (v >> (32 - s)));
}

inline uint16_t f32_to_bf16_rn(float f) {
    U32 b = 0u;
    std::memcpy(&b, &f, sizeof(U32));
    if ((b & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((b >> 16) | 0x0040u);
    const U32 lsb = (b >> 16) & 1u;
    b += 0x7fffu + lsb;
    return static_cast<uint16_t>(b >> 16);
}

inline U32 sim_f2fp_bf16(U32 init_u, float fc, int steps) {
    U32 u = init_u;
    const U32 hi = static_cast<U32>(f32_to_bf16_rn(fc)) << 16;
    for (int s = 0; s < steps; ++s) {
        float fu = 0.0f;
        std::memcpy(&fu, &u, sizeof(float));
        u = hi | static_cast<U32>(f32_to_bf16_rn(fu));
    }
    return u;
}

inline float e4m3_mag_value(unsigned mag) {
    if (mag < 8u) return std::ldexp(static_cast<float>(mag), -9);
    return std::ldexp(static_cast<float>(8u + (mag & 7u)), static_cast<int>(mag >> 3) - 10);
}

inline uint8_t f32_to_e4m3_rn(float input) {
    if (std::isnan(input)) return 0x7fu;
    const uint8_t sign = std::signbit(input) ? 0x80u : 0u;
    const double mag = std::fabs(static_cast<double>(input));
    if (mag >= e4m3_mag_value(126u)) return static_cast<uint8_t>(sign | 126u);
    unsigned best = 0u;
    for (unsigned code = 1u; code <= 126u; ++code) {
        const double prev_d = std::fabs(mag - e4m3_mag_value(best));
        const double next_d = std::fabs(mag - e4m3_mag_value(code));
        if (next_d < prev_d || (next_d == prev_d && (code % 2u) == 0u)) {
            best = code;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

inline uint16_t e4m3_to_fp16_bits(uint8_t byte) {
    const unsigned mag = byte & 0x7fu;
    const unsigned sign = (byte & 0x80u) << 8;
    if (mag == 0x7fu) return 0x7fffu;
    if (mag == 0u) return static_cast<uint16_t>(sign);
    int exp = static_cast<int>(mag >> 3) - 7;
    unsigned frac = mag & 7u;
    if (mag < 8u) {
        exp = -6;
        while (frac < 8u) {
            frac <<= 1;
            --exp;
        }
        frac -= 8u;
    }
    return static_cast<uint16_t>(sign | ((exp + 15) << 10) | (frac << 7));
}

inline U32 sim_f2fp_e4m3_pack(U32 init_u, float fc, int steps) {
    U32 u = init_u;
    const U32 hi_e4 = static_cast<U32>(f32_to_e4m3_rn(fc)) << 8;
    for (int s = 0; s < steps; ++s) {
        float fu = 0.0f;
        std::memcpy(&fu, &u, sizeof(float));
        const U32 lo_e4 = static_cast<U32>(f32_to_e4m3_rn(fu));
        u = 0x3f800000u | hi_e4 | lo_e4;
    }
    return u;
}

inline U32 sim_f2fp_e4m3_unpack(U32 init_u, int steps) {
    U32 u = init_u;
    for (int s = 0; s < steps; ++s) {
        const uint16_t h = static_cast<uint16_t>(u & 0xffffu);
        const U32 lo = e4m3_to_fp16_bits(static_cast<uint8_t>(h & 0xffu));
        const U32 hi = e4m3_to_fp16_bits(static_cast<uint8_t>(h >> 8));
        u = (((hi << 16) | lo) & 0x0707u) | 0x3838u;
    }
    return u;
}

inline float sim_mufu_cpu(int kind, float init_f, int steps) {
    U32 u = 0u;
    std::memcpy(&u, &init_f, sizeof(U32));
    for (int s = 0; s < steps; ++s) {
        float fx = 0.0f;
        std::memcpy(&fx, &u, sizeof(float));
        float fy = fx;
        if (kind == 1) {  // EX2
            fy = std::exp2f(fx);
            std::memcpy(&u, &fy, sizeof(U32));
            u = (u & 0x007fffffu) | 0x3f000000u;
        } else if (kind == 2) {  // RCP
            fy = 1.0f / fx;
            std::memcpy(&u, &fy, sizeof(U32));
            u = (u & 0x007fffffu) | 0x3f800000u;
        } else {  // LG2
            fy = std::log2f(fx);
            std::memcpy(&u, &fy, sizeof(U32));
            u = (u & 0x007fffffu) | 0x3fc00000u;
        }
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

__device__ __forceinline__ int enter_warp_barrier(volatile U32* s_enter, volatile U32* s_exit,
                                                  volatile U32* s_go, U64& out_c0, U64& out_ns0) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    if (tid == 0) {
        *s_go = 0u;
    }
    if (lane == 0) {
        s_enter[warp] = 1u;
        s_exit[warp] = 0u;
    }
    const int pre_ok = __syncthreads_and(1);
    if (tid == 0) {
        U32 enter_sum = 0u;
        for (int w = 0; w < num_warps; ++w) {
            enter_sum += s_enter[w];
        }
        *s_go = (pre_ok && enter_sum == static_cast<U32>(num_warps)) ? 1u : 0u;
    }
    const int go_ok = __syncthreads_and(1);
    const U32 go_flag = *s_go;
    const int active = (go_ok != 0 && go_flag == 1u) ? 1 : 0;
    if (tid == 0) {
        out_ns0 = active ? global_timer_ns() : 0ULL;
        out_c0 = active ? clock64() : 0ULL;
    }
    return active;
}

__device__ __forceinline__ void exit_warp_barrier_rec(volatile U32* s_exit, int data_pred,
                                                      U64 c0, U64 ns0, U32 sm,
                                                      TimingRec* out_rec) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    if (lane == 0) {
        s_exit[warp] = 1u;
    }
    const int exit_ok = __syncthreads_and(data_pred);
    if (tid == 0) {
        const U64 c1 = exit_ok ? clock64() : 0ULL;
        const U64 ns1 = exit_ok ? global_timer_ns() : 0ULL;
        asm volatile("" ::: "memory");
        U32 exit_sum = 0u;
        for (int w = 0; w < num_warps; ++w) {
            exit_sum += s_exit[w];
        }
        if (exit_ok && exit_sum == static_cast<U32>(num_warps) && c0 != 0ULL && ns0 != 0ULL) {
            *out_rec = TimingRec{c0, c1, ns0, ns1, sm};
        } else {
            *out_rec = TimingRec{0ULL, 0ULL, 0ULL, 0ULL, sm};
        }
    }
}

__device__ __forceinline__ void mma_bf16(float* d, U32 a, U32 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a), "r"(b));
}

__device__ __forceinline__ U32 smem_bijective_idx(int warp, int lane, int stride, int chain) {
    const int g = 32 / stride;
    const int w_mod = warp % stride;
    const int w_div = warp / stride;
    const int bank = (lane % g) * stride + w_mod;
    const int slot = (lane / g) * g + w_div;
    return static_cast<U32>(chain * 1024 + slot * 32 + bank);
}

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

double aggregate_sm_cycles_per_round(const std::vector<TimingRec>& recs, int rounds, double& out_mhz) {
    std::map<U32, std::pair<U64, U64>> sm_c;
    std::map<U32, std::pair<U64, U64>> sm_ns;
    for (const auto& r : recs) {
        auto it = sm_c.find(r.sm);
        if (it == sm_c.end()) {
            sm_c[r.sm] = {r.start_c, r.end_c};
            sm_ns[r.sm] = {r.start_ns, r.end_ns};
        } else {
            it->second.first = std::min(it->second.first, r.start_c);
            it->second.second = std::max(it->second.second, r.end_c);
            sm_ns[r.sm].first = std::min(sm_ns[r.sm].first, r.start_ns);
            sm_ns[r.sm].second = std::max(sm_ns[r.sm].second, r.end_ns);
        }
    }
    std::vector<double> cyc_list, mhz_list;
    for (const auto& kv : sm_c) {
        const double c = static_cast<double>(kv.second.second - kv.second.first);
        const auto& nsv = sm_ns[kv.first];
        const double ns = static_cast<double>(nsv.second - nsv.first);
        cyc_list.push_back(c / static_cast<double>(rounds));
        mhz_list.push_back(1000.0 * c / ns);
    }
    std::sort(cyc_list.begin(), cyc_list.end());
    std::sort(mhz_list.begin(), mhz_list.end());
    out_mhz = mhz_list[mhz_list.size() / 2];
    return cyc_list[cyc_list.size() / 2];
}

// ---------------------------------------------------------------------------
// 1. Sustained Clock Regime Probes (reused structure from probe_clock.cu)
// ---------------------------------------------------------------------------
__global__ void clock_compute_kernel(U32* state, int iters, ClockSample* out) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    U32 v = state[gtid];
    const U32 sm = sm_id();
    U64 c0 = 0ULL, t0 = 0ULL;
    const int active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, t0);
    const int n_iters = active ? iters : 0;
    #pragma unroll 1
    for (int i = 0; i < n_iters; ++i) {
        asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(v));
    }
    TimingRec rec{};
    exit_warp_barrier_rec(s_exit, static_cast<int>((v | 1u) != 0u), c0, t0, sm, &rec);
    state[gtid] = v;
    if (threadIdx.x == 0) {
        out[blockIdx.x] = (rec.end_c > rec.start_c && rec.end_ns > rec.start_ns)
                              ? ClockSample{rec.end_c - rec.start_c, rec.end_ns - rec.start_ns, sm}
                              : ClockSample{0ULL, 0ULL, sm};
    }
}

__global__ void clock_memory_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                     size_t n_vec, int passes, ClockSample* out) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const U32 sm = sm_id();
    U64 c0 = 0ULL, t0 = 0ULL;
    const int active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, t0);
    const int n_passes = active ? passes : 0;
    uint4 last_w = make_uint4(0u, 0u, 0u, 0u);
    for (int p = 0; p < n_passes; ++p) {
        for (size_t i = tid; i < n_vec; i += stride) {
            last_w = src[i];
            dst[i] = last_w;
        }
    }
    TimingRec rec{};
    const int pred = static_cast<int>(((last_w.x ^ last_w.y ^ last_w.z ^ last_w.w) | 1u) != 0u);
    exit_warp_barrier_rec(s_exit, pred, c0, t0, sm, &rec);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = (rec.end_c > rec.start_c && rec.end_ns > rec.start_ns)
                              ? ClockSample{rec.end_c - rec.start_c, rec.end_ns - rec.start_ns, sm}
                              : ClockSample{0ULL, 0ULL, sm};
    }
}

void run_clock_probes(U32* d_u32_big, uint4* d_src_big, uint4* d_dst_big, ClockSample* d_clk_samples) {
    using Clock = std::chrono::steady_clock;
    cudaFuncAttributes attr_c{}, attr_m{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr_c, clock_compute_kernel));
    CHECK_CUDA(cudaFuncGetAttributes(&attr_m, clock_memory_kernel));

    {
        const int blocks = 1;
        const int threads = 256;
        const int duration_s = 2;
        std::vector<ClockSample> host(blocks);
        const auto w0 = Clock::now();
        while (Clock::now() - w0 < std::chrono::milliseconds(500)) {
            clock_compute_kernel<<<blocks, threads>>>(d_u32_big, 200000, d_clk_samples);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        const auto start = Clock::now();
        std::fprintf(stderr, "CLOCK_WINDOW_BEGIN s2_clock_single_cta_compute %.9f\n",
                     std::chrono::duration<double>(start.time_since_epoch()).count());
        int rep = 0;
        while (Clock::now() - start < std::chrono::seconds(duration_s)) {
            clock_compute_kernel<<<blocks, threads>>>(d_u32_big, 200000, d_clk_samples);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpy(host.data(), d_clk_samples, blocks * sizeof(ClockSample), cudaMemcpyDeviceToHost));
            if (host[0].ns == 0 || host[0].cycles == 0) std::exit(4);
            const double mhz = 1000.0 * static_cast<double>(host[0].cycles) / static_cast<double>(host[0].ns);
            emit_row("s2_clock_single_cta_compute", "single_cta_compute", rep, "sustained_sm_mhz", "MHz",
                     mhz, mhz, attr_c.numRegs, attr_c.localSizeBytes, 1, 1);
            ++rep;
        }
        const auto end = Clock::now();
        std::fprintf(stderr, "CLOCK_WINDOW_END s2_clock_single_cta_compute %.9f reps=%d\n",
                     std::chrono::duration<double>(end.time_since_epoch()).count(), rep);
    }

    {
        const int blocks = kExpectedSMs;
        const int threads = 256;
        const int duration_s = 2;
        const size_t n_vec = (64ULL * kMiB) / sizeof(uint4);
        std::vector<ClockSample> host(blocks);
        const auto w0 = Clock::now();
        while (Clock::now() - w0 < std::chrono::milliseconds(500)) {
            clock_memory_kernel<<<blocks, threads>>>(d_src_big, d_dst_big, n_vec, 4, d_clk_samples);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        const auto start = Clock::now();
        std::fprintf(stderr, "CLOCK_WINDOW_BEGIN s2_clock_full_sm_memory %.9f\n",
                     std::chrono::duration<double>(start.time_since_epoch()).count());
        int rep = 0;
        while (Clock::now() - start < std::chrono::seconds(duration_s)) {
            clock_memory_kernel<<<blocks, threads>>>(d_src_big, d_dst_big, n_vec, 8, d_clk_samples);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpy(host.data(), d_clk_samples, blocks * sizeof(ClockSample), cudaMemcpyDeviceToHost));
            std::vector<double> mhz_list;
            std::set<U32> sms;
            for (int b = 0; b < blocks; ++b) {
                if (host[b].ns == 0 || host[b].cycles == 0) std::exit(4);
                mhz_list.push_back(1000.0 * static_cast<double>(host[b].cycles) / static_cast<double>(host[b].ns));
                sms.insert(host[b].sm);
            }
            if (static_cast<int>(sms.size()) != kExpectedSMs) std::exit(5);
            std::sort(mhz_list.begin(), mhz_list.end());
            const double med = mhz_list[mhz_list.size() / 2];
            emit_row("s2_clock_full_sm_memory", "full_sm_memory", rep, "sustained_sm_mhz", "MHz",
                     med, med, attr_m.numRegs, attr_m.localSizeBytes, kExpectedSMs, 1);
            ++rep;
        }
        const auto end = Clock::now();
        std::fprintf(stderr, "CLOCK_WINDOW_END s2_clock_full_sm_memory %.9f reps=%d\n",
                     std::chrono::duration<double>(end.time_since_epoch()).count(), rep);
    }
}

// ---------------------------------------------------------------------------
// 2. SMEM Latency Kernels (LDS_32, LDS_64, LDS_128, LDSM_x4, STS_LDS_32)
// ---------------------------------------------------------------------------
enum SmemLatKind {
    SL_LDS_32 = 0,
    SL_LDS_64 = 1,
    SL_LDS_128 = 2,
    SL_LDSM_X4 = 3,
    SL_STS_LDS_32 = 4,
};

constexpr int kSmemChaseNodes = 63;

template <int KIND>
__global__ void smem_lat_kernel(const U32* __restrict__ next_node, U32 salt,
                                U32 zero_mask1, U32 zero_mask2, int ops,
                                TimingRec* rec, U32* u_out) {
    // 63 nodes * 128 words = 8064 words = 32,256 B (fits all variants <= 48 KiB static SMEM).
    __shared__ __align__(128) U32 s_ring[8192];
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();
    const U32 s_base = static_cast<U32>(__cvta_generic_to_shared(s_ring));

    // Populate self-chaining permutation ring in SMEM (0 bank conflicts).
    if constexpr (KIND == SL_LDS_32) {
        for (int n = 0; n < kSmemChaseNodes; ++n) {
            const U32 nxt = next_node[n];
            s_ring[n * 32 + lane] = s_base + (nxt * 32u + static_cast<U32>(lane)) * 4u;
        }
    } else if constexpr (KIND == SL_LDS_64) {
        for (int n = 0; n < kSmemChaseNodes; ++n) {
            const U32 nxt = next_node[n];
            const U32 nxt_addr = s_base + (nxt * 64u + static_cast<U32>(lane) * 2u) * 4u;
            const U32 m = (salt ^ (static_cast<U32>(n + 1) * 0x9e3779b9u) ^ static_cast<U32>(lane));
            s_ring[n * 64 + lane * 2 + 0] = nxt_addr ^ m;
            s_ring[n * 64 + lane * 2 + 1] = m;
        }
    } else if constexpr (KIND == SL_LDS_128 || KIND == SL_LDSM_X4) {
        for (int n = 0; n < kSmemChaseNodes; ++n) {
            const U32 nxt = next_node[n];
            const U32 nxt_addr = s_base + (nxt * 128u + static_cast<U32>(lane) * 4u) * 4u;
            const U32 k1 = salt ^ (static_cast<U32>(n + 1) * 0x85ebca6bu) ^ static_cast<U32>(lane);
            const U32 k2 = (salt << 3) ^ (static_cast<U32>(n + 7) * 0xc2b2ae35u) ^ static_cast<U32>(lane * 3);
            const U32 k3 = (salt >> 2) ^ (static_cast<U32>(n + 13) * 0x27d4eb2fu) ^ static_cast<U32>(lane * 7);
            if constexpr (KIND == SL_LDS_128) {
                s_ring[n * 128 + lane * 4 + 0] = nxt_addr ^ k1 ^ k2 ^ k3;
                s_ring[n * 128 + lane * 4 + 1] = k1;
                s_ring[n * 128 + lane * 4 + 2] = k2;
                s_ring[n * 128 + lane * 4 + 3] = k3;
            } else {
                // For ldmatrix.m8n8.x4: matrix 0..3 each occupy 32 words (8 rows x 4 u32).
                // Matrix 0 row (lane/4) word (lane%4) loads into d0 of thread lane.
                const int m0_off = n * 128 + lane;
                s_ring[m0_off + 0] = nxt_addr ^ k1 ^ k2 ^ k3;
                s_ring[m0_off + 32] = k1;
                s_ring[m0_off + 64] = k2;
                s_ring[m0_off + 96] = k3;
            }
        }
    } else if constexpr (KIND == SL_STS_LDS_32) {
        s_ring[lane] = 0u;
    }
    __syncthreads();

    U32 ptr = 0u;
    if constexpr (KIND == SL_LDS_32) {
        ptr = s_base + static_cast<U32>(lane) * 4u;
    } else if constexpr (KIND == SL_LDS_64) {
        ptr = s_base + static_cast<U32>(lane * 2) * 4u;
    } else if constexpr (KIND == SL_LDS_128 || KIND == SL_LDSM_X4) {
        ptr = s_base + static_cast<U32>(lane * 4) * 4u;
    } else {
        ptr = static_cast<U32>(lane + 1);
    }
    const U32 sts_ptr = s_base + static_cast<U32>(lane) * 4u;

    __syncwarp();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    const int outer = ops / 32;
    #pragma unroll 1
    for (int o = 0; o < outer; ++o) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            if constexpr (KIND == SL_LDS_32) {
                asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ptr) : "r"(ptr) : "memory");
            } else if constexpr (KIND == SL_LDS_64) {
                U32 a, b;
                asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "r"(ptr) : "memory");
                asm volatile("xor.b32 %0, %1, %2;" : "=r"(ptr) : "r"(a), "r"(b));
            } else if constexpr (KIND == SL_LDS_128) {
                U32 a, b, c, d;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(ptr) : "memory");
                U32 t;
                asm volatile("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t) : "r"(a), "r"(b), "r"(c));
                asm volatile("xor.b32 %0, %1, %2;" : "=r"(ptr) : "r"(t), "r"(d));
            } else if constexpr (KIND == SL_LDSM_X4) {
                U32 a, b, c, d;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(ptr) : "memory");
                U32 t;
                asm volatile("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t) : "r"(a), "r"(b), "r"(c));
                asm volatile("xor.b32 %0, %1, %2;" : "=r"(ptr) : "r"(t), "r"(d));
            } else if constexpr (KIND == SL_STS_LDS_32) {
                U32 st_p, ld_p;
                asm volatile(
                    "lop3.b32 %1, %3, %0, %4, 0x78;\n\t"
                    "st.shared.u32 [%1], %0;\n\t"
                    "lop3.b32 %2, %3, %0, %5, 0x78;\n\t"
                    "ld.shared.u32 %0, [%2];\n\t"
                    "add.u32 %0, %0, 1;"
                    : "+r"(ptr), "=r"(st_p), "=r"(ld_p)
                    : "r"(sts_ptr), "r"(zero_mask1), "r"(zero_mask2)
                    : "memory");
            }
        }
    }

    __syncwarp();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();
    if (lane == 0) {
        rec[0] = TimingRec{c0, c1, ns0, ns1, sm};
    }
    if constexpr (KIND == SL_STS_LDS_32) {
        u_out[lane] = ptr;
    } else {
        u_out[lane] = ptr - s_base;
    }
}

template <int KIND>
void run_smem_latency(const char* cid, U32* d_next, TimingRec* d_rec, U32* d_uout) {
    const int ops = 2048;
    std::vector<U32> perm(kSmemChaseNodes);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937 rng(0x5a170001u + KIND);
    for (int i = kSmemChaseNodes - 1; i > 0; --i) {
        std::uniform_int_distribution<int> dist(0, i - 1);
        std::swap(perm[i], perm[dist(rng)]);
    }
    // perm is now a single Hamiltonian cycle of length 63!
    CHECK_CUDA(cudaMemcpy(d_next, perm.data(), kSmemChaseNodes * sizeof(U32), cudaMemcpyHostToDevice));
    U32 expected_node = 0u;
    for (int i = 0; i < ops; ++i) {
        expected_node = perm[expected_node];
    }

    auto fn = smem_lat_kernel<KIND>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }

    TimingRec h_rec{};
    std::vector<U32> h_u(32);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        const U32 salt = 0x13579bdfu + static_cast<U32>(rep + 10);
        fn<<<1, 32>>>(d_next, salt, 0u, 0u, ops, d_rec, d_uout);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(&h_rec, d_rec, sizeof(TimingRec), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_uout, 32 * sizeof(U32), cudaMemcpyDeviceToHost));
        for (int l = 0; l < 32; ++l) {
            U32 exp = 0u;
            if constexpr (KIND == SL_LDS_32) exp = (expected_node * 32u + l) * 4u;
            else if constexpr (KIND == SL_LDS_64) exp = (expected_node * 64u + l * 2u) * 4u;
            else if constexpr (KIND == SL_LDS_128 || KIND == SL_LDSM_X4) exp = (expected_node * 128u + l * 4u) * 4u;
            else exp = static_cast<U32>(l + 1 + ops);
            if (h_u[l] != exp) {
                std::fprintf(stderr, "SMEM lat checksum mismatch in %s lane %d: got %u expected %u\n",
                             cid, l, h_u[l], exp);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_rec.end_c - h_rec.start_c);
            const double ns = static_cast<double>(h_rec.end_ns - h_rec.start_ns);
            const double mhz = 1000.0 * cyc / ns;
            emit_row(cid, "smem_latency", rep, "cycles_per_op", "cycles",
                     cyc / ops, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SMEM Throughput & Bank Conflicts (LDS_32, LDS_128, STS_32, LDSM_x4, ATOMS)
// ---------------------------------------------------------------------------
enum SmemTputKind {
    ST_LDS_32 = 0,
    ST_LDS_128 = 1,
    ST_STS_32 = 2,
    ST_LDSM_X4 = 3,
};

template <int STRIDE>
__device__ __forceinline__ void smem_tput_lds128_body(int rounds, U32 salt, TimingRec* cta_rec, U32* u_sink) {
    __shared__ __align__(128) U32 s_buf[4096];
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const U32 sm = sm_id();
    const U32 s_base = static_cast<U32>(__cvta_generic_to_shared(s_buf));

    for (int s = 0; s < 3; ++s) {
        const int nxt = (s + 1) % 3;
        for (int v = tid; v < 256; v += blockDim.x) {
            s_buf[s * 1024 + v * 4 + 0] = s_base + static_cast<U32>(nxt * 1024 + v * 4) * 4u;
            s_buf[s * 1024 + v * 4 + 1] = salt ^ static_cast<U32>(s * 1024 + v * 4 + 1);
            s_buf[s * 1024 + v * 4 + 2] = salt ^ static_cast<U32>(s * 1024 + v * 4 + 2);
            s_buf[s * 1024 + v * 4 + 3] = salt ^ static_cast<U32>(s * 1024 + v * 4 + 3);
        }
    }
    const int v_idx = ((lane * STRIDE) + (warp & 7)) & 255;
    U32 ptr[4];
    for (int c = 0; c < 4; ++c) {
        ptr[c] = s_base + static_cast<U32>((c % 3) * 1024 + v_idx * 4) * 4u;
    }
    __syncthreads();

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    U32 acc1 = 0u, acc2 = 0u;
    const int n_rounds = enter_active ? rounds : 0;
    #pragma unroll 1
    for (int r = 0; r < n_rounds; ++r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i & 3;
            U32 v0, v1, v2, v3;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                         : "r"(ptr[c]) : "memory");
            ptr[c] = v0;
            acc1 += v1;
            acc2 = acc2 + v2 + v3;
        }
    }

    exit_warp_barrier_rec(s_exit, static_cast<int>((ptr[0] | acc1 | acc2 | 1u) != 0u),
                          c0, ns0, sm, &cta_rec[blockIdx.x]);

    U32 ok = 1u;
    U32 s1_all = 0u, s2_all = 0u;
    for (int s = 0; s < 3; ++s) {
        s1_all += salt ^ static_cast<U32>(s * 1024 + v_idx * 4 + 1);
        s2_all += (salt ^ static_cast<U32>(s * 1024 + v_idx * 4 + 2)) +
                  (salt ^ static_cast<U32>(s * 1024 + v_idx * 4 + 3));
    }
    for (int c = 0; c < 4; ++c) {
        const int final_s = (c + 1) % 3;
        const U32 exp_ptr = s_base + static_cast<U32>(final_s * 1024 + v_idx * 4) * 4u;
        if (ptr[c] != exp_ptr) ok = 0u;
    }
    const U32 e1 = 1365u * s1_all + (salt ^ static_cast<U32>(v_idx * 4 + 1));
    const U32 e2 = 1365u * s2_all + (salt ^ static_cast<U32>(v_idx * 4 + 2)) +
                   (salt ^ static_cast<U32>(v_idx * 4 + 3));
    if (acc1 != e1 || acc2 != e2) ok = 0u;
    u_sink[static_cast<size_t>(blockIdx.x) * blockDim.x + tid] = ok;
}

template <int KIND, int STRIDE>
__device__ __forceinline__ void smem_tput_body(int rounds, U32 salt, TimingRec* cta_rec, U32* u_sink) {
    if constexpr (KIND == ST_LDS_128) {
        smem_tput_lds128_body<STRIDE>(rounds, salt, cta_rec, u_sink);
        return;
    }
    // Allocate 4096 words = 16 KiB static SMEM (fits all variants <= 2 CTAs/SM easily).
    __shared__ __align__(128) U32 s_buf[4096];
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    const U32 sm = sm_id();
    const U32 s_base = static_cast<U32>(__cvta_generic_to_shared(s_buf));

    U32 ptr[4];
    U32 store_val[4];
    U32 aux1[4] = {}, aux2[4] = {}, aux3[4] = {};

    if constexpr (KIND == ST_LDS_32) {
        // 3 stages * 1024 words = 3072 words; hop st -> (st+1)%3.
        for (int s = 0; s < 3; ++s) {
            const int nxt = (s + 1) % 3;
            for (int l = tid; l < 1024; l += blockDim.x) {
                s_buf[s * 1024 + l] = s_base + static_cast<U32>(nxt * 1024 + l) * 4u;
            }
        }
        for (int c = 0; c < 4; ++c) {
            const U32 idx_in_stage = smem_bijective_idx(warp, lane, STRIDE, 0);
            ptr[c] = s_base + (static_cast<U32>(c % 3) * 1024u + idx_in_stage) * 4u;
        }
    } else if constexpr (KIND == ST_STS_32) {
        for (int l = tid; l < 4096; l += blockDim.x) {
            s_buf[l] = 0u;
        }
        for (int c = 0; c < 4; ++c) {
            const U32 widx = smem_bijective_idx(warp, lane, STRIDE, c);
            ptr[c] = s_base + widx * 4u;
            store_val[c] = 0x10000000u ^ salt ^ (static_cast<U32>(warp) << 12) ^
                           (static_cast<U32>(lane) << 4) ^ static_cast<U32>(c);
        }
    } else if constexpr (KIND == ST_LDSM_X4) {
        // 3 stages * 128 words = 384 words total (512 B per stage).
        for (int s = 0; s < 3; ++s) {
            const int nxt = (s + 1) % 3;
            for (int l = tid; l < 32; l += blockDim.x) {
                s_buf[s * 128 + l + 0] = s_base + static_cast<U32>(nxt * 128 + l * 4) * 4u;
                s_buf[s * 128 + l + 32] = salt ^ static_cast<U32>(s * 128 + l + 32);
                s_buf[s * 128 + l + 64] = salt ^ static_cast<U32>(s * 128 + l + 64);
                s_buf[s * 128 + l + 96] = salt ^ static_cast<U32>(s * 128 + l + 96);
            }
        }
        for (int c = 0; c < 4; ++c) {
            ptr[c] = s_base + static_cast<U32>((c % 3) * 128 + lane * 4) * 4u;
        }
    }
    __syncthreads();

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    const int outer = enter_active ? (rounds / 4) : 0;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = i & 3;
                if constexpr (KIND == ST_LDS_32) {
                    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ptr[c]) : "r"(ptr[c]) : "memory");
                } else if constexpr (KIND == ST_STS_32) {
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(ptr[c]), "r"(store_val[c]) : "memory");
                } else if constexpr (KIND == ST_LDSM_X4) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(ptr[c]), "=r"(aux1[c]), "=r"(aux2[c]), "=r"(aux3[c])
                                 : "r"(ptr[c]) : "memory");
                }
            }
        }
    }

    U32 done_guard = 0u;
    if constexpr (KIND == ST_STS_32) {
        // Read back one stored SMEM word via volatile LDS so exit barrier depends on store completion.
        U32 st_chk = 0u;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(st_chk) : "r"(ptr[3]) : "memory");
        done_guard = static_cast<U32>(st_chk == store_val[3]);
    } else {
        done_guard = static_cast<U32>((ptr[0] | 1u) != 0u);
    }
    exit_warp_barrier_rec(s_exit, static_cast<int>(done_guard), c0, ns0, sm, &cta_rec[blockIdx.x]);

    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    if constexpr (KIND == ST_STS_32) {
        U32 bad = 0u;
        for (int c = 0; c < 4; ++c) {
            const U32 widx = smem_bijective_idx(warp, lane, STRIDE, c);
            if (s_buf[widx] != store_val[c]) {
                bad += 1u;
            }
        }
        (void)num_warps;
        u_sink[gtid] = bad;
    } else if constexpr (KIND == ST_LDS_32) {
        U32 ok = 1u;
        const U32 idx_in_stage = smem_bijective_idx(warp, lane, STRIDE, 0);
        for (int c = 0; c < 4; ++c) {
            // 512 rounds * 2 ops/chain = 1024 hops; 1024 % 3 == 1.
            const U32 exp_stage = static_cast<U32>((c + 1) % 3);
            const U32 exp = s_base + (exp_stage * 1024u + idx_in_stage) * 4u;
            if (ptr[c] != exp) ok = 0u;
        }
        u_sink[gtid] = ok;
    } else {  // ST_LDSM_X4
        U32 ok = 1u;
        for (int c = 0; c < 4; ++c) {
            const int final_s = (c + 1) % 3;
            const int src_s = (final_s + 2) % 3;
            const U32 exp_ptr = s_base + static_cast<U32>(final_s * 128 + lane * 4) * 4u;
            const U32 exp1 = salt ^ static_cast<U32>(src_s * 128 + lane + 32);
            const U32 exp2 = salt ^ static_cast<U32>(src_s * 128 + lane + 64);
            const U32 exp3 = salt ^ static_cast<U32>(src_s * 128 + lane + 96);
            if (ptr[c] != exp_ptr || aux1[c] != exp1 || aux2[c] != exp2 || aux3[c] != exp3) ok = 0u;
        }
        u_sink[gtid] = ok;
    }
}

template <int KIND, int STRIDE>
__global__ void __launch_bounds__(1024, 1)
smem_tput_1cta(int rounds, U32 salt, TimingRec* cta_rec, U32* u_sink) {
    smem_tput_body<KIND, STRIDE>(rounds, salt, cta_rec, u_sink);
}

template <int KIND, int STRIDE>
__global__ void __launch_bounds__(512, 2)
smem_tput_2cta(int rounds, U32 salt, TimingRec* cta_rec, U32* u_sink) {
    smem_tput_body<KIND, STRIDE>(rounds, salt, cta_rec, u_sink);
}

template <int KIND, int STRIDE>
void run_smem_tput(const char* cid, int warps_per_sm, int ctas_per_sm, TimingRec* d_recs, U32* d_usink) {
    const int blocks = kExpectedSMs * ctas_per_sm;
    const int threads = (warps_per_sm / ctas_per_sm) * 32;
    const int rounds = 512;
    // Static SMEM of kernel is ~16.4 KiB; pad dyn SMEM so total per CTA forces exact ctas_per_sm.
    const int dyn_smem = (ctas_per_sm == 2) ? (22 * 1024) : (40 * 1024);
    auto fn = (ctas_per_sm == 2) ? smem_tput_2cta<KIND, STRIDE> : smem_tput_1cta<KIND, STRIDE>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active != ctas_per_sm || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Occupancy/spill mismatch in %s: active=%d expected=%d local=%zu regs=%d\n",
                     cid, active, ctas_per_sm, attr.localSizeBytes, attr.numRegs);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        const U32 salt = 0x2468ace0u + static_cast<U32>(rep + 10);
        fn<<<blocks, threads, dyn_smem>>>(rounds, salt, d_recs, d_usink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, ctas_per_sm, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        const U32 expected_flag = (KIND == ST_STS_32) ? 0u : 1u;
        for (size_t i = 0; i < h_u.size(); ++i) {
            if (h_u[i] != expected_flag) {
                std::fprintf(stderr, "SMEM tput validation failed in %s idx=%zu val=%u\n", cid, i, h_u[i]);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, "smem_throughput", rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// Atomic SMEM kernel
template <int LPW, bool SHARED_CTA>
__global__ void __launch_bounds__(1024, 1)
smem_atomic_kernel(int rounds, TimingRec* cta_rec, U32* u_sink) {
    // 32 warps * 4 chains * (32/LPW words) <= 4096 words.
    __shared__ __align__(128) U32 s_buf[4096];
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    const U32 sm = sm_id();
    const U32 s_base = static_cast<U32>(__cvta_generic_to_shared(s_buf));

    const int words_per_warp = 32 / LPW;
    for (int i = tid; i < 4096; i += blockDim.x) {
        s_buf[i] = 0u;
    }
    __syncthreads();

    U32 ptr[4];
    int val[4];
    U32 old_v[4] = {};
    for (int c = 0; c < 4; ++c) {
        const int slot = SHARED_CTA
                             ? c
                             : ((warp * 4 + c) * words_per_warp + (lane / LPW));
        ptr[c] = s_base + static_cast<U32>(slot) * 4u;
        val[c] = 100 + warp * 32 + lane + c * 2048;
    }

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    const int outer = enter_active ? (rounds / 4) : 0;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = i & 3;
                asm volatile("atom.shared.max.s32 %0, [%1], %2;"
                             : "=r"(old_v[c]) : "r"(ptr[c]), "r"(val[c]) : "memory");
            }
        }
    }

    const int chk_slot = SHARED_CTA ? 0 : (warp * 4 * words_per_warp);
    U32 slot_chk = 0u;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(slot_chk) : "r"(s_base + static_cast<U32>(chk_slot) * 4u) : "memory");
    const int data_pred = static_cast<int>(((old_v[0] ^ old_v[1] ^ old_v[2] ^ old_v[3] ^ slot_chk) | 1u) != 0u);
    exit_warp_barrier_rec(s_exit, data_pred, c0, ns0, sm, &cta_rec[blockIdx.x]);

    U32 ok = 1u;
    for (int c = 0; c < 4; ++c) {
        int exp_max = 0;
        if constexpr (SHARED_CTA) {
            exp_max = 100 + (num_warps - 1) * 32 + 31 + c * 2048;
            if (static_cast<int>(s_buf[c]) != exp_max) ok = 0u;
        } else {
            const int max_lane = ((lane / LPW) + 1) * LPW - 1;
            exp_max = 100 + warp * 32 + max_lane + c * 2048;
            const int slot = (warp * 4 + c) * words_per_warp + (lane / LPW);
            if (static_cast<int>(s_buf[slot]) != exp_max) ok = 0u;
        }
        // Consume old_v cleanly post-timing.
        if (static_cast<int>(old_v[c]) < 0) ok = 0u;
    }
    u_sink[static_cast<size_t>(blockIdx.x) * blockDim.x + tid] = ok;
}

template <int LPW, bool SHARED_CTA>
void run_smem_atomic(const char* cid, int warps_per_sm, TimingRec* d_recs, U32* d_usink) {
    const int blocks = kExpectedSMs;
    const int threads = warps_per_sm * 32;
    const int rounds = 256;
    const int dyn_smem = 40 * 1024;
    auto fn = smem_atomic_kernel<LPW, SHARED_CTA>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active != 1 || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Atomic occupancy/spill error in %s: active=%d local=%zu\n",
                     cid, active, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, dyn_smem>>>(rounds, d_recs, d_usink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_u.size(); ++i) {
            if (h_u[i] != 1u) {
                std::fprintf(stderr, "Atomic validation failed in %s idx=%zu\n", cid, i);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, "smem_atomic", rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. ALU / SFU / CVT / SHFL Latency & Throughput Kernels
// ---------------------------------------------------------------------------
enum AluKind {
    A_SHFL_BFLY = 0,
    A_MUFU_EX2 = 1,
    A_MUFU_RCP = 2,
    A_MUFU_LG2 = 3,
    A_HADD2 = 4,
    A_HADD2_HFMA2 = 5,
    A_F2FP_BF16 = 6,
    A_F2FP_E4M3_PACK = 7,
    A_F2FP_E4M3_UNPACK = 8,
    A_PRMT = 9,
    A_IADD3 = 10,
    A_LOP3 = 11,
};

template <int KIND>
__global__ void alu_lat_kernel(int ops, U32 arg1, U32 arg2, TimingRec* rec, U32* u_out, float* f_out) {
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();

    U32 u = static_cast<U32>(lane + 1);
    if constexpr (KIND == A_PRMT) {
        u = 0x10203040u + static_cast<U32>(lane);
    } else if constexpr (KIND == A_HADD2 || KIND == A_HADD2_HFMA2) {
        u = 0x00000000u;  // fp16x2 (0.0, 0.0) so 2048 * 2^-6 = 32.0 stays exact at every step
    } else if constexpr (KIND == A_F2FP_BF16) {
        u = 0x3f803f80u;  // (1.0, 1.0) bf16x2 == ~1.0019f as f32
    } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
        u = 0x3838u;  // (1.0, 1.0) e4m3x2
    } else if constexpr (KIND == A_MUFU_EX2) {
        u = __float_as_uint(0.5f + 0.001f * static_cast<float>(lane));
    } else if constexpr (KIND == A_MUFU_RCP) {
        u = arg1 + static_cast<U32>(lane * 4096);
    } else if constexpr (KIND == A_MUFU_LG2) {
        u = __float_as_uint(1.5f + 0.001f * static_cast<float>(lane));
    }
    float f = 1.0f + 0.0001f * static_cast<float>(lane);
    if constexpr (KIND == A_F2FP_BF16) {
        f = 1.0f + 0.001f * static_cast<float>(lane);
    }
    const U32 step1 = arg1 + static_cast<U32>(lane * 2);
    const U32 step2 = arg2 + static_cast<U32>(lane * 4);
    const U32 kOneF32Bits = 0x3f800000u;

    __syncwarp();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    const int outer = ops / 32;
    #pragma unroll 1
    for (int o = 0; o < outer; ++o) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            if constexpr (KIND == A_SHFL_BFLY) {
                asm volatile("shfl.sync.bfly.b32 %0, %0, 1, 0x1f, 0xffffffff;" : "+r"(u));
            } else if constexpr (KIND == A_MUFU_EX2) {
                asm volatile(
                    "{\n\t"
                    ".reg .f32 _f;\n\t"
                    "mov.b32 _f, %0;\n\t"
                    "ex2.approx.ftz.f32 _f, _f;\n\t"
                    "mov.b32 %0, _f;\n\t"
                    "lop3.b32 %0, %0, 0x007fffff, 0x3f000000, 0xea;\n\t"
                    "}"
                    : "+r"(u));
            } else if constexpr (KIND == A_MUFU_RCP) {
                asm volatile(
                    "{\n\t"
                    ".reg .f32 _f;\n\t"
                    "mov.b32 _f, %0;\n\t"
                    "rcp.approx.ftz.f32 _f, _f;\n\t"
                    "mov.b32 %0, _f;\n\t"
                    "lop3.b32 %0, %0, 0x007fffff, 0x3f800000, 0xea;\n\t"
                    "}"
                    : "+r"(u));
            } else if constexpr (KIND == A_MUFU_LG2) {
                asm volatile(
                    "{\n\t"
                    ".reg .f32 _f;\n\t"
                    "mov.b32 _f, %0;\n\t"
                    "lg2.approx.ftz.f32 _f, _f;\n\t"
                    "mov.b32 %0, _f;\n\t"
                    "lop3.b32 %0, %0, 0x007fffff, 0x3fc00000, 0xea;\n\t"
                    "}"
                    : "+r"(u));
            } else if constexpr (KIND == A_HADD2) {
                asm volatile("add.rn.f16x2 %0, %0, %1;" : "+r"(u) : "r"(arg1));
            } else if constexpr (KIND == A_HADD2_HFMA2) {
                asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(u) : "r"(arg1), "r"(arg2));
            } else if constexpr (KIND == A_F2FP_BF16) {
                asm volatile(
                    "{\n\t"
                    ".reg .f32 _f;\n\t"
                    "mov.b32 _f, %0;\n\t"
                    "cvt.rn.bf16x2.f32 %0, %1, _f;\n\t"
                    "}"
                    : "+r"(u) : "f"(f));
            } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 _h;\n\t"
                    "cvt.u16.u32 _h, %0;\n\t"
                    "cvt.rn.f16x2.e4m3x2 %0, _h;\n\t"
                    "lop3.b32 %0, %0, 0x0707, 0x3838, 0xea;\n\t"
                    "}"
                    : "+r"(u));
            } else if constexpr (KIND == A_PRMT) {
                asm volatile("prmt.b32 %0, %0, %0, 0x2103;" : "+r"(u));
            } else if constexpr (KIND == A_IADD3) {
                asm volatile(
                    "{\n\t"
                    ".reg .s32 _t;\n\t"
                    "add.s32 _t, %0, %1;\n\t"
                    "add.s32 %0, _t, %2;\n\t"
                    "}"
                    : "+r"(u) : "r"(step1), "r"(step2));
            } else if constexpr (KIND == A_LOP3) {
                asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(u) : "r"(step1), "r"(step2));
            }
        }
    }
    (void)kOneF32Bits;

    __syncwarp();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();
    if (lane == 0) {
        rec[0] = TimingRec{c0, c1, ns0, ns1, sm};
    }
    u_out[lane] = u;
    f_out[lane] = f;
}

template <int KIND>
void run_alu_latency(const char* cid, const char* subprobe, TimingRec* d_rec, U32* d_uout, float* d_fout) {
    const int ops = 2048;
    U32 arg1 = 0u, arg2 = 0u;
    if constexpr (KIND == A_HADD2) {
        arg1 = 0x24002400u;  // (0.015625, 0.015625) = 2^-6 fp16x2
    } else if constexpr (KIND == A_MUFU_RCP) {
        arg1 = 0x3f800000u;  // 1.0f bit pattern
    } else if constexpr (KIND == A_HADD2_HFMA2) {
        arg1 = 0x3c003c00u;  // (1.0, 1.0)
        arg2 = 0x24002400u;  // (0.015625, 0.015625)
    } else if constexpr (KIND == A_IADD3 || KIND == A_LOP3) {
        arg1 = 0x00000003u;
        arg2 = 0x9e3779b9u;
    }
    auto fn = alu_lat_kernel<KIND>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }

    TimingRec h_rec{};
    std::vector<U32> h_u(32);
    std::vector<float> h_f(32);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<1, 32>>>(ops, arg1, arg2, d_rec, d_uout, d_fout);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(&h_rec, d_rec, sizeof(TimingRec), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_uout, 32 * sizeof(U32), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f.data(), d_fout, 32 * sizeof(float), cudaMemcpyDeviceToHost));
        std::set<U32> distinct_u;
        for (int l = 0; l < 32; ++l) {
            distinct_u.insert(h_u[l]);
            if constexpr (KIND == A_SHFL_BFLY) {
                if (h_u[l] != static_cast<U32>(l + 1)) std::exit(6);
            } else if constexpr (KIND == A_HADD2 || KIND == A_HADD2_HFMA2) {
                if (h_u[l] != 0x50005000u) {
                    // 0.0 + 2048 * 2^-6 = 32.0 in IEEE fp16 == 0x5000
                    std::fprintf(stderr, "FP16 mismatch %s lane %d: %08x\n", cid, l, h_u[l]);
                    std::exit(6);
                }
            } else if constexpr (KIND == A_PRMT) {
                if (h_u[l] != rotl_bytes(0x10203040u + static_cast<U32>(l), ops)) std::exit(6);
            } else if constexpr (KIND == A_IADD3) {
                const U32 s1 = arg1 + static_cast<U32>(l * 2);
                const U32 s2 = arg2 + static_cast<U32>(l * 4);
                const U32 exp = static_cast<U32>(l + 1) + static_cast<U32>(ops) * (s1 + s2);
                if (h_u[l] != exp) std::exit(6);
            } else if constexpr (KIND == A_LOP3) {
                if (h_u[l] != static_cast<U32>(l + 1)) std::exit(6);
            } else if constexpr (KIND == A_F2FP_BF16) {
                const U32 exp = sim_f2fp_bf16(0x3f803f80u, 1.0f + 0.001f * static_cast<float>(l), ops);
                if (h_u[l] != exp) {
                    std::fprintf(stderr, "F2FP_BF16 mismatch %s lane %d: %08x exp %08x\n", cid, l, h_u[l], exp);
                    std::exit(6);
                }
            } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
                const U32 exp = sim_f2fp_e4m3_unpack(0x3838u, ops);
                if (h_u[l] != exp) {
                    std::fprintf(stderr, "F2FP_E4M3_UNPACK mismatch %s lane %d: %08x exp %08x\n", cid, l, h_u[l], exp);
                    std::exit(6);
                }
            } else if constexpr (KIND == A_MUFU_EX2) {
                float fv = 0.0f;
                std::memcpy(&fv, &h_u[l], sizeof(float));
                const float cpu_f = sim_mufu_cpu(1, 0.5f + 0.001f * static_cast<float>(l), ops);
                if (!std::isfinite(fv) || fv < 0.5f || fv > 1.0f || std::fabs(fv - cpu_f) > 1e-4f) {
                    std::fprintf(stderr, "MUFU_EX2 mismatch %s lane %d: %g cpu %g\n", cid, l, fv, cpu_f);
                    std::exit(6);
                }
            } else if constexpr (KIND == A_MUFU_RCP) {
                float fv = 0.0f;
                std::memcpy(&fv, &h_u[l], sizeof(float));
                const float init_r = 1.0f + static_cast<float>(l) * (4096.0f / 8388608.0f);
                const float cpu_f = sim_mufu_cpu(2, init_r, ops);
                if (!std::isfinite(fv) || fv < 1.0f || fv >= 2.0f || std::fabs(fv - cpu_f) > 5e-3f) {
                    std::fprintf(stderr, "MUFU_RCP mismatch %s lane %d: %g cpu %g\n", cid, l, fv, cpu_f);
                    std::exit(6);
                }
            } else if constexpr (KIND == A_MUFU_LG2) {
                float fv = 0.0f;
                std::memcpy(&fv, &h_u[l], sizeof(float));
                if (!std::isfinite(fv) || fv < 1.5f || fv >= 2.0f) {
                    std::fprintf(stderr, "MUFU_LG2 out-of-range %s lane %d: %g\n", cid, l, fv);
                    std::exit(6);
                }
            }
        }
        if constexpr (KIND == A_MUFU_RCP || KIND == A_MUFU_LG2) {
            if (distinct_u.size() < 8) {
                std::fprintf(stderr, "MUFU collapsed lane diversity %s: unique=%zu\n", cid, distinct_u.size());
                std::exit(6);
            }
        }
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_rec.end_c - h_rec.start_c);
            const double ns = static_cast<double>(h_rec.end_ns - h_rec.start_ns);
            const double mhz = 1000.0 * cyc / ns;
            emit_row(cid, subprobe, rep, "cycles_per_op", "cycles",
                     cyc / ops, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

template <int KIND, int CHAINS>
__global__ void __launch_bounds__(1024, 1)
alu_tput_kernel(int rounds, U32 arg1, U32 arg2, TimingRec* cta_rec, U32* u_sink, float* f_sink) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const U32 sm = sm_id();

    U32 u[CHAINS];
    float f[CHAINS];
    float fc[CHAINS];
    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) {
        if constexpr (KIND == A_PRMT) {
            u[c] = 0x10203040u + static_cast<U32>(c * 32 + lane);
        } else if constexpr (KIND == A_HADD2) {
            u[c] = 0x00000000u;  // 0.0, 0.0
        } else if constexpr (KIND == A_F2FP_BF16) {
            u[c] = 0x3f803f80u;
            fc[c] = 1.0f + 0.01f * static_cast<float>(c) + 0.001f * static_cast<float>(lane);
        } else if constexpr (KIND == A_F2FP_E4M3_PACK) {
            u[c] = 0x3f800000u + static_cast<U32>(c * 8192 + lane * 64);  // [1.0, 1.06]
            fc[c] = 1.0f + 0.01f * static_cast<float>(c);
        } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
            u[c] = 0x3838u + static_cast<U32>((c & 3) * 0x0101u);
        } else if constexpr (KIND == A_MUFU_EX2) {
            u[c] = __float_as_uint(0.5f + 0.01f * static_cast<float>(c) + 0.0001f * static_cast<float>(lane));
        } else if constexpr (KIND == A_MUFU_RCP) {
            u[c] = arg1 + static_cast<U32>(c * 65536 + lane * 4096);
        } else if constexpr (KIND == A_MUFU_LG2) {
            u[c] = __float_as_uint(1.5f + 0.01f * static_cast<float>(c) + 0.0001f * static_cast<float>(lane));
        } else {
            u[c] = static_cast<U32>(c * 32 + lane + 1);
        }
        f[c] = 1.0f + 0.01f * static_cast<float>(c) + 0.0001f * static_cast<float>(lane);
    }
    const U32 step1 = arg1 + static_cast<U32>(lane * 2);
    const U32 step2 = arg2 + static_cast<U32>(lane * 4);

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    const int outer = enter_active ? (rounds / 4) : 0;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = i % CHAINS;
                if constexpr (KIND == A_SHFL_BFLY) {
                    if (c == 0) asm volatile("shfl.sync.bfly.b32 %0, %0, 1, 0x1f, 0xffffffff;" : "+r"(u[c]));
                    else if (c == 1) asm volatile("shfl.sync.bfly.b32 %0, %0, 2, 0x1f, 0xffffffff;" : "+r"(u[c]));
                    else if (c == 2) asm volatile("shfl.sync.bfly.b32 %0, %0, 4, 0x1f, 0xffffffff;" : "+r"(u[c]));
                    else asm volatile("shfl.sync.bfly.b32 %0, %0, 8, 0x1f, 0xffffffff;" : "+r"(u[c]));
                } else if constexpr (KIND == A_MUFU_EX2) {
                    asm volatile(
                        "{\n\t"
                        ".reg .f32 _f;\n\t"
                        "mov.b32 _f, %0;\n\t"
                        "ex2.approx.ftz.f32 _f, _f;\n\t"
                        "mov.b32 %0, _f;\n\t"
                        "}"
                        : "+r"(u[c]));
                } else if constexpr (KIND == A_MUFU_RCP) {
                    asm volatile(
                        "{\n\t"
                        ".reg .f32 _f;\n\t"
                        "mov.b32 _f, %0;\n\t"
                        "rcp.approx.ftz.f32 _f, _f;\n\t"
                        "mov.b32 %0, _f;\n\t"
                        "lop3.b32 %0, %0, 0x007fffff, 0x3f800000, 0xea;\n\t"
                        "}"
                        : "+r"(u[c]));
                } else if constexpr (KIND == A_MUFU_LG2) {
                    asm volatile(
                        "{\n\t"
                        ".reg .f32 _f;\n\t"
                        "mov.b32 _f, %0;\n\t"
                        "lg2.approx.ftz.f32 _f, _f;\n\t"
                        "mov.b32 %0, _f;\n\t"
                        "lop3.b32 %0, %0, 0x007fffff, 0x3fc00000, 0xea;\n\t"
                        "}"
                        : "+r"(u[c]));
                } else if constexpr (KIND == A_HADD2) {
                    asm volatile("add.rn.f16x2 %0, %0, %1;" : "+r"(u[c]) : "r"(arg1));
                } else if constexpr (KIND == A_F2FP_BF16) {
                    asm volatile(
                        "{\n\t"
                        ".reg .f32 _f;\n\t"
                        "mov.b32 _f, %0;\n\t"
                        "cvt.rn.bf16x2.f32 %0, %1, _f;\n\t"
                        "}"
                        : "+r"(u[c]) : "f"(fc[c]));
                } else if constexpr (KIND == A_F2FP_E4M3_PACK) {
                    asm volatile(
                        "{\n\t"
                        ".reg .f32 _f;\n\t"
                        ".reg .b16 _h;\n\t"
                        "mov.b32 _f, %0;\n\t"
                        "cvt.rn.satfinite.e4m3x2.f32 _h, %1, _f;\n\t"
                        "cvt.u32.u16 %0, _h;\n\t"
                        "lop3.b32 %0, %0, 0x0000ffff, 0x3f800000, 0xea;\n\t"
                        "}"
                        : "+r"(u[c]) : "f"(fc[c]));
                } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 _h;\n\t"
                        "cvt.u16.u32 _h, %0;\n\t"
                        "cvt.rn.f16x2.e4m3x2 %0, _h;\n\t"
                        "lop3.b32 %0, %0, 0x0707, 0x3838, 0xea;\n\t"
                        "}"
                        : "+r"(u[c]));
                } else if constexpr (KIND == A_PRMT) {
                    asm volatile("prmt.b32 %0, %0, %0, 0x2103;" : "+r"(u[c]));
                } else if constexpr (KIND == A_IADD3) {
                    asm volatile(
                        "{\n\t"
                        ".reg .s32 _t;\n\t"
                        "add.s32 _t, %0, %1;\n\t"
                        "add.s32 %0, _t, %2;\n\t"
                        "}"
                        : "+r"(u[c]) : "r"(step1), "r"(step2));
                } else if constexpr (KIND == A_LOP3) {
                    asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(u[c]) : "r"(step1), "r"(step2));
                }
            }
        }
        // For MUFU_EX2 (CHAINS==8), 4 rounds = 4 ops/chain <= 65536.0; clamp once every 4 rounds!
        if constexpr (KIND == A_MUFU_EX2) {
            #pragma unroll
            for (int c = 0; c < CHAINS; ++c) {
                asm volatile("lop3.b32 %0, %0, 0x007fffff, 0x3f000000, 0xea;" : "+r"(u[c]));
            }
        }
    }

    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    U32 us = 0u;
    float fs = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) {
        us += u[c];
        fs += f[c];
    }
    exit_warp_barrier_rec(s_exit, static_cast<int>(((us | 1u) != 0u) && isfinite(fs)),
                          c0, ns0, sm, &cta_rec[blockIdx.x]);
    u_sink[gtid] = us;
    f_sink[gtid] = fs;
}

template <int KIND, int CHAINS>
void run_alu_tput(const char* cid, const char* subprobe, int warps_per_sm,
                  TimingRec* d_recs, U32* d_usink, float* d_fsink) {
    const int blocks = kExpectedSMs;
    const int threads = warps_per_sm * 32;
    const int rounds = 512;
    const int dyn_smem = 52 * 1024;
    U32 arg1 = 0u, arg2 = 0u;
    if constexpr (KIND == A_HADD2) {
        arg1 = 0x24002400u;  // (2^-6, 2^-6) -> 512 * 2^-6 = 8.0 (exact fp16 = 0x4800)
    } else if constexpr (KIND == A_MUFU_RCP) {
        arg1 = 0x3f800000u;  // 1.0f bit pattern
    } else if constexpr (KIND == A_IADD3 || KIND == A_LOP3) {
        arg1 = 0x00000003u;
        arg2 = 0x9e3779b9u;
    }

    auto fn = alu_tput_kernel<KIND, CHAINS>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active != 1 || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "ALU tput occupancy/spill error in %s: active=%d local=%zu regs=%d\n",
                     cid, active, attr.localSizeBytes, attr.numRegs);
        std::exit(4);
    }

    const int ops_per_chain = rounds * (8 / CHAINS);
    U32 exp_by_lane[32]{};
    for (int lane = 0; lane < 32; ++lane) {
        U32 exp = 0u;
        if constexpr (KIND == A_SHFL_BFLY || KIND == A_LOP3) {
            for (int c = 0; c < CHAINS; ++c) exp += static_cast<U32>(c * 32 + lane + 1);
        } else if constexpr (KIND == A_IADD3) {
            const U32 s1 = arg1 + static_cast<U32>(lane * 2);
            const U32 s2 = arg2 + static_cast<U32>(lane * 4);
            for (int c = 0; c < CHAINS; ++c) {
                exp += static_cast<U32>(c * 32 + lane + 1) + static_cast<U32>(ops_per_chain) * (s1 + s2);
            }
        } else if constexpr (KIND == A_HADD2) {
            exp = static_cast<U32>(CHAINS) * 0x48004800u;
        } else if constexpr (KIND == A_PRMT) {
            for (int c = 0; c < CHAINS; ++c) {
                exp += rotl_bytes(0x10203040u + static_cast<U32>(c * 32 + lane), ops_per_chain);
            }
        } else if constexpr (KIND == A_F2FP_BF16) {
            for (int c = 0; c < CHAINS; ++c) {
                const float fc_c = 1.0f + 0.01f * static_cast<float>(c) + 0.001f * static_cast<float>(lane);
                exp += sim_f2fp_bf16(0x3f803f80u, fc_c, ops_per_chain);
            }
        } else if constexpr (KIND == A_F2FP_E4M3_PACK) {
            for (int c = 0; c < CHAINS; ++c) {
                const U32 init_u = 0x3f800000u + static_cast<U32>(c * 8192 + lane * 64);
                const float fc_c = 1.0f + 0.01f * static_cast<float>(c);
                exp += sim_f2fp_e4m3_pack(init_u, fc_c, ops_per_chain);
            }
        } else if constexpr (KIND == A_F2FP_E4M3_UNPACK) {
            for (int c = 0; c < CHAINS; ++c) {
                const U32 init_u = 0x3838u + static_cast<U32>((c & 3) * 0x0101u);
                exp += sim_f2fp_e4m3_unpack(init_u, ops_per_chain);
            }
        }
        exp_by_lane[lane] = exp;
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    std::vector<float> h_f(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, dyn_smem>>>(rounds, arg1, arg2, d_recs, d_usink, d_fsink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f.data(), d_fsink, h_f.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < h_u.size(); ++i) {
            const int lane = static_cast<int>(i & 31);
            if constexpr (KIND == A_MUFU_EX2 || KIND == A_MUFU_RCP || KIND == A_MUFU_LG2) {
                if (h_u[i] == 0u) std::exit(6);
            } else {
                if (h_u[i] != exp_by_lane[lane]) {
                    std::fprintf(stderr, "ALU tput mismatch %s idx=%zu got=%08x exp=%08x\n",
                                 cid, i, h_u[i], exp_by_lane[lane]);
                    std::exit(6);
                }
            }
        }
        if constexpr (KIND == A_MUFU_EX2 || KIND == A_MUFU_RCP || KIND == A_MUFU_LG2) {
            std::set<U32> distinct_w0(h_u.begin(), h_u.begin() + 32);
            if (distinct_w0.size() < 8) {
                std::fprintf(stderr, "ALU tput MUFU collapsed lane diversity %s: unique=%zu\n", cid, distinct_w0.size());
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, subprobe, rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Stage 2b Mixed-Pair Interference Kernels
//    Pairs: FFMA_SHFL, FFMA_IMAD, LDS_HMMA, LDS_FFMA, F2FP_FFMA, F2FP_IMAD,
//           HADD2_FFMA, PRMT_IMAD, IADD3_FFMA, LDSM_HMMA
// ---------------------------------------------------------------------------
enum Mix2Pair {
    M2_FFMA_SHFL = 0,
    M2_FFMA_IMAD = 1,
    M2_LDS_HMMA = 2,
    M2_LDS_FFMA = 3,
    M2_F2FP_FFMA = 4,
    M2_F2FP_IMAD = 5,
    M2_HADD2_FFMA = 6,
    M2_PRMT_IMAD = 7,
    M2_IADD3_FFMA = 8,
    M2_LDSM_HMMA = 9,
};

enum Mix2Mode {
    M2_INTERLEAVE = 0,
    M2_SPLIT = 1,
};

template <int PAIR, int MODE>
__global__ void __launch_bounds__(1024, 1)
mixed2_kernel(int rounds, U32 arg1, U32 arg2, TimingRec* cta_rec, U32* u_sink, float* f_sink) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    // 3 stages * 1024 words = 3072 words (fits LDS_32 and LDSM_x4).
    __shared__ __align__(128) U32 s_ring[3072];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    const U32 sm = sm_id();
    const U32 s_base = static_cast<U32>(__cvta_generic_to_shared(s_ring));

    if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDS_FFMA) {
        for (int s = 0; s < 3; ++s) {
            const int nxt = (s + 1) % 3;
            for (int l = tid; l < 1024; l += blockDim.x) {
                s_ring[s * 1024 + l] = s_base + static_cast<U32>(nxt * 1024 + l) * 4u;
            }
        }
    } else if constexpr (PAIR == M2_LDSM_HMMA) {
        for (int s = 0; s < 3; ++s) {
            const int nxt = (s + 1) % 3;
            for (int l = tid; l < 32; l += blockDim.x) {
                s_ring[s * 128 + l + 0] = s_base + static_cast<U32>(nxt * 128 + l * 4) * 4u;
                s_ring[s * 128 + l + 32] = 0x55550000u + static_cast<U32>(s * 128 + l);
                s_ring[s * 128 + l + 64] = 0x66660000u + static_cast<U32>(s * 128 + l);
                s_ring[s * 128 + l + 96] = 0x77770000u + static_cast<U32>(s * 128 + l);
            }
        }
    }

    float f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float d[4][4] = {};
    U32 ua[4], ub[4], aux1[4] = {}, aux2[4] = {}, aux3[4] = {};
    const float fc_bf[4] = {1.01f, 1.02f, 1.03f, 1.04f};
    for (int i = 0; i < 4; ++i) {
        ua[i] = static_cast<U32>(lane + i * 32 + 1);
        ub[i] = static_cast<U32>(lane + i * 32 + 5);
        if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDS_FFMA) {
            const U32 widx = smem_bijective_idx(warp, lane, 1, 0);
            ua[i] = s_base + (static_cast<U32>(i % 3) * 1024u + widx) * 4u;
        } else if constexpr (PAIR == M2_LDSM_HMMA) {
            ua[i] = s_base + static_cast<U32>((i % 3) * 128 + lane * 4) * 4u;
        } else if constexpr (PAIR == M2_F2FP_FFMA || PAIR == M2_F2FP_IMAD) {
            ua[i] = 0x3f803f80u;
        } else if constexpr (PAIR == M2_HADD2_FFMA) {
            ua[i] = 0x00000000u;
        } else if constexpr (PAIR == M2_PRMT_IMAD) {
            ua[i] = 0x10203040u + static_cast<U32>(i * 32 + lane);
        }
    }
    const U32 step1 = arg1 + static_cast<U32>(lane * 2);
    const U32 step2 = arg2 + static_cast<U32>(lane * 4);
    const bool split_second = (num_warps <= 4) ? ((warp & 1) != 0) : (((warp / 4) & 1) != 0);

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    auto emit_A = [&](int ch) {
        if constexpr (PAIR == M2_FFMA_SHFL || PAIR == M2_FFMA_IMAD) {
            asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[ch]));
        } else if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDS_FFMA) {
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ua[ch]) : "r"(ua[ch]) : "memory");
        } else if constexpr (PAIR == M2_LDSM_HMMA) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(ua[ch]), "=r"(aux1[ch]), "=r"(aux2[ch]), "=r"(aux3[ch])
                         : "r"(ua[ch]) : "memory");
        } else if constexpr (PAIR == M2_F2FP_FFMA || PAIR == M2_F2FP_IMAD) {
            asm volatile("{\n\t.reg .f32 _f;\n\tmov.b32 _f, %0;\n\tcvt.rn.bf16x2.f32 %0, %1, _f;\n\t}"
                         : "+r"(ua[ch]) : "f"(fc_bf[ch]));
        } else if constexpr (PAIR == M2_HADD2_FFMA) {
            asm volatile("add.rn.f16x2 %0, %0, %1;" : "+r"(ua[ch]) : "r"(arg1));
        } else if constexpr (PAIR == M2_PRMT_IMAD) {
            asm volatile("prmt.b32 %0, %0, %0, 0x2103;" : "+r"(ua[ch]));
        } else if constexpr (PAIR == M2_IADD3_FFMA) {
            asm volatile("{\n\t.reg .s32 _t;\n\tadd.s32 _t, %0, %1;\n\tadd.s32 %0, _t, %2;\n\t}"
                         : "+r"(ua[ch]) : "r"(step1), "r"(step2));
        }
    };

    auto emit_B = [&](int ch) {
        if constexpr (PAIR == M2_FFMA_SHFL) {
            asm volatile("shfl.sync.bfly.b32 %0, %0, 1, 0x1f, 0xffffffff;" : "+r"(ub[ch]));
        } else if constexpr (PAIR == M2_FFMA_IMAD || PAIR == M2_F2FP_IMAD || PAIR == M2_PRMT_IMAD) {
            asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(ub[ch]) : "r"(kImadMul), "r"(kImadAdd));
        } else if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDSM_HMMA) {
            mma_bf16(d[ch], 0x3f803f80u, 0x3f803f80u);
        } else if constexpr (PAIR == M2_LDS_FFMA || PAIR == M2_F2FP_FFMA ||
                             PAIR == M2_HADD2_FFMA || PAIR == M2_IADD3_FFMA) {
            asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[ch]));
        }
    };

    const int outer = enter_active ? (rounds / 4) : 0;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            if constexpr (MODE == M2_INTERLEAVE) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    emit_A(i);
                    emit_B(i);
                }
            } else {
                if (!split_second) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) emit_A(i & 3);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) emit_B(i & 3);
                }
            }
        }
    }

    float fs = f[0] + f[1] + f[2] + f[3];
    for (int i = 0; i < 4; ++i) fs += d[i][0] + d[i][1] + d[i][2] + d[i][3];
    const U32 us = ua[0] + ua[1] + ua[2] + ua[3] + ub[0] + ub[1] + ub[2] + ub[3] +
                   aux1[0] + aux2[0] + aux3[0];
    exit_warp_barrier_rec(s_exit, static_cast<int>(((us | 1u) != 0u) && isfinite(fs)),
                          c0, ns0, sm, &cta_rec[blockIdx.x]);
    const U32 sbase_sub =
        (PAIR == M2_LDS_HMMA || PAIR == M2_LDS_FFMA || PAIR == M2_LDSM_HMMA) ? (4u * s_base) : 0u;
    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    u_sink[gtid] = us - sbase_sub;
    f_sink[gtid] = fs;
}

template <int PAIR, int MODE>
void run_mixed2(const char* cid, int warps_per_sm, TimingRec* d_recs, U32* d_usink, float* d_fsink) {
    const int blocks = kExpectedSMs;
    const int threads = warps_per_sm * 32;
    const int rounds = 512;
    const int dyn_smem = 52 * 1024;
    U32 arg1 = 0u, arg2 = 0u;
    if constexpr (PAIR == M2_HADD2_FFMA) {
        arg1 = 0x24002400u;
    } else if constexpr (PAIR == M2_IADD3_FFMA) {
        arg1 = 0x00000003u;
        arg2 = 0x9e3779b9u;
    }
    auto fn = mixed2_kernel<PAIR, MODE>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active != 1 || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Mixed2 occupancy/spill error in %s: active=%d local=%zu regs=%d\n",
                     cid, active, attr.localSizeBytes, attr.numRegs);
        std::exit(4);
    }

    const float fc_bf[4] = {1.01f, 1.02f, 1.03f, 1.04f};
    std::vector<U32> exp_u_cta(threads, 0u);
    std::vector<float> exp_f_cta(threads, 4.0f);
    for (int tid = 0; tid < threads; ++tid) {
        const int warp = tid / 32;
        const int lane = tid & 31;
        const bool split_second = (warps_per_sm <= 4) ? ((warp & 1) != 0) : (((warp / 4) & 1) != 0);
        const int nA = (MODE == M2_INTERLEAVE) ? rounds : (!split_second ? (rounds * 2) : 0);
        const int nB = (MODE == M2_INTERLEAVE) ? rounds : (split_second ? (rounds * 2) : 0);

        U32 exp_u = 0u;
        for (int ch = 0; ch < 4; ++ch) {
            U32 ua_e = static_cast<U32>(lane + ch * 32 + 1);
            U32 ub_e = static_cast<U32>(lane + ch * 32 + 5);
            if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDS_FFMA) {
                ua_e = (static_cast<U32>((ch % 3 + nA) % 3) * 1024u +
                        static_cast<U32>(warp * 32 + lane)) *
                       4u;
            } else if constexpr (PAIR == M2_LDSM_HMMA) {
                ua_e = (static_cast<U32>((ch % 3 + nA) % 3) * 128u + static_cast<U32>(lane * 4)) * 4u;
            } else if constexpr (PAIR == M2_F2FP_FFMA || PAIR == M2_F2FP_IMAD) {
                ua_e = sim_f2fp_bf16(0x3f803f80u, fc_bf[ch], nA);
            } else if constexpr (PAIR == M2_HADD2_FFMA) {
                ua_e = (nA == 0) ? 0u : ((nA == 512) ? 0x48004800u : 0x4c004c00u);
            } else if constexpr (PAIR == M2_PRMT_IMAD) {
                ua_e = rotl_bytes(0x10203040u + static_cast<U32>(ch * 32 + lane), nA);
            } else if constexpr (PAIR == M2_IADD3_FFMA) {
                const U32 s1 = arg1 + static_cast<U32>(lane * 2);
                const U32 s2 = arg2 + static_cast<U32>(lane * 4);
                ua_e = static_cast<U32>(lane + ch * 32 + 1) + static_cast<U32>(nA) * (s1 + s2);
            }
            if constexpr (PAIR == M2_FFMA_IMAD || PAIR == M2_F2FP_IMAD || PAIR == M2_PRMT_IMAD) {
                ub_e = imad_advance(static_cast<U32>(lane + ch * 32 + 5), static_cast<U32>(nB));
            }
            exp_u += ua_e + ub_e;
        }
        if constexpr (PAIR == M2_LDSM_HMMA) {
            if (nA > 0) {
                const U32 src_s = static_cast<U32>((nA - 1) % 3);
                exp_u += (0x55550000u + src_s * 128u + static_cast<U32>(lane)) +
                         (0x66660000u + src_s * 128u + static_cast<U32>(lane)) +
                         (0x77770000u + src_s * 128u + static_cast<U32>(lane));
            }
        }

        float exp_f = 4.0f;
        if constexpr (PAIR == M2_FFMA_SHFL || PAIR == M2_FFMA_IMAD) {
            exp_f = 4.0f * (1.0f + static_cast<float>(nA));
        } else if constexpr (PAIR == M2_LDS_HMMA || PAIR == M2_LDSM_HMMA) {
            exp_f = 4.0f + 256.0f * static_cast<float>(nB);
        } else if constexpr (PAIR == M2_LDS_FFMA || PAIR == M2_F2FP_FFMA ||
                             PAIR == M2_HADD2_FFMA || PAIR == M2_IADD3_FFMA) {
            exp_f = 4.0f * (1.0f + static_cast<float>(nB));
        }
        exp_u_cta[tid] = exp_u;
        exp_f_cta[tid] = exp_f;
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    std::vector<float> h_f(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, dyn_smem>>>(rounds, arg1, arg2, d_recs, d_usink, d_fsink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f.data(), d_fsink, h_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_f.size(); ++i) {
            const int tid = static_cast<int>(i % threads);
            if (!std::isfinite(h_f[i]) || h_f[i] != exp_f_cta[tid] || h_u[i] != exp_u_cta[tid]) {
                std::fprintf(stderr, "Mixed2 validation failed in %s idx=%zu got_u=%08x exp_u=%08x got_f=%g exp_f=%g\n",
                             cid, i, h_u[i], exp_u_cta[tid], h_f[i], exp_f_cta[tid]);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, "mixed_pairs_s2", rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. L1D Cache (.ca vs .cg) & RoPE Reuse Kernels
// ---------------------------------------------------------------------------
__global__ void warm_cg_kernel(const uint4* __restrict__ buf, size_t n_vec, U32* sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    U32 acc = 0u;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(buf + i) : "memory");
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) sink[0] = acc;
}

template <int POLICY_CA>
__global__ void l1d_chase_kernel(const U32* __restrict__ ring, const U32* __restrict__ start_idx,
                                 size_t n_lines, int steps, TimingRec* out, U32* u_out) {
    extern __shared__ U32 dyn_smem[];
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();

    U32 warm_acc = 0u;
    for (size_t i = lane; i < n_lines; i += 32) {
        U32 v;
        if constexpr (POLICY_CA) {
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ring + i * 32ULL) : "memory");
        } else {
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ring + i * 32ULL) : "memory");
        }
        warm_acc ^= v;
    }
    U32 idx = start_idx[0];
    if (__syncthreads_or(warm_acc == 0xffffffffu && blockIdx.x == 999999u)) {
        dyn_smem[0] = warm_acc;
    }

    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    const int outer = steps / 32;
    #pragma unroll 1
    for (int o = 0; o < outer; ++o) {
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
            if constexpr (POLICY_CA) {
                asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(ring + idx) : "memory");
            } else {
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(ring + idx) : "memory");
            }
        }
    }

    if (__syncthreads_or(idx == 0xffffffffu && blockIdx.x == 999999u)) {
        dyn_smem[0] = idx;
    }
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();
    if (lane == 0) {
        out[0] = TimingRec{c0, c1, ns0, ns1, sm};
        u_out[0] = idx;
    }
}

template <int POLICY_CA>
void run_l1d_chase(const char* cid, size_t footprint_kib, int dyn_smem,
                   U32* d_ring, U32* d_starts, const uint4* d_flush, U32* d_flush_sink,
                   TimingRec* d_rec, U32* d_uout) {
    const int steps = 2048;
    const size_t n_lines = (footprint_kib * kKiB) / 128ULL;
    std::vector<U32> cycle_order(n_lines);
    std::iota(cycle_order.begin(), cycle_order.end(), 0u);
    std::mt19937 rng(0xca001d00u + static_cast<U32>(footprint_kib));
    std::shuffle(cycle_order.begin(), cycle_order.end(), rng);
    std::vector<U32> h_ring(n_lines * 32ULL, 0u);
    for (size_t i = 0; i < n_lines; ++i) {
        const U32 cur = cycle_order[i];
        const U32 nxt = cycle_order[(i + 1) % n_lines];
        h_ring[static_cast<size_t>(cur) * 32ULL] = nxt * 32u;
    }
    CHECK_CUDA(cudaMemcpy(d_ring, h_ring.data(), h_ring.size() * sizeof(U32), cudaMemcpyHostToDevice));

    auto fn = l1d_chase_kernel<POLICY_CA>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    CHECK_CUDA(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout,
        dyn_smem > 0 ? cudaSharedmemCarveoutMaxShared : cudaSharedmemCarveoutMaxL1));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }

    TimingRec h_rec{};
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        // Flush L2 before large footprint or .cg control to isolate steady state cleanly.
        if (footprint_kib >= 256 || !POLICY_CA) {
            warm_cg_kernel<<<kExpectedSMs, 256>>>(d_flush, (128ULL * kMiB) / sizeof(uint4), d_flush_sink);
        }
        const size_t start_pos = (static_cast<size_t>(rep + kWarmups) * static_cast<size_t>(steps)) % n_lines;
        const U32 start_w = cycle_order[start_pos] * 32u;
        CHECK_CUDA(cudaMemcpy(d_starts, &start_w, sizeof(U32), cudaMemcpyHostToDevice));
        fn<<<1, 32, dyn_smem>>>(d_ring, d_starts, n_lines, steps, d_rec, d_uout);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(&h_rec, d_rec, sizeof(TimingRec), cudaMemcpyDeviceToHost));
        U32 got = 0u;
        CHECK_CUDA(cudaMemcpy(&got, d_uout, sizeof(U32), cudaMemcpyDeviceToHost));
        U32 exp = start_w;
        for (int s = 0; s < steps; ++s) exp = h_ring[exp];
        if (got != exp || h_rec.end_c <= h_rec.start_c) {
            std::fprintf(stderr, "L1D chase mismatch %s: got=%u exp=%u\n", cid, got, exp);
            std::exit(6);
        }
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_rec.end_c - h_rec.start_c);
            const double ns = static_cast<double>(h_rec.end_ns - h_rec.start_ns);
            const double mhz = 1000.0 * cyc / ns;
            emit_row(cid, "l1d_chase", rep, "cycles_per_load", "cycles",
                     cyc / steps, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

__global__ void init_l1d_u64_rings_kernel(U64* buf) {
    U64* cta = buf + static_cast<size_t>(blockIdx.x) * 2048ULL;
    for (int s = 0; s < 3; ++s) {
        const int nxt = (s + 1) % 3;
        for (int j = threadIdx.x; j < 512; j += blockDim.x) {
            cta[s * 512 + j] = static_cast<U64>(reinterpret_cast<uintptr_t>(cta + nxt * 512 + j));
        }
    }
}

template <int POLICY_CA, int STRIDE>
__global__ void __launch_bounds__(1024, 1)
l1d_tput_kernel(U64* buf, int rounds, TimingRec* cta_rec, U32* u_sink) {
    extern __shared__ U32 dyn_smem[];
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const U32 sm = sm_id();
    U64* cta_buf = buf + static_cast<size_t>(blockIdx.x) * 2048ULL;

    // Warm CTA's 12 KiB (3-stage) 64-bit ring slice inside this SM via .ca (or .cg for bypass control).
    U32 warm_acc = 0u;
    for (int i = tid; i < 1536; i += blockDim.x) {
        U64 v;
        if constexpr (POLICY_CA) {
            asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(cta_buf + i) : "memory");
        } else {
            asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(cta_buf + i) : "memory");
        }
        warm_acc ^= static_cast<U32>(v ^ (v >> 32));
    }
    if (__syncthreads_or(warm_acc == 0xffffffffu && blockIdx.x == 999999u)) {
        dyn_smem[0] = warm_acc;
    }

    int off = 0;
    if constexpr (STRIDE == 1) {
        off = (warp & 15) * 32 + lane;
    } else if constexpr (STRIDE == 4) {
        off = (warp & 3) * 128 + lane * 4;
    } else {  // STRIDE == 32: 128 B/lane -> 32 distinct cache lines per warp
        off = lane * 16 + (warp & 15);
    }
    U64 p[4];
    for (int c = 0; c < 4; ++c) {
        p[c] = static_cast<U64>(reinterpret_cast<uintptr_t>(cta_buf + (c % 3) * 512 + off));
    }

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    const int outer = enter_active ? (rounds / 4) : 0;
    #pragma unroll 1
    for (int r = 0; r < outer; ++r) {
        #pragma unroll
        for (int u_it = 0; u_it < 4; ++u_it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = i & 3;
                if constexpr (POLICY_CA) {
                    asm volatile("ld.global.ca.u64 %0, [%0];" : "+l"(p[c]) :: "memory");
                } else {
                    asm volatile("ld.global.cg.u64 %0, [%0];" : "+l"(p[c]) :: "memory");
                }
            }
        }
    }

    const int data_pred = static_cast<int>(((p[0] ^ static_cast<U64>(warm_acc)) | 1ULL) != 0ULL);
    exit_warp_barrier_rec(s_exit, data_pred, c0, ns0, sm, &cta_rec[blockIdx.x]);

    U32 ok = 1u;
    for (int c = 0; c < 4; ++c) {
        const U64 exp = static_cast<U64>(reinterpret_cast<uintptr_t>(cta_buf + ((c + 1) % 3) * 512 + off));
        if (p[c] != exp) ok = 0u;
    }
    u_sink[static_cast<size_t>(blockIdx.x) * blockDim.x + tid] = ok;
}

template <int POLICY_CA, int STRIDE>
void run_l1d_tput(const char* cid, int warps_per_sm, int dyn_smem,
                  U64* d_buf, TimingRec* d_recs, U32* d_usink) {
    const int blocks = kExpectedSMs;
    const int threads = warps_per_sm * 32;
    const int rounds = 512;
    auto fn = l1d_tput_kernel<POLICY_CA, STRIDE>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    CHECK_CUDA(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout,
        dyn_smem > 0 ? cudaSharedmemCarveoutMaxShared : cudaSharedmemCarveoutMaxL1));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active < 1 || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "L1D tput occupancy/spill error in %s: active=%d local=%zu\n",
                     cid, active, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads, dyn_smem>>>(d_buf, rounds, d_recs, d_usink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_u.size(); ++i) {
            if (h_u[i] != 1u) {
                std::fprintf(stderr, "L1D tput mismatch in %s idx=%zu got=%u expected=1\n", cid, i, h_u[i]);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, "l1d_throughput", rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// RoPE 8-token reuse kernel: pass 1 clears L1D with d_evict (L2 hot), pass 2 warms L1D via .ca.
template <int PASS_NUM>
__global__ void l1d_rope_reuse_kernel(U32* rope, const U32* __restrict__ evict_256k,
                                      TimingRec* cta_rec, U32* u_sink) {
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int num_warps = blockDim.x / 32;
    const U32 sm = sm_id();
    // 16 warps max * 8 tokens * 160 words (= 640 B stride across non-conflicting L1D sets).
    U32* cta_rope = rope + static_cast<size_t>(blockIdx.x) * (128ULL * 160ULL);

    U32 warm_acc = 0u;
    if constexpr (PASS_NUM == 1) {
        // Put cta_rope in L2 via .cg, then flush L1D via 256 KiB .ca sweep!
        for (int t = 0; t < num_warps * 8; ++t) {
            U32 v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(cta_rope + t * 160 + lane) : "memory");
            warm_acc ^= v;
        }
        for (size_t i = tid; i < 65536ULL; i += blockDim.x) {
            U32 e;
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(e) : "l"(evict_256k + i) : "memory");
            warm_acc ^= e;
        }
    } else {
        // Warm cta_rope directly into SM's L1D via .ca!
        for (int t = 0; t < num_warps * 8; ++t) {
            U32 v;
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(cta_rope + t * 160 + lane) : "memory");
            warm_acc ^= v;
        }
    }
    if (__syncthreads_or(warm_acc == 0xffffffffu && blockIdx.x == 999999u)) {
        u_sink[0] = warm_acc;
    }

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    U32 a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    if (enter_active) {
        // Round r uses (lane ^ r) within the same 128B token cache lines so ptxas cannot CSE
        // the 4 rounds while every round touches the exact same 8 cache lines per warp.
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const U32* r_base = cta_rope + (warp * 8) * 160 + (lane ^ r);
            U32 v0, v1, v2, v3, v4, v5, v6, v7;
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v0) : "l"(r_base + 0 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v1) : "l"(r_base + 1 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v2) : "l"(r_base + 2 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v3) : "l"(r_base + 3 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v4) : "l"(r_base + 4 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v5) : "l"(r_base + 5 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v6) : "l"(r_base + 6 * 160) : "memory");
            asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v7) : "l"(r_base + 7 * 160) : "memory");
            a0 = a0 + v0 + v1;
            a1 = a1 + v2 + v3;
            a2 = a2 + v4 + v5;
            a3 = a3 + v6 + v7;
        }
    }

    const U32 final_acc = a0 + a1 + a2 + a3;
    exit_warp_barrier_rec(s_exit, static_cast<int>(((final_acc ^ warm_acc) | 1u) != 0u),
                          c0, ns0, sm, &cta_rec[blockIdx.x]);
    u_sink[static_cast<size_t>(blockIdx.x) * blockDim.x + tid] = final_acc;
}

template <int PASS_NUM>
void run_l1d_rope_reuse(const char* cid, int warps_per_sm, U32* d_rope, const U32* d_evict,
                        const std::vector<U32>& h_rope, TimingRec* d_recs, U32* d_usink) {
    const int blocks = kExpectedSMs;
    const int threads = warps_per_sm * 32;
    const int rounds = 4;
    auto fn = l1d_rope_reuse_kernel<PASS_NUM>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_u(static_cast<size_t>(blocks) * threads);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        fn<<<blocks, threads>>>(d_rope, d_evict, d_recs, d_usink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, 1, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_u.data(), d_usink, h_u.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_u.size(); ++i) {
            const int b = static_cast<int>(i / threads);
            const int tid = static_cast<int>(i % threads);
            const int warp = tid / 32;
            const int lane = tid & 31;
            const size_t cta_off = static_cast<size_t>(b) * (128ULL * 160ULL);
            U32 expected = 0u;
            for (int r = 0; r < 4; ++r) {
                const int rl = lane ^ r;
                for (int t = 0; t < 8; ++t) {
                    expected += h_rope[cta_off + static_cast<size_t>(warp * 8 + t) * 160ULL + rl];
                }
            }
            if (h_u[i] != expected) {
                std::fprintf(stderr, "RoPE reuse mismatch in %s idx=%zu: got %u expected %u\n",
                             cid, i, h_u[i], expected);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            double mhz = 0.0;
            const double cyc_r = aggregate_sm_cycles_per_round(h_rec, rounds, mhz);
            emit_row(cid, "l1d_reuse", rep, "cycles_per_round", "cycles",
                     cyc_r, mhz, attr.numRegs, attr.localSizeBytes, distinct_sms, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. TMA cp.async.bulk (UBLKCP) Latency & Throughput Kernels
// ---------------------------------------------------------------------------
template <bool MBAR_ONLY, bool EVICT_FIRST>
__global__ void tma_lat_kernel(const U32* __restrict__ src, int steps, TimingRec* out, U32* u_chk) {
    // 64 * 128 words = 8192 words = 32 KiB static SMEM (128B aligned).
    __shared__ __align__(128) U32 s_tile[64 * 128];
    __shared__ __align__(8) U64 s_bar;
    const int tid = threadIdx.x;
    const U32 sm = sm_id();
    for (int i = tid; i < 64 * 128; i += blockDim.x) {
        s_tile[i] = 0xa55a5aa5u;
    }
    const U32 bar_addr = static_cast<U32>(__cvta_generic_to_shared(&s_bar));
    const U32 tile_base = static_cast<U32>(__cvta_generic_to_shared(s_tile));
    U64 policy = 0ULL;
    if constexpr (EVICT_FIRST) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_addr) : "memory");
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    U64 c0 = 0ULL, c1 = 0ULL, ns0 = 0ULL, ns1 = 0ULL;
    if (tid == 0) {
        ns0 = global_timer_ns();
        c0 = clock64();
        #pragma unroll 1
        for (int s = 0; s < steps; ++s) {
            const U32 parity = static_cast<U32>(s & 1);
            if constexpr (MBAR_ONLY) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;"
                             :: "r"(bar_addr) : "memory");
            } else {
                const U32 dst_addr = tile_base + static_cast<U32>(s & 63) * 512u;
                const U32* gsrc = src + static_cast<size_t>(s) * 128ULL;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 448;"
                             :: "r"(bar_addr) : "memory");
                if constexpr (EVICT_FIRST) {
                    asm volatile(
                        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                        "[%0], [%1], 448, [%2], %3;"
                        :: "r"(dst_addr), "l"(gsrc), "r"(bar_addr), "l"(policy) : "memory");
                } else {
                    asm volatile(
                        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                        "[%0], [%1], 448, [%2];"
                        :: "r"(dst_addr), "l"(gsrc), "r"(bar_addr) : "memory");
                }
            }
            asm volatile(
                "{ .reg .pred done;\n\t"
                "AGAIN_LAT_%=:\n\t"
                "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t"
                "@!done bra AGAIN_LAT_%=; }"
                :: "r"(bar_addr), "r"(parity) : "memory");
        }
        c1 = clock64();
        ns1 = global_timer_ns();
        out[0] = TimingRec{c0, c1, ns0, ns1, sm};
    }
    __syncthreads();
    if constexpr (!MBAR_ONLY) {
        U32 bad = 0u;
        const int tail_start = (steps >= 64) ? (steps - 64) : 0;
        for (int s = tail_start; s < steps; ++s) {
            const int slot = s & 63;
            for (int w = tid; w < 112; w += blockDim.x) {
                if (s_tile[slot * 128 + w] != src[static_cast<size_t>(s) * 128ULL + w]) {
                    bad += 1u;
                }
            }
        }
        u_chk[tid] = bad;
    } else {
        u_chk[tid] = 0u;
    }
}

template <bool MBAR_ONLY, bool EVICT_FIRST>
void run_tma_latency(const char* cid, int steps, bool flush_l2, bool warm_l2,
                     const U32* d_src, const std::vector<U32>& h_src,
                     const uint4* d_flush, U32* d_flush_sink, TimingRec* d_rec, U32* d_uchk) {
    auto fn = tma_lat_kernel<MBAR_ONLY, EVICT_FIRST>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Local spill (%zu B) in %s\n", attr.localSizeBytes, cid);
        std::exit(4);
    }
    TimingRec h_rec{};
    std::vector<U32> h_bad(32);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if (flush_l2) {
            warm_cg_kernel<<<kExpectedSMs, 256>>>(d_flush, (128ULL * kMiB) / sizeof(uint4), d_flush_sink);
        } else if (warm_l2) {
            warm_cg_kernel<<<1, 256>>>(reinterpret_cast<const uint4*>(d_src),
                                       (static_cast<size_t>(steps) * 512ULL) / sizeof(uint4),
                                       d_flush_sink);
        }
        fn<<<1, 32>>>(d_src, steps, d_rec, d_uchk);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(&h_rec, d_rec, sizeof(TimingRec), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_bad.data(), d_uchk, 32 * sizeof(U32), cudaMemcpyDeviceToHost));
        for (U32 b : h_bad) {
            if (b != 0u) {
                std::fprintf(stderr, "TMA lat data verify failed in %s bad=%u\n", cid, b);
                std::exit(6);
            }
        }
        (void)h_src;
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_rec.end_c - h_rec.start_c);
            const double ns = static_cast<double>(h_rec.end_ns - h_rec.start_ns);
            const double mhz = 1000.0 * cyc / ns;
            emit_row(cid, "tma_latency", rep, "cycles_per_op", "cycles",
                     cyc / steps, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

template <int BYTES, int PROD_WARPS, bool BACKING_L2, bool EVICT_FIRST>
__global__ void tma_tput_kernel(const U32* __restrict__ src, int steps_per_warp,
                                TimingRec* cta_rec, U32* u_chk) {
    constexpr int kStages = 4;
    constexpr int kSlotWords = (BYTES == 448) ? 128 : 256;
    constexpr int kCopyWords = BYTES / 4;
    // Max PROD_WARPS * 4 * 256 = 4096 words = 16 KiB static SMEM.
    __shared__ __align__(128) U32 s_tile[PROD_WARPS][kStages][kSlotWords];
    __shared__ __align__(8) U64 s_bar[PROD_WARPS][kStages];
    __shared__ volatile U32 s_enter[32];
    __shared__ volatile U32 s_exit[32];
    __shared__ volatile U32 s_go;

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const U32 sm = sm_id();

    for (int i = tid; i < PROD_WARPS * kStages * kSlotWords; i += blockDim.x) {
        (&s_tile[0][0][0])[i] = 0xa55a5aa5u;
    }
    if (lane == 0 && warp < PROD_WARPS) {
        for (int st = 0; st < kStages; ++st) {
            const U32 baddr = static_cast<U32>(__cvta_generic_to_shared(&s_bar[warp][st]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(baddr) : "memory");
        }
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    U64 policy = 0ULL;
    if constexpr (EVICT_FIRST) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    }

    U64 c0 = 0ULL, ns0 = 0ULL;
    const int enter_active = enter_warp_barrier(s_enter, s_exit, &s_go, c0, ns0);

    U32 tma_done = 1u;
    if (lane == 0 && warp < PROD_WARPS && enter_active) {
        const size_t stream_idx = static_cast<size_t>(blockIdx.x) * PROD_WARPS + warp;
        // L2-resident configs loop cleanly within 32 distinct slots/warp (<= 22 MiB total);
        // DRAM configs read distinct non-overlapping slots across steps_per_warp (<= 42.5 MiB).
        const size_t n_slots = BACKING_L2 ? 32ULL : static_cast<size_t>(steps_per_warp);
        const U32* stream_src = src + stream_idx * n_slots * static_cast<size_t>(kSlotWords);

        for (int s = 0; s < steps_per_warp; ++s) {
            const int st = s & (kStages - 1);
            const U32 baddr = static_cast<U32>(__cvta_generic_to_shared(&s_bar[warp][st]));
            const U32 daddr = static_cast<U32>(__cvta_generic_to_shared(&s_tile[warp][st][0]));
            if (s >= kStages) {
                const U32 wait_par = static_cast<U32>(((s - kStages) / kStages) & 1);
                asm volatile(
                    "{ .reg .pred done;\n\t"
                    "AGAIN_TP_%=:\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t"
                    "@!done bra AGAIN_TP_%=; }"
                    :: "r"(baddr), "r"(wait_par) : "memory");
            }
            const size_t slot = BACKING_L2 ? static_cast<size_t>(s & 31) : static_cast<size_t>(s);
            const U32* gsrc = stream_src + slot * static_cast<size_t>(kSlotWords);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(baddr), "r"(BYTES) : "memory");
            if constexpr (EVICT_FIRST) {
                asm volatile(
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                    "[%0], [%1], %2, [%3], %4;"
                    :: "r"(daddr), "l"(gsrc), "r"(BYTES), "r"(baddr), "l"(policy) : "memory");
            } else {
                asm volatile(
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                    "[%0], [%1], %2, [%3];"
                    :: "r"(daddr), "l"(gsrc), "r"(BYTES), "r"(baddr) : "memory");
            }
        }
        // Drain final kStages transfers.
        for (int k = 0; k < kStages; ++k) {
            const int s = steps_per_warp - kStages + k;
            if (s >= 0) {
                const int st = s & (kStages - 1);
                const U32 baddr = static_cast<U32>(__cvta_generic_to_shared(&s_bar[warp][st]));
                const U32 wait_par = static_cast<U32>((s / kStages) & 1);
                asm volatile(
                    "{ .reg .pred done;\n\t"
                    "AGAIN_DR_%=:\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t"
                    "@!done bra AGAIN_DR_%=; }"
                    :: "r"(baddr), "r"(wait_par) : "memory");
            }
        }
        const int last_st = (steps_per_warp - 1) & (kStages - 1);
        tma_done = s_tile[warp][last_st][0];
    }

    exit_warp_barrier_rec(s_exit, static_cast<int>((tma_done | 1u) != 0u),
                          c0, ns0, sm, &cta_rec[blockIdx.x]);

    // Verify all words of the final kStages transfers landed accurately.
    U32 bad = 0u;
    const size_t n_slots = BACKING_L2 ? 32ULL : static_cast<size_t>(steps_per_warp);
    for (int w = 0; w < PROD_WARPS; ++w) {
        const size_t stream_idx = static_cast<size_t>(blockIdx.x) * PROD_WARPS + w;
        const U32* stream_src = src + stream_idx * n_slots * static_cast<size_t>(kSlotWords);
        for (int k = 0; k < kStages; ++k) {
            const int s = steps_per_warp - kStages + k;
            const int st = s & (kStages - 1);
            const size_t slot = BACKING_L2 ? static_cast<size_t>(s & 31) : static_cast<size_t>(s);
            const U32* gsrc = stream_src + slot * static_cast<size_t>(kSlotWords);
            for (int wd = tid; wd < kCopyWords; wd += blockDim.x) {
                if (s_tile[w][st][wd] != gsrc[wd]) bad += 1u;
            }
        }
    }
    u_chk[static_cast<size_t>(blockIdx.x) * blockDim.x + tid] = bad;
}

template <int BYTES, int PROD_WARPS, bool BACKING_L2, bool EVICT_FIRST>
void run_tma_tput(const char* cid, int blocks, int ctas_per_sm, const U32* d_src,
                  size_t src_vec4_count, const uint4* d_flush, U32* d_flush_sink,
                  TimingRec* d_recs, U32* d_uchk) {
    const int threads = PROD_WARPS * 32;
    const int steps_per_warp = 128;
    const int dyn_smem = (ctas_per_sm == 2) ? (30 * 1024) : (52 * 1024);
    auto fn = tma_tput_kernel<BYTES, PROD_WARPS, BACKING_L2, EVICT_FIRST>;
    CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, dyn_smem));
    if (active != ctas_per_sm || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "TMA tput occupancy/spill error in %s: active=%d expected=%d local=%zu\n",
                     cid, active, ctas_per_sm, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<TimingRec> h_rec(blocks);
    std::vector<U32> h_bad(static_cast<size_t>(blocks) * threads);
    const double total_bytes = static_cast<double>(blocks) * PROD_WARPS * steps_per_warp * BYTES;
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if constexpr (BACKING_L2) {
            warm_cg_kernel<<<kExpectedSMs, 256>>>(reinterpret_cast<const uint4*>(d_src),
                                                  src_vec4_count, d_flush_sink);
        } else {
            warm_cg_kernel<<<kExpectedSMs, 256>>>(d_flush, (128ULL * kMiB) / sizeof(uint4), d_flush_sink);
        }
        fn<<<blocks, threads, dyn_smem>>>(d_src, steps_per_warp, d_recs, d_uchk);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_rec.data(), d_recs, blocks * sizeof(TimingRec), cudaMemcpyDeviceToHost));
        int distinct_sms = 0;
        check_sm_placement(h_rec, ctas_per_sm, distinct_sms);
        CHECK_CUDA(cudaMemcpy(h_bad.data(), d_uchk, h_bad.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_bad.size(); ++i) {
            if (h_bad[i] != 0u) {
                std::fprintf(stderr, "TMA tput checksum failed in %s idx=%zu bad=%u\n", cid, i, h_bad[i]);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            U64 min_ns = h_rec[0].start_ns, max_ns = h_rec[0].end_ns;
            std::vector<double> mhz_list;
            for (const auto& r : h_rec) {
                min_ns = std::min(min_ns, r.start_ns);
                max_ns = std::max(max_ns, r.end_ns);
                mhz_list.push_back(1000.0 * static_cast<double>(r.end_c - r.start_c) /
                                   static_cast<double>(r.end_ns - r.start_ns));
            }
            std::sort(mhz_list.begin(), mhz_list.end());
            const double gbps = total_bytes / static_cast<double>(max_ns - min_ns);
            emit_row(cid, "tma_throughput", rep, "bandwidth_gbps", "GB/s",
                     gbps, mhz_list[mhz_list.size() / 2], attr.numRegs, attr.localSizeBytes,
                     distinct_sms, 1);
        }
    }
}

__global__ void fill_pattern_u32(U32* buf, size_t n_words, U32 seed) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        buf[i] = static_cast<U32>(i) * 0x9e3779b9u + seed;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string only = "all";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            only = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--only all|clock|smem|shuffle|alu|mixed|l1d|tma]\n", argv[0]);
            return 1;
        }
    }
    const auto want = [&](const char* grp) { return only == "all" || only == grp; };

    require_rtx5090();

    // Shared scratch buffers sized conservatively for all 5 groups.
    constexpr size_t kMaxThreadsAll = static_cast<size_t>(kExpectedSMs) * 2ULL * 1024ULL;
    constexpr size_t kFlushBytes = 128ULL * kMiB;
    constexpr size_t kBigBytes = 64ULL * kMiB;
    constexpr size_t kTmaSrcBytes = 48ULL * kMiB;

    U32* d_u32_big = nullptr;
    uint4* d_src_big = nullptr;
    uint4* d_dst_big = nullptr;
    uint4* d_flush = nullptr;
    U32* d_tma_src = nullptr;
    ClockSample* d_clk = nullptr;
    TimingRec* d_recs = nullptr;
    U32* d_usink = nullptr;
    float* d_fsink = nullptr;
    U32* d_next = nullptr;
    U32* d_ring = nullptr;
    U32* d_starts = nullptr;
    U32* d_l1buf = nullptr;
    U32* d_rope = nullptr;
    U32* d_evict = nullptr;

    CHECK_CUDA(cudaMalloc(&d_u32_big, static_cast<size_t>(kExpectedSMs) * 256 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_src_big, kBigBytes));
    CHECK_CUDA(cudaMalloc(&d_dst_big, kBigBytes));
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushBytes));
    CHECK_CUDA(cudaMalloc(&d_tma_src, kTmaSrcBytes));
    CHECK_CUDA(cudaMalloc(&d_clk, kExpectedSMs * sizeof(ClockSample)));
    CHECK_CUDA(cudaMalloc(&d_recs, kExpectedSMs * 2 * sizeof(TimingRec)));
    CHECK_CUDA(cudaMalloc(&d_usink, kMaxThreadsAll * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_fsink, kMaxThreadsAll * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_next, 256 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_ring, 4ULL * kMiB));
    CHECK_CUDA(cudaMalloc(&d_starts, 32 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_l1buf, static_cast<size_t>(kExpectedSMs) * 4096ULL * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_rope, static_cast<size_t>(kExpectedSMs) * 128ULL * 160ULL * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_evict, 256ULL * kKiB));

    CHECK_CUDA(cudaMemset(d_u32_big, 1, static_cast<size_t>(kExpectedSMs) * 256 * sizeof(U32)));
    CHECK_CUDA(cudaMemset(d_src_big, 0x3a, kBigBytes));
    CHECK_CUDA(cudaMemset(d_dst_big, 0x00, kBigBytes));
    CHECK_CUDA(cudaMemset(d_flush, 0x55, kFlushBytes));
    fill_pattern_u32<<<kExpectedSMs * 4, 256>>>(d_tma_src, kTmaSrcBytes / sizeof(U32), 0x11223344u);
    fill_pattern_u32<<<kExpectedSMs * 2, 256>>>(d_evict, (256ULL * kKiB) / sizeof(U32), 0x778899aau);

    U64* d_l1buf64 = reinterpret_cast<U64*>(d_l1buf);
    init_l1d_u64_rings_kernel<<<kExpectedSMs, 256>>>(d_l1buf64);
    CHECK_CUDA(cudaGetLastError());

    const size_t rope_words = static_cast<size_t>(kExpectedSMs) * 128ULL * 160ULL;
    std::vector<U32> h_rope(rope_words);
    for (size_t i = 0; i < rope_words; ++i) {
        h_rope[i] = 500u + static_cast<U32>((i * 17ULL) & 65535ULL);
    }
    CHECK_CUDA(cudaMemcpy(d_rope, h_rope.data(), rope_words * sizeof(U32), cudaMemcpyHostToDevice));
    std::vector<U32> h_tma_lat_src;

    CHECK_CUDA(cudaDeviceSynchronize());
    print_csv_header();

    if (want("clock")) {
        run_clock_probes(d_u32_big, d_src_big, d_dst_big, d_clk);
    }

    if (want("smem")) {
        run_smem_latency<SL_LDS_32>("s2_lat_LDS_32", d_next, d_recs, d_usink);
        run_smem_latency<SL_LDS_64>("s2_lat_LDS_64", d_next, d_recs, d_usink);
        run_smem_latency<SL_LDS_128>("s2_lat_LDS_128", d_next, d_recs, d_usink);
        run_smem_latency<SL_LDSM_X4>("s2_lat_LDSM_x4", d_next, d_recs, d_usink);
        run_smem_latency<SL_STS_LDS_32>("s2_lat_STS_LDS_32", d_next, d_recs, d_usink);

        run_smem_tput<ST_LDS_32, 1>("s2_tput_LDS_32_s1_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 1>("s2_tput_LDS_32_s1_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 1>("s2_tput_LDS_32_s1_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 1>("s2_tput_LDS_32_s1_w32", 32, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 1>("s2_tput_LDS_32_s1_b340_w32", 32, 2, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 2>("s2_tput_LDS_32_s2_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 2>("s2_tput_LDS_32_s2_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 2>("s2_tput_LDS_32_s2_w32", 32, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 4>("s2_tput_LDS_32_s4_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 4>("s2_tput_LDS_32_s4_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 8>("s2_tput_LDS_32_s8_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 8>("s2_tput_LDS_32_s8_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 8>("s2_tput_LDS_32_s8_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 16>("s2_tput_LDS_32_s16_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 16>("s2_tput_LDS_32_s16_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_32, 32>("s2_tput_LDS_32_s32_w16", 16, 1, d_recs, d_usink);

        run_smem_tput<ST_LDS_128, 1>("s2_tput_LDS_128_s1_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 1>("s2_tput_LDS_128_s1_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 1>("s2_tput_LDS_128_s1_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 1>("s2_tput_LDS_128_s1_w32", 32, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 2>("s2_tput_LDS_128_s2_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 2>("s2_tput_LDS_128_s2_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 8>("s2_tput_LDS_128_s8_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDS_128, 8>("s2_tput_LDS_128_s8_w16", 16, 1, d_recs, d_usink);

        run_smem_tput<ST_STS_32, 1>("s2_tput_STS_32_s1_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 1>("s2_tput_STS_32_s1_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 1>("s2_tput_STS_32_s1_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 1>("s2_tput_STS_32_s1_w32", 32, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 1>("s2_tput_STS_32_s1_b340_w32", 32, 2, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 2>("s2_tput_STS_32_s2_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 2>("s2_tput_STS_32_s2_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 8>("s2_tput_STS_32_s8_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 8>("s2_tput_STS_32_s8_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 8>("s2_tput_STS_32_s8_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 32>("s2_tput_STS_32_s32_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_STS_32, 32>("s2_tput_STS_32_s32_w16", 16, 1, d_recs, d_usink);

        run_smem_tput<ST_LDSM_X4, 1>("s2_tput_LDSM_x4_w4", 4, 1, d_recs, d_usink);
        run_smem_tput<ST_LDSM_X4, 1>("s2_tput_LDSM_x4_w8", 8, 1, d_recs, d_usink);
        run_smem_tput<ST_LDSM_X4, 1>("s2_tput_LDSM_x4_w16", 16, 1, d_recs, d_usink);
        run_smem_tput<ST_LDSM_X4, 1>("s2_tput_LDSM_x4_w32", 32, 1, d_recs, d_usink);
        run_smem_tput<ST_LDSM_X4, 1>("s2_tput_LDSM_x4_b340_w32", 32, 2, d_recs, d_usink);

        run_smem_atomic<1, false>("s2_tput_ATOMS_MAX_s1_w4", 4, d_recs, d_usink);
        run_smem_atomic<1, false>("s2_tput_ATOMS_MAX_s1_w8", 8, d_recs, d_usink);
        run_smem_atomic<1, false>("s2_tput_ATOMS_MAX_s1_w16", 16, d_recs, d_usink);
        run_smem_atomic<1, false>("s2_tput_ATOMS_MAX_s1_w32", 32, d_recs, d_usink);
        run_smem_atomic<4, false>("s2_tput_ATOMS_MAX_c4_w4", 4, d_recs, d_usink);
        run_smem_atomic<4, false>("s2_tput_ATOMS_MAX_c4_w8", 8, d_recs, d_usink);
        run_smem_atomic<4, false>("s2_tput_ATOMS_MAX_c4_w16", 16, d_recs, d_usink);
        run_smem_atomic<32, false>("s2_tput_ATOMS_MAX_c32_w4", 4, d_recs, d_usink);
        run_smem_atomic<32, false>("s2_tput_ATOMS_MAX_c32_w16", 16, d_recs, d_usink);
        run_smem_atomic<32, false>("s2_tput_ATOMS_MAX_c32_w32", 32, d_recs, d_usink);
        run_smem_atomic<32, true>("s2_tput_ATOMS_MAX_shared_cta_c32_w16", 16, d_recs, d_usink);
    }

    if (want("shuffle")) {
        run_alu_latency<A_SHFL_BFLY>("s2_lat_SHFL_BFLY", "shuffle_latency", d_recs, d_usink, d_fsink);
        run_alu_tput<A_SHFL_BFLY, 4>("s2_tput_SHFL_BFLY_w4", "shuffle_throughput", 4, d_recs, d_usink, d_fsink);
        run_alu_tput<A_SHFL_BFLY, 4>("s2_tput_SHFL_BFLY_w8", "shuffle_throughput", 8, d_recs, d_usink, d_fsink);
        run_alu_tput<A_SHFL_BFLY, 4>("s2_tput_SHFL_BFLY_w16", "shuffle_throughput", 16, d_recs, d_usink, d_fsink);
        run_alu_tput<A_SHFL_BFLY, 4>("s2_tput_SHFL_BFLY_w32", "shuffle_throughput", 32, d_recs, d_usink, d_fsink);
    }

    if (want("alu")) {
        run_alu_latency<A_MUFU_EX2>("s2_lat_MUFU_EX2", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_MUFU_RCP>("s2_lat_MUFU_RCP", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_MUFU_LG2>("s2_lat_MUFU_LG2", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_HADD2>("s2_lat_HADD2", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_HADD2_HFMA2>("s2_lat_HADD2_HFMA2", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_F2FP_BF16>("s2_lat_F2FP_BF16", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_F2FP_E4M3_UNPACK>("s2_lat_F2FP_E4M3_UNPACK", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_PRMT>("s2_lat_PRMT", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_IADD3>("s2_lat_IADD3", "alu_latency", d_recs, d_usink, d_fsink);
        run_alu_latency<A_LOP3>("s2_lat_LOP3", "alu_latency", d_recs, d_usink, d_fsink);

        for (int w : {4, 16, 32}) {
            run_alu_tput<A_MUFU_EX2, 8>(("s2_tput_MUFU_EX2_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_MUFU_RCP, 8>(("s2_tput_MUFU_RCP_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_MUFU_LG2, 8>(("s2_tput_MUFU_LG2_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_HADD2, 8>(("s2_tput_HADD2_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_F2FP_BF16, 8>(("s2_tput_F2FP_BF16_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_PRMT, 8>(("s2_tput_PRMT_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_IADD3, 8>(("s2_tput_IADD3_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_LOP3, 8>(("s2_tput_LOP3_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
        }
        for (int w : {4, 16}) {
            run_alu_tput<A_F2FP_E4M3_PACK, 8>(("s2_tput_F2FP_E4M3_PACK_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
            run_alu_tput<A_F2FP_E4M3_UNPACK, 8>(("s2_tput_F2FP_E4M3_UNPACK_w" + std::to_string(w)).c_str(), "alu_throughput", w, d_recs, d_usink, d_fsink);
        }
    }

    if (want("mixed")) {
        run_mixed2<M2_FFMA_SHFL, M2_INTERLEAVE>("s2_mix_FFMA_SHFL_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_FFMA_SHFL, M2_SPLIT>("s2_mix_FFMA_SHFL_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_FFMA_SHFL, M2_INTERLEAVE>("s2_mix_FFMA_SHFL_interleave_1_1_w32", 32, d_recs, d_usink, d_fsink);
        run_mixed2<M2_FFMA_IMAD, M2_INTERLEAVE>("s2_mix_FFMA_IMAD_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_FFMA_IMAD, M2_SPLIT>("s2_mix_FFMA_IMAD_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_FFMA_IMAD, M2_SPLIT>("s2_mix_FFMA_IMAD_split_warps_w32", 32, d_recs, d_usink, d_fsink);
        run_mixed2<M2_LDS_HMMA, M2_INTERLEAVE>("s2_mix_LDS_HMMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_LDS_HMMA, M2_SPLIT>("s2_mix_LDS_HMMA_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_LDS_FFMA, M2_INTERLEAVE>("s2_mix_LDS_FFMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_LDS_FFMA, M2_SPLIT>("s2_mix_LDS_FFMA_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_F2FP_FFMA, M2_INTERLEAVE>("s2_mix_F2FP_FFMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_F2FP_FFMA, M2_SPLIT>("s2_mix_F2FP_FFMA_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_F2FP_FFMA, M2_SPLIT>("s2_mix_F2FP_FFMA_split_warps_w32", 32, d_recs, d_usink, d_fsink);
        run_mixed2<M2_F2FP_IMAD, M2_INTERLEAVE>("s2_mix_F2FP_IMAD_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_F2FP_IMAD, M2_SPLIT>("s2_mix_F2FP_IMAD_split_warps_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_HADD2_FFMA, M2_INTERLEAVE>("s2_mix_HADD2_FFMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_PRMT_IMAD, M2_INTERLEAVE>("s2_mix_PRMT_IMAD_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_IADD3_FFMA, M2_INTERLEAVE>("s2_mix_IADD3_FFMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
        run_mixed2<M2_LDSM_HMMA, M2_INTERLEAVE>("s2_mix_LDSM_HMMA_interleave_1_1_w16", 16, d_recs, d_usink, d_fsink);
    }

    if (want("l1d")) {
        run_l1d_chase<1>("s2_chase_ca_kib4_smem0", 4, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib16_smem0", 16, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib64_smem0", 64, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib128_smem0", 128, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib256_smem0", 256, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib4096_smem0", 4096, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib16_smem96k", 16, 98304, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib64_smem96k", 64, 98304, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<1>("s2_chase_ca_kib128_smem96k", 128, 98304, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<0>("s2_chase_cg_kib16_smem0", 16, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);
        run_l1d_chase<0>("s2_chase_cg_kib256_smem0", 256, 0, d_ring, d_starts, d_flush, d_usink, d_recs, d_usink);

        run_l1d_tput<1, 1>("s2_tput_LDG_ca_16k_s1_w4", 4, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 1>("s2_tput_LDG_ca_16k_s1_w8", 8, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 1>("s2_tput_LDG_ca_16k_s1_w16", 16, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 1>("s2_tput_LDG_ca_16k_s1_w32", 32, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 4>("s2_tput_LDG_ca_16k_s4_w4", 4, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 4>("s2_tput_LDG_ca_16k_s4_w16", 16, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 32>("s2_tput_LDG_ca_16k_s32_w4", 4, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 32>("s2_tput_LDG_ca_16k_s32_w16", 16, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 32>("s2_tput_LDG_ca_16k_s32_w32", 32, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<0, 32>("s2_tput_LDG_cg_16k_s32_w16", 16, 0, d_l1buf64, d_recs, d_usink);
        run_l1d_tput<1, 1>("s2_tput_LDG_ca_16k_s1_smem96k_w8", 8, 98304, d_l1buf64, d_recs, d_usink);

        run_l1d_rope_reuse<1>("s2_ca_rope_reuse_p1_w8", 8, d_rope, d_evict, h_rope, d_recs, d_usink);
        run_l1d_rope_reuse<2>("s2_ca_rope_reuse_p2_w8", 8, d_rope, d_evict, h_rope, d_recs, d_usink);
        run_l1d_rope_reuse<1>("s2_ca_rope_reuse_p1_w16", 16, d_rope, d_evict, h_rope, d_recs, d_usink);
        run_l1d_rope_reuse<2>("s2_ca_rope_reuse_p2_w16", 16, d_rope, d_evict, h_rope, d_recs, d_usink);
    }

    if (want("tma")) {
        run_tma_latency<true, false>("s2_tma_mbar_only_lat", 256, false, false, d_tma_src, h_tma_lat_src, d_flush, d_usink, d_recs, d_usink);
        run_tma_latency<false, false>("s2_tma_ublkcp_448_l2_lat", 256, false, true, d_tma_src, h_tma_lat_src, d_flush, d_usink, d_recs, d_usink);
        run_tma_latency<false, false>("s2_tma_ublkcp_448_dram_lat", 64, true, false, d_tma_src, h_tma_lat_src, d_flush, d_usink, d_recs, d_usink);
        run_tma_latency<false, true>("s2_tma_ublkcp_448_dram_evict_lat", 64, true, false, d_tma_src, h_tma_lat_src, d_flush, d_usink, d_recs, d_usink);

        run_tma_tput<448, 4, true, false>("s2_tma_ublkcp_448_tput_b1_p4", 1, 1, d_tma_src, (1ULL * 4 * 32 * 128) / 4, d_flush, d_usink, d_recs, d_usink);
        run_tma_tput<448, 1, true, false>("s2_tma_ublkcp_448_tput_b170_p1", 170, 1, d_tma_src, (170ULL * 1 * 32 * 128) / 4, d_flush, d_usink, d_recs, d_usink);
        run_tma_tput<448, 4, false, false>("s2_tma_ublkcp_448_dram_tput_b170_p4", 170, 1, d_tma_src, (170ULL * 4 * 128 * 128) / 4, d_flush, d_usink, d_recs, d_usink);
        run_tma_tput<448, 4, false, true>("s2_tma_ublkcp_448_dram_evict_tput_b170_p4", 170, 1, d_tma_src, (170ULL * 4 * 128 * 128) / 4, d_flush, d_usink, d_recs, d_usink);
        run_tma_tput<448, 2, true, false>("s2_tma_ublkcp_448_tput_b340_p2", 340, 2, d_tma_src, (340ULL * 2 * 32 * 128) / 4, d_flush, d_usink, d_recs, d_usink);
        run_tma_tput<1024, 2, false, false>("s2_tma_ublkcp_1024_tput_b170_p2", 170, 1, d_tma_src, (170ULL * 2 * 128 * 256) / 4, d_flush, d_usink, d_recs, d_usink);
    }

    CHECK_CUDA(cudaFree(d_evict));
    CHECK_CUDA(cudaFree(d_rope));
    CHECK_CUDA(cudaFree(d_l1buf));
    CHECK_CUDA(cudaFree(d_starts));
    CHECK_CUDA(cudaFree(d_ring));
    CHECK_CUDA(cudaFree(d_next));
    CHECK_CUDA(cudaFree(d_fsink));
    CHECK_CUDA(cudaFree(d_usink));
    CHECK_CUDA(cudaFree(d_recs));
    CHECK_CUDA(cudaFree(d_clk));
    CHECK_CUDA(cudaFree(d_tma_src));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_dst_big));
    CHECK_CUDA(cudaFree(d_src_big));
    CHECK_CUDA(cudaFree(d_u32_big));
    return 0;
}
