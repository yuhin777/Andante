// Memory path probes for RTX 5090 (SM120) against model/sm120/memory.md:
//   M1: Pointer-chase latency vs footprint (L2 hit vs DRAM) and loaded burst depth
//   M2: Streaming copy (cudaMemcpyDeviceToDevice vs copy kernel vs .cg read stream)
//   M3: Stride & permutation sweeps at fixed useful bytes
//   M4: Store-heavy write-back & dirty-eviction DRAM read contrast
//   M5: L2 partition conflict, hash discrimination (linear vs xor7), & MSHR merge
//   M6: Co-running compute + memory grids (concurrent streams & intra-CTA split)
//
// Reused pointer-chase, copy verification, and co-run idioms from:
//   - workspace/sm120-analytical/model/sm120-analytical/probes/latency.cu (rev cfe35f5)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/burst.cu (rev cfe35f5)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/corun.cu (rev cfe35f5)
//   - experiments/level2-sm120/hybrid/copy/probe.cu (rev c4e36a7)

#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace sm120_probe;

constexpr int kWarmups = 3;
constexpr int kReps = 11;
constexpr size_t kMiB = 1ULL << 20;
constexpr size_t kKiB = 1ULL << 10;

// Exact xor7 L2 partition and set hash from model/sm120/memory.md.
inline uint32_t l2_part_xor7(uint64_t addr) {
    const uint64_t a = addr >> 8;
    const uint32_t seed = static_cast<uint32_t>(
        ((a & 15ULL) << 3) | ((addr >> 7) & 1ULL) | ((a >> 7) & 6ULL));
    const uint32_t fold = static_cast<uint32_t>(
        (a >> 6) ^ (a >> 7) ^ (a >> 8) ^ (a >> 9) ^ (a >> 10) ^ (a >> 11) ^ (a >> 12));
    return (seed ^ fold ^ static_cast<uint32_t>(a) ^ static_cast<uint32_t>(a >> 3) ^
            static_cast<uint32_t>(a << 3)) &
           127U;
}

inline uint32_t l2_set_xor7(uint64_t addr) {
    const uint64_t line = ((addr >> 12) & 15ULL) | ((addr >> 14) & ~15ULL);
    const uint64_t b = line >> 8;
    const uint32_t fold2 = static_cast<uint32_t>(
        b ^ (b >> 2) ^ (b >> 3) ^ (b >> 4) ^ (b >> 7) ^ (b >> 10) ^ (b >> 12) ^ (b >> 13) ^
        (b >> 15) ^ (b >> 17) ^ (b >> 18) ^ (b >> 19) ^ (b << 4));
    return (static_cast<uint32_t>(line) ^ fold2) & 255U;
}

// ---------------------------------------------------------------------------
// Utility kernels: L2 flush, copy prepare/verify, checksum init
// ---------------------------------------------------------------------------
__global__ void flush_l2_kernel(const uint4* __restrict__ buf, size_t n_vec, U32* sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    U32 acc = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(buf + i)
                     : "memory");
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) {
        sink[0] = acc;
    }
}

__device__ __forceinline__ U32 copy_pattern(size_t word_idx, U32 trial) {
    return static_cast<U32>(word_idx) * 0x9e3779b9u + trial * 0x85ebca6bu;
}

__global__ void prepare_copy_kernel(U32* src, U32* dst, size_t n_words, U32 trial) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        const U32 v = copy_pattern(i, trial);
        src[i] = v;
        dst[i] = ~v;
    }
}

__global__ void verify_copy_kernel(const U32* src, const U32* dst, size_t n_words,
                                   U32 trial, U32* first_bad) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        const U32 exp = copy_pattern(i, trial);
        if (src[i] != exp || dst[i] != exp) {
            atomicMin(first_bad, static_cast<U32>(i));
            return;
        }
    }
}

__global__ void fill_const_u32(U32* buf, size_t n_words, U32 val) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        buf[i] = val;
    }
}

__global__ void verify_const_u32(const U32* buf, size_t n_words, U32 val, U32* bad) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_words; i += stride) {
        if (buf[i] != val) {
            atomicMin(bad, static_cast<U32>(i));
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// M1: Pointer-chase latency (unloaded and loaded burst)
// ---------------------------------------------------------------------------
struct ChaseResult {
    U64 cycles;
    U64 ns;
    U32 sm;
    U32 checksum;
};

template <int BURST>
__global__ void chase_kernel(const U32* __restrict__ ring, const U32* __restrict__ start_idx,
                             int steps, ChaseResult* out, U32* warp_sink) {
    const int warp_gid = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();

    U32 idx[BURST];
    #pragma unroll
    for (int d = 0; d < BURST; ++d) {
        idx[d] = start_idx[warp_gid * BURST + d];
    }

    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    #pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        #pragma unroll
        for (int d = 0; d < BURST; ++d) {
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(idx[d])
                         : "l"(ring + idx[d])
                         : "memory");
        }
    }

    // Consume all burst chains before stopping clock.
    U32 combined = 0;
    #pragma unroll
    for (int d = 0; d < BURST; ++d) {
        combined ^= idx[d];
    }
    if (__syncthreads_or(combined == 0xffffffffu)) {
        asm volatile("trap;");
    }
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();

    if (threadIdx.x == 0) {
        out[blockIdx.x] = ChaseResult{c1 - c0, ns1 - ns0, sm, combined};
    } else if (lane == 0) {
        warp_sink[warp_gid] = combined;
    }
}

void build_chase_ring(std::vector<U32>& host_ring, size_t n_lines, U32 seed, std::vector<U32>& cycle_order) {
    cycle_order.resize(n_lines);
    std::iota(cycle_order.begin(), cycle_order.end(), 0u);
    std::mt19937 rng(seed);
    std::shuffle(cycle_order.begin(), cycle_order.end(), rng);
    host_ring.assign(n_lines * 32ULL, 0u);
    for (size_t i = 0; i < n_lines; ++i) {
        const U32 cur = cycle_order[i];
        const U32 nxt = cycle_order[(i + 1) % n_lines];
        // Stride 32 u32s = 128 bytes per cache line.
        host_ring[static_cast<size_t>(cur) * 32ULL] = nxt * 32u;
    }
}

template <int BURST>
void run_chase_config(const char* cid, const char* subprobe, const char* metric,
                      U32* d_ring, const uint4* d_flush, U32* d_flush_sink,
                      const std::vector<U32>& host_ring, const std::vector<U32>& cycle_order,
                      size_t n_lines, int blocks, int warps, int steps, bool flush_l2,
                      U32* d_starts, ChaseResult* d_out) {
    auto fn = chase_kernel<BURST>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));

    const int total_chains = blocks * warps * BURST;
    std::vector<U32> h_starts(total_chains);
    std::vector<ChaseResult> h_out(blocks);
    const size_t chain_spacing = std::max<size_t>(1, n_lines / static_cast<size_t>(total_chains));

    // For L2 footprints (flush_l2 == false), warm up the entire ring once before timing.
    if (!flush_l2) {
        flush_l2_kernel<<<kExpectedSMs, 256>>>(reinterpret_cast<const uint4*>(d_ring),
                                               (n_lines * 128ULL) / sizeof(uint4), d_flush_sink);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if (flush_l2) {
            flush_l2_kernel<<<kExpectedSMs, 256>>>(d_flush, (128ULL * kMiB) / sizeof(uint4), d_flush_sink);
        }
        const size_t rep_advance = static_cast<size_t>(rep + kWarmups) * static_cast<size_t>(steps);
        for (int c = 0; c < total_chains; ++c) {
            const size_t pos = (static_cast<size_t>(c) * chain_spacing + rep_advance) % n_lines;
            h_starts[c] = cycle_order[pos] * 32u;
        }
        CHECK_CUDA(cudaMemcpy(d_starts, h_starts.data(), total_chains * sizeof(U32), cudaMemcpyHostToDevice));
        fn<<<blocks, warps * 32>>>(d_ring, d_starts, steps, d_out, d_flush_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, blocks * sizeof(ChaseResult), cudaMemcpyDeviceToHost));

        // Independently verify warp 0's endpoint on block 0.
        U32 exp_c0 = 0;
        for (int d = 0; d < BURST; ++d) {
            U32 cur = h_starts[d];
            for (int s = 0; s < steps; ++s) {
                cur = host_ring[cur];
            }
            exp_c0 ^= cur;
        }
        if (h_out[0].checksum != exp_c0) {
            std::fprintf(stderr, "Chase validation failed in %s: got %u expected %u\n",
                         cid, h_out[0].checksum, exp_c0);
            std::exit(6);
        }

        std::set<U32> sms;
        std::vector<double> cyc_list, mhz_list;
        for (int b = 0; b < blocks; ++b) {
            if (h_out[b].cycles == 0 || h_out[b].ns == 0) {
                std::fprintf(stderr, "Zero cycle/ns in %s block %d\n", cid, b);
                std::exit(4);
            }
            sms.insert(h_out[b].sm);
            cyc_list.push_back(static_cast<double>(h_out[b].cycles) / steps);
            mhz_list.push_back(1000.0 * static_cast<double>(h_out[b].cycles) / static_cast<double>(h_out[b].ns));
        }
        if (blocks >= kExpectedSMs && static_cast<int>(sms.size()) != kExpectedSMs) {
            std::fprintf(stderr, "Expected %d SMs in %s, got %zu\n", kExpectedSMs, cid, sms.size());
            std::exit(5);
        }
        if (rep >= 0) {
            std::sort(cyc_list.begin(), cyc_list.end());
            std::sort(mhz_list.begin(), mhz_list.end());
            emit_row(cid, subprobe, rep, metric, "cycles",
                     cyc_list[cyc_list.size() / 2], mhz_list[mhz_list.size() / 2],
                     attr.numRegs, attr.localSizeBytes, static_cast<int>(sms.size()), 1);
        }
    }
}

// ---------------------------------------------------------------------------
// M2 & M4: Copy / Read / Store kernels
// ---------------------------------------------------------------------------
template <typename VecT>
__global__ void copy_vec_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst, size_t n_vec) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void read_cg_u4_kernel(const uint4* __restrict__ src, size_t n_vec, int rounds, U32* out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    U32 acc = 0;
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 v;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src + i)
                         : "memory");
            acc += v.x + v.y + v.z + v.w;
        }
    }
    out[tid] = acc;
}

template <int CACHE_WB, int VEC_WORDS>
__global__ void store_stream_kernel(U32* __restrict__ dst, size_t n_vec, U32 val) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_vec; i += stride) {
        if constexpr (VEC_WORDS == 4) {
            uint4* ptr = reinterpret_cast<uint4*>(dst) + i;
            if constexpr (CACHE_WB) {
                asm volatile("st.global.wb.v4.u32 [%0], {%1,%1,%1,%1};"
                             :: "l"(ptr), "r"(val) : "memory");
            } else {
                asm volatile("st.global.cg.v4.u32 [%0], {%1,%1,%1,%1};"
                             :: "l"(ptr), "r"(val) : "memory");
            }
        } else {
            U32* ptr = dst + i;
            if constexpr (CACHE_WB) {
                asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
            } else {
                asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
            }
        }
    }
}

void run_memcpy_d2d(const char* cid, size_t size_mib, U32* d_src, U32* d_dst, U32* d_bad,
                    cudaStream_t stream, U64* d_clock) {
    const size_t bytes = size_mib * kMiB;
    const size_t n_words = bytes / sizeof(U32);
    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));

    U32 trial = 1000u + static_cast<U32>(size_mib);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        ++trial;
        prepare_copy_kernel<<<kExpectedSMs * 4, 256, 0, stream>>>(d_src, d_dst, n_words, trial);
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemsetAsync(d_bad, 0xff, sizeof(U32), stream));
        verify_copy_kernel<<<kExpectedSMs * 4, 256, 0, stream>>>(d_src, d_dst, n_words, trial, d_bad);
        U32 bad = ~0u;
        CHECK_CUDA(cudaMemcpyAsync(&bad, d_bad, sizeof(U32), cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (bad != ~0u || ms <= 0.0f) {
            std::fprintf(stderr, "Copy verify failed in %s bad=%u ms=%f\n", cid, bad, ms);
            std::exit(6);
        }
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            const double gbps = (2.0 * static_cast<double>(bytes)) / (static_cast<double>(ms) * 1e6);
            emit_row(cid, "memcpy_d2d", rep, "bandwidth_gbps", "GB/s", gbps, mhz, 0, 0, kExpectedSMs, 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

template <typename VecT>
void run_copy_kernel(const char* cid, const char* subprobe, size_t size_mib, int ctas, int warps,
                     U32* d_src, U32* d_dst, U32* d_bad, cudaStream_t stream, U64* d_clock) {
    const size_t bytes = size_mib * kMiB;
    const size_t n_words = bytes / sizeof(U32);
    const size_t n_vec = bytes / sizeof(VecT);
    const int threads = warps * 32;

    auto fn = copy_vec_kernel<VecT>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));

    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));

    U32 trial = 2000u + static_cast<U32>(size_mib + ctas + warps);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        ++trial;
        prepare_copy_kernel<<<kExpectedSMs * 4, 256, 0, stream>>>(d_src, d_dst, n_words, trial);
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        fn<<<ctas, threads, 0, stream>>>(reinterpret_cast<const VecT*>(d_src),
                                         reinterpret_cast<VecT*>(d_dst), n_vec);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemsetAsync(d_bad, 0xff, sizeof(U32), stream));
        verify_copy_kernel<<<kExpectedSMs * 4, 256, 0, stream>>>(d_src, d_dst, n_words, trial, d_bad);
        U32 bad = ~0u;
        CHECK_CUDA(cudaMemcpyAsync(&bad, d_bad, sizeof(U32), cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (bad != ~0u || ms <= 0.0f) {
            std::fprintf(stderr, "Copy kernel verify failed in %s bad=%u ms=%f\n", cid, bad, ms);
            std::exit(6);
        }
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            const double gbps = (2.0 * static_cast<double>(bytes)) / (static_cast<double>(ms) * 1e6);
            emit_row(cid, subprobe, rep, "bandwidth_gbps", "GB/s", gbps, mhz,
                     attr.numRegs, attr.localSizeBytes, std::min(ctas, kExpectedSMs), 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

void run_read_stream(const char* cid, size_t size_mib, int ctas, int warps, int rounds,
                     U32* d_src, U32* d_sink, cudaStream_t stream, U64* d_clock) {
    const size_t bytes = size_mib * kMiB;
    const size_t n_words = bytes / sizeof(U32);
    const size_t n_vec = bytes / sizeof(uint4);
    const int threads = warps * 32;
    fill_const_u32<<<kExpectedSMs * 4, 256, 0, stream>>>(d_src, n_words, 1u);

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, read_cg_u4_kernel));

    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    std::vector<U32> h_sink(static_cast<size_t>(ctas) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if (size_mib > 96) {
            flush_l2_kernel<<<kExpectedSMs, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(d_src), (128ULL * kMiB) / sizeof(uint4), d_sink);
        }
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        read_cg_u4_kernel<<<ctas, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_src), n_vec, rounds, d_sink);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemcpyAsync(h_sink.data(), d_sink, h_sink.size() * sizeof(U32),
                                   cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const size_t total_threads = static_cast<size_t>(ctas) * threads;
        U64 total_sum = 0;
        for (U32 v : h_sink) total_sum += v;
        if (total_sum != static_cast<U64>(rounds) * n_vec * 4ULL || ms <= 0.0f) {
            std::fprintf(stderr, "Read stream sum mismatch in %s got=%llu exp=%llu\n",
                         cid, total_sum, static_cast<U64>(rounds) * n_vec * 4ULL);
            std::exit(6);
        }
        (void)total_threads;
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            const double total_bytes = static_cast<double>(bytes) * rounds;
            const double gbps = total_bytes / (static_cast<double>(ms) * 1e6);
            emit_row(cid, "read_stream", rep, "bandwidth_gbps", "GB/s", gbps, mhz,
                     attr.numRegs, attr.localSizeBytes, std::min(ctas, kExpectedSMs), 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

template <int CACHE_WB, int VEC_WORDS>
void run_store_stream(const char* cid, size_t size_mib, int ctas, int warps,
                      U32* d_dst, U32* d_bad, cudaStream_t stream, U64* d_clock) {
    const size_t bytes = size_mib * kMiB;
    const size_t n_words = bytes / sizeof(U32);
    const size_t n_vec = n_words / VEC_WORDS;
    const int threads = warps * 32;

    auto fn = store_stream_kernel<CACHE_WB, VEC_WORDS>;
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));

    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        const U32 val = 0x10203040u + static_cast<U32>(rep + kWarmups);
        CHECK_CUDA(cudaMemsetAsync(d_dst, 0, bytes, stream));
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        fn<<<ctas, threads, 0, stream>>>(d_dst, n_vec, val);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemsetAsync(d_bad, 0xff, sizeof(U32), stream));
        verify_const_u32<<<kExpectedSMs * 4, 256, 0, stream>>>(d_dst, n_words, val, d_bad);
        U32 bad = ~0u;
        CHECK_CUDA(cudaMemcpyAsync(&bad, d_bad, sizeof(U32), cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (bad != ~0u || ms <= 0.0f) {
            std::fprintf(stderr, "Store verify failed in %s bad=%u\n", cid, bad);
            std::exit(6);
        }
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            const double gbps = static_cast<double>(bytes) / (static_cast<double>(ms) * 1e6);
            emit_row(cid, "store_stream", rep, "bandwidth_gbps", "GB/s", gbps, mhz,
                     attr.numRegs, attr.localSizeBytes, std::min(ctas, kExpectedSMs), 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

// ---------------------------------------------------------------------------
// M3: Stride & permutation sweep at fixed useful bytes
// ---------------------------------------------------------------------------
__global__ void stride_read_kernel(const U32* __restrict__ buf, U32 buf_mask,
                                   size_t useful_words, U32 stride_words, bool do_perm,
                                   U32* out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t grid_t = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t buf_words = static_cast<size_t>(buf_mask) + 1ULL;
    const size_t pass_cap = buf_words / stride_words;
    U32 acc = 0;

    for (size_t idx = tid; idx < useful_words; idx += grid_t) {
        size_t pos;
        if (do_perm) {
            // Bijective permutation over buf_words so all lanes hit distinct 32B sectors.
            pos = ((idx * 2654435761ULL + 1013904223ULL) & buf_mask);
        } else {
            const size_t pass = idx / pass_cap;
            const size_t in_pass = idx % pass_cap;
            // Shift subsequent passes by +32 words (128B line) to avoid reusing the same cache line.
            pos = (in_pass * stride_words + (pass & 31ULL) * 32ULL + (pass >> 5)) & buf_mask;
        }
        U32 v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(buf + pos) : "memory");
        acc += v;
    }
    out[tid] = acc;
}

void run_stride_perm(const char* cid, size_t useful_mib, U32 stride_bytes, bool do_perm,
                     U32* d_buf, size_t buf_bytes, U32* d_sink, cudaStream_t stream, U64* d_clock) {
    const size_t buf_words = buf_bytes / sizeof(U32);
    const U32 buf_mask = static_cast<U32>(buf_words - 1ULL);
    const size_t useful_words = (useful_mib * kMiB) / sizeof(U32);
    const U32 stride_words = stride_bytes / sizeof(U32);
    const int ctas = kExpectedSMs;
    const int warps = 8;
    const int threads = warps * 32;

    fill_const_u32<<<kExpectedSMs * 4, 256, 0, stream>>>(d_buf, buf_words, 1u);
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, stride_read_kernel));

    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    std::vector<U32> h_sink(static_cast<size_t>(ctas) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if (useful_mib > 96) {
            flush_l2_kernel<<<kExpectedSMs, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(d_buf), (128ULL * kMiB) / sizeof(uint4), d_sink);
        }
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        stride_read_kernel<<<ctas, threads, 0, stream>>>(
            d_buf, buf_mask, useful_words, stride_words, do_perm, d_sink);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemcpyAsync(h_sink.data(), d_sink, h_sink.size() * sizeof(U32),
                                   cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        U64 total_sum = 0;
        for (U32 v : h_sink) total_sum += v;
        if (total_sum != useful_words || ms <= 0.0f) {
            std::fprintf(stderr, "Stride sum mismatch in %s got=%llu exp=%zu\n",
                         cid, total_sum, useful_words);
            std::exit(6);
        }
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            const double gbps = static_cast<double>(useful_mib * kMiB) / (static_cast<double>(ms) * 1e6);
            emit_row(cid, "stride_perm", rep, "useful_bandwidth_gbps", "GB/s", gbps, mhz,
                     attr.numRegs, attr.localSizeBytes, kExpectedSMs, 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

// ---------------------------------------------------------------------------
// M4 contrast: dirty L2 writeback impact on subsequent cold DRAM read
// ---------------------------------------------------------------------------
void run_dirty_evict_contrast(const char* cid, size_t dirty_mib, size_t read_mib,
                              U32* d_dirty, U32* d_read, U32* d_flush, U32* d_sink,
                              cudaStream_t stream, U64* d_clock) {
    const size_t read_words = (read_mib * kMiB) / sizeof(U32);
    const size_t read_vec = (read_mib * kMiB) / sizeof(uint4);
    fill_const_u32<<<kExpectedSMs * 4, 256, 0, stream>>>(d_read, read_words, 1u);

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, read_cg_u4_kernel));

    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    const int ctas = kExpectedSMs;
    const int threads = 256;
    std::vector<U32> h_sink(static_cast<size_t>(ctas) * threads);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        // 1. Flush L2 cleanly first so baseline and dirty arms start identically.
        flush_l2_kernel<<<kExpectedSMs, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_flush), (128ULL * kMiB) / sizeof(uint4), d_sink);
        // 2. Dirty dirty_mib bytes in L2 with st.global.wb.
        if (dirty_mib > 0) {
            const size_t dirty_vec = (dirty_mib * kMiB) / sizeof(uint4);
            store_stream_kernel<1, 4><<<ctas, threads, 0, stream>>>(d_dirty, dirty_vec, 0x55555555u);
        }
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        read_cg_u4_kernel<<<ctas, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_read), read_vec, 1, d_sink);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));

        CHECK_CUDA(cudaMemcpyAsync(h_sink.data(), d_sink, h_sink.size() * sizeof(U32),
                                   cudaMemcpyDeviceToHost, stream));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpyAsync(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        U64 total_sum = 0;
        for (U32 v : h_sink) total_sum += v;
        if (total_sum != read_vec * 4ULL || ms <= 0.0f) {
            std::fprintf(stderr, "Dirty contrast read sum mismatch in %s\n", cid);
            std::exit(6);
        }
        if (rep >= 0) {
            const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
            emit_row(cid, "dirty_evict_contrast", rep, "read_elapsed_us", "us",
                     static_cast<double>(ms) * 1000.0, mhz,
                     attr.numRegs, attr.localSizeBytes, kExpectedSMs, 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

// ---------------------------------------------------------------------------
// M5: L2 partition conflict (xor7 vs linear) and MSHR merge limit
// ---------------------------------------------------------------------------
__global__ void l2_conflict_kernel(const U32* __restrict__ buf, const U32* __restrict__ word_offsets,
                                   int n_offsets, int rounds, ChaseResult* out, U32* sink) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();
    U32 acc = 0;

    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        const int idx = (r * 8 + warp + lane + blockIdx.x + (acc & 1u)) % n_offsets;
        U32 v;
        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(buf + word_offsets[idx])
                     : "memory");
        acc += v;
    }

    if (__syncthreads_or(acc == 0xffffffffu)) {
        asm volatile("trap;");
    }
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();

    if (threadIdx.x == 0) {
        out[blockIdx.x] = ChaseResult{c1 - c0, ns1 - ns0, sm, acc};
    }
    sink[tid] = acc;
}

void run_l2_hash_pattern(const char* cid, const std::string& pat,
                         U32* d_buf, size_t buf_bytes, U32* d_offsets,
                         ChaseResult* d_out, U32* d_sink) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(d_buf);
    const size_t n_lines = buf_bytes / 128ULL;
    std::vector<U32> offsets;

    if (pat == "spread_all") {
        for (int i = 0; i < 256; ++i) offsets.push_back(static_cast<U32>(i * 32));
    } else if (pat == "linear_p0") {
        // 16 KiB stride keeps (A >> 7) % 128 constant under linear mapping.
        for (int i = 0; i < 256; ++i) offsets.push_back(static_cast<U32>(i * (16384 / 4)));
    } else if (pat == "xor7_p0" || pat == "xor7_p3") {
        const uint32_t target_p = (pat == "xor7_p0") ? 0u : 3u;
        for (size_t line = 0; line < n_lines && offsets.size() < 256; ++line) {
            const uint64_t addr = base + line * 128ULL;
            if (l2_part_xor7(addr) == target_p) {
                offsets.push_back(static_cast<U32>(line * 32ULL));
            }
        }
    } else {
        size_t need = 16;
        if (pat == "xor7_p0_s0_24ways") need = 24;
        else if (pat == "xor7_p0_s0_32ways") need = 32;
        for (size_t line = 0; line < n_lines && offsets.size() < need; ++line) {
            const uint64_t addr = base + line * 128ULL;
            if (l2_part_xor7(addr) == 0u && l2_set_xor7(addr) == 0u) {
                offsets.push_back(static_cast<U32>(line * 32ULL));
            }
        }
        if (offsets.size() < need) {
            std::fprintf(stderr, "Insufficient xor7 (p=0,s=0) lines in %s: got %zu need %zu\n",
                         cid, offsets.size(), need);
            std::exit(5);
        }
    }

    CHECK_CUDA(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(U32), cudaMemcpyHostToDevice));
    fill_const_u32<<<kExpectedSMs * 4, 256>>>(d_buf, buf_bytes / sizeof(U32), 1u);

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, l2_conflict_kernel));

    const int blocks = kExpectedSMs;
    const int warps = 8;
    const int rounds = 64;
    std::vector<ChaseResult> h_out(blocks);
    std::vector<U32> h_sink(static_cast<size_t>(blocks) * warps * 32);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        l2_conflict_kernel<<<blocks, warps * 32>>>(
            d_buf, d_offsets, static_cast<int>(offsets.size()), rounds, d_out, d_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, blocks * sizeof(ChaseResult), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sink.data(), d_sink, h_sink.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (U32 v : h_sink) {
            if (v != static_cast<U32>(rounds)) {
                std::fprintf(stderr, "L2 conflict validation failed in %s got=%u exp=%d\n", cid, v, rounds);
                std::exit(6);
            }
        }
        std::set<U32> sms;
        std::vector<double> cyc, mhz;
        for (int b = 0; b < blocks; ++b) {
            sms.insert(h_out[b].sm);
            cyc.push_back(static_cast<double>(h_out[b].cycles) / rounds);
            mhz.push_back(1000.0 * static_cast<double>(h_out[b].cycles) / static_cast<double>(h_out[b].ns));
        }
        if (static_cast<int>(sms.size()) != kExpectedSMs) {
            std::fprintf(stderr, "Expected %d SMs in %s, got %zu\n", kExpectedSMs, cid, sms.size());
            std::exit(5);
        }
        if (rep >= 0) {
            std::sort(cyc.begin(), cyc.end());
            std::sort(mhz.begin(), mhz.end());
            emit_row(cid, "l2_partition_conflict", rep, "cycles_per_round", "cycles",
                     cyc[cyc.size() / 2], mhz[mhz.size() / 2],
                     attr.numRegs, attr.localSizeBytes, static_cast<int>(sms.size()), 1);
        }
    }
}

__global__ void mshr_merge_kernel(const U32* __restrict__ buf, size_t base_line,
                                  bool same_sector, int rounds, ChaseResult* out, U32* sink) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const U32 sm = sm_id();
    U32 acc = 0;

    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();

    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        const size_t line = base_line + static_cast<size_t>(r) * 32ULL + (same_sector ? 0ULL : static_cast<size_t>(warp));
        const U32* ptr = buf + line * 32ULL + (same_sector ? 0 : lane * 0);
        U32 v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
        acc += v;
        __syncthreads();
    }

    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();

    if (threadIdx.x == 0) {
        out[0] = ChaseResult{c1 - c0, ns1 - ns0, sm, acc};
    }
    sink[threadIdx.x] = acc;
}

void run_mshr_merge(const char* cid, bool same_sector, int warps,
                    U32* d_buf, const uint4* d_flush, U32* d_sink, ChaseResult* d_out) {
    const int rounds = 32;
    fill_const_u32<<<kExpectedSMs * 4, 256>>>(d_buf, (256ULL * kMiB) / sizeof(U32), 1u);
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, mshr_merge_kernel));

    std::vector<ChaseResult> h_out(1);
    std::vector<U32> h_sink(warps * 32);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        flush_l2_kernel<<<kExpectedSMs, 256>>>(d_flush, (128ULL * kMiB) / sizeof(uint4), d_sink);
        const size_t base_line = static_cast<size_t>((rep + kWarmups) * rounds) * 32ULL;
        mshr_merge_kernel<<<1, warps * 32>>>(d_buf, base_line, same_sector, rounds, d_out, d_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, sizeof(ChaseResult), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sink.data(), d_sink, h_sink.size() * sizeof(U32), cudaMemcpyDeviceToHost));
        for (U32 v : h_sink) {
            if (v != static_cast<U32>(rounds)) {
                std::fprintf(stderr, "MSHR merge validation failed in %s got=%u exp=%d\n", cid, v, rounds);
                std::exit(6);
            }
        }
        if (rep >= 0) {
            const double cyc = static_cast<double>(h_out[0].cycles) / rounds;
            const double mhz = 1000.0 * static_cast<double>(h_out[0].cycles) / static_cast<double>(h_out[0].ns);
            emit_row(cid, "l2_mshr_merge", rep, "cycles_per_round", "cycles",
                     cyc, mhz, attr.numRegs, attr.localSizeBytes, 1, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// M6: Co-running compute + memory grids (held-out controls)
// ---------------------------------------------------------------------------
__global__ void corun_ffma_grid_kernel(int rounds, float* sink) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[i & 3]));
        }
    }
    sink[tid] = f[0] + f[1] + f[2] + f[3];
}

__global__ void corun_hmma_grid_kernel(int rounds, float* sink) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float d[4][4] = {};
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
                : "+f"(d[i & 3][0]), "+f"(d[i & 3][1]), "+f"(d[i & 3][2]), "+f"(d[i & 3][3])
                : "r"(0x3f803f80u));
        }
    }
    sink[tid] = d[0][0] + d[1][0] + d[2][0] + d[3][0];
}

__global__ void corun_intra_cta_kernel(const uint4* __restrict__ src, size_t n_vec,
                                       int mem_warps, int comp_warps, int comp_rounds,
                                       U32* u_sink, float* f_sink) {
    const int warp = threadIdx.x / 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (warp < mem_warps) {
        const size_t w_tid = static_cast<size_t>(blockIdx.x) * mem_warps * 32 + threadIdx.x;
        const size_t w_stride = static_cast<size_t>(gridDim.x) * mem_warps * 32;
        U32 acc = 0;
        for (size_t i = w_tid; i < n_vec; i += w_stride) {
            uint4 v;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src + i)
                         : "memory");
            acc += v.x + v.y + v.z + v.w;
        }
        u_sink[tid] = acc;
    } else if (warp < mem_warps + comp_warps) {
        float f[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        #pragma unroll 1
        for (int r = 0; r < comp_rounds; ++r) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) {
                asm volatile("fma.rn.f32 %0, %0, 0f3f800000, 0f3f800000;" : "+f"(f[i & 3]));
            }
        }
        f_sink[tid] = f[0] + f[1] + f[2] + f[3];
    }
}

void run_corun_streams(const char* cid, int mode, size_t mem_mib, int ctas, bool use_hmma,
                       U32* d_src, U32* d_u_sink, float* d_f_sink,
                       cudaStream_t s_mem, cudaStream_t s_comp, U64* d_clock) {
    // mode: 0 = solo mem, 1 = solo compute, 2 = concurrent mem + compute
    const int threads = 256;
    const size_t n_vec = (mem_mib * kMiB) / sizeof(uint4);
    const int mem_rounds = (mem_mib == 16) ? 16 : 1;
    const int comp_rounds = 4096;

    fill_const_u32<<<kExpectedSMs * 4, 256, 0, s_mem>>>(d_src, (mem_mib * kMiB) / sizeof(U32), 1u);
    CHECK_CUDA(cudaStreamSynchronize(s_mem));

    cudaEvent_t a_m = nullptr, b_m = nullptr, a_c = nullptr, b_c = nullptr;
    CHECK_CUDA(cudaEventCreate(&a_m));
    CHECK_CUDA(cudaEventCreate(&b_m));
    CHECK_CUDA(cudaEventCreate(&a_c));
    CHECK_CUDA(cudaEventCreate(&b_c));

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        if (mode != 1 && mem_mib > 96) {
            flush_l2_kernel<<<kExpectedSMs, 256, 0, s_mem>>>(
                reinterpret_cast<const uint4*>(d_src), (128ULL * kMiB) / sizeof(uint4), d_u_sink);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const double mhz = sample_core_mhz(d_clock, 200000ULL);

        if (mode == 0 || mode == 2) {
            CHECK_CUDA(cudaEventRecord(a_m, s_mem));
            read_cg_u4_kernel<<<ctas, threads, 0, s_mem>>>(
                reinterpret_cast<const uint4*>(d_src), n_vec, mem_rounds, d_u_sink);
            CHECK_CUDA(cudaEventRecord(b_m, s_mem));
        }
        if (mode == 1 || mode == 2) {
            CHECK_CUDA(cudaEventRecord(a_c, s_comp));
            if (use_hmma) {
                corun_hmma_grid_kernel<<<ctas, threads, 0, s_comp>>>(comp_rounds, d_f_sink);
            } else {
                corun_ffma_grid_kernel<<<ctas, threads, 0, s_comp>>>(comp_rounds, d_f_sink);
            }
            CHECK_CUDA(cudaEventRecord(b_c, s_comp));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        float ms_mem = 0.0f, ms_comp = 0.0f;
        if (mode == 0 || mode == 2) CHECK_CUDA(cudaEventElapsedTime(&ms_mem, a_m, b_m));
        if (mode == 1 || mode == 2) CHECK_CUDA(cudaEventElapsedTime(&ms_comp, a_c, b_c));

        const double primary_us = (mode == 1)
                                      ? static_cast<double>(ms_comp) * 1000.0
                                      : (mode == 0 ? static_cast<double>(ms_mem) * 1000.0
                                                   : std::max(static_cast<double>(ms_mem), static_cast<double>(ms_comp)) * 1000.0);
        if (rep >= 0) {
            emit_row(cid, "corun_compute_memory", rep, "elapsed_us", "us",
                     primary_us, mhz, 0, 0, std::min(ctas, kExpectedSMs), 1);
            if (mode == 2) {
                emit_row(cid, "corun_compute_memory", rep, "mem_stream_us", "us",
                         static_cast<double>(ms_mem) * 1000.0, mhz, 0, 0, std::min(ctas, kExpectedSMs), 1);
                emit_row(cid, "corun_compute_memory", rep, "compute_stream_us", "us",
                         static_cast<double>(ms_comp) * 1000.0, mhz, 0, 0, std::min(ctas, kExpectedSMs), 1);
            }
        }
    }
    CHECK_CUDA(cudaEventDestroy(b_c));
    CHECK_CUDA(cudaEventDestroy(a_c));
    CHECK_CUDA(cudaEventDestroy(b_m));
    CHECK_CUDA(cudaEventDestroy(a_m));
}

void run_corun_intra(const char* cid, int mem_warps, int comp_warps, size_t mem_mib,
                     U32* d_src, U32* d_u_sink, float* d_f_sink, cudaStream_t stream, U64* d_clock) {
    const int ctas = kExpectedSMs;
    const int threads = (mem_warps + comp_warps) * 32;
    const size_t n_vec = (mem_mib * kMiB) / sizeof(uint4);
    const int comp_rounds = 4096;

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, corun_intra_cta_kernel));
    cudaEvent_t a = nullptr, b = nullptr;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        flush_l2_kernel<<<kExpectedSMs, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_src), (128ULL * kMiB) / sizeof(uint4), d_u_sink);
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 200000ULL);
        CHECK_CUDA(cudaEventRecord(a, stream));
        corun_intra_cta_kernel<<<ctas, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_src), n_vec, mem_warps, comp_warps, comp_rounds,
            d_u_sink, d_f_sink);
        CHECK_CUDA(cudaEventRecord(b, stream));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpy(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost));
        const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
        if (rep >= 0) {
            emit_row(cid, "corun_compute_memory", rep, "elapsed_us", "us",
                     static_cast<double>(ms) * 1000.0, mhz,
                     attr.numRegs, attr.localSizeBytes, kExpectedSMs, 1);
        }
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(a));
}

}  // namespace

int main() {
    require_rtx5090();

    cudaStream_t stream = nullptr, s_mem = nullptr, s_comp = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_mem, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_comp, cudaStreamNonBlocking));

    constexpr size_t kBufABytes = 768ULL * kMiB;
    constexpr size_t kBufBBytes = 768ULL * kMiB;
    constexpr size_t kFlushBytes = 128ULL * kMiB;
    U32 *d_a = nullptr, *d_b = nullptr, *d_flush = nullptr;
    U32 *d_bad = nullptr, *d_starts = nullptr, *d_sink = nullptr;
    float* d_f_sink = nullptr;
    ChaseResult* d_chase = nullptr;
    U64* d_clock = nullptr;

    CHECK_CUDA(cudaMalloc(&d_a, kBufABytes));
    CHECK_CUDA(cudaMalloc(&d_b, kBufBBytes));
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushBytes));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_starts, static_cast<size_t>(kExpectedSMs) * 32 * 8 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_sink, static_cast<size_t>(kExpectedSMs) * 16 * 1024 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_f_sink, static_cast<size_t>(kExpectedSMs) * 1024 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_chase, static_cast<size_t>(kExpectedSMs) * sizeof(ChaseResult)));
    CHECK_CUDA(cudaMalloc(&d_clock, 2 * sizeof(U64)));

    fill_const_u32<<<kExpectedSMs * 4, 256>>>(d_flush, kFlushBytes / sizeof(U32), 7u);
    CHECK_CUDA(cudaDeviceSynchronize());

    print_csv_header();

    // M1: Unloaded pointer-chase footprints
    for (int kib : {64, 512, 2048, 4096, 16384, 32768, 49152, 65536, 81920,
                    131072, 196608, 262144, 393216, 524288}) {
        const size_t n_lines = (static_cast<size_t>(kib) * kKiB) / 128ULL;
        std::vector<U32> host_ring, order;
        build_chase_ring(host_ring, n_lines, 8621u + static_cast<U32>(kib), order);
        CHECK_CUDA(cudaMemcpy(d_a, host_ring.data(), host_ring.size() * sizeof(U32), cudaMemcpyHostToDevice));
        char cid[64];
        std::snprintf(cid, sizeof(cid), "chase_kib%d_b1_w1_d1", kib);
        run_chase_config<1>(cid, "ptr_chase_unloaded", "cycles_per_load",
                            d_a, reinterpret_cast<const uint4*>(d_flush), d_sink,
                            host_ring, order, n_lines, 1, 1, 2048, kib > 98304,
                            d_starts, d_chase);
    }

    // M1: Loaded pointer-chase (16 MiB L2 and 512 MiB DRAM, plus held-out 32/256 MiB)
    for (int mib : {16, 512}) {
        const size_t n_lines = (static_cast<size_t>(mib) * kMiB) / 128ULL;
        std::vector<U32> host_ring, order;
        build_chase_ring(host_ring, n_lines, 9911u + static_cast<U32>(mib), order);
        CHECK_CUDA(cudaMemcpy(d_a, host_ring.data(), host_ring.size() * sizeof(U32), cudaMemcpyHostToDevice));
        for (int w : {1, 8, 32}) {
            for (int d : {1, 2, 4, 8}) {
                char cid[64];
                std::snprintf(cid, sizeof(cid), "chase_mib%d_b1_w%d_d%d", mib, w, d);
                if (d == 1) run_chase_config<1>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, 1, w, 512, mib > 96, d_starts, d_chase);
                else if (d == 2) run_chase_config<2>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, 1, w, 512, mib > 96, d_starts, d_chase);
                else if (d == 4) run_chase_config<4>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, 1, w, 512, mib > 96, d_starts, d_chase);
                else run_chase_config<8>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, 1, w, 512, mib > 96, d_starts, d_chase);
            }
        }
        for (int w : {1, 4, 8, 16}) {
            for (int d : {1, 2, 4, 8}) {
                char cid[64];
                std::snprintf(cid, sizeof(cid), "chase_mib%d_b170_w%d_d%d", mib, w, d);
                if (d == 1) run_chase_config<1>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, kExpectedSMs, w, 512, mib > 96, d_starts, d_chase);
                else if (d == 2) run_chase_config<2>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, kExpectedSMs, w, 512, mib > 96, d_starts, d_chase);
                else if (d == 4) run_chase_config<4>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, kExpectedSMs, w, 512, mib > 96, d_starts, d_chase);
                else run_chase_config<8>(cid, "ptr_chase_loaded", "cycles_per_step", d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, host_ring, order, n_lines, kExpectedSMs, w, 512, mib > 96, d_starts, d_chase);
            }
        }
    }
    for (int mib : {32, 256}) {
        const size_t n_lines = (static_cast<size_t>(mib) * kMiB) / 128ULL;
        std::vector<U32> host_ring, order;
        build_chase_ring(host_ring, n_lines, 9911u + static_cast<U32>(mib), order);
        CHECK_CUDA(cudaMemcpy(d_a, host_ring.data(), host_ring.size() * sizeof(U32), cudaMemcpyHostToDevice));
        char cid[64];
        std::snprintf(cid, sizeof(cid), "chase_mib%d_b170_w8_d4", mib);
        run_chase_config<4>(cid, "ptr_chase_loaded", "cycles_per_step",
                            d_a, reinterpret_cast<const uint4*>(d_flush), d_sink,
                            host_ring, order, n_lines, kExpectedSMs, 8, 512, mib > 96,
                            d_starts, d_chase);
    }

    // M2: cudaMemcpyDeviceToDevice & copy kernels
    for (size_t mib : {16ULL, 32ULL, 64ULL, 256ULL, 384ULL, 512ULL, 768ULL}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "memcpy_d2d_mib%zu", mib);
        run_memcpy_d2d(cid, mib, d_a, d_b, d_bad, stream, d_clock);
        std::snprintf(cid, sizeof(cid), "copy_u4_mib%zu_c170_w8", mib);
        run_copy_kernel<uint4>(cid, "copy_kernel", mib, kExpectedSMs, 8, d_a, d_b, d_bad, stream, d_clock);
        if (mib == 16 || mib == 256 || mib == 512) {
            std::snprintf(cid, sizeof(cid), "copy_u1_mib%zu_c170_w8", mib);
            run_copy_kernel<U32>(cid, "copy_kernel", mib, kExpectedSMs, 8, d_a, d_b, d_bad, stream, d_clock);
        }
        if (mib == 16 || mib == 256 || mib == 384) {
            std::snprintf(cid, sizeof(cid), "copy_u2_mib%zu_c170_w8", mib);
            run_copy_kernel<uint2>(cid, "copy_kernel", mib, kExpectedSMs, 8, d_a, d_b, d_bad, stream, d_clock);
        }
    }
    for (int ctas : {34, 85, 340, 680, 1360}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "copy_u4_mib256_c%d_w8", ctas);
        run_copy_kernel<uint4>(cid, "copy_geometry", 256, ctas, 8, d_a, d_b, d_bad, stream, d_clock);
    }
    for (int w : {1, 2, 4, 16, 32}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "copy_u4_mib256_c170_w%d", w);
        run_copy_kernel<uint4>(cid, "copy_geometry", 256, kExpectedSMs, w, d_a, d_b, d_bad, stream, d_clock);
    }

    // M2: Read-only .cg stream
    for (size_t mib : {16ULL, 512ULL}) {
        const int rounds = (mib == 16) ? 16 : 1;
        for (int ctas : {170, 340}) {
            for (int w : {4, 8, 16}) {
                char cid[64];
                std::snprintf(cid, sizeof(cid), "read_cg_mib%zu_c%d_w%d", mib, ctas, w);
                run_read_stream(cid, mib, ctas, w, rounds, d_a, d_sink, stream, d_clock);
            }
        }
    }

    // M3: Stride & permutation sweeps at fixed useful bytes
    for (size_t useful_mib : {16ULL, 128ULL}) {
        const size_t buf_bytes = (useful_mib <= 96) ? (64ULL * kMiB) : (512ULL * kMiB);
        for (U32 stride : {4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 4096u}) {
            char cid[64];
            std::snprintf(cid, sizeof(cid), "stride_stride_%u_mib%zu", stride, useful_mib);
            run_stride_perm(cid, useful_mib, stride, false, d_a, buf_bytes, d_sink, stream, d_clock);
        }
        char cid[64];
        std::snprintf(cid, sizeof(cid), "stride_perm_mib%zu", useful_mib);
        run_stride_perm(cid, useful_mib, 4u, true, d_a, buf_bytes, d_sink, stream, d_clock);
    }
    for (U32 stride : {4u, 32u, 128u}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "stride_stride_%u_mib32", stride);
        run_stride_perm(cid, 32ULL, stride, false, d_a, 64ULL * kMiB, d_sink, stream, d_clock);
    }
    run_stride_perm("stride_perm_mib32", 32ULL, 4u, true, d_a, 64ULL * kMiB, d_sink, stream, d_clock);

    // M4: Store-heavy write-back & dirty-evict contrast
    run_store_stream<0, 4>("store_cg_u4_mib16_c170_w8", 16, kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<1, 4>("store_wb_u4_mib16_c170_w8", 16, kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<0, 4>("store_cg_u4_mib256_c170_w8", 256, kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<1, 4>("store_wb_u4_mib256_c170_w8", 256, kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<0, 1>("store_cg_u1_mib256_c340_w8", 256, 2 * kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<1, 4>("store_wb_u4_mib512_c340_w8", 512, 2 * kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<1, 4>("store_wb_u4_mib384_c680_w8", 384, 4 * kExpectedSMs, 8, d_b, d_bad, stream, d_clock);
    run_store_stream<1, 4>("store_wb_u4_mib16_c170_w16", 16, kExpectedSMs, 16, d_b, d_bad, stream, d_clock);

    run_dirty_evict_contrast("writeback_dirty0_read128", 0, 128, d_b, d_a, d_flush, d_sink, stream, d_clock);
    run_dirty_evict_contrast("writeback_dirty64_read128", 64, 128, d_b, d_a, d_flush, d_sink, stream, d_clock);
    run_dirty_evict_contrast("writeback_dirty96_read128", 96, 128, d_b, d_a, d_flush, d_sink, stream, d_clock);

    // M5: L2 partition conflict (xor7 vs linear) and MSHR merge
    for (const char* pat : {"spread_all", "linear_p0", "xor7_p0", "xor7_p3",
                            "xor7_p0_s0_16ways", "xor7_p0_s0_24ways", "xor7_p0_s0_32ways"}) {
        std::string cid = std::string("l2hash_") + pat;
        run_l2_hash_pattern(cid.c_str(), pat, d_a, 256ULL * kMiB, d_starts, d_chase, d_sink);
    }
    for (int w : {1, 2, 4, 8, 12, 16, 24, 32}) {
        char cid[64];
        std::snprintf(cid, sizeof(cid), "merge_same_sector_w%d", w);
        run_mshr_merge(cid, true, w, d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, d_chase);
        std::snprintf(cid, sizeof(cid), "merge_distinct_sectors_w%d", w);
        run_mshr_merge(cid, false, w, d_a, reinterpret_cast<const uint4*>(d_flush), d_sink, d_chase);
    }

    // M6: Co-running compute + memory grids (held_out)
    run_corun_streams("corun_stream_mem256_solo_c85", 0, 256, 85, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_ffma_solo_c85", 1, 256, 85, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem256_ffma_c85", 2, 256, 85, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem256_solo_c170", 0, 256, 170, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_ffma_solo_c170", 1, 256, 170, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem256_ffma_c170", 2, 256, 170, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_hmma_solo_c85", 1, 256, 85, true, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem256_hmma_c85", 2, 256, 85, true, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem16_solo_c170", 0, 16, 170, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_streams("corun_stream_mem16_ffma_c170", 2, 16, 170, false, d_a, d_sink, d_f_sink, s_mem, s_comp, d_clock);
    run_corun_intra("corun_intrasha_mem256_solo", 4, 0, 256, d_a, d_sink, d_f_sink, stream, d_clock);
    run_corun_intra("corun_intrasha_mem256_ffma", 4, 4, 256, d_a, d_sink, d_f_sink, stream, d_clock);

    CHECK_CUDA(cudaFree(d_clock));
    CHECK_CUDA(cudaFree(d_chase));
    CHECK_CUDA(cudaFree(d_f_sink));
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_starts));
    CHECK_CUDA(cudaFree(d_bad));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaStreamDestroy(s_comp));
    CHECK_CUDA(cudaStreamDestroy(s_mem));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
