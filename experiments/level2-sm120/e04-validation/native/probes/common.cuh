// Shared helpers for Stage 1 RTX 5090 (SM120) service and memory probes.
// Reused device-guard, %globaltimer, %smid, and clock-ratio idioms from:
//   - workspace/sm120-analytical/model/sm120-analytical/probes/independent.cu (rev cfe35f5)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/dependency.cu (rev cfe35f5)
//   - experiments/level2-sm120/hybrid/copy/probe.cu (rev c4e36a7)

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__,             \
                         cudaGetErrorName(err__), cudaGetErrorString(err__));                        \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

namespace sm120_probe {

using U32 = unsigned int;
using U64 = unsigned long long;

constexpr int kExpectedSMs = 170;
constexpr int kL2Bytes = 96 << 20;
constexpr int kSmemReserve52K = 52 * 1024;
constexpr int kSmemReserve40K = 40 * 1024;

__device__ __forceinline__ U64 global_timer_ns() {
    U64 ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

__device__ __forceinline__ U32 sm_id() {
    U32 sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm;
}

// Reused from independent.cu (rev cfe35f5): measure core cycles vs %globaltimer ns.
__global__ void clock_ratio_kernel(U64* out, U64 wait_ns) {
    U64 t0, t1;
    U64 c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < wait_ns);
    out[0] = clock64() - c0;
    out[1] = t1 - t0;
}

inline double sample_core_mhz(U64* d_scratch, U64 wait_ns = 1000000ULL) {
    clock_ratio_kernel<<<1, 1>>>(d_scratch, wait_ns);
    CHECK_CUDA(cudaGetLastError());
    U64 host[2] = {0, 0};
    CHECK_CUDA(cudaMemcpy(host, d_scratch, sizeof(host), cudaMemcpyDeviceToHost));
    if (host[1] == 0) {
        return 0.0;
    }
    return 1000.0 * static_cast<double>(host[0]) / static_cast<double>(host[1]);
}

inline cudaDeviceProp require_rtx5090() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (std::strcmp(prop.name, "NVIDIA GeForce RTX 5090") != 0 ||
        prop.major != 12 || prop.minor != 0 ||
        prop.multiProcessorCount != kExpectedSMs ||
        prop.l2CacheSize != kL2Bytes) {
        std::fprintf(stderr,
                     "Expected NVIDIA GeForce RTX 5090 (SM12.0, 170 SMs, 96 MiB L2), got %s "
                     "(SM%d.%d, %d SMs, %d L2)\n",
                     prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize);
        std::exit(3);
    }
    return prop;
}

inline void print_csv_header() {
    std::puts("config_id,subprobe,rep,metric,unit,value,aux_mhz,registers,local_bytes,distinct_sms,validated");
}

inline void emit_row(const char* config_id, const char* subprobe, int rep,
                     const char* metric, const char* unit, double value,
                     double aux_mhz, int registers, size_t local_bytes,
                     int distinct_sms, int validated) {
    std::printf("%s,%s,%d,%s,%s,%.12g,%.6f,%d,%zu,%d,%d\n",
                config_id, subprobe, rep, metric, unit, value, aux_mhz,
                registers, local_bytes, distinct_sms, validated);
}

}  // namespace sm120_probe
