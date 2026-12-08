// Independent uncontended stream. No operator inputs or development controls.
// nvcc -O3 -std=c++17 -arch=sm_120 probes/dependency.cu -o dependency
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

using U = unsigned;
using Tick = unsigned long long;
constexpr U sms = 170, reserve = 52 * 1024, short_run = 1536, long_run = 24576;
struct Result { Tick cycles, ns; U sm; float sum; };

__device__ __forceinline__ Tick now() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

__global__ void initialize(float *p) {
    for (U i = blockIdx.x * blockDim.x + threadIdx.x; i < long_run * sms * 32;
         i += blockDim.x * gridDim.x)
        p[i] = float(1 + (i & 31) + ((i >> 5) & 7));
}

// Only the loop boundaries vary across group sizes. All lanes perform the
// same work, in the same order, on the same input words. Keep the runtime
// induction and the floating-point recurrence in the register-only arm.
template<bool load>
__global__ void stream(const float *p, Result *out, U steps, U span) {
    U lane = threadIdx.x, id = blockIdx.x * 32 + lane, sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    float sum = 0;
    __syncthreads();
    Tick begin = now(), start = clock64();
    #pragma unroll 1
    for (U base = 0; base < steps; base += span) {
        #pragma unroll 1
        for (U j = 0; j < span; ++j) {
            U i = (base + j) * (sms * 32) + id;
            float v;
            if constexpr (load) {
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p + i) : "memory");
            } else {
                asm volatile("mov.f32 %0, %1;" : "=f"(v) : "f"(float(1 + lane + ((i >> 5) & 7))));
            }
            asm volatile("fma.rn.f32 %0, %1, 0f3f800000, %0;" : "+f"(sum) : "f"(v));
        }
        __syncwarp();
    }
    Tick cycles = clock64() - start, ns = now() - begin;
    out[id] = {cycles, ns, sm, sum};
}

template<bool load>
void run(float *p, Result *out, U steps) {
    CHECK(cudaFuncSetAttribute(stream<load>, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr, stream<load>));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, stream<load>, 32, reserve));
    if (active != 1 || attr.localSizeBytes) exit(4);
    std::vector<Result> rows(sms * 32);
    constexpr U spans[] = {1, 3, 6};
    for (int rep = -3; rep < 13; ++rep) {
        for (int arm = 0; arm < 3; ++arm) {
            U span = spans[(arm + rep + 3) % 3];
            stream<load><<<sms, 32, reserve>>>(p, out, steps, span);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(rows.data(), out, rows.size()*sizeof(Result), cudaMemcpyDeviceToHost));
            std::set<U> seen;
            std::vector<Tick> times;
            std::vector<double> clocks;
            for (U b = 0; b < sms; ++b) {
                auto s = rows[b*32];
                if (!s.cycles || !s.ns || !seen.insert(s.sm).second) exit(5);
                times.push_back(s.cycles);
                clocks.push_back(1000. * s.cycles / s.ns);
                // 170 mod 8 = 2. Every four steps the upper term visits
                // 0,2,4,6 (even block) or 1,3,5,7 (odd block) exactly once.
                for (U lane = 0; lane < 32; ++lane) {
                    auto r = rows[b*32 + lane];
                    if (r.sm != s.sm || r.sum != float(steps * (4 + lane + (b & 1)))) exit(6);
                }
            }
            std::sort(times.begin(), times.end());
            std::sort(clocks.begin(), clocks.end());
            if (rep >= 0)
                printf("%s,%u,%u,%d,%llu,%llu,%.5f,%d,%zu,1\n",
                       load ? "cg" : "register", steps, span, rep, times[sms/2], times.back(),
                       clocks[sms/2], attr.numRegs, seen.size());
        }
    }
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "device=%s SMs=%d l2_bytes=%d\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize);
    if (strcmp(prop.name, "NVIDIA GeForce RTX 5090") || prop.multiProcessorCount != sms ||
        prop.major != 12 || prop.minor || prop.l2CacheSize != (96 << 20)) return 3;
    float *p;
    Result *out;
    CHECK(cudaMalloc(&p, long_run * sms * 32 * sizeof(float)));
    CHECK(cudaMalloc(&out, sms * 32 * sizeof(Result)));
    initialize<<<sms * 8, 256>>>(p);
    CHECK(cudaDeviceSynchronize());
    puts("arm,steps,span,rep,median_cycles,max_cycles,mhz,registers,sms,validated");
    run<false>(p, out, short_run);
    run<true>(p, out, short_run);
    run<true>(p, out, long_run);
    CHECK(cudaDeviceSynchronize());
    fprintf(stderr, "PASS single-warp stream, all lane sums and SM placements\n");
}
