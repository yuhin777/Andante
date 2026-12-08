// Development only. One CTA per SM, two disjoint groups of equally many warps.
// Build with nvcc -std=c++17 -O3 -arch=sm_120.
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
constexpr U sms = 170, reserve = 52 * 1024, max_words = 256 * 1024 * 1024 / 4;
struct Stamp { Tick begin, end; U sm; };
struct Case { U tile, warps, mib; bool scatter; };
struct Buffers { float *input, *sums; Stamp *stamps; };

__global__ void initialize(float *p) {
    for (U i = blockIdx.x * blockDim.x + threadIdx.x; i < 2 * max_words;
         i += blockDim.x * gridDim.x)
        p[i] = float(1 + (i & 7));
}

__device__ __forceinline__ Tick now_ns() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

template<int D, int I>
__global__ __launch_bounds__(512, 1) void sweep(Buffers buf, Case c, U competitor) {
    const U lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const bool aux = warp >= c.warps;
    const U j = blockIdx.x * c.warps + warp - (aux ? c.warps : 0);
    const U n = c.mib << 18;
    const bool compute = aux && competitor == 1;
    const float *input = buf.input + (aux ? max_words : 0);
    float acc[4] = {};
    U sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    __syncthreads();
    Tick begin = now_ns();
    if (!aux || competitor) {
        for (U base = j * D * c.tile; base < n; base += sms * c.warps * D * c.tile) {
            for (U offset = 0; offset < c.tile; offset += 32) {
                if (offset + lane >= c.tile) continue;
                if (compute) {
                    #pragma unroll
                    for (int d = 0; d < D; ++d) {
                        if (base + d * c.tile >= n) continue;
                        #pragma unroll
                        for (int q = 0; q < 64; ++q)
                            asm volatile("fma.rn.f32 %0, 0f3f800000, 0f3f800000, %0;"
                                         : "+f"(acc[q & 3]));
                    }
                } else {
                    float v[D];
                    #pragma unroll
                    for (int d = 0; d < D; ++d) {
                        U i = base + d * c.tile + offset + lane;
                        if (!aux && c.scatter) i = (i * 2654435761u + 1013904223u) & (n - 1);
                        // Every development array is a multiple of D * tile.
                        asm volatile("ld.global.cg.f32 %0, [%1];"
                                     : "=f"(v[d]) : "l"(input + i) : "memory");
                    }
                    #pragma unroll
                    for (int d = 0; d < D; ++d) {
                        #pragma unroll
                        for (int q = 0; q < I; ++q)
                            if (!aux || q == 0)
                                asm volatile("fma.rn.f32 %0, %1, 0f3f800000, %0;"
                                             : "+f"(acc[d]) : "f"(v[d]));
                    }
                }
            }
            __syncwarp();
        }
    }
    const U tid = blockIdx.x * blockDim.x + threadIdx.x;
    buf.sums[tid] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    __syncwarp();
    Tick end = now_ns();
    if (!lane) buf.stamps[tid / 32] = Stamp{begin, end, sm};
}

template<int D, int I>
void run(Buffers buf, Case c) {
    const U total = c.mib << 18, threads = 64 * c.warps;
    if (total % (D * c.tile)) exit(3);
    CHECK(cudaFuncSetAttribute(sweep<D,I>, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr, sweep<D,I>));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, sweep<D,I>, threads, reserve));
    if (active != 1 || attr.localSizeBytes) {
        fprintf(stderr, "unexpected occupancy or local allocation: %d %zu\n", active, attr.localSizeBytes);
        exit(4);
    }
    std::vector<float> sums(sms * threads);
    std::vector<Stamp> stamps(sms * threads / 32);
    const char *names[] = {"none", "compute", "memory"};
    const U groups = total / (D * c.tile);
    for (int rep = -2; rep < 9; ++rep) {
        for (int arm = 0; arm < 3; ++arm) {
            const U kind = (arm + rep + 3) % 3;
            sweep<D,I><<<sms,threads,reserve>>>(buf, c, kind);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(sums.data(), buf.sums, sums.size()*sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(stamps.data(), buf.stamps, stamps.size()*sizeof(Stamp), cudaMemcpyDeviceToHost));
            Tick begin[2] = {~0ull, ~0ull}, end[2] = {};
            std::set<U> seen;
            U overlap = 0;
            Tick words[2] = {};
            for (U block = 0; block < sms; ++block) {
                U home = stamps[block * 2 * c.warps].sm;
                seen.insert(home);
                Tick a[2] = {~0ull, ~0ull}, b[2] = {};
                for (U warp = 0; warp < 2 * c.warps; ++warp) {
                    const U aux = warp >= c.warps;
                    const U index = block * 2 * c.warps + warp;
                    Stamp s = stamps[index];
                    if (s.sm != home || s.end < s.begin) exit(5);
                    a[aux] = std::min(a[aux], s.begin);
                    b[aux] = std::max(b[aux], s.end);
                    const U j = block * c.warps + warp % c.warps, nw = sms * c.warps;
                    const U steps = (groups / nw + (j < groups % nw)) * D * ((c.tile + 31) / 32);
                    for (U lane = 0; lane < 32; ++lane) {
                        U count = lane < c.tile && (!aux || kind) ? steps : 0;
                        U sample = 1 + ((lane + (!aux && c.scatter ? 7 : 0)) & 7);
                        U expected = count * (aux ? (kind == 1 ? 64 : sample) : sample * I);
                        if (sums[32 * index + lane] != float(expected)) {
                            fprintf(stderr, "bad sum %u %u %.9g expected %u\n", index, lane,
                                    sums[32 * index + lane], expected);
                            exit(6);
                        }
                        words[aux] += count;
                    }
                }
                overlap += std::max(a[0], a[1]) < std::min(b[0], b[1]);
                for (int k = 0; k < 2; ++k) {
                    begin[k] = std::min(begin[k], a[k]);
                    end[k] = std::max(end[k], b[k]);
                }
            }
            if (seen.size() != sms || words[0] != total || words[1] != (kind ? total : 0)
                || (kind && overlap != sms) || end[0] <= begin[0]) {
                fprintf(stderr, "placements=%zu overlap=%u words=%llu,%llu\n",
                        seen.size(), overlap, words[0], words[1]);
                exit(7);
            }
            if (rep >= 0)
                printf("%u,%d,%u,%s,%s,%d,%u,%d,%.3f,%.3f,%u,%u,%u,%u,%u,%u,%u,%d,1\n",
                       c.tile, D, c.warps, c.scatter ? "random" : "contiguous", names[kind],
                       I, c.mib, rep, (end[0]-begin[0])/1000., kind ? (end[1]-begin[1])/1000. : 0.,
                       total, kind == 2 ? total : 0, c.scatter ? total : total/8,
                       kind == 2 ? total/8 : 0, total*I, kind == 1 ? 64u : (kind ? 1u : 0u),
                       kind ? overlap : 0, attr.numRegs);
        }
    }
}

int main() {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, 0));
    fprintf(stderr, "device=%s SMs=%d l2_bytes=%d\n", p.name, p.multiProcessorCount, p.l2CacheSize);
    if (strcmp(p.name, "NVIDIA GeForce RTX 5090") || p.multiProcessorCount != sms ||
        p.major != 12 || p.minor || p.l2CacheSize != (96 << 20)) return 8;
    Buffers buf{};
    CHECK(cudaMalloc(&buf.input, 2ull * max_words * sizeof(float)));
    CHECK(cudaMalloc(&buf.sums, sms * 512 * sizeof(float)));
    CHECK(cudaMalloc(&buf.stamps, sms * 16 * sizeof(Stamp)));
    initialize<<<sms*8,256>>>(buf.input);
    CHECK(cudaDeviceSynchronize());
    puts("tile,depth,warps,locality,competitor,intensity,working_set_mib,rep,elapsed_us,aux_us,"
         "words,aux_loads,sectors,aux_sectors,ffma,aux_ffma_per_word,overlap_sms,registers,validated");
    for (U m : {16u, 256u})
        for (U t : {16u, 64u, 128u})
            for (U w : {4u, 8u})
                for (bool scatter : {false, true}) {
                    Case c{t, w, m, scatter};
                    run<1,1>(buf,c); run<1,8>(buf,c);
                    run<2,1>(buf,c); run<2,8>(buf,c);
                    run<4,1>(buf,c); run<4,8>(buf,c);
                    fflush(stdout);
                }
    CHECK(cudaDeviceSynchronize());
    fprintf(stderr, "PASS 432 development controls, 9 repetitions, per-lane sums and co-residency\n");
}
