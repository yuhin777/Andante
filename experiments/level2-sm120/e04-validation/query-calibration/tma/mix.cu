// One CTA per launch. Four warp leaders issue bulk copies, eight full warps load.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr unsigned producers = 4, readers = 8, warps = producers + readers;
constexpr unsigned threads = warps * 32, slots = 4, words = 448 / 4;
constexpr unsigned landing_words = producers * slots * words;
constexpr unsigned sites = 8, read_words = readers * sites * 32;
enum Mode { copy = 0, load, mixed, serial };
constexpr const char* names[] = {"copy", "load", "mixed", "serial"};

struct Window {
    unsigned long long begin, first, penultimate, end;
};
struct Result {
    Window times[warps];
    unsigned sums[threads], payload[landing_words];
};

__device__ __forceinline__ unsigned long long stamp() {
    unsigned long long stamp;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(stamp) :: "memory");
    return stamp;
}

// Force the consumer clock to follow the previously issued loads and their uses.
__device__ __forceinline__ unsigned long long load_stamp(unsigned sum) {
    unsigned long long stamp;
    asm volatile("{ .reg .pred valid; setp.ne.u32 valid,%1,0; mov.u64 %0,0;"
                 " @valid mov.u64 %0,%%clock64; }" : "=l"(stamp) : "r"(sum) : "memory");
    return stamp;
}

__device__ __forceinline__ void copy_group(unsigned* dst, const unsigned* src,
                                          unsigned bar, unsigned parity) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "n"(slots * words * sizeof(unsigned)) : "memory");
#pragma unroll
    for (unsigned j = 0; j < slots; ++j) {
        unsigned dest = __cvta_generic_to_shared(dst + words * j);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1], 448, [%2];"
                     :: "r"(dest), "l"(src + words * j), "r"(bar) : "memory");
    }
    asm volatile("{ .reg .pred done; WAIT: mbarrier.try_wait.parity.shared::cta.b64"
                 " done, [%0], %1; @!done bra.uni WAIT; }"
                 :: "r"(bar), "r"(parity) : "memory");
}

__global__ void probe(const unsigned* src, Result* out, Mode mode, unsigned groups,
                      unsigned loads) {
    __shared__ __align__(128) unsigned landing[landing_words];
    __shared__ __align__(128) unsigned tile[read_words];
    __shared__ unsigned long long barriers[producers];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const bool issuer = warp < producers && lane == 0;
    const bool reader = warp >= producers;
    const unsigned bar = __cvta_generic_to_shared(barriers + (warp % producers));
    for (unsigned i = tid; i < read_words; i += threads) tile[i] = i + 1;
    if (issuer) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    // Prime both alternating source regions and initialize the checked destination
    // identically in all four modes. Phase parity returns to zero.
    if (issuer) {
        const unsigned offset = warp * slots * words;
        copy_group(landing + offset, src + landing_words + offset, bar, 0);
        copy_group(landing + offset, src + offset, bar, 1);
    }
    __syncthreads();
    Window w{};
    if (issuer && mode != load) {
        const unsigned offset = warp * slots * words;
        w.begin = stamp();
#pragma unroll 1
        for (unsigned g = 0; g < groups; ++g) {
            copy_group(landing + offset, src + ((g + 1) % 2) * landing_words + offset,
                       bar, g % 2);
            if (g == 0) w.first = stamp();
            if (g + 2 == groups) w.penultimate = stamp();
        }
        w.end = stamp();
    }
    if (mode == serial) __syncthreads();

    unsigned sum = 0;
    if (reader && mode != copy) {
        const unsigned base = (warp - producers) * sites * 32 + lane;
        w.begin = stamp();
#pragma unroll 1
        for (unsigned g = 0; g < groups; ++g) {
#pragma unroll 1
            for (unsigned r = 0; r < loads; ++r) {
#pragma unroll
                for (unsigned j = 0; j < sites; ++j) {
                    unsigned v;
                    unsigned address = __cvta_generic_to_shared(tile + base + 32 * j);
                    asm volatile("ld.volatile.shared.u32 %0, [%1];"
                                 : "=r"(v) : "r"(address) : "memory");
                    sum += v;
                }
            }
            if (g == 0) w.first = load_stamp(sum);
            if (g + 2 == groups) w.penultimate = load_stamp(sum);
        }
        w.end = load_stamp(sum);
    }
    __syncthreads();
    if (lane == 0) out->times[warp] = w;
    out->sums[tid] = sum;
    for (unsigned i = tid; i < landing_words; i += threads) out->payload[i] = landing[i];
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}
static void require(bool ok, const char* what, unsigned i) {
    if (!ok) {
        std::fprintf(stderr, "Failed %s at index %u\n", what, i);
        std::exit(1);
    }
}
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int groups = std::atoi(argv[1]), loads = std::atoi(argv[2]), samples = std::atoi(argv[3]);
    if (groups < 3 || groups % 2 == 0 || groups > 63 || loads < 1 || loads > 64 || samples < 1) return 2;
    std::vector<unsigned> host(2 * landing_words);
    for (unsigned i = 0; i < host.size(); ++i) host[i] = 0x1230000u + 37u * i;
    unsigned* src;
    Result* out;
    check(cudaMalloc(&src, host.size() * sizeof(unsigned)));
    check(cudaMalloc(&out, sizeof(Result)));
    check(cudaMemcpy(src, host.data(), host.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
    for (int s = 0; s < samples; ++s) {
        for (int m = 0; m < 4; ++m) {
            const auto mode = Mode((m + s) % 4);
            probe<<<1,threads>>>(src, out, mode, groups, loads);
            check(cudaGetLastError());
            Result result{};
            check(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < landing_words; ++i) {
                require(result.payload[i] == host[(mode == load ? 0 : landing_words) + i], "TMA payload", i);
            }
            for (unsigned t = 0; t < threads; ++t) {
                unsigned sum = 0;
                if (t / 32 >= producers && mode != copy) {
                    const unsigned base = (t/32 - producers) * sites * 32 + t%32;
                    for (unsigned j = 0; j < sites; ++j) sum += base + 32*j + 1;
                }
                require(result.sums[t] == sum * groups * loads, "ordinary load checksum", t);
            }
            for (unsigned w = 0; w < warps; ++w) {
                const Window& t = result.times[w];
                bool active = w < producers ? mode != load : mode != copy;
                if (active) require(t.begin < t.first && t.first < t.penultimate && t.penultimate < t.end, "clock order", w);
                else require(t.begin == 0 && t.first == 0 && t.penultimate == 0 && t.end == 0, "inactive window", w);
                std::printf("W,%d,%d,%d,%s,%u,%llu,%llu,%llu,%llu\n", s,groups,loads,names[mode],w,t.begin,t.first,t.penultimate,t.end);
            }
            std::printf("PASS sample=%d mode=%s groups=%d loads=%d\n",s,names[mode],groups,loads);
        }
    }
    check(cudaFree(out));
    check(cudaFree(src));
}
