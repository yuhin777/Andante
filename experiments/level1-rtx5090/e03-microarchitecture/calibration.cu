// SM120 microarchitecture calibration. Each CTA-local experiment uses a single resident CTA.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        std::exit(2);
    }
}
void require(bool valid, const char *what) {
    if (!valid) {
        std::fprintf(stderr, "Incorrect result: %s\n", what);
        std::exit(3);
    }
}
struct Lane { unsigned begin, end, value; };
__device__ __forceinline__ unsigned tick() {
    unsigned value;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(value) :: "memory");
    return value;
}
__device__ __forceinline__ void finish(Lane *out, unsigned begin, unsigned value) {
    Lane *lane = out + threadIdx.x;
    asm volatile("st.volatile.global.u32 [%0],%1;" :: "l"(&lane->value), "r"(value) : "memory");
    unsigned end = tick();
    lane->begin = begin;
    lane->end = end;
}
enum Op { Fp4, Fp8, Bf16, Fma, Imad };
template<Op op>
__device__ __forceinline__ void mma(float (&d)[4], unsigned word) {
#define FRAGMENT "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3}"
#define ACC "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    if constexpr (op == Fp4)
        asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                     FRAGMENT ", {%5}, {0,0}, {%5}, {0,0};" : ACC : "r"(word), "r"(0x7f7f7f7fu));
    if constexpr (op == Fp8)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " FRAGMENT ";" : ACC : "r"(word));
    if constexpr (op == Bf16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " FRAGMENT ";" : ACC : "r"(word));
#undef FRAGMENT
#undef ACC
}
template<Op op, int chains>
__global__ void compute(Lane *out, int loops, unsigned packed, float multiplier, unsigned factor) {
    float d[chains][4] = {};
    unsigned ints[chains] = {};
    __syncthreads();
    unsigned begin = tick();
    // Opaque inputs and checked outputs bound the timed chain at both ends.
    unsigned word = begin == 0xffffffffu ? 0 : packed;
    for (int c = 0; c < chains; ++c) {
        d[c][0] = float(threadIdx.x + c + (word == 0));
        ints[c] = threadIdx.x + c + (word == 0);
    }
#pragma unroll 1
    for (int i = 0; i < loops; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int c = 0; c < chains; ++c) {
                if constexpr (op <= Bf16) mma<op>(d[c], word);
                if constexpr (op == Fma)
                    asm volatile("fma.rn.f32 %0,%0,%1,%2;" : "+f"(d[c][0]) : "f"(multiplier), "f"(1.f));
                if constexpr (op == Imad)
                    asm volatile("mad.lo.u32 %0,%0,%1,%2;" : "+r"(ints[c]) : "r"(factor), "r"(1u));
            }
        }
    }
    unsigned sum = 0;
    for (int c = 0; c < chains; ++c)
        sum += op == Imad ? ints[c] : unsigned(d[c][0]);
    finish(out, begin, sum);
}

template<int stride, int width>
__global__ void shared_reads(Lane *out, int loops) {
    constexpr int pitch = stride * width * 32;
    __shared__ __align__(128) unsigned tile[8 * pitch];
    for (int j = threadIdx.x; j < 8 * pitch; j += blockDim.x) tile[j] = j + 1;
    __syncthreads();
    unsigned base = __cvta_generic_to_shared(tile + (threadIdx.x % 32) * stride * width);
    unsigned acc[8][width] = {};
    unsigned begin = tick();
#pragma unroll 1
    for (int i = 0; i < loops; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned v[width];
            unsigned addr = base + k * pitch * 4;
            if constexpr (width == 1)
                asm volatile("ld.volatile.shared.u32 %0,[%1];" : "=r"(v[0]) : "r"(addr) : "memory");
            else
                asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                    : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
            for (int n = 0; n < width; ++n) acc[k][n] += v[n];
        }
    }
    unsigned sum = 0;
    for (int k = 0; k < 8; ++k) for (int n = 0; n < width; ++n) sum += acc[k][n];
    finish(out, begin, sum);
}

template<bool bypass>
__device__ __forceinline__ unsigned follow(const unsigned *next, unsigned idx) {
    unsigned val;
    if constexpr (bypass)
        asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(val) : "l"(next + idx) : "memory");
    else
        asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(val) : "l"(next + idx) : "memory");
    return val;
}
template<bool bypass>
__global__ void chase(Lane *out, const unsigned *next, int nodes, int loops) {
    if (threadIdx.x != 0) return;
    unsigned idx = 0;
    for (int i = 0; i < nodes; ++i) idx = follow<bypass>(next, idx);
    // The checked warm-up result retires the complete cycle before the timer.
    asm volatile("st.volatile.global.u32 [%0],%1;" :: "l"(&out->value), "r"(idx) : "memory");
    unsigned begin = tick();
    for (int i = 0; i < loops; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) idx = follow<bypass>(next, idx);
    }
    finish(out, begin, idx);
}

template<bool copy>
__global__ void bulk(Lane *out, const unsigned *input, int loops) {
    __shared__ __align__(128) unsigned tile[112];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x != 0) return;
    unsigned dst = __cvta_generic_to_shared(tile);
    unsigned bar = __cvta_generic_to_shared(&barrier);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    unsigned sum = 0;
    unsigned begin = tick();
#pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        if constexpr (copy) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],448;" :: "r"(bar) : "memory");
            const unsigned *src = input + (i & 1) * 112;
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],448,[%2];"
                         :: "r"(dst), "l"(src), "r"(bar) : "memory");
        } else {
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(bar) : "memory");
        }
        asm volatile("{ .reg .pred p; wait_phase: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; "
                     "@!p bra.uni wait_phase; }" :: "r"(bar), "r"(i & 1) : "memory");
        if constexpr (copy) {
            unsigned val;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(val) : "r"(dst) : "memory");
            sum += val;
        }
    }
    finish(out, begin, sum);
}
__global__ void stream_copy(uint4 *dest, const uint4 *source, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
        dest[i] = source[i];
}

constexpr int reps = 13;
template<class Launch, class Expected>
void measure(const char *name, Lane *out, int threads, int live, int short_n, int long_n,
             double units_per_loop, Launch launch, Expected expected) {
    std::vector<Lane> result(live);
    for (int r = -3; r < reps; ++r) for (int j = 0; j < 2; ++j) {
        int n = ((r + j) & 1) ? short_n : long_n;
        launch(n);
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), out, live * sizeof(Lane), cudaMemcpyDeviceToHost));
        unsigned origin = result[0].begin;
        int earliest = 0, latest = 0;
        for (int t = 0; t < live; ++t) {
            require(result[t].value == expected(t, n), name);
            earliest = std::min(earliest, int(result[t].begin - origin));
            latest = std::max(latest, int(result[t].end - origin));
        }
        if (r >= 0) std::printf("%s,%d,1,%d,%d,%.0f,%d,cycles\n",
                                name, r, threads, n, units_per_loop * n, latest - earliest);
    }
}

template<Op op, int chains>
void measure_compute(const char *name, Lane *out) {
    const int threads = chains == 1 ? 32 : 512;
    constexpr unsigned word = op == Fp4 ? 0x22222222u : op == Fp8 ? 0x38383838u : 0x3f803f80u;
    measure(name, out, threads, threads, 32, 160, 8 * chains * (threads / 32),
        [&](int n) { compute<op,chains><<<1,threads>>>(out, n, word, 1.f, 3u); },
        [](int t, int n) {
            unsigned total = 0;
            for (int c = 0; c < chains; ++c) {
                unsigned value = t + c;
                if constexpr (op == Imad) for (int i = 0; i < 8*n; ++i) value = 3u*value + 1u;
                else value += 8*n * (op == Fp4 ? 64 : op == Fp8 ? 32 : op == Bf16 ? 16 : 1);
                total += value;
            }
            return total;
        });
}
template<int stride, int width>
void measure_shared(const char *name, Lane *out) {
    const int threads = 512;
    measure(name, out, threads, threads, 32, 160, 8 * threads * 4 * width,
        [&](int n) { shared_reads<stride,width><<<1,threads>>>(out, n); },
        [](int t, int n) {
            unsigned sum = 0;
            for (int k = 0; k < 8; ++k)
                for (int c = 0; c < width; ++c) sum += 1 + k * stride * width * 32 + (t%32)*stride*width + c;
            return n * sum;
        });
}
template<bool bypass>
void measure_cache(const char *name, Lane *out, int bytes) {
    // One node per 32-byte sector in a seeded, single-cycle permutation.
    int nodes = bytes / 32;
    std::vector<unsigned> order(nodes), next(bytes / 4);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(120);
    std::shuffle(order.begin() + 1, order.end(), rng);
    for (int i = 0; i < nodes; ++i) next[8 * order[i]] = 8 * order[(i+1) % nodes];
    unsigned *dev;
    check(cudaMalloc(&dev, bytes));
    check(cudaMemcpy(dev, next.data(), bytes, cudaMemcpyHostToDevice));
    measure(name, out, 32, 1, 257, 1031, 8,
        [&](int n) { chase<bypass><<<1,32>>>(out, dev, nodes, n); },
        [&](int, int n) { return order[(8*n) % nodes] * 8; });
    check(cudaFree(dev));
}
void measure_dram(int sms, size_t l2_bytes) {
    // Source and destination buffers each span 4x L2 (8x L2 total traffic).
    const size_t bytes = 4 * l2_bytes;
    require(bytes > 0 && bytes % sizeof(uint4) == 0, "positive 16B-aligned L2 cache size");
    std::vector<unsigned> src(bytes/4), retrieved(bytes/4);
    unsigned state = 120;
    for (unsigned &word : src) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        word = state;
    }
    uint4 *input, *output;
    check(cudaMalloc(&input, bytes));
    check(cudaMalloc(&output, bytes));
    check(cudaMemcpy(input, src.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int r = -3; r < reps; ++r) {
        check(cudaEventRecord(begin));
        stream_copy<<<sms*32,256>>>(output, input, bytes/sizeof(uint4));
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        if (r >= 0) std::printf("dram_copy,%d,%d,256,1,%zu,%.9f,ms\n", r, sms*32, 2*bytes, ms);
    }
    check(cudaMemcpy(retrieved.data(), output, bytes, cudaMemcpyDeviceToHost));
    require(src == retrieved, "complete 4x L2 DRAM copy buffer (8x L2 total traffic)");
    check(cudaFree(input));
    check(cudaFree(output));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}

int main() {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,0));
    require(prop.major == 12 && prop.minor == 0, "SM120 target");
    std::fprintf(stderr,"device=%s SMs=%d l2_bytes=%d shm_per_sm=%zu warp=%d\n",
                 prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.sharedMemPerMultiprocessor, prop.warpSize);
    Lane *out;
    check(cudaMalloc(&out, 512 * sizeof(Lane)));
    std::puts("probe,rep,blocks,threads,loops,work,duration,unit");
    // Warm the board before the first short probe. All timed cases additionally
    // discard three repetitions. Clock telemetry is recorded by the launcher.
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        compute<Fp4,4><<<1,512>>>(out, 512, 0x22222222u, 1.f, 3u);
        check(cudaDeviceSynchronize());
    } while (std::chrono::steady_clock::now() < deadline);
    measure_compute<Fp4,1>("fp4_dep",out);   measure_compute<Fp4,4>("fp4_ind",out);
    measure_compute<Fp8,1>("fp8_dep",out);   measure_compute<Fp8,4>("fp8_ind",out);
    measure_compute<Bf16,1>("bf16_dep",out); measure_compute<Bf16,4>("bf16_ind",out);
    measure_compute<Fma,1>("ffma_dep",out);  measure_compute<Fma,4>("ffma_ind",out);
    measure_compute<Imad,1>("imad_dep",out); measure_compute<Imad,4>("imad_ind",out);
    measure_shared<1,1>("shared_stride1",out);
    measure_shared<2,1>("shared_stride2",out);
    measure_shared<8,1>("shared_stride8",out);
    measure_shared<32,1>("shared_stride32",out);
    measure_shared<1,4>("shared_v4",out);
    measure_cache<false>("l1_ca_16KiB",out,16 << 10);
    measure_cache<true>("l2_cg_4MiB",out,4 << 20);
    unsigned *input;
    unsigned host[224] = {};
    host[0] = 17; host[112] = 29;
    check(cudaMalloc(&input, sizeof(host)));
    check(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    measure("barrier_only", out, 32, 1, 32, 160, 1,
        [&](int n) { bulk<false><<<1,32>>>(out,input,n); }, [](int, int) { return 0u; });
    measure("bulk_448B", out, 32, 1, 32, 160, 1,
        [&](int n) { bulk<true><<<1,32>>>(out,input,n); }, [](int, int n) { return unsigned(n/2 * 46); });
    measure_dram(prop.multiProcessorCount, prop.l2CacheSize);
    check(cudaFree(input));
    check(cudaFree(out));
    std::fputs("PASS all lane, pointer-cycle, barrier payload and copy checks\n",stderr);
}
