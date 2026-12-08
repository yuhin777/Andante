// No operator inputs. Compile with nvcc -O3 -arch=sm_120 independent.cu -o independent.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
  fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(2); } } while (0)

using U = unsigned;
using T = unsigned long long;
constexpr int repeats = 8192, launches = 256;
__global__ void empty() { asm volatile(""); }

template<int op>
__global__ void measure(T* result, U* data, U index) {
    U v = threadIdx.x + 1;
    __syncthreads();
    T a = clock64();
    #pragma unroll 32
    for (int i = 0; i < repeats; ++i) {
        if constexpr (op == 0) __syncthreads();
        if constexpr (op == 1)
            asm volatile("shfl.sync.bfly.b32 %0,%0,1,31,0xffffffff;" : "+r"(v));
        if constexpr (op == 2)
            asm volatile("redux.sync.max.u32 %0,%0,0xffffffff;" : "+r"(v));
        if constexpr (op == 3)
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(index) : "l"(data + index) : "memory");
    }
    __syncthreads();
    T b = clock64();
    if (!threadIdx.x) { result[0] = b - a; result[1] = op == 3 ? index : v; }
}

// One CTA per SM or more. Each sweep re-reads an L2-resident buffer using .cg.
__global__ void read_l2(uint4* p, int n, U* output, int rounds) {
    U v = 0;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < rounds; ++j)
        for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
            uint4 x;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                         : "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w) : "l"(p+i) : "memory");
            v += x.x + x.y + x.z + x.w;
        }
    output[tid] = v;
}

__global__ void clock_ratio(T* out) {
    T t, u, c = clock64();
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(t));
    do { asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(u)); } while (u-t < 1000000);
    out[0] = clock64() - c;
    out[1] = u-t;
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d, 0));
    fprintf(stderr, "device=%s SMs=%d l2_bytes=%d\n", d.name, d.multiProcessorCount, d.l2CacheSize);
    if (strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount != 170 ||
        d.major != 12 || d.minor || d.l2CacheSize != (96<<20)) return 3;
    constexpr int lines = 1<<22, count = (32<<20)/16, rounds = 128;
    std::vector<U> perm(lines), links(lines * 32);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(709));
    for (int i = 0; i < lines; ++i) links[32*perm[i]] = 32*perm[(i+1)%lines];
    U *data, *out;
    T *r, h[2];
    CHECK(cudaMalloc(&data, links.size()*4));
    CHECK(cudaMalloc(&out, count*4));
    CHECK(cudaMalloc(&r, 16));
    CHECK(cudaMemcpy(data,links.data(),links.size()*4,cudaMemcpyHostToDevice));
    cudaStream_t s;
    cudaEvent_t a,b;
    CHECK(cudaStreamCreate(&s));
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    cudaGraph_t g;
    cudaGraphExec_t exe;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i=0;i<launches;++i) empty<<<1,32,0,s>>>();
    CHECK(cudaStreamEndCapture(s,&g));
    CHECK(cudaGraphInstantiate(&exe,g,0));
    auto timed = [&](auto fn) {
        CHECK(cudaEventRecord(a,s));
        fn();
        CHECK(cudaEventRecord(b,s));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        return ms*1000.;
    };
    auto read = [&]() { CHECK(cudaMemcpy(h,r,16,cudaMemcpyDeviceToHost)); };
    const int blocks=170*8, threads=256;
    auto stream = [&]() { read_l2<<<blocks,threads,0,s>>>((uint4*)data,count,out,rounds); };
    for (int i=0;i<200;++i) stream();
    CHECK(cudaDeviceSynchronize());
    std::vector<U> dest(blocks*threads);
    CHECK(cudaMemcpy(dest.data(),out,dest.size()*4,cudaMemcpyDeviceToHost));
    for (size_t i=0;i<dest.size();++i) {
        U v=0;
        for (size_t j=i;j<count;j+=dest.size()) v+=links[j*4];
        if (v*rounds != dest[i]) return 4;
    }
    puts("probe,value,unit");
    for (int rep=-2;rep<13;++rep) {
        auto emit = [&](const char* probe, double val, const char* unit){
            if (rep>=0) printf("%s,%.12g,%s\n",probe,val,unit);
        };
        clock_ratio<<<1,1>>>(r); read();
        double mhz=1000.*h[0]/h[1];
        fprintf(stderr,"rep=%d clock_mhz=%.3f\n",rep,mhz);
        double gap=timed([&](){ CHECK(cudaGraphLaunch(exe,s)); })/launches;
        emit("launch",gap*mhz,"cycles");
        measure<0><<<1,384>>>(r,data,0); read();
        emit("barrier",double(h[0])/repeats,"cycles");
        measure<1><<<1,1024>>>(r,data,0); read();
        if (h[1]!=1) return 5;
        emit("shuffle_rate",32.*repeats/h[0],"warp/SM/cycle");
        measure<2><<<1,1024>>>(r,data,0); read();
        if (h[1]!=32) return 6;
        emit("reduce_rate",32.*repeats/h[0],"warp/SM/cycle");
        int pos=(rep+2)*repeats;
        measure<3><<<1,1>>>(r,data,32*perm[pos]); read();
        if (h[1]!=32*perm[pos+repeats]) return 7;
        emit("dram_latency",double(h[0])/repeats,"cycles");
        stream();
        double bw=double(count)*16*rounds/(timed(stream)*mhz);
        emit("l2_bw",bw,"B/cycle");
    }
    CHECK(cudaDeviceSynchronize());
    fprintf(stderr,"PASS ring endpoints, vector sums, shuffle and reduction checks\n");
}
