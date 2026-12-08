// Independent loaded-latency and reuse-distance experiment. No projection or attention code.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using U = unsigned;
using Tick = unsigned long long;
#define TRY(expr) do { auto e=(expr); if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e)); exit(2);} } while(0)
struct Result { Tick cycles, ns; U endpoint; };
constexpr int iterations = 1024;

template<int width>
__global__ void chase(U* input, Result* result, int mask) {
    int tid=threadIdx.x + blockIdx.x*blockDim.x;
    U id = ((tid / 32 * 32 + threadIdx.x % 32) & mask);
    __syncthreads();
    Tick ns, stop;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    Tick t = clock64();
    #pragma unroll 16
    for (int k=0; k<iterations; ++k) {
        U base = id & ~(width-1);
        U lane = threadIdx.x % width;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(id) : "l"(input+base+lane) : "memory");
    }
    __syncwarp();
    t = clock64()-t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stop) :: "memory");
    if (!(threadIdx.x % 32)) result[tid/32] = {t, stop-ns, id};
}

template<int w>
void run(int mib, U* input, Result* result) {
    int n=mib<<18;
    std::vector<U> p(n/w), host(n);
    std::iota(p.begin(),p.end(),0);
    std::shuffle(p.begin(),p.end(),std::mt19937(8621));
    for(int j=0;j<n/w;j++) for(int x=0;x<w;x++)
        host[p[j]*w+x]=p[(j+1)%(n/w)]*w+x;
    TRY(cudaMemcpy(input,host.data(),n*4,cudaMemcpyHostToDevice));
    for (int blocks: {1,170}) for(int warps: {1,2,4,8,16,32}) {
        std::vector<Result> results(warps*blocks);
        std::vector<U> expected(results.size());
        for (size_t j=0;j<expected.size();j++) {
            U id=j*32;
            for(int k=0;k<iterations;k++) id=host[id];
            expected[j]=id;
        }
        for(int rep=-3;rep<9;rep++) {
            chase<w><<<blocks,32*warps>>>(input,result,n-1);
            TRY(cudaMemcpy(results.data(),result,results.size()*sizeof(Result),cudaMemcpyDeviceToHost));
            std::vector<Tick> values;
            std::vector<double> clocks;
            for(size_t j=0;j<results.size();j++){
                auto v=results[j];
                if(v.endpoint!=expected[j] || !v.ns) exit(4);
                values.push_back(v.cycles);
                clocks.push_back(double(v.cycles)*1000/v.ns);
            }
            std::sort(values.begin(),values.end());
            std::sort(clocks.begin(),clocks.end());
            if(rep>=0) printf("%d,%d,%d,%d,%d,%.5f,%.5f,%.4f\n",mib,w,blocks,warps,rep,
                double(values[values.size()/2])/iterations,double(values.back())/iterations,
                clocks[clocks.size()/2]);
        }
    }
}
int main() {
    cudaDeviceProp prop{};
    TRY(cudaGetDeviceProperties(&prop,0));
    if(strcmp(prop.name,"NVIDIA GeForce RTX 5090") || prop.multiProcessorCount!=170) return 3;
    U* input;
    Result* result;
    TRY(cudaMalloc(&input,512<<20));
    TRY(cudaMalloc(&result,sizeof(Result)*170*32));
    puts("mib,words_per_step,blocks,warps,rep,median_cycles,max_cycles,mhz");
    for(int n: {8,512}) {
        run<32>(n,input,result);
        run<1>(n,input,result);
    }
    fprintf(stderr,"PASS %s, all dependent chain endpoints\n",prop.name);
}
