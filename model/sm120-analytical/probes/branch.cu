// Differential control-flow probe with register values only, no kernel under study.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc));exit(2);}} while(0)
using U=unsigned;
using Tick=unsigned long long;
constexpr U blocks=170, rounds=4096;

template<bool gated>
__global__ void recurrence(float *out, Tick *timing, const U *choice, int active, U iterations) {
    float x=0.f;
    const int lane=threadIdx.x%32;
    const U tid=blockDim.x*blockIdx.x+threadIdx.x;
    U selector=choice[tid];
    __syncthreads();
    Tick t=clock64();
    #pragma unroll 1
    for (U j=0;j<iterations;j++) {
        if constexpr(gated) {
            if(lane<active) {
                // One arm is long enough that predicating both is unprofitable.
                // The input selects only the short arm in the measurement.
                if ((selector+j) & (1u<<31)) {
                    #pragma unroll
                    for(int k=0;k<23;k++)
                        asm volatile("fma.rn.f32 %0,0f3f800000,0f40000000,%0;" : "+f"(x));
                } else {
                    asm volatile("fma.rn.f32 %0,0f3f800000,0f3f800000,%0;" : "+f"(x));
                }
            }
        } else {
            asm volatile("fma.rn.f32 %0,0f3f800000,0f3f800000,%0;" : "+f"(x));
        }
        __syncwarp();
    }
    __syncthreads();
    if(!threadIdx.x) timing[blockIdx.x]=clock64()-t;
    out[tid]=x;
}

template<bool gated>
void test(float *result, Tick *elapsed, U *choice, int warps, int active) {
    constexpr int reserve=52<<10;
    CHECK(cudaFuncSetAttribute(recurrence<gated>,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    std::vector<Tick> t(blocks);
    std::vector<float> host(blocks*warps*32);
    for(int rep=-2;rep<13;rep++) for(int steps:{512,4096}) {
        recurrence<gated><<<blocks,warps*32,reserve>>>(result,elapsed,choice,active,steps);
        CHECK(cudaMemcpy(t.data(),elapsed,t.size()*8,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host.data(),result,host.size()*4,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<host.size();i++) if(host[i]!=(int(i%32)<active?steps:0)) exit(4);
        std::sort(t.begin(),t.end());
        if(rep>=0) printf("%d,%d,%d,%d,%d,%llu,%llu\n",warps,int(gated),active,steps,rep,t[blocks/2],t.back());
    }
}
int main(){
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p,0));
    if(strcmp(p.name,"NVIDIA GeForce RTX 5090") || p.multiProcessorCount!=170) return 3;
    Tick* elapsed; float* result; U* choice;
    CHECK(cudaMalloc(&elapsed,blocks*8));
    CHECK(cudaMalloc(&result,blocks*512*4));
    CHECK(cudaMalloc(&choice,blocks*512*4));
    CHECK(cudaMemset(choice,0,blocks*512*4));
    puts("warps,gated,active,steps,rep,median_cycles,max_cycles");
    for(int w:{1,4,8,16}) {
        test<false>(result,elapsed,choice,w,32);
        for(int a:{8,16,24,32}) test<true>(result,elapsed,choice,w,a);
    }
    fprintf(stderr,"PASS %s register branches and masks\n",p.name);
}
