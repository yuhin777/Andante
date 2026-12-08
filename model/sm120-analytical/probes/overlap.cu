// Exercise mixed-issue and dependency boundaries at fixed arithmetic work.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cmath>
using U = unsigned;
using Tick = unsigned long long;
#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e)); exit(2);} } while(0)

template<int K>
__device__ __forceinline__ void mma(float* y, U a) {
    if constexpr(K==64) {
        U scale=0x7f7f7f7f;
        asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3},{%5},{0,0},{%5},{0,0};"
            : "+f"(y[0]),"+f"(y[1]),"+f"(y[2]),"+f"(y[3]) : "r"(a),"r"(scale));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
            : "+f"(y[0]),"+f"(y[1]),"+f"(y[2]),"+f"(y[3]) : "r"(a));
    }
}

template<int K,int phase>
__global__ void mix(U a, float* sink, Tick* cycles) {
    float x[4][4]={}, f[4]={};
    __syncthreads();
    Tick t=clock64();
    #pragma unroll 1
    for(int i=0;i<1024;i++){
        if constexpr(phase!=1){
            #pragma unroll
            for(int j=0;j<16;j++) mma<K>(x[j%4],a);
        }
        if constexpr(phase==3) __syncthreads();
        if constexpr(phase!=0) {
            #pragma unroll
            for(int j=0;j<96;j++)
                asm volatile("fma.rn.f32 %0,0f3f800000,0f3f800000,%0;" : "+f"(f[j%4]));
        }
        if constexpr(phase==3) __syncthreads();
    }
    __syncthreads();
    Tick elapsed=clock64()-t;
    if(!threadIdx.x) *cycles=elapsed;
    float sum=0;
    for(int j=0;j<4;j++) {
        sum+=f[j];
        for(int q=0;q<4;q++) sum+=x[j][q];
    }
    sink[threadIdx.x]=sum;
}

template<int K,int phase>
void probe(float* sink,Tick* cycles){
    for(int w:{4,8,16}){
        std::vector<float> host(w*32);
        for(int rep=-2;rep<13;rep++){
            mix<K,phase><<<1,w*32>>>(K==64?0x22222222u:0x3f803f80u,sink,cycles);
            Tick t;
            CHECK(cudaMemcpy(&t,cycles,sizeof(t),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host.data(),sink,w*32*sizeof(float),cudaMemcpyDeviceToHost));
            float expected=1024*((phase==1?0:16*K*4)+(phase==0?0:96));
            for(auto v:host) if(v!=expected){fprintf(stderr,"bad value %g expected %g\n",v,expected);exit(3);}
            if(rep>=0) printf("%d,%d,%d,%d,%.3f\n",K,w,phase,rep,t/1024.);
        }
    }
}
int main(){
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=170) return 4;
    float* sink; Tick* cycles;
    CHECK(cudaMalloc(&sink,512*sizeof(float)));
    CHECK(cudaMalloc(&cycles,sizeof(Tick)));
    puts("K,warps,phase,rep,cycles");
    probe<64,0>(sink,cycles); probe<64,1>(sink,cycles);
    probe<64,2>(sink,cycles); probe<64,3>(sink,cycles);
    probe<16,0>(sink,cycles); probe<16,1>(sink,cycles);
    probe<16,2>(sink,cycles); probe<16,3>(sink,cycles);
    fprintf(stderr,"PASS %s mixed tensor and scalar arithmetic\n",d.name);
}
