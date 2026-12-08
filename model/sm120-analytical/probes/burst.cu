// Dependent bursts of scattered loads. No operator, irregular control loop or auxiliary warps.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(2); }} while(0)
using U=unsigned;
using Tick=unsigned long long;
constexpr U sms=170, reserve=52*1024, rounds=256;

__global__ void initialize(U *x, U n) {
    for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) x[i]=1+(i&31);
}

template<int D>
__global__ void burst(U *p, U mask, U *sums, Tick *cycles) {
    U tid=blockIdx.x*blockDim.x+threadIdx.x, span=blockDim.x*gridDim.x;
    U sum=0;
    __syncthreads();
    Tick t=clock64();
    #pragma unroll 1
    for(U i=0;i<rounds;i++) {
        U values[D];
        #pragma unroll
        for(int k=0;k<D;k++) {
            U logical=tid+span*(i*D+k);
            U j=(logical*747796405u+2891336453u+(sum>>30)) & mask;
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(values[k]) : "l"(p+j) : "memory");
        }
        #pragma unroll
        for(int k=0;k<D;k++) sum+=values[k];
    }
    __syncthreads();
    if(!threadIdx.x) cycles[blockIdx.x]=clock64()-t;
    sums[tid]=sum;
}

template<int D>
void run(U *p,U *sums,Tick *cycles,U mib,int warps) {
    CHECK(cudaFuncSetAttribute(burst<D>,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    U n=mib<<18;
    std::vector<Tick> t(sms);
    std::vector<U> result(sms*32*warps);
    for(int r=-3;r<9;r++) {
        burst<D><<<sms,32*warps,reserve>>>(p,n-1,sums,cycles);
        CHECK(cudaMemcpy(t.data(),cycles,sms*8,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(result.data(),sums,result.size()*4,cudaMemcpyDeviceToHost));
        for(U j=0;j<result.size();j++) {
            U expect=rounds*D*(1+((j*747796405u+2891336453u)&31));
            if(result[j]!=expect) exit(4);
        }
        std::sort(t.begin(),t.end());
        if(r>=0) printf("%u,%d,%d,%d,%.6f,%.6f\n",mib,warps,D,r,
                        double(t[sms/2])/rounds,double(t.back())/rounds);
    }
}
int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms) return 3;
    U *p,*s;
    Tick *t;
    CHECK(cudaMalloc(&p,512<<20));
    CHECK(cudaMalloc(&s,sms*32*16*4));
    CHECK(cudaMalloc(&t,sms*8));
    puts("mib,warps,depth,rep,median_cycles,max_cycles");
    for(int mib:{8,512}) {
        initialize<<<sms,256>>>(p,mib<<18);
        for(int w:{2,4,8,16}) {
            run<1>(p,s,t,mib,w);
            run<2>(p,s,t,mib,w);
            run<4>(p,s,t,mib,w);
        }
    }
    fprintf(stderr,"PASS %s dependent bursts and lane sums\n",d.name);
}
