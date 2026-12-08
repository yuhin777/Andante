// Independent cooperative-grid synchronization and publication contrasts.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc)); exit(2);}} while(0)
using U=unsigned;
using Tick=unsigned long long;
constexpr int count=512;

template<int phase>
__global__ void publish(U* counters, U* ledger, Tick* duration, int steps) {
    auto grid=cooperative_groups::this_grid();
    U tid=blockIdx.x * blockDim.x + threadIdx.x;
    U checksum=0;
    grid.sync();
    Tick a=clock64();
    #pragma unroll 1
    for (int i=0;i<steps;i++){
        if constexpr (phase==1) {
            // Each writer owns its address.
            reinterpret_cast<volatile U*>(ledger)[tid]=i;
            __threadfence();
        }
        if constexpr (phase==2 || phase==3) {
            if(!threadIdx.x) {
                int k=phase==2?blockIdx.x*32:0;
                U ticket=atomicAdd(counters+k,1u);
                // Make the grid rendezvous depend on the returned ticket.
                reinterpret_cast<volatile U*>(ledger)[tid]=ticket;
                checksum+=ticket;
            }
        }
        grid.sync();
    }
    if(!threadIdx.x) {
        duration[blockIdx.x]=clock64()-a;
        if constexpr(phase>=2) ledger[tid]=checksum;
    }
}

template<int phase>
void test(U* counters, U* ledger, Tick* elapsed, int blocks) {
    constexpr int threads=384, reserved=72<<10;
    CHECK(cudaFuncSetAttribute(publish<phase>,cudaFuncAttributeMaxDynamicSharedMemorySize,reserved));
    std::vector<Tick> t(blocks);
    std::vector<U> data(blocks*threads), out(blocks*32);
    for(int rep=-2;rep<13;rep++) for(int steps:{64,count}) {
        CHECK(cudaMemset(counters,0,blocks*32*sizeof(U)));
        void* args[]={&counters,&ledger,&elapsed,&steps};
        CHECK(cudaLaunchCooperativeKernel((void*)publish<phase>,blocks,threads,args,reserved));
        CHECK(cudaMemcpy(t.data(),elapsed,t.size()*sizeof(Tick),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(data.data(),ledger,data.size()*sizeof(U),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(out.data(),counters,out.size()*sizeof(U),cudaMemcpyDeviceToHost));
        if constexpr(phase==1) for(auto x:data) if(x!=steps-1) exit(4);
        if constexpr(phase>=2) {
            Tick sum=0,n=(phase==2?1:blocks)*steps;
            for(int b=0;b<blocks;b++) {
                if(out[32*b]!=(phase==2||b==0?n:0)) exit(5);
                sum+=data[threads*b];
            }
            if(sum!=n*(n-1)/2*(phase==2?blocks:1)) exit(6);
        }
        std::sort(t.begin(),t.end());
        if(rep>=0) printf("%d,%d,%d,%d,%llu,%llu\n",blocks,phase,steps,rep,t[blocks/2],t.back());
    }
}
int main() {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p,0));
    if(strcmp(p.name,"NVIDIA GeForce RTX 5090") || p.multiProcessorCount!=170 || !p.cooperativeLaunch) return 3;
    U *counters,*ledger;
    Tick* elapsed;
    CHECK(cudaMalloc(&counters,170*32*4));
    CHECK(cudaMalloc(&ledger,170*384*4));
    CHECK(cudaMalloc(&elapsed,170*8));
    puts("blocks,phase,steps,rep,median_cycles,max_cycles");
    for(int blocks:{1,85,170}){
        test<0>(counters,ledger,elapsed,blocks);
        test<1>(counters,ledger,elapsed,blocks);
        test<2>(counters,ledger,elapsed,blocks);
        test<3>(counters,ledger,elapsed,blocks);
    }
    fprintf(stderr,"PASS %s cooperative grids, releases and returned tickets\n",p.name);
}
