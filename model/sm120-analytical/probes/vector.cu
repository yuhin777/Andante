// Uncontended aligned streams. Same instruction count, different lane width.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc));exit(2);}} while(0)
using U = unsigned;
using Tick = unsigned long long;
constexpr int reps=512;
template<int width, int depth>
__global__ void read_stream(const U* p, Tick* cycles, U* sums, int words) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    U acc=0;
    __syncthreads();
    Tick start=clock64();
    #pragma unroll 1
    for(int j=0;j<reps;j++){
        U x[depth][width];
        #pragma unroll
        for(int i=0;i<depth;i++){
            int base=(width*(tid+(j*depth+i)*blockDim.x*gridDim.x)) & (words-1);
            if constexpr (width==1) {
                asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(x[i][0]) : "l"(p+base) : "memory");
            } else {
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                    : "=r"(x[i][0]),"=r"(x[i][1]),"=r"(x[i][2]),"=r"(x[i][3])
                    : "l"(p+base) : "memory");
            }
        }
        #pragma unroll
        for(int i=0;i<depth;i++)
            for(int z=0;z<width;z++) acc+=x[i][z];
        __syncwarp();
    }
    __syncthreads();
    if(!threadIdx.x) cycles[blockIdx.x]=clock64()-start;
    sums[tid]=acc;
}

template<int width, int depth>
void run(U* p, Tick* clocks, U* sums){
    for(int mib:{32,512}) for(int blocks:{32,170}) for(int warps:{4,8}){
        int t=warps*32;
        std::vector<U> host(t*blocks);
        std::vector<Tick> elapsed(blocks);
        for(int i=-3;i<9;i++){
            read_stream<width,depth><<<blocks,t>>>(p,clocks,sums,mib<<18);
            CHECK(cudaMemcpy(elapsed.data(),clocks,blocks*8,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host.data(),sums,host.size()*4,cudaMemcpyDeviceToHost));
            for(U x:host) if(x!=U(0x01010101)*width*depth*reps) exit(4);
            std::sort(elapsed.begin(),elapsed.end());
            if(i>=0) printf("%d,%d,%d,%d,%d,%d,%.4f,%.4f\n",mib,blocks,warps,width,depth,i,
                double(elapsed[blocks/2])/reps,double(elapsed.back())/reps);
        }
    }
}
int main(){
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090")||d.multiProcessorCount!=170) return 3;
    U *p,*sums;
    Tick* clocks;
    CHECK(cudaMalloc(&p,512<<20));
    CHECK(cudaMalloc(&sums,170*256*4));
    CHECK(cudaMalloc(&clocks,170*8));
    CHECK(cudaMemset(p,1,512<<20));
    puts("mib,blocks,warps,words,depth,rep,median_cycles,max_cycles");
    run<1,1>(p,clocks,sums); run<4,1>(p,clocks,sums);
    run<1,3>(p,clocks,sums); run<4,3>(p,clocks,sums);
    run<1,6>(p,clocks,sums); run<4,6>(p,clocks,sums);
    fprintf(stderr,"PASS %s vector reads and all lane sums\n",d.name);
}
