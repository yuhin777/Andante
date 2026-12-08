// Isolate contention at one shared atomic counter, a bank and an array.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(2); }} while(0)
using Tick=unsigned long long;
constexpr int blocks=170, bins=256, reserve=52*1024;

__global__ void count(unsigned *out, Tick *cycles, int mask, int stride, int rounds) {
    extern __shared__ unsigned hist[];
    int tid=threadIdx.x;
    if(tid<bins) hist[tid]=0;
    unsigned *cell=hist+((tid&mask)*stride);
    __syncthreads();
    Tick t=clock64();
    #pragma unroll 1
    for(int i=0;i<rounds;i++)
        asm volatile("red.shared.add.u32 [%0], 1;" :: "r"(unsigned(__cvta_generic_to_shared(cell))) : "memory");
    __syncthreads();
    if(tid==0) cycles[blockIdx.x]=clock64()-t;
    if(tid<bins) out[blockIdx.x*bins+tid]=hist[tid];
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=blocks) return 3;
    unsigned *out;
    Tick *clock;
    CHECK(cudaMalloc(&out,blocks*bins*4));
    CHECK(cudaMalloc(&clock,blocks*8));
    CHECK(cudaFuncSetAttribute(count,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    std::vector<unsigned> final(blocks*bins);
    std::vector<Tick> time(blocks);
    puts("threads,cells,stride,rounds,rep,median_cycles,max_cycles");
    for(int threads:{384,1024}) for(int stride:{1,32}) for(int cells:{1,2,4,8,32,256}) {
        if((cells-1)*stride>=bins || (cells==1 && stride!=1)) continue;
        for(int rep=-2;rep<13;rep++) for(int n:{1,9,33}) {
            count<<<blocks,threads,reserve>>>(out,clock,cells-1,stride,n);
            CHECK(cudaMemcpy(final.data(),out,final.size()*4,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(time.data(),clock,blocks*8,cudaMemcpyDeviceToHost));
            for(int i=0;i<blocks*bins;i++) {
                int j=i%bins, u=j/stride;
                unsigned expected=(j%stride || u>=cells) ? 0 : n*((threads+cells-1-u)/cells);
                if(final[i]!=expected) return 4;
            }
            std::sort(time.begin(),time.end());
            if(rep>=0) printf("%d,%d,%d,%d,%d,%llu,%llu\n",threads,cells,stride,n,rep,time[blocks/2],time.back());
        }
    }
    fprintf(stderr,"PASS %s shared atomic counts\n",d.name);
}
