// Shared signed atomic maxima. Each step has four rounds per chunk.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(2); }} while(0)
using Tick = unsigned long long;
constexpr int sms=170, threads=256, reserve=52*1024;
struct Sample { Tick cycles, ns; unsigned sm; };
static_assert(8*4*7*32*sizeof(int)<=reserve);

__device__ __forceinline__ Tick timer() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

template<int lanes, int chunks, bool separate, bool join>
__global__ void maxima(int steps, Sample* samples, unsigned* output) {
    extern __shared__ int data[];
    constexpr int width=32/lanes, pitch=4*7*width;
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int base=(separate ? warp*pitch : 0)+lane/lanes;
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    for(int i=tid;i<(separate ? 8 : 1)*pitch;i+=threads) data[i]=0;
    __syncthreads();
    Tick begin=timer(), start=clock64();
    #pragma unroll 1
    for(int step=0;step<steps;step++) {
        int value=(step*threads+tid+1)*32;
        #pragma unroll
        for(int g=0;g<2;g++) {
            #pragma unroll
            for(int vc=0;vc<chunks;vc++) {
                #pragma unroll
                for(int h=0;h<2;h++) {
                    int r=g*14+vc*2+h;
                    atomicMax(data+base+r*width,value+r);
                }
            }
        }
        if constexpr(join) __syncthreads();
    }
    if constexpr(!join) __syncthreads();
    Tick elapsed=clock64()-start, ns=timer()-begin;
    __syncthreads();
    if(!tid) samples[blockIdx.x]={elapsed,ns,sm};

    // Check the final winner of each lane's addresses after the timed join.
    int winner=(separate ? warp : 7)*32+(lane/lanes+1)*lanes-1;
    unsigned matches=0;
    #pragma unroll 1
    for(int i=0;i<4*chunks;i++) {
        int r=i/(2*chunks)*14+i%(2*chunks);
        int expected=((steps-1)*threads+winner+1)*32+r;
        if(data[base+r*width]==expected) matches|=1u<<i;
    }
    output[blockIdx.x*threads+tid]=matches;
}

template<int lanes, int chunks, bool separate, bool join>
void run(Sample* samples, unsigned* output) {
    auto kernel=maxima<lanes,chunks,separate,join>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,kernel));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,reserve));
    if(active!=1 || attr.localSizeBytes) {
        fprintf(stderr,"FAIL blocks=%d local=%zu\n",active,attr.localSizeBytes);
        exit(4);
    }
    std::vector<Sample> rows(sms);
    std::vector<unsigned> host(sms*threads);
    constexpr int lengths[]={1,8,32};
    for(int rep=-3;rep<9;rep++) for(int j=0;j<3;j++) {
        int steps=lengths[(rep+j+3)%3];
        CHECK(cudaMemset(output,0,host.size()*sizeof(unsigned)));
        maxima<lanes,chunks,separate,join><<<sms,threads,reserve>>>(steps,samples,output);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(rows.data(),samples,sms*sizeof(Sample),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host.data(),output,host.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
        std::set<unsigned> seen;
        for(int b=0;b<sms;b++) {
            Sample s=rows[b];
            if(!s.cycles || !s.ns || !seen.insert(s.sm).second) {
                fprintf(stderr,"FAIL interval or placement CTA %d SM %u\n",b,s.sm);
                exit(5);
            }
            for(int tid=0;tid<threads;tid++) {
                unsigned mask=host[b*threads+tid];
                if(mask!=(1u<<(4*chunks))-1u) {
                    fprintf(stderr,"FAIL CTA %d tid %d mask %x\n",b,tid,mask);
                    exit(6);
                }
            }
            if(rep>=0) printf("%d,%d,%d,%d,%d,%d,%d,%u,%llu,%llu,%d\n",lanes,chunks,
                              int(separate),int(join),steps,rep,b,s.sm,s.cycles,s.ns,attr.numRegs);
        }
    }
}

template<int lanes,int chunks>
void sweep(Sample* samples, unsigned* output) {
    run<lanes,chunks,false,false>(samples,output);
    run<lanes,chunks,false,true>(samples,output);
    run<lanes,chunks,true,false>(samples,output);
    run<lanes,chunks,true,true>(samples,output);
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms ||
       d.major!=12 || d.minor!=0 || d.l2CacheSize!=(96<<20)) return 3;
    Sample* samples;
    unsigned* output;
    CHECK(cudaMalloc(&samples,sms*sizeof(Sample)));
    CHECK(cudaMalloc(&output,sms*threads*sizeof(unsigned)));
    puts("lanes,chunks,private,join,steps,rep,cta,sm,cycles,ns,registers");
#ifdef AMAX_WIDE
    sweep<4,3>(samples,output);
    sweep<4,5>(samples,output);
    sweep<8,3>(samples,output);
    sweep<8,5>(samples,output);
    sweep<16,3>(samples,output);
    sweep<16,5>(samples,output);
#else
    sweep<1,1>(samples,output);
    sweep<1,7>(samples,output);
    sweep<2,1>(samples,output);
    sweep<2,7>(samples,output);
    sweep<4,1>(samples,output);
    sweep<4,7>(samples,output);
#endif
    CHECK(cudaFree(output));
    CHECK(cudaFree(samples));
    fprintf(stderr,"PASS %s shared maxima, all lanes and SM placements\n",d.name);
}
