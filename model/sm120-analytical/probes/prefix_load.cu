// A warm, disjoint 8 KiB histogram per CTA. Only the first 1, 4 or 8 warps read.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(2); }} while(0)
using U = unsigned;
using Tick = unsigned long long;
constexpr U sms=170, threads=384, words=2048, reserve=52*1024, warm=4;
constexpr U lengths[]={64,256,1024};
enum Arm { stride_cg, consecutive_cg, stride_ca, consecutive_ca };
constexpr const char* names[]={"stride_cg","consecutive_cg","stride_ca","consecutive_ca"};
struct Sample { Tick cycles,ns; U sm; };

__device__ __forceinline__ Tick timer() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

template<Arm arm>
__global__ void prefix_load(const U* data, U warps, U steps, Sample* samples, U* output) {
    constexpr bool stride=arm==stride_cg || arm==stride_ca;
    U tid=threadIdx.x, sm, sum=0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    const U* last=data+(blockIdx.x+1)*words-1;
    Tick begin=0, start=0;
    #pragma unroll 1
    for(U i=0;i<steps+warm;i++) {
        if(i==warm) {
            begin=timer();
            start=clock64();
            __syncthreads();
        }
        if(tid<32*warps) {
            // All words are even. The preceding sum gates the next burst.
            U lane=tid^(sum&1u);
            U offset=stride ? lane*8 : (lane/32)*256+lane%32;
            U values[8];
            #pragma unroll
            for(U j=0;j<8;j++) {
                const U* p=last-offset-j*(stride ? 1 : 32);
                if constexpr(arm==stride_cg || arm==consecutive_cg)
                    asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(values[j]) : "l"(p) : "memory");
                else
                    asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(values[j]) : "l"(p) : "memory");
            }
            #pragma unroll
            for(U v:values) sum+=v;
        }
        if(__syncthreads_or(sum&1u)) asm volatile("trap;");
    }
    Tick elapsed=clock64()-start, ns=timer()-begin;
    __syncthreads();
    if(!tid) samples[blockIdx.x]={elapsed,ns,sm};
    output[blockIdx.x*threads+tid]=sum;
}

template<Arm arm>
void measure(const U* data, Sample* samples, U* output, U blocks, U warps, U steps,
             int rep, const std::vector<U>& reference) {
    auto kernel=prefix_load<arm>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,kernel));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,reserve));
    if(active!=1 || attr.localSizeBytes) {
        fprintf(stderr,"FAIL %s blocks=%d local=%zu\n",names[arm],active,attr.localSizeBytes);
        exit(4);
    }
    std::vector<Sample> rows(blocks);
    std::vector<U> host(blocks*threads);
    CHECK(cudaMemset(output,0xff,host.size()*sizeof(U)));
    prefix_load<arm><<<blocks,threads,reserve>>>(data,warps,steps,samples,output);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(rows.data(),samples,blocks*sizeof(Sample),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host.data(),output,host.size()*sizeof(U),cudaMemcpyDeviceToHost));
    std::set<U> seen;
    for(U b=0;b<blocks;b++) {
        auto r=rows[b];
        if(!r.cycles || !r.ns || !seen.insert(r.sm).second) {
            fprintf(stderr,"FAIL %s interval or placement CTA %u SM %u\n",names[arm],b,r.sm);
            exit(5);
        }
        for(U tid=0;tid<threads;tid++) {
            U id=b*threads+tid;
            U want=tid<32*warps ? reference[id]*(steps+warm) : 0;
            if(host[id]!=want) {
                fprintf(stderr,"FAIL %s CTA %u tid %u got=%u expected=%u\n",
                        names[arm],b,tid,host[id],want);
                exit(6);
            }
        }
        if(rep>=0) printf("%s,%u,%u,%u,%d,%u,%u,%llu,%llu,%d\n",names[arm],blocks,warps,
                          steps,rep,b,r.sm,r.cycles,r.ns,attr.numRegs);
    }
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms ||
       d.major!=12 || d.minor!=0 || d.l2CacheSize!=(96<<20)) return 3;
    std::vector<U> input(sms*words), stride(sms*threads), consecutive(sms*threads);
    for(U i=0;i<input.size();i++) {
        U v=i*747796405u+2891336453u;
        input[i]=(v^(v>>16))&~1u;
        // Invert ownership from the ascending input words.
        U base=i/words*threads, reverse=words-1-i%words;
        stride[base+reverse/8]+=input[i];
        consecutive[base+reverse/256*32+reverse%32]+=input[i];
    }
    U *data, *output;
    Sample* samples;
    CHECK(cudaMalloc(&data,input.size()*sizeof(U)));
    CHECK(cudaMalloc(&samples,sms*sizeof(Sample)));
    CHECK(cudaMalloc(&output,sms*threads*sizeof(U)));
    CHECK(cudaMemcpy(data,input.data(),input.size()*sizeof(U),cudaMemcpyHostToDevice));
    puts("arm,blocks,warps,steps,rep,cta,sm,cycles,ns,registers");
    auto arms={measure<stride_cg>,measure<consecutive_cg>,measure<stride_ca>,measure<consecutive_ca>};
    for(U blocks:{1u,sms}) for(U warps:{1u,4u,8u}) {
        for(int rep=-3;rep<9;rep++) for(int k=0;k<3;k++) {
            U steps=lengths[(rep+3+k)%3];
            for(int j=0;j<4;j++) {
                int a=(rep+4+k+j)%4;
                arms.begin()[a](data,samples,output,blocks,warps,steps,rep,
                                a%2 ? consecutive : stride);
            }
        }
    }
    CHECK(cudaFree(data));
    CHECK(cudaFree(samples));
    CHECK(cudaFree(output));
    fprintf(stderr,"PASS %s prefix loads, all lane sums and SM placements\n",d.name);
}
