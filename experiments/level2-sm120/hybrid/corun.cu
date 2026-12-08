// Independent coalesced pointer chains with memory or arithmetic neighbors.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(2); }} while(0)
using U = unsigned;
using Tick = unsigned long long;
constexpr U sms=170, max_warps=16, reserve=52*1024, stride=sms*max_warps*32;
constexpr U steps=8191, arithmetic=256, mul=1664525u, add=1013904223u;
struct Sample { Tick start,end,ns; U sm; };
struct Arm { const char* name; U aux; bool compute; };
constexpr Arm arms[]={{"solo",0,false},{"load",4,false},{"load",8,false},
                      {"compute",4,true},{"compute",8,true}};

__global__ void initialize(U* data,U span) {
    for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<stride*span;i+=gridDim.x*blockDim.x)
        data[i]=(i+stride)%(stride*span);
}

__device__ __forceinline__ Tick timer() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

__global__ void corun(const U* data,U fg,bool compute,Sample* records,U* result) {
    U warp=threadIdx.x/32, lane=threadIdx.x%32, sm;
    U x=(warp*sms+blockIdx.x)*32+lane;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    __syncthreads();
    Tick begin=timer(), start=clock64();
    if(compute && warp>=fg) {
        #pragma unroll 1
        for(U i=0;i<steps;i++) {
            #pragma unroll
            for(U j=0;j<arithmetic;j++)
                asm volatile("mad.lo.u32 %0,%0,%1,%2;" : "+r"(x) : "r"(mul),"r"(add));
        }
    } else {
        #pragma unroll 1
        for(U i=0;i<steps;i++)
            asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(x) : "l"(data+x) : "memory");
    }
    // Full 32-step LCG periods preserve the low five bits as well.
    if(!__all_sync(0xffffffffu,(x&31u)==lane)) asm volatile("trap;");
    Tick end=clock64(), ns=timer()-begin;
    // No CTA join or output store contributes to a warp's endpoint.
    __syncthreads();
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(!lane) records[id/32]={start,end,ns,sm};
    result[id]=x;
}

// Exponentiate the affine transform modulo 2^32 for the compute oracle.
U advance(U x) {
    U a=mul,b=add;
    for(U n=steps*arithmetic;n;n>>=1) {
        if(n&1u) x=a*x+b;
        b=a*b+b;
        a*=a;
    }
    return x;
}

Tick elapsed(const Sample& s) { return s.end-s.start; }

void run(U* data,Sample* records,U* result,U span,U fg,Arm arm,int rep,int regs) {
    U warps=fg+arm.aux;
    std::vector<Sample> rows(sms*warps);
    std::vector<U> host(sms*warps*32);
    CHECK(cudaMemset(result,0xff,host.size()*sizeof(U)));
    corun<<<sms,warps*32,reserve>>>(data,fg,arm.compute,records,result);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(rows.data(),records,rows.size()*sizeof(Sample),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host.data(),result,host.size()*sizeof(U),cudaMemcpyDeviceToHost));
    std::set<U> seen;
    for(U b=0;b<sms;b++) {
        Sample* p=rows.data()+b*warps;
        if(!seen.insert(p[0].sm).second) {
            fprintf(stderr,"FAIL duplicate SM %u\n",p[0].sm);
            exit(5);
        }
        Tick first=p[0].start,last=p[0].end,aux_start=0,aux_end=~Tick(0);
        for(U w=0;w<warps;w++) {
            auto s=p[w];
            if(s.end<=s.start || !s.ns || s.sm!=p[0].sm) {
                fprintf(stderr,"FAIL interval or placement CTA %u warp %u\n",b,w);
                exit(5);
            }
            if(w<fg) {
                first=std::min(first,s.start);
                last=std::max(last,s.end);
            } else {
                aux_start=std::max(aux_start,s.start);
                aux_end=std::min(aux_end,s.end);
            }
            for(U l=0;l<32;l++) {
                U initial=(w*sms+b)*32+l;
                U want=(arm.compute && w>=fg) ? advance(initial) : initial+(steps%span)*stride;
                U got=host[(b*warps+w)*32+l];
                if(got!=want) {
                    fprintf(stderr,"FAIL CTA %u warp %u lane %u got %u expected %u\n",b,w,l,got,want);
                    exit(6);
                }
            }
        }
        if(rep<0) continue;
        std::sort(p,p+fg,[](Sample a,Sample b){ return elapsed(a)<elapsed(b); });
        Tick left=std::max(first,aux_start),right=std::min(last,aux_end);
        Tick overlap=arm.aux && right>left ? right-left : 0;
        printf("%u,%u,%s,%u,%u,%d,%u,%u,%llu,%llu,%llu,%llu,%llu,%d\n",
               span,fg,arm.name,arm.aux,steps,rep,b,p[0].sm,elapsed(p[fg/2]),p[fg/2].ns,
               elapsed(p[fg-1]),last-first,overlap,regs);
    }
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms ||
       d.major!=12 || d.minor!=0 || d.l2CacheSize!=(96<<20)) return 3;
    CHECK(cudaFuncSetAttribute(corun,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,corun));
    for(U fg:{1u,4u,8u}) for(Arm arm:arms) {
        int active;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,corun,32*(fg+arm.aux),reserve));
        if(active!=1 || attr.localSizeBytes) {
            fprintf(stderr,"FAIL blocks=%d local=%zu\n",active,attr.localSizeBytes);
            return 4;
        }
    }
    U *data,*result;
    Sample* records;
    CHECK(cudaMalloc(&data,stride*8192*sizeof(U)));
    CHECK(cudaMalloc(&result,stride*sizeof(U)));
    CHECK(cudaMalloc(&records,sms*max_warps*sizeof(Sample)));
    puts("span,fg,arm,aux,steps,rep,cta,sm,fg_cycles,fg_ns,fg_max,fg_window,overlap,registers");
    for(U span:{64u,8192u}) {
        initialize<<<sms,256>>>(data,span);
        CHECK(cudaGetLastError());
        for(int rep=-2;rep<9;rep++) for(U fg:{1u,4u,8u}) for(int j=0;j<5;j++)
            run(data,records,result,span,fg,arms[(rep+j+5)%5],rep,attr.numRegs);
    }
    CHECK(cudaFree(records));
    CHECK(cudaFree(result));
    CHECK(cudaFree(data));
    fprintf(stderr,"PASS %s co-run endpoints, all lanes and SM placements\n",d.name);
}
