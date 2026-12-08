// Synthetic 16-bit loads with controlled shared pointer dependencies.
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
using Half = unsigned short;
constexpr U sms=170, threads=256, reserve=96*1024, pitch=576, rows=2048;
constexpr U depth=16, tile=4*depth, lengths[]={64,256,1024};
static_assert(rows*sizeof(Tick)<=reserve);
enum Arm { direct, generic, early, late };
constexpr const char* names[]={"direct","generic","early","late"};
struct Sample { Tick cycles,ns; U sm; };

__host__ __device__ U datum(U i) {
    U v=i*747796405u+2891336453u;
    return (v^(v>>16))&65534u;
}

__global__ void initialize(Half* p, U n) {
    for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        p[i]=static_cast<Half>(datum(i));
}

__device__ __forceinline__ Tick timer() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

template<Arm arm, U groups>
__global__ void indirect(Tick base, U span, U steps, Sample* samples, U* output) {
    extern __shared__ Tick table[];
    U warp=threadIdx.x/32, lane=threadIdx.x%32, sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    Tick origin=base+blockIdx.x*span*pitch;
    if constexpr(arm==early || arm==late) {
        for(U i=threadIdx.x;i<span;i+=threads) table[i]=origin+i*pitch;
    }
    U shared=static_cast<U>(__cvta_generic_to_shared(table));
    U column=warp*16+(lane/4)*2;
    U sums[groups]={};
    __syncthreads();
    Tick begin=timer(), start=clock64();
    #pragma unroll 1
    for(U i=0;i<steps;i++) {
        U first=((i*tile)&(span-1))+(lane%4);
        U gate=sums[0]&1u;
        Tick ptr[depth];
        #pragma unroll
        for(U k=0;k<depth;k++) {
            U row=first+4*k;
            if constexpr(arm==early || arm==late) {
                if constexpr(arm==late) row^=gate;
                U addr=shared+row*8;
                asm volatile("ld.shared.u64 %0,[%1];" : "=l"(ptr[k]) : "r"(addr) : "memory");
            } else {
                ptr[k]=origin+row*pitch;
            }
        }
        Half values[depth];
        #pragma unroll
        for(U k=0;k<depth;k++) {
            Tick addr=ptr[k]+column;
            if constexpr(arm!=late) addr+=gate*2;
            if constexpr(arm==direct)
                asm volatile("ld.global.u16 %0,[%1];" : "=h"(values[k]) : "l"(addr) : "memory");
            else
                asm volatile("ld.u16 %0,[%1];" : "=h"(values[k]) : "l"(addr) : "memory");
        }
        U acc=sums[0];
        #pragma unroll
        for(U k=0;k<depth;k++) acc+=values[k];
        // Rotate registers so the next dependent use is groups steps away.
        #pragma unroll
        for(U g=1;g<groups;g++) sums[g-1]=sums[g];
        sums[groups-1]=acc;
    }
    U bits=0;
    #pragma unroll
    for(U g=0;g<groups;g++) bits|=sums[g];
    if(__syncthreads_or(bits&1u)) asm volatile("trap;");
    Tick elapsed=clock64()-start, ns=timer()-begin;
    if(!threadIdx.x) samples[blockIdx.x]={elapsed,ns,sm};
    U id=blockIdx.x*threads+threadIdx.x;
    #pragma unroll
    for(U g=0;g<groups;g++) output[id*groups+g]=sums[g];
}

// Sum each lane's column over one full sweep per group for the shortest
// run. The small footprint repeats the same tile in every group.
template<U groups>
std::vector<U> reference(U span) {
    std::vector<U> result(sms*threads*groups);
    for(U id=0;id<sms*threads;id++) {
        U tid=id%threads, column=(tid/32)*8+(tid%32)/4;
        for(U r=tid%4;r<span;r+=4) {
            U index=((id/threads)*span+r)*(pitch/2)+column;
            result[id*groups+(r/tile)%groups]+=datum(index);
        }
        for(U g=0;g<groups;g++) {
            U* lane=&result[id*groups];
            if(span==tile && g) lane[g]=lane[0];
        }
    }
    U repeats=lengths[0]/std::max(span/tile,groups);
    for(U& v:result) v*=repeats;
    return result;
}

template<Arm arm, U groups>
void measure(Tick base, Sample* samples, U* output, U span, U steps, int rep,
             const std::vector<U>& expected) {
    auto kernel=indirect<arm,groups>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,kernel));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,reserve));
    if(active!=1 || attr.localSizeBytes) {
        fprintf(stderr,"FAIL %s groups=%u blocks=%d local=%zu\n",names[arm],groups,active,attr.localSizeBytes);
        exit(4);
    }
    std::vector<Sample> records(sms);
    std::vector<U> host(expected.size());
    indirect<arm,groups><<<sms,threads,reserve>>>(base,span,steps,samples,output);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(records.data(),samples,sms*sizeof(Sample),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host.data(),output,host.size()*sizeof(U),cudaMemcpyDeviceToHost));
    std::set<U> seen;
    std::vector<Tick> cycles;
    for(auto r:records) {
        if(!r.cycles || !r.ns || !seen.insert(r.sm).second) {
            fprintf(stderr,"FAIL %s groups=%u steps=%u interval or placement sm=%u\n",
                    names[arm],groups,steps,r.sm);
            exit(5);
        }
        cycles.push_back(r.cycles);
    }
    for(U i=0;i<host.size();i++) {
        U want=expected[i]*(steps/lengths[0]);
        if(host[i]!=want) {
            fprintf(stderr,"FAIL %s span=%u groups=%u steps=%u tid=%u group=%u got=%u expected=%u\n",
                    names[arm],span,groups,steps,i/groups,i%groups,host[i],want);
            exit(6);
        }
    }
    std::sort(cycles.begin(),cycles.end());
    if(rep>=0) for(U b=0;b<sms;b++) {
        auto r=records[b];
        printf("%s,%u,%u,%u,%d,%u,%u,%llu,%llu,%d,%llu,%llu\n",names[arm],span,groups,steps,rep,
               b,r.sm,r.cycles,r.ns,attr.numRegs,cycles[sms/2],cycles.back());
    }
}

template<U groups>
void sweep(Tick base, Sample* samples, U* output, U span) {
    auto expected=reference<groups>(span);
    auto arms={measure<direct,groups>,measure<generic,groups>,measure<early,groups>,measure<late,groups>};
    for(int rep=-3;rep<9;rep++) for(int k=0;k<3;k++) {
        U steps=lengths[(rep+3+k)%3];
        for(int j=0;j<4;j++) {
            auto run=arms.begin()[(rep+4+k+j)%4];
            run(base,samples,output,span,steps,rep,expected);
        }
    }
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms ||
       d.major!=12 || d.minor!=0) return 3;
    Half* data;
    Sample* samples;
    U* output;
    constexpr U bytes=sms*rows*pitch;
    CHECK(cudaMalloc(&data,bytes));
    CHECK(cudaMalloc(&samples,sms*sizeof(Sample)));
    CHECK(cudaMalloc(&output,sms*threads*4*sizeof(U)));
    initialize<<<sms,threads>>>(data,bytes/2);
    CHECK(cudaGetLastError());
    puts("arm,rows,groups,steps,rep,cta,sm,cycles,ns,registers,median_cycles,max_cycles");
    for(U span:{tile,rows}) {
        sweep<1>(reinterpret_cast<Tick>(data),samples,output,span);
        sweep<4>(reinterpret_cast<Tick>(data),samples,output,span);
    }
    CHECK(cudaFree(data));
    CHECK(cudaFree(samples));
    CHECK(cudaFree(output));
    fprintf(stderr,"PASS %s indirect loads, all lane groups and SM placements\n",d.name);
}
