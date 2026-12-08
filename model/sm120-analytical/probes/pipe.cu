// Paired BF16 matrix updates with interchangeable operand paths.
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
constexpr U sms=170, warps=8, threads=32*warps, reserve=52*1024;
constexpr U stages=4, words=384;
static_assert(warps*stages*words*sizeof(U)<=reserve);
enum Arm { reg, shared_b, shared_fb, convert_b, convert_fb };
constexpr const char* names[]={"reg","shared","shared_fb","convert","convert_fb"};
struct Sample { Tick cycles,ns; U sm; };
struct Fragment { U a,b,c,d; };

__device__ __forceinline__ Tick timer() {
    Tick ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

__device__ __forceinline__ Fragment matrix(U addr) {
    Fragment f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(f.a),"=r"(f.b),"=r"(f.c),"=r"(f.d) : "r"(addr) : "memory");
    return f;
}

template<bool convert>
__device__ __forceinline__ U operand(U addr, float scale) {
    U out;
    if constexpr(convert) {
        unsigned short bits;
        asm volatile("ld.shared.u16 %0,[%1];" : "=h"(bits) : "r"(addr) : "memory");
        asm volatile("{\n\t"
            ".reg .b32 h; .reg .b16 lo,hi; .reg .f32 x,y;\n\t"
            "cvt.rn.f16x2.e4m3x2 h,%1;\n\t"
            "mov.b32 {lo,hi},h;\n\t"
            "cvt.f32.f16 x,lo; cvt.f32.f16 y,hi;\n\t"
            "mul.rn.f32 x,x,%2; mul.rn.f32 y,y,%2;\n\t"
            "cvt.rn.bf16x2.f32 %0,y,x;\n\t}"
            : "=r"(out) : "h"(bits),"f"(scale));
    } else {
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(out) : "r"(addr) : "memory");
    }
    return out;
}

__device__ __forceinline__ void update(float* x, Fragment a, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3])
        : "r"(a.a),"r"(a.b),"r"(a.c),"r"(a.d),"r"(b0),"r"(b1));
}

template<Arm arm, U pairs>
__global__ void pipeline(U steps, U one, U two, float scale, Sample* samples, float* output) {
    constexpr bool convert=arm==convert_b || arm==convert_fb;
    constexpr bool feedback=arm==shared_fb || arm==convert_fb;
    extern __shared__ U data[];
    U warp=threadIdx.x/32, lane=threadIdx.x%32, sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    U* tile=data+warp*stages*words;
    U a0=(warp&1) ? two : one, a1=a0+0x00800080u;
    if constexpr(arm!=reg) {
        // Per warp and stage, two 512-byte A matrices, two 128-byte
        // B planes and two zero planes for the unused feedback branch.
        #pragma unroll
        for(U s=0;s<stages;s++) {
            U* p=tile+s*words;
            #pragma unroll
            for(U j=0;j<4;j++) {
                p[j*32+lane]=a0;
                p[128+j*32+lane]=a1;
            }
            U z=s==0 ? 0x30 : s==1 ? 0x38 : s==2 ? 0x3c : 0x40;
            U bf=s==0 ? 0x3f80 : s==1 ? 0x4000 : s==2 ? 0x4040 : 0x4080;
            p[256+lane]=convert ? z*0x101u : bf*0x10001u;
            p[288+lane]=convert ? (z+8)*0x101u : (bf+128)*0x10001u;
            p[320+lane]=p[352+lane]=0;
        }
    }
    U origin=static_cast<U>(__cvta_generic_to_shared(tile));
    float sums[pairs][2][4]={};
    __syncthreads();
    Tick begin=timer(), start=clock64();
    #pragma unroll 1
    for(U base=0;base<steps;base+=4) {
        #pragma unroll
        for(U j=0;j<4;j++) {
            constexpr U bytes=words*sizeof(U);
            U p=j%pairs;
            Fragment x={a0,a0,a0,a0}, y={a1,a1,a1,a1};
            U b0=one, b1=two;
            if constexpr(arm!=reg) {
                U addr=origin+(((base/4+j)&3)*bytes);
                x=matrix(addr+16*lane);
                y=matrix(addr+512+16*lane);
                U b=addr+1024+4*lane;
                if constexpr(feedback) {
                    U bits=__float_as_uint(sums[p][0][0]) | __float_as_uint(sums[p][1][0]);
                    b+=(bits&1u)<<8;
                }
                b0=operand<convert>(b,scale);
                b1=operand<convert>(b+128,scale);
            }
            update(sums[p][0],x,b0,b1);
            update(sums[p][1],y,b0,b1);
        }
    }
    // Consume every accumulator before stopping thread zero's CTA clock.
    U bits=0;
    #pragma unroll
    for(U p=0;p<pairs;p++) {
        #pragma unroll
        for(U i=0;i<8;i++) bits|=__float_as_uint(sums[p][i/4][i%4]);
    }
    if(__syncthreads_or(bits&1u)) asm volatile("trap;");
    Tick elapsed=clock64()-start, ns=timer()-begin;
    if(!threadIdx.x) samples[blockIdx.x]={elapsed,ns,sm};
    U id=blockIdx.x*threads+threadIdx.x;
    #pragma unroll
    for(U p=0;p<pairs;p++) {
        #pragma unroll
        for(U i=0;i<8;i++) output[(id*pairs+p)*8+i]=sums[p][i/4][i%4];
    }
}

template<Arm arm, U pairs>
void run(Sample* samples, float* output) {
    auto kernel=pipeline<arm,pairs>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr,kernel));
    int active;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,reserve));
    if(active!=1 || attr.localSizeBytes) {
        fprintf(stderr,"FAIL %s pairs=%u blocks=%d local=%zu\n",
                names[arm],pairs,active,attr.localSizeBytes);
        exit(4);
    }
    std::vector<Sample> rows(sms);
    std::vector<float> host(sms*threads*pairs*8);
    constexpr U lengths[]={64,256,1024};
    for(int rep=-3;rep<9;rep++) for(int k=0;k<3;k++) {
        U steps=lengths[(k+rep+3)%3];
        pipeline<arm,pairs><<<sms,threads,reserve>>>(steps,0x3f803f80u,0x40004000u,2.f,samples,output);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(rows.data(),samples,sms*sizeof(Sample),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host.data(),output,host.size()*sizeof(float),cudaMemcpyDeviceToHost));
        std::set<U> seen;
        std::vector<Tick> cycles;
        for(auto r:rows) {
            if(!r.cycles || !r.ns || !seen.insert(r.sm).second) {
                fprintf(stderr,"FAIL %s pairs=%u steps=%u interval or placement sm=%u\n",
                        names[arm],pairs,steps,r.sm);
                exit(5);
            }
            cycles.push_back(r.cycles);
        }
        for(U id=0;id<sms*threads;id++) {
            U a=1+((id/32)&1);
            U total=(steps/pairs)*(arm==reg ? 24 : 60);
            for(U i=0;i<8*pairs;i++) {
                float expected=float(total*a*(1+(i%8)/4));
                float result=host[id*8*pairs+i];
                if(result!=expected) {
                    fprintf(stderr,"FAIL %s pairs=%u steps=%u tid=%u index=%u got=%g expected=%g\n",
                            names[arm],pairs,steps,id,i,result,expected);
                    exit(6);
                }
            }
        }
        std::sort(cycles.begin(),cycles.end());
        if(rep>=0) for(U b=0;b<sms;b++) {
            auto r=rows[b];
            printf("%s,%u,%u,%d,%u,%u,%llu,%llu,%d,%llu,%llu\n",
                   names[arm],pairs,steps,rep,b,r.sm,r.cycles,r.ns,attr.numRegs,
                   cycles[sms/2],cycles.back());
        }
    }
}

template<U pairs>
void sweep(Sample* samples, float* output) {
    run<reg,pairs>(samples,output);
    run<shared_b,pairs>(samples,output);
    run<shared_fb,pairs>(samples,output);
    run<convert_b,pairs>(samples,output);
    run<convert_fb,pairs>(samples,output);
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms ||
       d.major!=12 || d.minor!=0) return 3;
    Sample* samples;
    float* output;
    CHECK(cudaMalloc(&samples,sms*sizeof(Sample)));
    CHECK(cudaMalloc(&output,sms*threads*4*8*sizeof(float)));
    puts("arm,pairs,steps,rep,cta,sm,cycles,ns,registers,median_cycles,max_cycles");
    sweep<1>(samples,output);
    sweep<2>(samples,output);
    sweep<4>(samples,output);
    CHECK(cudaFree(samples));
    CHECK(cudaFree(output));
    fprintf(stderr,"PASS %s paired updates, all lane fragments and SM placements\n",d.name);
}
