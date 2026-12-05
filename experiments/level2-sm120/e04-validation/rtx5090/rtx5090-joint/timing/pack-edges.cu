#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

enum Mode { normal, shifted, nested, predicated, indirect, split_word, signed_low, constant_zero };

template <Mode mode>
__global__ void test_pack(const uint16_t *a, const uint16_t *b,
                          const uint32_t *words, uint32_t *output) {
    const unsigned lane = threadIdx.x;
    uint32_t packed = 0, side = 0;
    uint16_t low = a[lane], high = b[lane];
    if constexpr (mode == split_word)
        asm volatile("mov.b32 {%0,%1},%2;" : "=h"(low), "=h"(high) : "r"(words[lane]));
    if constexpr (mode == constant_zero)
        asm volatile("mov.b16 %0,0; mov.b16 %1,0;" : "=h"(low), "=h"(high));
    if constexpr (mode == nested)
        asm volatile("{.reg .u32 l,h,t; .reg .b64 pair; cvt.u32.u16 l,%2; cvt.u32.u16 h,%3;"
                     "shl.b32 t,h,16; or.b32 %0,t,l; {mov.b64 pair,{l,h}; cvt.u32.u64 %1,pair;}}"
                     : "=r"(packed), "=r"(side) : "h"(low), "h"(high));
    else if constexpr (mode == predicated)
        asm volatile("{.reg .u32 l,h,t; .reg .pred p; setp.ne.u32 p,%3,0; mov.u32 t,0;"
                     "cvt.u32.u16 l,%1; cvt.u32.u16 h,%2; @p shl.b32 t,h,16; or.b32 %0,t,l;}"
                     : "=r"(packed) : "h"(low), "h"(high), "r"(lane & 1));
    else if constexpr (mode == indirect) {
        __shared__ unsigned tile[64];
        uint16_t address = uint16_t(__cvta_generic_to_shared(tile+lane));
        asm volatile("{.reg .u32 l,h,t; cvt.u32.u16 l,%2; cvt.u32.u16 h,%3;"
                     "shl.b32 t,h,16; or.b32 %0,t,l; st.shared.u32 [l],h; ld.shared.u32 %1,[l];}"
                     : "=r"(packed), "=r"(side) : "h"(address), "h"(high) : "memory");
        packed &= 0xffff0000u;
    }
    else if constexpr (mode == signed_low)
        asm volatile("{.reg .u32 l,h,t; cvt.s32.s16 l,%1; cvt.u32.u16 h,%2; shl.b32 t,h,16; or.b32 %0,t,l;}"
                     : "=r"(packed) : "h"(low), "h"(high));
    else
        asm volatile("{.reg .u32 l,h,t; cvt.u32.u16 l,%1; cvt.u32.u16 h,%2; shl.b32 t,h,%3; or.b32 %0,t,l;}"
                     : "=r"(packed) : "h"(low), "h"(high), "n"(mode==shifted?8:16));
    output[lane] = packed;
    output[64 + lane] = side;
}

int main() {
    uint16_t *a,*b; uint32_t *words,*output;
    if(cudaMalloc(&a,128)||cudaMalloc(&b,128)||cudaMalloc(&words,256)||cudaMalloc(&output,512)) return 2;
    std::vector<uint16_t> x(64),y(64); std::vector<uint32_t> p(64), result(128);
    for(unsigned i=0;i<64;++i){x[i]=i*9499u+15; y[i]=i*10357u+65535; p[i]=i*0xcba9187u+0x82df0002u;}
    if(cudaMemcpy(a,x.data(),128,cudaMemcpyHostToDevice)||cudaMemcpy(b,y.data(),128,cudaMemcpyHostToDevice)||
       cudaMemcpy(words,p.data(),256,cudaMemcpyHostToDevice)) return 2;
    for(int m=normal;m<=constant_zero;++m){
        switch(m){
#define RUN(mode) case mode: test_pack<mode><<<1,64>>>(a,b,words,output); break
        RUN(normal); RUN(shifted); RUN(nested); RUN(predicated); RUN(indirect); RUN(split_word); RUN(signed_low); RUN(constant_zero);
#undef RUN
        }
        if(cudaMemcpy(result.data(),output,512,cudaMemcpyDeviceToHost)) return 3;
        for(unsigned i=0;i<64;++i){
            uint32_t l=m==indirect?0:x[i], h=(m==predicated&&!(i&1))?0:y[i];
            if(m==signed_low) l=uint32_t(int32_t(int16_t(l)));
            uint32_t expect=m==split_word?p[i]:(l|(h<<(m==shifted?8:16)));
            if (m==constant_zero) expect=0;
            uint32_t extra=m==nested?x[i]:m==indirect?y[i]:0;
            if(result[i]!=expect||result[64+i]!=extra){std::printf("FAIL mode %d lane %u: %x %x expected %x %x\n",m,i,result[i],result[64+i],expect,extra);return 1;}
        }
        std::printf("mode %d: 128 words pass\n",m);
    }
}
