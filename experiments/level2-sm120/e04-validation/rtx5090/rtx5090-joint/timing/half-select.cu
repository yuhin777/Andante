// Measure half selection and conversion in an integer/FP32 feedback chain.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Sample { uint32_t begin, end, value; };

template<int select> __device__ __forceinline__ float selected(uint32_t word) {
    float f;
    if constexpr (select == 0) {
        asm volatile("{ .reg .f16 l,h; mov.b32 {l,h},%1; cvt.f32.f16 %0,l; }"
                     : "=f"(f) : "r"(word));
    } else if constexpr (select == 1) {
        asm volatile("{ .reg .f16 l,h; mov.b32 {l,h},%1; cvt.f32.f16 %0,h; }"
                     : "=f"(f) : "r"(word));
    } else {
        float other;
        asm volatile("{ .reg .f16 l,h; mov.b32 {l,h},%2; cvt.f32.f16 %0,l; cvt.f32.f16 %1,h; }"
                     : "=f"(f), "=f"(other) : "r"(word));
        f += other;
    }
    return f;
}

template<int select> __global__ void probe(Sample* out, unsigned count) {
    unsigned id = threadIdx.x;
    unsigned v = 0x3u + id;
    unsigned begin, end;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(begin) :: "memory");
    #pragma unroll 1
    for (unsigned k = 0; k < count; k++) {
        #pragma unroll
        for (int j=0; j<8; ++j) {
            unsigned bits = 0x3c004000u | (v & 0x03ff03ffu);
            float f = selected<select>(bits);
            v = (v * 1664525u + __float_as_uint(f)) ^ 0x9e3779b9u;
        }
    }
    asm volatile("st.volatile.global.u32 [%0],%1;" :: "l"(&out[id].value),"r"(v) : "memory");
    asm volatile("mov.u32 %0, %%clock;" : "=r"(end) :: "memory");
    out[id].begin=begin; out[id].end=end;
}

void check(cudaError_t rc) { if (rc != cudaSuccess) {std::fprintf(stderr,"%s\n",cudaGetErrorString(rc)); std::exit(2);} }

int main(int argc,char** argv) {
    if (argc != 3) return 2;
    int select=std::atoi(argv[1]), repetitions=std::atoi(argv[2]);
    if(select<0 || select>2 || repetitions<1) return 2;
    Sample* device; check(cudaMalloc(&device,32*sizeof(Sample)));
    std::vector<Sample> out(32);
    for(int r=0;r<repetitions;r++) for(int pair=0;pair<2;pair++) {
        unsigned count=(r+pair)%2 ? 20:4;
        if(select==0) probe<0><<<1,32>>>(device,count);
        else if(select==1) probe<1><<<1,32>>>(device,count);
        else probe<2><<<1,32>>>(device,count);
        check(cudaGetLastError());
        check(cudaMemcpy(out.data(),device,32*sizeof(Sample),cudaMemcpyDeviceToHost));
        unsigned cycles=0;
        for(unsigned i=0;i<32;i++) {
            unsigned v=3+i;
            for(unsigned j=0;j<8*count;j++) {
                unsigned word=0x3c004000u|(v&0x03ff03ffu);
                float low=2.0f+(word&1023)*(1.0f/512);
                float high=1.0f+((word>>16)&1023)*(1.0f/1024);
                float f=select==0?low:select==1?high:low+high;
                std::uint32_t bits; std::memcpy(&bits,&f,sizeof(bits));
                v=(v*1664525u+bits)^0x9e3779b9u;
            }
            if(v!=out[i].value) { std::fprintf(stderr,"mismatch idx=%u got=%08x expected=%08x\n",i,out[i].value,v); return 1; }
            cycles=std::max(cycles,out[i].end-out[i].begin);
        }
        std::printf("HALF mode=%d rep=%d count=%u cycles=%u\n",select,r,count,cycles);
    }
    check(cudaFree(device));
}
