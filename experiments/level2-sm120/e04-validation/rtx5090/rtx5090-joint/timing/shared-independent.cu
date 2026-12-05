// Measure a block of independent scalar word loads with consumed values.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <limits>
struct Sample { unsigned begin, end, checksum; };
template<unsigned offset> __device__ __forceinline__ unsigned load_word(unsigned base) {
    unsigned value;
    asm volatile("ld.volatile.shared.b32 %0,[%1+%2];":"=r"(value):"r"(base),"n"(offset):"memory");
    return value;
}
__global__ void independent(Sample* out,unsigned count,unsigned stride) {
    __shared__ unsigned words[4096];
    unsigned tid=threadIdx.x, lane=tid%32, warp=tid/32;
    for(unsigned i=tid;i<4096;i+=blockDim.x)words[i]=i*17+3;
    __syncthreads();
    unsigned index=warp*32+lane*stride;
    unsigned base=static_cast<unsigned>(__cvta_generic_to_shared(&words[index]));
    unsigned a[8]={}, begin, end;
    asm volatile("mov.u32 %0,%%clock;":"=r"(begin)::"memory");
    #pragma unroll 1
    for(unsigned k=0;k<count;k++) {
        unsigned v[8];
        v[0]=load_word<0>(base);
        v[1]=load_word<128>(base);
        v[2]=load_word<256>(base);
        v[3]=load_word<384>(base);
        v[4]=load_word<512>(base);
        v[5]=load_word<640>(base);
        v[6]=load_word<768>(base);
        v[7]=load_word<896>(base);
        #pragma unroll
        for(int j=0;j<8;j++) a[j]+=v[j];
    }
    unsigned sum=0;
    #pragma unroll
    for(int j=0;j<8;j++)sum+=a[j];
    asm volatile("st.volatile.global.u32 [%0],%1;"::"l"(&out[tid].checksum),"r"(sum):"memory");
    asm volatile("mov.u32 %0,%%clock;":"=r"(end)::"memory");
    out[tid].begin=begin;out[tid].end=end;
}
static void check(cudaError_t rc){if(rc!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(rc));std::exit(2);}}
int main(int argc,char**argv) {
    if(argc!=4)return 2;
    int warps=std::atoi(argv[1]), stride=std::atoi(argv[2]),reps=std::atoi(argv[3]);
    if((warps!=1&&warps!=4&&warps!=8&&warps!=16)||(stride!=1&&stride!=8)||reps<1)return 2;
    Sample* dev;std::vector<Sample> out(warps*32);check(cudaMalloc(&dev,out.size()*sizeof(Sample)));
    for(int rep=0;rep<reps;rep++)for(int pair=0;pair<2;pair++) {
        unsigned count=((rep+pair)&1)?20:4;
        independent<<<1,warps*32>>>(dev,count,stride);check(cudaGetLastError());
        check(cudaMemcpy(out.data(),dev,out.size()*sizeof(Sample),cudaMemcpyDeviceToHost));
        unsigned lo=std::numeric_limits<unsigned>::max(),hi=0;
        for(unsigned i=0;i<out.size();i++) {
            unsigned idx=(i/32)*32+(i%32)*stride;
            unsigned want=count*(8*(idx*17+3)+28*32*17);
            if(out[i].checksum!=want){std::fprintf(stderr,"bad lane %u\n",i);return 1;}
            lo=std::min(lo,out[i].begin);hi=std::max(hi,out[i].end);
        }
        std::printf("INDEP warps=%d stride=%d rep=%d count=%u cycles=%u\n",warps,stride,rep,count,hi-lo);
    }
    check(cudaFree(dev));
}
