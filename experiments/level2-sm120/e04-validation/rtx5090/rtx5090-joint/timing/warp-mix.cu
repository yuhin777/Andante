#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Sample { unsigned begin, end; float acc[4][4]; };
static void check(cudaError_t status) {
    if (status!=cudaSuccess) { std::fprintf(stderr,"%s\n", cudaGetErrorString(status)); std::exit(2); }
}
template<bool scaled, int count> __device__ __forceinline__ void execute(unsigned begin, Sample *record) {
    float acc[4][4];
    #pragma unroll
    for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++) acc[i][j]=float((begin>>31)+i+j);
    #pragma unroll
    for(int i=0;i<count;i++) {
        float *v=acc[i%4];
        if constexpr(scaled) {
            unsigned ones=0x22222222, scale=0x7f7f7f7f;
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3},%5,{0,0},%5,{0,0};"
            :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"r"(ones),"r"(scale));
        } else {
            unsigned ones=0x38383838;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
            :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"r"(ones));
        }
    }
    unsigned end;
    float sum=acc[0][0]+acc[1][0]+acc[2][0]+acc[3][0];
    asm volatile("{.reg .pred okay; setp.ge.f32 okay,%1,0f00000000; mov.u32 %0,0; @okay mov.u32 %0,%%clock;}" :"=r"(end):"f"(sum));
    record->begin=begin;record->end=end;
    #pragma unroll
    for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++) record->acc[i][j]=acc[i][j];
}
template<int n> __global__ void test(Sample* data,int other,int mode) {
    unsigned warp=threadIdx.x/32, lane=threadIdx.x%32;
    __syncthreads();
    if(warp!=0 && warp!=other) return;
    bool second=warp!=0;
    Sample* dst=&data[second*32+lane];
    bool scaled=mode&(second?2:1);
    unsigned begin=clock();
    if(scaled) execute<true,n>(begin,dst);
    else execute<false,n>(begin,dst);
}
int main(int argc,char**argv) {
    if(argc!=5)return 2;
    int other=atoi(argv[1]),mode=atoi(argv[2]),n=atoi(argv[3]),samples=atoi(argv[4]);
    if((other!=1&&other!=4)||mode<0||mode>3||(n!=32&&n!=96)||samples<1)return 2;
    Sample* dev;std::vector<Sample> out(64);check(cudaMalloc(&dev,64*sizeof(Sample)));
    for(int it=0;it<samples;it++) {
        if(n==32) test<32><<<1,160>>>(dev,other,mode);
        else test<96><<<1,160>>>(dev,other,mode);
        check(cudaGetLastError());check(cudaMemcpy(out.data(),dev,64*sizeof(Sample),cudaMemcpyDeviceToHost));
        int lo=0,hi=0;
        for(unsigned lane=0;lane<64;lane++){
            const auto &s=out[lane];
            unsigned term=(mode&(lane>=32?2:1))?64:32;
            for(int i=0;i<4;i++)for(int j=0;j<4;j++)if(s.acc[i][j]!=float(term*n/4+i+j+(s.begin>>31)))return 1;
            lo=std::min(lo,int(s.begin-out[0].begin)); hi=std::max(hi,int(s.end-out[0].begin));
        }
        std::printf("pair %d %d %d %d %d %u %u\n",other,mode,n,it,hi-lo,out[0].end-out[0].begin,out[32].end-out[32].begin);
    }
    check(cudaFree(dev));
}
