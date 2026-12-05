// Keep the loaded shared address on the recurrence for every timed operation.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <vector>

struct Sample { unsigned begin, end, value, checksum; };
template<int form> __global__ void chase(Sample* out, unsigned iters, unsigned stride) {
    __shared__ unsigned words[1024];
    unsigned lane = threadIdx.x;
    unsigned idx = stride == 99 ? (lane == 1 ? 0 : lane) : lane * stride;
    unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(words));
    unsigned ptr=base+idx*4;
    for (unsigned i=lane;i<1024;i+=blockDim.x)
        words[i]=i>=4 ? base+(i-4)*4 : 0;
    __syncthreads();
    unsigned checksum=0, begin, end;
    asm volatile("mov.u32 %0,%%clock;" : "=r"(begin) :: "memory");
    #pragma unroll 1
    for(unsigned t=0;t<iters;t++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            if constexpr(form==0) {
                asm volatile("ld.volatile.shared.b32 %0,[%0+16];":"+r"(ptr)::"memory");
            } else if constexpr(form==1) {
                asm volatile("{ .reg .b32 next; add.u32 next,%0,16; ld.volatile.shared.b32 %0,[next]; }":"+r"(ptr)::"memory");
            } else {
                unsigned next;
                asm volatile("add.u32 %0,%1,16;":"=r"(next):"r"(ptr));
                asm volatile("ld.volatile.shared.b32 %0,[%1];":"=r"(ptr):"r"(next):"memory");
                asm volatile("add.u32 %0,%0,%1;":"+r"(checksum):"r"(next));
            }
        }
    }
    asm volatile("st.volatile.global.u32 [%0],%1;"::"l"(&out[lane].value),"r"(ptr-base):"memory");
    asm volatile("mov.u32 %0,%%clock;" : "=r"(end) :: "memory");
    out[lane].begin=begin;out[lane].end=end;
    out[lane].checksum=checksum - (form==2 ? iters*8*(base+16):0);
}

static void check(cudaError_t rc) {
    if(rc!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(rc)); std::exit(2); }
}
int main(int argc,char**argv) {
    if(argc!=5)return 2;
    unsigned active=std::atoi(argv[4]); if(active<1 || active>32)return 2;
    int form=std::atoi(argv[1]),stride=std::atoi(argv[2]), reps=std::atoi(argv[3]);
    if(form<0||form>2||(stride!=0&&stride!=1&&stride!=2&&stride!=4&&stride!=8&&stride!=16&&stride!=32&&stride!=99)||reps<1)return 2;
    Sample *dev;check(cudaMalloc(&dev,32*sizeof(Sample)));std::vector<Sample> out(32);
    for(int r=0;r<reps;r++)for(int k=0;k<2;k++) {
        unsigned count=((r+k)&1)?20:4;
        if(form==0) chase<0><<<1,active>>>(dev,count,stride);
        else if(form==1) chase<1><<<1,active>>>(dev,count,stride);
        else chase<2><<<1,active>>>(dev,count,stride);
        check(cudaGetLastError());check(cudaMemcpy(out.data(),dev,32*sizeof(Sample),cudaMemcpyDeviceToHost));
        unsigned cyc=0;
        for(unsigned i=0;i<active;i++){
            unsigned addr=4*(stride==99 ? (i==1?0:i) : i*stride);
            if(out[i].value!=addr || out[i].checksum!=(form==2 ? count*8*addr:0)) {
                std::fprintf(stderr,"lane %u expected %u observed %u checksum %u\n",i,addr,out[i].value,out[i].checksum);
                return 1;
            }
            cyc=std::max(cyc,out[i].end-out[i].begin);
        }
        std::printf("SHARED form=%d stride=%d rep=%d count=%u cycles=%u\n",form,stride,r,count,cyc);
    }
    check(cudaFree(dev));
}
