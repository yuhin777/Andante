// Check observable shared values and address intermediates across control edges.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
struct Result { unsigned x, y, escaped; };
template<int mode> __global__ void address_edges(Result* out) {
    __shared__ unsigned mem[64];
    const unsigned lane=threadIdx.x;
    mem[lane]=1000+lane; mem[lane+32]=1032+lane; __syncthreads();
    unsigned base=static_cast<unsigned>(__cvta_generic_to_shared(mem));
    unsigned offset=4*lane,x,y,escaped=0;
    if constexpr(mode==0) {
        asm volatile("{ .reg .u32 root,t,at; add.u32 root,%2,%3; ld.volatile.shared.b32 %0,[root]; add.u32 t,%2,16; add.u32 at,t,%3; ld.volatile.shared.b32 %1,[at]; }"
                     : "=&r"(x),"=&r"(y):"r"(base),"r"(offset):"memory");
    } else if constexpr(mode==1) {
        asm volatile("{ .reg .u32 root,t,at; add.u32 root,%3,%4; ld.volatile.shared.b32 %0,[root]; add.u32 t,%3,16; add.u32 at,t,%4; ld.volatile.shared.b32 %1,[at]; { sub.u32 %2,at,%3; } }"
                     : "=&r"(x),"=&r"(y),"=&r"(escaped):"r"(base),"r"(offset):"memory");
    } else if constexpr(mode==2) {
        asm volatile("{ .reg .u32 root,t,at; add.u32 root,%2,%3; ld.volatile.shared.b32 %0,[root]; add.u32 root,root,4; add.u32 t,%2,16; add.u32 at,t,%3; ld.volatile.shared.b32 %1,[at]; }"
                     : "=&r"(x),"=&r"(y):"r"(base),"r"(offset):"memory");
    } else if constexpr(mode==3) {
        asm volatile("{ .reg .pred p; .reg .u32 root,t,at; add.u32 root,%2,%3; ld.volatile.shared.b32 %0,[root]; setp.eq.u32 p,%3,0; mov.u32 t,%2; @!p add.u32 t,%2,16; add.u32 at,t,%3; ld.volatile.shared.b32 %1,[at]; }"
                     : "=&r"(x),"=&r"(y):"r"(base),"r"(offset):"memory");
    } else {
        asm volatile("{ .reg .u32 root,t,at; .reg .pred p; add.u32 root,%2,%3; ld.volatile.shared.b32 %0,[root]; setp.eq.u32 p,%3,0; @p bra SAME; add.u32 t,%2,16; bra MERGE; SAME: mov.u32 t,%2; MERGE: add.u32 at,t,%3; ld.volatile.shared.b32 %1,[at]; }"
                     : "=&r"(x),"=&r"(y):"r"(base),"r"(offset):"memory");
    }
    out[lane]={x,y,escaped};
}
static void check(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(2);}}
int main(){
    Result* gpu;Result host[32];
    check(cudaMalloc(&gpu,sizeof(host)));
    for(int m=0;m<5;m++) {
        if(m==0)address_edges<0><<<1,32>>>(gpu);
        if(m==1)address_edges<1><<<1,32>>>(gpu);
        if(m==2)address_edges<2><<<1,32>>>(gpu);
        if(m==3)address_edges<3><<<1,32>>>(gpu);
        if(m==4)address_edges<4><<<1,32>>>(gpu);
        check(cudaGetLastError());check(cudaMemcpy(host,gpu,sizeof(host),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<32;i++){
            const auto& r=host[i];
            if(r.x!=1000+i || r.y!=1000+i+((m>=3 && i==0)?0:4) || r.escaped!=(m==1?16+4*i:0)){
                std::fprintf(stderr,"mismatch mode %d lane %u: %u %u %u\n",m,i,r.x,r.y,r.escaped);return 1;
            }
        }
        std::printf("PASS mode=%d\n",m);
    }
    check(cudaFree(gpu));
}
