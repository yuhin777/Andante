struct Probe {
    const uint4* data;
    unsigned* checksum;
    unsigned long long* ticks;
    int kind, fan;
};
using U32=unsigned;
__device__ __forceinline__ void init_probe(char*,Probe) {}
__device__ __forceinline__ U32 load_line(const uint4* p) {
    uint4 a;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p):"memory");
    return a.x+a.y+a.z+a.w;
}
__device__ __forceinline__ void run_probe(char*,Probe pr,int tid) {
    const int m=pr.fan, count=m*256;
    const unsigned long long start=clock64();
    const auto key=pr.data+((blockIdx.x/m)&1023)*(1024*68);
    const auto scale=key+1024*64;
    U32 sum=0;
    if(pr.kind) {
        // Keep the 1024 B and 64 B loads of each 16-Key frame together.
        // A different warp takes the scales in alternating frames.
        #pragma unroll 4
        for(int t=0;t<count;t++) {
            sum+=load_line(key+64*t+tid);
            if ((tid&31)<4 && (tid>>5)==(t&1))
                sum+=load_line(scale+4*t+(tid&3));
        }
    }
    U32 total=__reduce_add_sync(0xffffffff,sum);
    if((tid&31)==0) {
        int i=2*blockIdx.x+(tid>>5);
        pr.checksum[i]=total;
        pr.ticks[i]=clock64()-start;
    }
}
