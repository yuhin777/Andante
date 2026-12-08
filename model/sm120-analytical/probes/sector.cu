// Synthetic scalar and vector gathers with controlled sector reuse.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { auto e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(2); }} while(0)
using U = unsigned;
using Tick = unsigned long long;
using Byte = unsigned char;
constexpr U sms=170, reserve=52*1024, depth=8, rows=8192, warm_rows=256;
#ifdef SECTOR_MIDDLE
constexpr U spans[]={2048};
#else
constexpr U spans[]={warm_rows,rows};
#endif
enum Layout { full, half_row, paired };
const char* names[]={"full","half","paired"};

// Even halfwords keep the runtime address dependency zero for every lane.
__host__ __device__ U datum(U i) {
    U v=i*747796405u+2891336453u;
    return (v^(v>>16))&65534u;
}

__global__ void initialize(unsigned short* p, U n) {
    for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        p[i]=static_cast<unsigned short>(datum(i));
}

#ifdef SECTOR_CA
#define SECTOR_CACHE "ca"
#else
#define SECTOR_CACHE "cg"
#endif

template<U width>
__device__ __forceinline__ U load(const Byte* p) {
    if constexpr(width==2) {
        unsigned short v;
        asm volatile("ld.global." SECTOR_CACHE ".u16 %0,[%1];":"=h"(v):"l"(p):"memory");
        return v;
    } else if constexpr(width==4) {
        U v;
        asm volatile("ld.global." SECTOR_CACHE ".u32 %0,[%1];":"=r"(v):"l"(p):"memory");
        return v;
    } else {
        U a,b,c,d;
        asm volatile("ld.global." SECTOR_CACHE ".v4.u32 {%0,%1,%2,%3},[%4];"
                     :"=r"(a),"=r"(b),"=r"(c),"=r"(d):"l"(p):"memory");
        return (a+b)+(c+d);
    }
}

template<U width, Layout layout, bool chained>
__global__ void gather(const Byte* p, U pitch, U span, U rounds, U* sums, Tick* cycles) {
    constexpr U warp_rows=32*depth*width/128;
    constexpr U group=(layout==full ? 32 : 16)/width;
    U warp=threadIdx.x/32, lane=threadIdx.x%32;
    U stripe=blockDim.x/32*warp_rows;
    U row=(layout==paired ? warp&~1u : warp)*warp_rows+lane/group;
    U column=(lane%group)*width+(layout==paired ? (warp&1)*16 : 0);
    U acc=0;
    __syncthreads();
    Tick start=clock64();
    #pragma unroll 1
    for(U i=0;i<rounds;i++) {
        U first=blockIdx.x*span+((i*stripe)&(span-1))+row;
        U values[depth];
        #pragma unroll
        for(U k=0;k<depth;k++) {
            U next=layout==half_row ? 0 : (k/4)*(32/group);
            U col=layout==half_row ? k*16 : (k%4)*32;
            // A possible 16-byte displacement depends on every prior result
            // in the chain, or on the preceding burst for independent loads.
            const Byte* addr=p+(first+next)*pitch+column+col+((acc&1u)<<4);
            U v=load<width>(addr);
            if constexpr(chained) acc+=v;
            else values[k]=v;
        }
        if constexpr(!chained) {
            #pragma unroll
            for(U k=0;k<depth;k++) acc+=values[k];
        }
    }
    // Make the last load contribute to the timed interval for all warps.
    if(__syncthreads_or(acc&1u)) asm volatile("trap;");
    if(!threadIdx.x) cycles[blockIdx.x]=clock64()-start;
    sums[blockIdx.x*blockDim.x+threadIdx.x]=acc;
}

// Host reference iterates the rows and columns owned by each lane. It does
// not replay the sequence of burst addresses or use the dependency bit.
template<U width>
U expected(U tid, U warps, U pitch, U span, Layout layout) {
    U lanes=(layout==full ? 32 : 16)/width;
    U warp=(tid/32)%warps, lane=tid%32;
    U block=tid/(32*warps), warp_rows=2*width;
    U start=(layout==paired ? warp/2*2 : warp)*warp_rows;
    U column=(lane%lanes)*width+(layout==paired ? (warp%2)*16 : 0);
    U sum=0;
    for(U base=0;base<span;base+=warps*warp_rows) {
        U count=warp_rows*(layout==paired ? 2 : 1);
        for(U r=lane/lanes;r<count;r+=32/lanes) {
            U addr=(block*span+base+start+r)*pitch;
            for(U c=column;c<128;c+=(layout==half_row ? 16 : 32)) {
                U h=(addr+c)/2;
                if constexpr(width==2) sum+=datum(h);
                else for(U j=0;j<width/2;j+=2)
                    sum+=datum(h+j)+(datum(h+j+1)<<16);
            }
        }
    }
    return sum*(rows/span);
}

template<U width, Layout layout, bool chained>
void measure(Byte* p, U* sums, Tick* cycles, U blocks, U warps, U pitch, U span,
             const std::vector<U>& reference) {
    auto kernel=gather<width,layout,chained>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
    const U rounds=rows/(warps*2*width);
    const U unique=warps*depth*width;
    std::vector<Tick> elapsed(blocks);
    std::vector<U> result(reference.size());
    for(int rep=-3;rep<9;rep++) {
        gather<width,layout,chained><<<blocks,warps*32,reserve>>>(p,pitch,span,rounds,sums,cycles);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(elapsed.data(),cycles,blocks*sizeof(Tick),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(result.data(),sums,result.size()*sizeof(U),cudaMemcpyDeviceToHost));
        for(U j=0;j<result.size();j++) if(result[j]!=reference[j]) {
            fprintf(stderr,"FAIL %s width=%u pitch=%u tid=%u got=%u expected=%u\n",
                    names[layout],width,pitch,j,result[j],reference[j]);
            exit(4);
        }
        std::sort(elapsed.begin(),elapsed.end());
        if(!elapsed.front()) exit(5);
        if(rep>=0) printf("%s,%u,%u,%u,%u,%s,%s,%u,%u,%u,%d,%.6f,%.6f\n",
            span==rows ? "stream" : span==warm_rows ? "warm" : "middle",blocks,warps,width,pitch,names[layout],
            chained ? "chain" : "independent",rounds,layout==full ? unique : 2*unique,
            unique,rep,double(elapsed[blocks/2])/rounds,double(elapsed.back())/rounds);
    }
}

template<U width, Layout layout>
void run(Byte* p, U* sums, Tick* cycles, U blocks, U warps, U pitch, U span) {
    std::vector<U> reference(blocks*warps*32);
    for(U j=0;j<reference.size();j++) reference[j]=expected<width>(j,warps,pitch,span,layout);
    measure<width,layout,false>(p,sums,cycles,blocks,warps,pitch,span,reference);
    measure<width,layout,true>(p,sums,cycles,blocks,warps,pitch,span,reference);
}

template<U width>
void sweep(Byte* p, U* sums, Tick* cycles, U blocks, U warps, U pitch, U span) {
    run<width,full>(p,sums,cycles,blocks,warps,pitch,span);
    run<width,half_row>(p,sums,cycles,blocks,warps,pitch,span);
    if(warps==8) run<width,paired>(p,sums,cycles,blocks,warps,pitch,span);
}

int main() {
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sms) return 3;
    Byte* p;
    U* sums;
    Tick* cycles;
    constexpr U bytes=sms*rows*768;
    CHECK(cudaMalloc(&p,bytes));
    CHECK(cudaMalloc(&sums,sms*256*sizeof(U)));
    CHECK(cudaMalloc(&cycles,sms*sizeof(Tick)));
    initialize<<<sms,256>>>(reinterpret_cast<unsigned short*>(p),bytes/2);
    CHECK(cudaGetLastError());
    puts("regime,blocks,warps,lane_bytes,pitch_bytes,layout,dependency,rounds,"
         "issued_sectors,unique_sectors,rep,median_cycles,max_cycles");
    for(U span:spans) for(U pitch:{128u,576u,768u}) for(U warps:{1u,8u}) {
        sweep<2>(p,sums,cycles,sms,warps,pitch,span);
        sweep<4>(p,sums,cycles,sms,warps,pitch,span);
        sweep<16>(p,sums,cycles,sms,warps,pitch,span);
    }
    for(U pitch:{128u,576u,768u}) sweep<16>(p,sums,cycles,1,1,pitch,spans[0]);
    fprintf(stderr,"PASS %s sector layouts, dependencies and all lane sums cache=." SECTOR_CACHE "\n",d.name);
}
