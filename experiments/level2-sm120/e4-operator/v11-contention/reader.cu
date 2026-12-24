// One 8-row prefix per warp. A block contains 128 / GRID warps.
// Global timestamps describe issue gates rather than memory acceptance.
#include <cuda_runtime.h>
using ns = unsigned long long;
static_assert(GRID==8 || GRID==64);
constexpr int warps_per_block=128/GRID;
constexpr int threads=32*warps_per_block;
__device__ __forceinline__ ns now_ns() {
  ns t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
__device__ __forceinline__ void wait_ns(ns target) {
  while (now_ns()<target) __nanosleep(64);
}

__global__ void mark_epoch(ns *stamp) {
  wait_ns(now_ns()+600000);
  *stamp=now_ns();
}
__global__ void lag_delay(ns interval) { wait_ns(now_ns()+interval); }

__device__ __forceinline__ uint4 read_k(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned fold(uint4 v) {
  return (v.x^v.y)+(v.z^v.w);
}
__global__ void sweep_data(const uint4 *p) {
  __shared__ volatile unsigned scratch[256];
  unsigned sum=0;
  for (int t=blockIdx.x*256+threadIdx.x; t<(384<<16); t+=1024*256) sum+=fold(read_k(p+t));
  scratch[threadIdx.x]=sum;
}

__global__ __launch_bounds__(threads) void index_reader(
    const uint4 *keys, int length, int fan, int local, int ratio, int period, int math_ns, ns *trace) {
  unsigned t=blockIdx.x*warps_per_block + threadIdx.x/32, lane=threadIdx.x%32;
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  int halves=2*(((length-1024+8*(int(t)+1)-local)/ratio+15)/16);
  auto p=keys+size_t(t/fan)*(length/ratio/16)*68;
  unsigned sum=0,late=0;
  ns slip=0,peak=0,last=0;
  __syncthreads();
  ns begin=now_ns();
  ns clk=clock64();
  if (math_ns) {
    float u=(threadIdx.x+1)*0.0001f;
    do {
      #pragma unroll
      for(int i=0;i<64;i++) u=__fmaf_rn(u,.999999f,.000001f);
    } while(now_ns()<begin+math_ns);
    last=now_ns();
    sum=__float_as_uint(u);
  } else {
    // Each half loads 16 contiguous data sectors and one of two scale
    // sectors. Keep up to eight halves in flight, carrying no deadline debt.
    #pragma unroll 1
    for (int h=0;h<halves;h+=8) {
      uint4 values[8],scales[8];
      #pragma unroll
      for(int j=0;j<8;j++) {
        int i=h+j;
        if (i<halves) {
          auto g=p+(i/2)*68;
          ns target=begin+ns(i)*8*period*1000/2730;
          ns gate;
          do {gate=now_ns();} while(gate<target);
          values[j]=read_k(g+(i%2)*32+lane);
          if(lane<2) scales[j]=read_k(g+64+(i%2)*2+lane);
          ns diff=gate-target;
          slip+=diff;
          peak=peak>diff?peak:diff;
          late+=(diff*2730 >= 8*period*1000);
          last=gate;
        }
      }
      #pragma unroll
      for(int j=0;j<8;j++) if(h+j<halves) {
        sum+=fold(values[j]);
        if(lane<2) sum+=fold(scales[j]);
      }
    }
  }
  for(int d=16;d>0;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  __syncwarp();
  ns elapsed_cycles=clock64()-clk;
  ns end=now_ns();
  if (!lane) {
    auto x=trace+9*t;
    x[0]=begin; x[1]=last; x[2]=end; x[3]=sm; x[4]=sum;
    x[5]=slip; x[6]=peak; x[7]=late; x[8]=elapsed_cycles;
  }
}

extern "C" int resources(int *x) {
  cudaFuncAttributes a{};
  auto e=cudaFuncGetAttributes(&a,index_reader);
  if (e!=cudaSuccess) return e;
  x[0]=a.numRegs; x[1]=a.sharedSizeBytes; x[2]=a.localSizeBytes;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(x+3,index_reader,threads,0);
}
extern "C" int flush(cudaStream_t s,const uint4 *p) {
  sweep_data<<<1024,256,0,s>>>(p); return cudaGetLastError();
}
extern "C" int mark(cudaStream_t s,ns *x) {
  mark_epoch<<<1,1,0,s>>>(x); return cudaGetLastError();
}
extern "C" int delay(cudaStream_t s,int d) {
  lag_delay<<<1,1,0,s>>>(d); return cudaGetLastError();
}
extern "C" int reader(cudaStream_t s,const uint4 *k,int length,int fan,int local,int ratio,
                      int period,int math_ns,ns *trace) {
  index_reader<<<GRID,threads,0,s>>>(k,length,fan,local,ratio,period,math_ns,trace);
  return cudaGetLastError();
}
