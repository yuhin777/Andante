// Read the exact archived tile footprints without sharing data with the real consumer.
// One warp per tile keeps the proxy's SM footprint small. It still competes for issue slots.
#include <cuda_runtime.h>
using tick = unsigned long long;
__device__ __forceinline__ tick time_ns() {
  tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
__device__ __forceinline__ void until(tick target) {
  while (time_ns() < target) __nanosleep(64);
}
__global__ void delay(tick ns) { until(time_ns()+ns); }
__device__ __forceinline__ unsigned vector_read(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
  return (v.x ^ v.z) + (v.y ^ v.w);
}
__global__ void condition(const uint4* p, int count, unsigned* out) {
  unsigned sum=0;
  for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=gridDim.x*blockDim.x)
    sum ^= vector_read(p+i);
  out[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}

__device__ __forceinline__ unsigned walk(const uint4* p, int vectors, tick start, unsigned ns) {
  // Up to 8 KiB in flight per warp. Absolute pacing cannot accumulate a new delay per miss.
  unsigned sum=0;
  for (int j=0;j<vectors;j+=512) {
    unsigned a[16];
    #pragma unroll
    for (int k=0;k<16;++k) {
      int u=j+k*32+threadIdx.x;
      a[k]=(u<vectors)?vector_read(p+u):0;
    }
    #pragma unroll
    for (int k=0;k<16;++k) sum+=a[k]^(k*65537u);
    until(start+tick(ns)*min(j+512,vectors)/vectors);
  }
  return sum;
}

__global__ void scan(const uint4* q, const uint4* keys, int stride, int pair, int nq,
                     int id_words, int qns, const int2* spec, unsigned* ids, tick* trace,
                     int math_ns) {
  int t=blockIdx.x;
  int2 meta=spec[t];
  tick begin=time_ns(), middle=begin;
  unsigned sum=0;
  if (!math_ns) {
    sum=walk(q+t*nq,nq,begin,qns);
    middle=time_ns();
    sum+=walk(keys+size_t(pair?t/2:0)*stride,meta.x,middle,meta.y);
    tick stamp=time_ns();
    for (int j=threadIdx.x;j<id_words;j+=32) {
      ids[t*id_words+j]=sum+j;
      if ((j&255)>=224) until(stamp+tick(j+1)*2000/2730);
    }
    __threadfence();
  } else {
    float v=float(threadIdx.x)*.001f;
    do {
      #pragma unroll
      for(int j=0;j<64;++j) v=__fmaf_rn(v,0.999999f,0.000001f);
    } while(time_ns()<begin+math_ns);
    sum=__float_as_uint(v);
  }
  __syncwarp();
  tick end=time_ns();
  if (!threadIdx.x) {
    trace[4*t]=begin; trace[4*t+1]=middle; trace[4*t+2]=end; trace[4*t+3]=sum;
  }
}

extern "C" int gate(cudaStream_t stream, tick ns) {
  delay<<<1,1,0,stream>>>(ns);
  return cudaGetLastError();
}
extern "C" int touch(cudaStream_t stream, const uint4* p, int n, unsigned* out) {
  condition<<<1024,256,0,stream>>>(p,n,out);
  return cudaGetLastError();
}
extern "C" int reader(cudaStream_t stream, const uint4* q, const uint4* k, int stride, int pair,
                      int nq, int words, int qns, const int2* spec, unsigned* ids, tick* trace, int math) {
  scan<<<128,32,0,stream>>>(q,k,stride,pair,nq,words,qns,spec,ids,trace,math);
  return cudaGetLastError();
}
