#pragma once
#include <cuda_runtime.h>
using Tick = unsigned long long;
struct Record { Tick sm, start, end; };
__device__ Record *index_trace, *attn_trace;
__device__ __forceinline__ Tick timestamp() {
  Tick value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}
// Thread zero's measured interval lies inside the lifetime of its CTA.
struct Scope {
  Record *records;
  __device__ explicit Scope(Record *ptr) : records(ptr) {
    if (threadIdx.x == 0) {
      unsigned sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      records[blockIdx.x].sm = sm;
      records[blockIdx.x].start = timestamp();
    }
  }
  __device__ ~Scope() {
    if (threadIdx.x == 0) records[blockIdx.x].end = timestamp();
  }
};
