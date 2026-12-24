// Distinct SM sets within a retained primary context. The stream is the unit of dispatch.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
using u64 = unsigned long long;
#define DRIVER(x) do { CUresult rc=(x); if(rc!=CUDA_SUCCESS){const char* text; cuGetErrorName(rc,&text); fprintf(stderr,"%s failed: %s (%d)\n",#x,text,(int)rc);return int(rc);} } while(0)

#ifndef PROBE_ONLY
extern "C" int create_pair(int size, void **result, int *counts) {
  CUdevice dev;
  DRIVER(cuDeviceGet(&dev,0));
  CUdevResource whole{}, cuts[2]{};
  DRIVER(cuDeviceGetDevResource(dev,&whole,CU_DEV_RESOURCE_TYPE_SM));
  unsigned groups=1;
  DRIVER(cuDevSmResourceSplitByCount(cuts,&groups,&whole,cuts+1,0,size));
  if(groups!=1) return -1;
  for(int j=0;j<2;j++) {
    CUgreenCtx green{};
    CUstream stream{};
    CUdevResourceDesc desc{};
    DRIVER(cuDevResourceGenerateDesc(&desc,cuts+j,1));
    DRIVER(cuGreenCtxCreate(&green,desc,dev,CU_GREEN_CTX_DEFAULT_STREAM));
    DRIVER(cuGreenCtxStreamCreate(&stream,green,CU_STREAM_NON_BLOCKING,0));
    CUdevResource actual{};
    DRIVER(cuGreenCtxGetDevResource(green,&actual,CU_DEV_RESOURCE_TYPE_SM));
    counts[j]=actual.sm.smCount;
    result[2*j]=stream;
    result[2*j+1]=green;
  }
  return 0;
}

extern "C" int drop_pair(void **result) {
  for(int j=0;j<2;j++){
    DRIVER(cuStreamDestroy((CUstream)result[2*j]));
    DRIVER(cuGreenCtxDestroy((CUgreenCtx)result[2*j+1]));
  }
  return 0;
}

#endif
__device__ __forceinline__ u64 timer(){
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
__global__ void sm_probe(u64 *r, int interval) {
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  const u64 a=timer(), c0=clock64();
  while(timer()<a+interval) __nanosleep(64);
  u64 c1=clock64(), b=timer();
  if(!threadIdx.x) {
    u64 *p=r+blockIdx.x*4;
    p[0]=sm; p[1]=a; p[2]=b; p[3]=c1-c0;
  }
}
extern "C" int probe(cudaStream_t s,u64* x,int n,int interval){
  // 1024 threads per block gives one resident block per SM on the target.
  sm_probe<<<n,1024,0,s>>>(x,interval);
  return cudaGetLastError();
}
