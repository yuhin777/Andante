// Reuse the exact pressure reader and exercise an equally placed no-load control.
#include "hot.cuh"

__global__ void idle(u64 ns,Stamp* dst){
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;":"=r"(s));
  __syncthreads();
  u64 begin=timer(),c=clock64();
  while(timer()<begin+ns) __nanosleep(64);
  if(!threadIdx.x)dst[blockIdx.x]={begin,timer(),clock64()-c,s,0};
}
extern "C" int launch_k(cudaStream_t s,int n,int steps,int ns,int sleep_ns,
                         const uint4 *p,Stamp *stamps){
  if(sleep_ns) idle<<<n,256,0,s>>>(sleep_ns,stamps);
  else drive<true><<<n,threads,0,s>>>({n,steps,16,88,u64(ns)},p,stamps);
  return cudaGetLastError();
}
extern "C" int flush(cudaStream_t s,const uint4 *p,unsigned *out) {
  clear_l2<<<2048,256,0,s>>>(p,(384u<<20)/16,out);
  return cudaGetLastError();
}
extern "C" int delay(cudaStream_t s,int ns) {
  wait_for<<<1,1,0,s>>>(ns);
  return cudaGetLastError();
}
extern "C" int sampling(int begin) {
  return begin?cudaProfilerStart():cudaProfilerStop();
}
