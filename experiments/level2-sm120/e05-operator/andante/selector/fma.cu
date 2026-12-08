#include <cuda_runtime.h>
#include <stdint.h>
// Exact integer-bounded dot products are materialized as FP32. Match
// score.h's odd product, fused head pair, lane order, tree and rank encoding.
__global__ void ordered(const float* __restrict__ dots,const float* __restrict__ weights,
                        uint32_t* out,int n) {
  unsigned x=blockIdx.x*blockDim.x+threadIdx.x;
  if(x>=n)return;
  const int r=blockIdx.y;
  const float* z=dots+r*64*n+x;
  const float* w=weights+r*64;
  float accum[4]={};
#pragma unroll
  for(int h=0;h<64;h+=2) {
    float odd=__fmul_rn(fmaxf(0.f,z[(h+1)*n]),w[h+1]);
    float pair=__fmaf_rn(fmaxf(0.f,z[h*n]),w[h],odd);
    int i=h/2%4;
    accum[i]=__fadd_rn(accum[i],pair);
  }
  float score=__fadd_rn(__fadd_rn(accum[0],accum[1]),__fadd_rn(accum[2],accum[3]));
  if (score==0) score=0.f;
  uint32_t rank=__float_as_uint(score);
  out[r*n+x]=!isfinite(score)?0:(rank & 0x80000000u ? ~rank : rank ^ 0x80000000u);
}
extern "C" int make_ranks(const float* dots,const float* weights,uint32_t* ranks,int rows,int n,cudaStream_t stream) {
  ordered<<<dim3((n+255)/256,rows),256,0,stream>>>(dots,weights,ranks,n);
  return int(cudaGetLastError());
}
