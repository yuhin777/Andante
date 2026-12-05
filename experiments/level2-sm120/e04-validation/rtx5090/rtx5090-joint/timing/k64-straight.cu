#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}
struct Lane {
  unsigned begin, end;
  float acc[4][4];
};
template <int chains, int count>
__global__ void probe(Lane* out) {
  float d[chains][4];
  __syncthreads();
  unsigned begin = clock();
#pragma unroll
  for (int c=0; c<chains; ++c)
#pragma unroll
    for (int i=0; i<4; ++i)
      d[c][i] = float(c+i+(begin>>31));
  const unsigned a = 0x22222222u, scale=0x7f7f7f7fu;
#pragma unroll
  for (int packet=0; packet<count/8; ++packet) {
#pragma unroll
    for (int i=0; i<8; ++i) {
      float* v=d[i%chains];
      asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                   "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3}, %5, {0,0}, %5, {0,0};"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "r"(a),"r"(scale));
    }
  }
  unsigned end;
  float total=0;
#pragma unroll
  for (int c=0;c<chains;++c) total+=d[c][0];
  asm volatile("{ .reg .pred p; setp.ge.f32 p, %1, 0f00000000; mov.u32 %0,0; @p mov.u32 %0, %%clock; }"
               : "=r"(end) : "f"(total));
  auto& row=out[threadIdx.x];
  row.begin=begin;
  row.end=end;
#pragma unroll
  for (int c=0;c<chains;++c)
#pragma unroll
    for (int i=0;i<4;++i) row.acc[c][i]=d[c][i];
}
int main(int argc,char** argv) {
  if(argc!=5) return 2;
  int warps=std::atoi(argv[1]), chains=std::atoi(argv[2]), count=std::atoi(argv[3]), samples=std::atoi(argv[4]);
  if ((warps!=1 && warps!=4 && warps!=8) || (chains!=1 && chains!=2 && chains!=4) || (count!=32 && count!=96) || samples<1) return 2;
  int lanes=warps*32;
  Lane* device;
  check(cudaMalloc(&device,lanes*sizeof(Lane)));
  std::vector<Lane> data(lanes);
  for (int sample=0;sample<samples;++sample) {
    if (chains==1 && count==32) probe<1,32><<<1,lanes>>>(device);
    if (chains==1 && count==96) probe<1,96><<<1,lanes>>>(device);
    if (chains==2 && count==32) probe<2,32><<<1,lanes>>>(device);
    if (chains==2 && count==96) probe<2,96><<<1,lanes>>>(device);
    if (chains==4 && count==32) probe<4,32><<<1,lanes>>>(device);
    if (chains==4 && count==96) probe<4,96><<<1,lanes>>>(device);
    check(cudaGetLastError());
    check(cudaMemcpy(data.data(),device,lanes*sizeof(Lane),cudaMemcpyDeviceToHost));
    int low=0,high=0;
    for (const auto& row:data) {
      low=std::min(low,int(row.begin-data[0].begin));
      high=std::max(high,int(row.end-data[0].begin));
      for (int c=0;c<chains;++c) for (int i=0;i<4;++i)
        if (row.acc[c][i]!=float(64*count/chains+c+i+(row.begin>>31))) {
          std::fprintf(stderr,"incorrect accumulator %f\n",row.acc[c][i]); return 1;
        }
    }
    if (high<=low || high-low>1000000) return 1;
    std::printf("K64 %d %d %d %d %d\n",warps,chains,count,sample,high-low);
  }
  check(cudaFree(device));
}
