// SM120 controls. Tensor PTX and differential timing follow E3 at 3326929.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cg = cooperative_groups;
using U = unsigned;
using T = unsigned long long;
constexpr int sms = 170, samples = 13, scratch = 98304;
void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(2);
  }
}
void require(bool ok, const char* label) {
  if (!ok) {
    std::fprintf(stderr, "Check failed: %s\n", label);
    std::exit(3);
  }
}
struct Lane { U start, end, value; };
__device__ __forceinline__ U tick() {
  U t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t) :: "memory");
  return t;
}
__device__ __forceinline__ void finish(Lane* out, U begin, U value) {
  Lane* p = out + threadIdx.x;
  asm volatile("st.volatile.global.u32 [%0],%1;" :: "l"(&p->value), "r"(value) : "memory");
  p->end = tick();
  p->start = begin;
}

enum Kind { BF, FP, K64, Mixed };
template<Kind op>
__device__ __forceinline__ void issue(float (&d)[4], U w) {
#define FRAG "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3}"
#define ACC "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
  if constexpr (op == BF)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " FRAG ";" : ACC : "r"(w));
  if constexpr (op == FP)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " FRAG ";" : ACC : "r"(w));
  if constexpr (op == K64)
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 FRAG ", {%5}, {0,0}, {%5}, {0,0};" : ACC : "r"(w), "r"(0x7f7f7f7fu));
#undef FRAG
#undef ACC
}

template<Kind op, int C>
__global__ void tensor(Lane* out, int n, U a, U b) {
  float d[C][4] = {};
  __syncthreads();
  U begin = tick();
#pragma unroll
  for (int c = 0; c < C; ++c) d[c][0] = float(threadIdx.x + c + (begin >> 31));
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    if constexpr (op == Mixed) {
      // Seven BF16/FP8/BF16 triplets and four BF16 grants per chain.
#pragma unroll
      for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int c = 0; c < C; ++c) issue<BF>(d[c], a);
#pragma unroll
        for (int c = 0; c < C; ++c) issue<FP>(d[c], b);
#pragma unroll
        for (int c = 0; c < C; ++c) issue<BF>(d[c], a);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int c = 0; c < C; ++c) issue<BF>(d[c], a);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < C; ++c) issue<op>(d[c], a);
    }
  }
  U sum = 0;
#pragma unroll
  for (int c = 0; c < C; ++c)
#pragma unroll
    for (int x = 0; x < 4; ++x) sum += U(d[c][x]);
  finish(out, begin, sum);
}

// Input and output each cover 64 entries by 64 BF16 components exactly once.
template<bool swizzle>
__host__ __device__ int offset(int entry, int word) {
  return entry * 32 + (word ^ (swizzle ? ((entry & 7) << 2) : 0));
}
template<bool swizzle>
__global__ void rotary(Lane* out, int n) {
  __shared__ __align__(128) U panel[2048];
  int warp = threadIdx.x / 32, gid = (threadIdx.x & 31) / 4, tid = threadIdx.x & 3;
  int e = warp * 8 + gid, dim = warp * 8 + gid;
  U begin = tick(), sum = 0;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int w = 4*k + tid;
      U v = e*64 + w*2 + 1 + i;
      U addr = __cvta_generic_to_shared(panel + offset<swizzle>(e, w));
      asm volatile("st.volatile.shared.u32 [%0],%1;" :: "r"(addr), "r"(v | ((v+1)<<16)) : "memory");
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      int entry = (k / 4)*16 + tid*2 + (k & 1) + ((k & 2)*4);
      U p = __cvta_generic_to_shared(panel + offset<swizzle>(entry, dim / 2)) + (dim & 1)*2;
      unsigned short v;
      asm volatile("ld.volatile.shared.u16 %0,[%1];" : "=h"(v) : "r"(p) : "memory");
      sum += v;
    }
    __syncthreads();
  }
  finish(out, begin, sum);
}

void row(const char* name, int rep, int n, double work, double dt, const char* unit) {
  if (rep >= 0) std::printf("%s,%d,%d,%.0f,%.9f,%s\n", name, rep, n, work, dt, unit);
}
template<class Launch, class Expected>
void local(const char* name, Lane* out, int threads, int work, Launch launch, Expected expected) {
  std::vector<Lane> host(threads);
  for (int r = -3; r < samples; ++r) for (int j = 0; j < 2; ++j) {
    int n = (r+j)&1 ? 32 : 160;
    launch(n);
    check(cudaGetLastError());
    check(cudaMemcpy(host.data(), out, threads*sizeof(Lane), cudaMemcpyDeviceToHost));
    int lo = 0, hi = 0;
    for (int t = 0; t < threads; ++t) {
      const auto& lane = host[t];
      require(lane.value == expected(t, n, lane.start), name);
      lo = std::min(lo, int(lane.start-host[0].start));
      hi = std::max(hi, int(lane.end-host[0].start));
    }
    require(hi > lo, name);
    row(name, r, n, double(work)*n, hi-lo, "cycles");
  }
}
template<Kind op, int C>
void tensor_test(const char* name, Lane* out) {
  constexpr int threads = C == 1 ? 32 : 256;
  constexpr U a = op == FP ? 0x38383838u : op == K64 ? 0x22222222u : 0x3f803f80u;
  constexpr int work = (op == Mixed ? 25 : 8)*C*(threads/32);
  local(name, out, threads, work,
        [=](int n) { tensor<op,C><<<1,threads>>>(out,n,a,0x38383838u); },
        [](int t, int n, U start) {
          constexpr int gain = op == Mixed ? 18*16 + 7*32 : 8*(op == FP ? 32 : op == K64 ? 64 : 16);
          return C*(4*gain*n+t+(start>>31)) + C*(C-1)/2;
        });
}
template<bool S>
void rotary_test(const char* name, Lane* out) {
  local(name, out, 256, 1, [=](int n) { rotary<S><<<1,256>>>(out,n); },
        [](int t, int n, U) {
          U sum = 0;
          for (int entry = 0; entry < 64; ++entry)
            if ((entry/2)%4 == t%4) sum += entry*64 + t/4 + 1;
          return n*sum + 8*n*(n-1);
        });
}

__global__ void stream_copy(uint4* dst, const uint4* src, int n) {
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i<n; i += gridDim.x*blockDim.x)
    dst[i] = src[i];
}
template<bool scatter>
__global__ void hot_read(U* dst, const U* src, int n, int loops) {
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  U sum = 0;
  for (int j = 0; j < loops; ++j)
    for (int i = id; i < n; i += gridDim.x*blockDim.x) {
      // Each 256-word tile is read once. Transpose a 32 by 8 tile for fanout.
      int ix = scatter ? (i&~255) + (i&31)*8 + ((i&255)>>5) : i;
      U v;
      asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v) : "l"(src+ix) : "memory");
      sum += v;
    }
  dst[id] = sum;
}

template<bool grid>
__global__ void sync_test(U* dst, int n) {
  auto g = cg::this_grid();
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    if constexpr (grid) g.sync();
    else asm volatile("bar.sync 0;" ::: "memory");
  }
  if (!threadIdx.x) {
    U sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    dst[blockIdx.x] = sm;
  }
}

__device__ __forceinline__ T timer() {
  T t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
__global__ void clocks(T* dst) {
  U x = threadIdx.x;
  T n0 = timer(), c0 = clock64();
#pragma unroll 1
  for (int i = 0; i < 200000; ++i)
    asm volatile("add.u32 %0,%0,1;" : "+r"(x));
  T c1 = clock64(), n1 = timer();
  if (!threadIdx.x) {
    dst[3*blockIdx.x] = c1-c0;
    dst[3*blockIdx.x+1] = n1-n0;
    dst[3*blockIdx.x+2] = x;
  }
}

template<class Launch>
void events(const char* name, int n, size_t work, Launch launch) {
  cudaEvent_t begin, end;
  check(cudaEventCreate(&begin));
  check(cudaEventCreate(&end));
  for (int r = -3; r < samples; ++r) {
    check(cudaEventRecord(begin));
    launch();
    check(cudaGetLastError());
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, begin, end));
    require(ms > 0, name);
    row(name, r, n, double(work), ms, "ms");
  }
  check(cudaEventDestroy(begin));
  check(cudaEventDestroy(end));
}

template<bool grid>
void sync_run(const char* name, U* out) {
  check(cudaFuncSetAttribute(sync_test<grid>,cudaFuncAttributeMaxDynamicSharedMemorySize,scratch));
  int blocks = 0;
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,sync_test<grid>,384,scratch));
  require(blocks == 1, "single-CTA occupancy");
  for (int n : {256,2304}) {
    events(name,n,n,[&] {
      void* args[] = {&out,&n};
      check(cudaLaunchCooperativeKernel((void*)sync_test<grid>,dim3(sms),dim3(384),args,scratch,0));
    });
    std::vector<U> ids(sms);
    check(cudaMemcpy(ids.data(),out,sms*sizeof(U),cudaMemcpyDeviceToHost));
    std::sort(ids.begin(),ids.end());
    require(std::adjacent_find(ids.begin(),ids.end())==ids.end(),"one block on each of 170 SMs");
  }
}

void memory(size_t l2) {
  constexpr int blocks = sms*16, threads = 256, lanes = blocks*threads;
  constexpr int hot = lanes*8, loops = 16;
  size_t bytes = 4*l2;
  require(bytes >= hot*sizeof(U) && hot*sizeof(U) < l2, "cache size");
  U *src, *dst;
  check(cudaMalloc(&src,bytes));
  check(cudaMalloc(&dst,bytes));
  std::vector<U> data(bytes/4), ret(bytes/4);
  U x = 713;
  for (auto& v : data) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    v = x;
  }
  check(cudaMemcpy(src,data.data(),bytes,cudaMemcpyHostToDevice));
  events("dram_copy",1,2*bytes,[&] {
    stream_copy<<<sms*32,256>>>((uint4*)dst,(const uint4*)src,bytes/16);
  });
  check(cudaMemcpy(ret.data(),dst,bytes,cudaMemcpyDeviceToHost));
  require(ret==data,"DRAM input and output");
  for (int s : {0,1}) {
    events(s ? "l2_scatter" : "l2_linear",loops,loops*hot*sizeof(U),[&] {
      if (s) hot_read<true><<<blocks,threads>>>(dst,src,hot,loops);
      else hot_read<false><<<blocks,threads>>>(dst,src,hot,loops);
    });
    check(cudaMemcpy(ret.data(),dst,lanes*sizeof(U),cudaMemcpyDeviceToHost));
    for (int i = 0; i < lanes; ++i) {
      U total = 0;
      int j = s ? i/256*256 + i%32*8 + i%256/32 : i;
      for (; j < hot; j += lanes) total += data[j];
      require(ret[i]==total*loops,"warm read checksum");
    }
  }
  check(cudaFree(src));
  check(cudaFree(dst));
}

int main() {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop,0));
  require(prop.major == 12 && prop.minor == 0 && prop.multiProcessorCount == sms &&
          prop.cooperativeLaunch && prop.l2CacheSize==96*1024*1024, "SM120 / 170 SM / 96 MiB L2");
  std::fprintf(stderr,"%s | %d SMs | %d L2 bytes\n",prop.name,prop.multiProcessorCount,prop.l2CacheSize);
  std::puts("probe,sample,loops,work,elapsed,unit");
  Lane* out;
  check(cudaMalloc(&out,std::max(256*sizeof(Lane),3*sms*sizeof(T))));
  for (int r = -3; r < samples; ++r) {
    clocks<<<sms,32>>>((T*)out);
    check(cudaGetLastError());
    std::vector<T> raw(3*sms);
    check(cudaMemcpy(raw.data(),out,raw.size()*sizeof(T),cudaMemcpyDeviceToHost));
    for (int i = 0; i < sms; ++i) {
      require(raw[3*i+2]==200000 && raw[3*i+1]>0,"clock loop");
      row("sm_clock",r,i,raw[3*i],raw[3*i+1],"ns");
    }
  }
  tensor_test<BF,1>("bf16_dep",out);
  tensor_test<BF,4>("bf16_ind",out);
  tensor_test<FP,1>("fp8_dep",out);
  tensor_test<FP,4>("fp8_ind",out);
  tensor_test<K64,1>("k64_dep",out);
  tensor_test<K64,4>("k64_ind",out);
  tensor_test<Mixed,1>("mixed_dep",out);
  tensor_test<Mixed,4>("mixed_ind",out);
  rotary_test<false>("rotary_plain",out);
  rotary_test<true>("rotary_xor",out);
  sync_run<false>("cta_sync",(U*)out);
  sync_run<true>("grid_sync",(U*)out);
  check(cudaFree(out));
  memory(prop.l2CacheSize);
  std::fprintf(stderr,"All numerical and placement checks passed.\n");
}
