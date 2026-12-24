// SM120 K-sector scan probe. See protocol.md for the ideal issue sequence.
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #expr, cudaGetErrorString(e)); exit(2); } } while (0)
void check(bool ok, const char *why) {
  if (!ok) { fprintf(stderr, "%s\n", why); exit(3); }
}

using Tick = unsigned long long;
constexpr unsigned sms = 84, warps = 8, threads = 32*warps, reserve = 65536;
constexpr unsigned mib = (1<<20) / sizeof(uint4);
constexpr unsigned pool = 68*mib, displacement = 384*mib, guard = 4096;
struct Trace {
  Tick first_ns, last_ns, end_ns, first_cycle, last_cycle, end_cycle;
  Tick slip_sum, slip_max;
  unsigned late, sm, digest;
};

__device__ __forceinline__ Tick timer() {
  Tick q;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(q) :: "memory");
  return q;
}

__device__ __forceinline__ Tick cycle() {
  Tick q;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(q) :: "memory");
  return q;
}

__global__ void init(uint4 *data) {
  for (unsigned j = blockIdx.x*blockDim.x+threadIdx.x; j < pool+displacement;
       j += blockDim.x*gridDim.x) {
    unsigned x = (j ^ 0x12345u) * 2654435761u;
    data[j] = make_uint4(x, x^(x>>13), x*67u, (x<<7)+j);
  }
}

__device__ __forceinline__ uint4 get(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned fold(uint4 v) {
  return (v.x ^ v.y) + (v.z ^ v.w);
}

__global__ void flush(const uint4 *data) {
  __shared__ volatile unsigned sink[threads];
  unsigned sum = 0;
  for (unsigned j = blockIdx.x*blockDim.x+threadIdx.x; j < displacement;
       j += blockDim.x*gridDim.x) sum += fold(get(data+j));
  sink[threadIdx.x] = sum;
}

__global__ void scan(const uint4 *data, unsigned keys, unsigned p, unsigned lag,
                     Tick *epoch, Trace *out) {
  extern __shared__ Tick base[];
  unsigned t = threadIdx.x, w = t/32, lane = t%32;
  auto grid = cooperative_groups::this_grid();
  grid.sync();
  if (!blockIdx.x && !t) *epoch = timer() + 50000;
  grid.sync();
  Tick origin = *epoch;
  while (timer() < origin) {}
  __syncthreads();
  if (!t) *base = cycle();
  __syncthreads();
  Tick ref = *base + guard;
  Tick release = ref + (blockIdx.x < sms/2 ? 0u : lag);
  unsigned sum = 0, late = 0;
  Tick first_ns=0, last_ns=0, first_cycle=0, last_cycle=0, slip_sum=0, slip_max=0;
  unsigned halves = keys/8;
  #pragma unroll 1
  for (unsigned h = w; h < halves; h += warps) {
    unsigned group = h/2, half = h%2;
    const uint4 *g = data + group*68;
    Tick target = release + h*8*p;
    Tick now;
    do { now = cycle(); } while (now < target);
    if (h == w) {
      first_ns = timer()-origin;
      first_cycle = now-ref;
    }
    if (h + warps >= halves) {
      last_ns = timer()-origin;
      last_cycle = now-ref;
    }
    // The 32 lanes fetch 16 sectors, then lanes 0 and 1 fetch one scale.
    uint4 values = get(g + half*32 + lane);
    uint4 scales = make_uint4(0,0,0,0);
    if (lane < 2) scales = get(g + 64 + half*2 + lane);
    sum += fold(values) + fold(scales);
    Tick slip = now-target;
    slip_sum += slip;
    if (slip > slip_max) slip_max = slip;
    late += slip >= 8*p;
  }
  for (int s=16; s; s/=2) sum += __shfl_down_sync(0xffffffffu, sum, s);
  __syncthreads();
  if (!lane) {
    Tick done = cycle()-ref;
    Tick ns = timer()-origin;
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    out[blockIdx.x*warps+w] = {first_ns,last_ns,ns,first_cycle,last_cycle,done,
                               slip_sum,slip_max,late,sm,sum};
  }
}

struct Config {
  std::string name;
  unsigned keys, p, quarters, lag;
  std::array<unsigned,warps> oracle{};
  // Scatter physical sectors into half owners, separately from GPU code.
  void reference() {
    for (unsigned j=0; j<keys/16*68; ++j) {
      unsigned sector=j/2, offset=sector%34;
      unsigned half=(sector/34)*2+(offset<32 ? offset/16 : offset-32);
      unsigned x=(j^0x12345u)*2654435761u;
      oracle[half%warps] += (x>>13) + ((x*67u)^((x<<7)+j));
    }
  }
};

int main(int argc, char **argv) {
  check(argc==3, "scan time|order seed");
  bool profile = std::string(argv[1])=="order";
  check(profile || std::string(argv[1])=="time", "unknown series");
  std::mt19937 rng(std::stoul(argv[2]));
  std::ifstream plan("design.txt");
  std::vector<Config> configs;
  Config r{};
  while (plan >> r.name >> r.keys >> r.p >> r.quarters >> r.lag) {
    check((r.keys==524288 || r.keys==1048576) && (r.p==16 || r.p==32)
          && r.quarters<=5 && r.lag==r.quarters*r.keys*r.p/4, "bad panel");
    r.oracle.fill(0);
    r.reference();
    configs.push_back(r);
  }
  check(plan.eof() && configs.size()==20, "missing panel");
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop,0));
  CHECK(cudaFuncSetAttribute(scan,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
  int resident = 0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,scan,threads,reserve));
  fprintf(stderr,"name=%s sms=%d l2=%d coop=%d blocks_per_sm=%d shared=%d\n",
          prop.name,prop.multiProcessorCount,prop.l2CacheSize,prop.cooperativeLaunch,resident,reserve);
  check(std::string(prop.name).find("5080") != std::string::npos && resident==1
        && prop.cooperativeLaunch && prop.multiProcessorCount==sms && prop.l2CacheSize==64*(1<<20),
        "need 84 disjoint SMs on 5080 with 64 MiB L2");
  uint4 *data;
  Trace *out;
  Tick *epoch;
  CHECK(cudaMalloc(&data,(pool+displacement)*sizeof(uint4)));
  CHECK(cudaMalloc(&out,sms*warps*sizeof(Trace)));
  CHECK(cudaMalloc(&epoch,sizeof(Tick)));
  init<<<1024,threads>>>(data);
  for (int n=0; n<40; ++n) flush<<<1024,threads>>>(data+pool);
  CHECK(cudaDeviceSynchronize());
  puts("range,case,rep,cta,warp,sm,digest,first_ns,last_ns,end_ns,first_cycle,last_cycle,end_cycle,slip_sum,slip_max,late");
  for (int rep=0; rep<(profile ? 2 : 5); ++rep) {
    std::shuffle(configs.begin(),configs.end(),rng);
    int idx=0;
    for (auto &c:configs) {
      void *args[] = {&data,&c.keys,&c.p,&c.lag,&epoch,&out};
      flush<<<1024,threads>>>(data+pool);
      CHECK(cudaDeviceSynchronize());
      if (profile) CHECK(cudaProfilerStart());
      CHECK(cudaLaunchCooperativeKernel((void*)scan,sms,threads,args,reserve));
      CHECK(cudaDeviceSynchronize());
      if (profile) CHECK(cudaProfilerStop());
      std::array<Trace,sms*warps> raw;
      std::array<unsigned,sms> used;
      CHECK(cudaMemcpy(raw.data(),out,sizeof(raw),cudaMemcpyDeviceToHost));
      for (unsigned b=0;b<sms;++b) {
        used[b]=raw[b*warps].sm;
        for (unsigned w=0;w<warps;++w) {
          auto v=raw[b*warps+w];
          check(v.sm==used[b] && v.digest==c.oracle[w], "bad SM or K digest");
          check(v.first_ns<v.last_ns && v.last_ns<=v.end_ns && v.first_cycle<v.last_cycle
                && v.last_cycle<v.end_cycle, "bad clock order");
          printf("%d,%s,%d,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u\n",
                 rep*20+idx,c.name.c_str(),rep,b,w,v.sm,v.digest,v.first_ns,v.last_ns,v.end_ns,
                 v.first_cycle,v.last_cycle,v.end_cycle,v.slip_sum,v.slip_max,v.late);
        }
      }
      std::sort(used.begin(),used.end());
      check(std::adjacent_find(used.begin(),used.end())==used.end(),"overlapping SM placement");
      fflush(stdout);
      ++idx;
    }
  }
  CHECK(cudaFree(epoch));
  CHECK(cudaFree(out));
  CHECK(cudaFree(data));
}
