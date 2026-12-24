// SM120 scanner fan-out and capacity validation. Adapted from ../../v11-scan/scan.cu. See protocol.md for the ideal issue sequence.
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <map>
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
constexpr unsigned pool = 1024*mib, displacement = 384*mib, guard = 4096;
struct Trace {
  Tick first_ns, mid_ns, last_ns, end_ns, first_cycle, mid_cycle, last_cycle, end_cycle;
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

struct Source {
  unsigned groups, start, period, base;
};
struct Work {
  Source src[sms];
  unsigned natural;
};

__global__ void scan(const uint4 *data, Work work, Tick *epoch, Trace *out) {
  extern __shared__ Tick base[];
  unsigned t=threadIdx.x, w=t/32, lane=t%32;
  Source s=work.src[blockIdx.x];
  if (!work.natural) {
    auto grid=cooperative_groups::this_grid();
    grid.sync();
    if (!blockIdx.x && !t) *epoch=timer()+50000;
    grid.sync();
    Tick origin=*epoch;
    while (timer()<origin) {}
  }
  __syncthreads();
  if (!t) *base=cycle();
  __syncthreads();
  Tick ref=*base+guard;
  Tick release=ref+s.start;
  unsigned sum=0, late=0, halves=s.groups*2;
  unsigned middle=w+warps*(((halves-1-w)/warps+1)/2);
  Tick first_ns=0,mid_ns=0,last_ns=0,first_cycle=0,mid_cycle=0,last_cycle=0,slip_sum=0,slip_max=0;
  #pragma unroll 1
  for (unsigned h=w;h<halves;h+=warps) {
    const uint4 *g=data+s.base+(h/2)*68;
    unsigned half=h%2;
    Tick target=release+h*s.period;
    Tick now;
    do { now=cycle(); } while (now<target);
    if (h==w) { first_ns=timer(); first_cycle=now-ref; }
    if (h==middle) { mid_ns=timer(); mid_cycle=now-ref; }
    if (h+warps>=halves) { last_ns=timer(); last_cycle=now-ref; }
    uint4 values=get(g+half*32+lane);
    uint4 scales=make_uint4(0,0,0,0);
    if (lane<2) scales=get(g+64+half*2+lane);
    sum += fold(values)+fold(scales);
    Tick slip=now-target;
    slip_sum+=slip;
    if (slip>slip_max) slip_max=slip;
    late+=slip>=s.period;
  }
  for (int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
  __syncthreads();
  if (!lane) {
    Tick done=cycle()-ref;
    Tick ns=timer();
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    out[blockIdx.x*warps+w]={first_ns,mid_ns,last_ns,ns,first_cycle,mid_cycle,last_cycle,done,
                              slip_sum,slip_max,late,sm,sum};
  }
}

using Digest=std::array<unsigned,warps>;
struct Config {
  std::string name;
  Work work;
  unsigned active;
  Digest oracle[sms];
};

// Independent forward walk over physical records with unique-word seeds.
Digest reference(Source s) {
  Digest result{};
  for (unsigned j=0; j<s.groups*68; ++j) {
    unsigned sector=j/2, offset=sector%34;
    unsigned h=(sector/34)*2+(offset<32 ? offset/16 : offset-32);
    unsigned x=((s.base+j)^0x12345u)*2654435761u;
    result[h%warps] += (x>>13)+((x*67u)^((x<<7)+s.base+j));
  }
  return result;
}

std::vector<Config> plan() {
  std::ifstream f("design/launch.txt");
  std::vector<Config> cases;
  std::map<std::pair<unsigned,unsigned>,Digest> reference_cache;
  Config r{};
  while (f >> r.name >> r.work.natural >> r.active) {
    check(r.active>0 && r.active<=sms && r.work.natural<=1,"bad grid");
    for (unsigned b=0;b<r.active;++b) {
      Source &s=r.work.src[b];
      check(bool(f>>s.groups>>s.start>>s.period>>s.base),"missing source");
      check(s.groups>=warps*4 && s.base+68ull*s.groups<=pool && s.base%8==0
            && s.period>=128 && s.start+2ull*s.period*s.groups<4294967296ull,
            "invalid address or gate");
      auto key=std::make_pair(s.groups,s.base);
      if (!reference_cache.count(key)) reference_cache[key]=reference(s);
      r.oracle[b]=reference_cache[key];
    }
    cases.push_back(r);
  }
  check(f.eof()&&!cases.empty(),"missing design");
  return cases;
}

int main(int argc,char **argv) {
  check(argc==3,"scan time|order seed");
  bool profile=std::string(argv[1])=="order";
  check(profile || std::string(argv[1])=="time","unknown series");
  std::mt19937 rng(std::stoul(argv[2]));
  auto configs=plan();
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop,0));
  CHECK(cudaFuncSetAttribute(scan,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
  int resident=0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,scan,threads,reserve));
  fprintf(stderr,"name=%s sms=%d l2=%d coop=%d blocks_per_sm=%d shared=%d cases=%zu\n",
          prop.name,prop.multiProcessorCount,prop.l2CacheSize,prop.cooperativeLaunch,resident,reserve,configs.size());
  check(std::string(prop.name).find("5080")!=std::string::npos && resident==1
        && prop.cooperativeLaunch && prop.multiProcessorCount==sms && prop.l2CacheSize==64*(1<<20),
        "need disjoint SMs on RTX 5080 with 64 MiB L2");
  uint4 *data;
  Trace *out;
  Tick *epoch;
  CHECK(cudaMalloc(&data,(pool+displacement)*sizeof(uint4)));
  CHECK(cudaMalloc(&out,sms*warps*sizeof(Trace)));
  CHECK(cudaMalloc(&epoch,sizeof(Tick)));
  init<<<1024,threads>>>(data);
  for (int n=0; n<40; ++n) flush<<<1024,threads>>>(data+pool);
  CHECK(cudaDeviceSynchronize());
  puts("range,case,rep,cta,warp,sm,digest,first_ns,mid_ns,last_ns,end_ns,first_cycle,mid_cycle,last_cycle,end_cycle,slip_sum,slip_max,late");
  unsigned idx=0;
  for (int rep=0;rep<(profile ? 2 : 5);++rep) {
    std::shuffle(configs.begin(),configs.end(),rng);
    for (auto &c:configs) {
      void *args[]={&data,&c.work,&epoch,&out};
      flush<<<1024,threads>>>(data+pool);
      CHECK(cudaDeviceSynchronize());
      if (profile) CHECK(cudaProfilerStart());
      CHECK(cudaLaunchCooperativeKernel((void*)scan,c.active,threads,args,reserve));
      CHECK(cudaDeviceSynchronize());
      if (profile) CHECK(cudaProfilerStop());
      std::array<Trace,sms*warps> raw;
      std::array<unsigned,sms> used;
      CHECK(cudaMemcpy(raw.data(),out,c.active*warps*sizeof(Trace),cudaMemcpyDeviceToHost));
      Tick origin=~Tick(0);
      for (unsigned j=0;j<c.active*warps;++j) origin=std::min(origin,raw[j].first_ns);
      for (unsigned b=0;b<c.active;++b) {
        used[b]=raw[b*warps].sm;
        for (unsigned w=0;w<warps;++w) {
          auto v=raw[b*warps+w];
          check(v.sm==used[b] && v.digest==c.oracle[b][w],"bad SM or K digest");
          check(v.first_ns<v.mid_ns && v.mid_ns<v.last_ns && v.last_ns<=v.end_ns &&
                v.first_cycle<v.mid_cycle && v.mid_cycle<v.last_cycle && v.last_cycle<v.end_cycle,
                "bad clock order");
          printf("%u,%s,%d,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u\n",
                 idx,c.name.c_str(),rep,b,w,v.sm,v.digest,v.first_ns-origin,v.mid_ns-origin,
                 v.last_ns-origin,v.end_ns-origin,v.first_cycle,v.mid_cycle,v.last_cycle,
                 v.end_cycle,v.slip_sum,v.slip_max,v.late);
        }
      }
      std::sort(used.begin(),used.begin()+c.active);
      check(std::adjacent_find(used.begin(),used.begin()+c.active)==used.begin()+c.active,
            "overlapping SM placement");
      fflush(stdout);
      ++idx;
    }
  }
  CHECK(cudaFree(epoch));
  CHECK(cudaFree(out));
  CHECK(cudaFree(data));
}
