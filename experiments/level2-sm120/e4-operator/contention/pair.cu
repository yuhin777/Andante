// Disjoint resident CTAs. All times below use the device-wide nanosecond clock.
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #expr, cudaGetErrorString(e)); exit(2); } } while (0)
void check(bool ok, const char *why) {
  if (!ok) { fprintf(stderr, "%s\n", why); exit(3); }
}

using Tick = unsigned long long;
#if defined(PROFILE) || defined(WINNERS)
constexpr int sms = 84;
#else
constexpr int sms = 170;
#endif
constexpr int threads = 512, reserve = 64 * 1024;
constexpr int hot = 64 * 1024, cold = 8 * 1024 * 1024;
constexpr int slab = cold / sizeof(uint4), unroll = 8;
struct Work {
  char layout;                 // H = hot, C = private stream, P = pair-shared stream.
  int math, passes;
};
struct Trace { Tick begin, end; unsigned sm, sum; };

__device__ __forceinline__ Tick timer() {
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__global__ void init(uint4 *p) {
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < sms * slab;
       j += gridDim.x * blockDim.x) {
    unsigned x = (j ^ 0x12345u) * 2654435761u;
    p[j] = make_uint4(x, x ^ (x >> 13), x * 67u, (x << 7) + j);
  }
}

__device__ __forceinline__ unsigned read4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return (v.x ^ v.y) + (v.z ^ v.w);
}

#ifdef WINNERS
#include "winners.cuh"
#endif

// Each warp reads a full 512-byte record. An odd multiplier permutes all
// records of a power-of-two extent once per lap on the gather side.
__device__ unsigned stream(const uint4 *p, bool gather, Work w) {
  unsigned mask = (w.layout == 'H' ? hot : cold) / 512 - 1;
  unsigned sum = 0;
  float z = 0.125f + threadIdx.x * 0.0001f;
  for (unsigned i = 0; i < w.passes * slab; i += threads * unroll) {
    unsigned x[unroll];
    #pragma unroll
    for (int k = 0; k < unroll; ++k) {
      unsigned j = (i + k * threads + threadIdx.x) / 32;
      unsigned r = (gather ? (j * 4051u + 127u) : j) & mask;
      x[k] = read4(p + r * 32 + threadIdx.x % 32);
    }
    #pragma unroll
    for (int k = 0; k < unroll; ++k) sum += x[k] ^ (k * 65537u);
    for (int k = 0; k < w.math; ++k) {
      #pragma unroll
      for (int j = 0; j < unroll; ++j) z = __fmaf_rn(z, 0.999997f, 0.000003f);
    }
  }
  return sum ^ __float_as_uint(z);
}

// Negative control. The peer occupies its own SMs with arithmetic and no data reads.
__device__ unsigned compute(Tick until) {
  float z = threadIdx.x * 0.001f;
  do {
    #pragma unroll
    for (int j = 0; j < 128; ++j) z = __fmaf_rn(z, 0.999997f, 0.000003f);
  } while (timer() < until);
  return __float_as_uint(z);
}

// Modes 1,2 are solo, 3 is joint, 4,5 substitute arithmetic for A,I respectively.
__global__ void pair(const uint4 *p, int split, Work i, Work a, int mode,
                     int lag, int peer_ns, Tick *epoch, Trace *tr) {
  extern __shared__ unsigned partial[];
  const int block = blockIdx.x, tid = threadIdx.x;
  bool main = block >= split;
  Work w = main ? a : i;
  bool active = mode >= 3 || mode == 1 + main;
  bool arithmetic = mode == (main ? 4 : 5);
  int page = w.layout == 'P' ? (block & ~1) : block;
  p += page * slab;
  // Condition the small working set in every launch, outside the window.
  if (active && !arithmetic && w.layout == 'H') {
    unsigned warm = 0;
    for (int j = tid; j < hot / int(sizeof(uint4)); j += threads) warm += read4(p + j);
    // A discarded non-volatile load can vanish during assembly.
    static_cast<volatile unsigned*>(partial)[tid] = warm;
  }
  auto grid = cooperative_groups::this_grid();
  grid.sync();
  if (block == 0 && tid == 0) *epoch = timer() + 30000;
  grid.sync();
  if (!active) return;
  Tick start = *epoch + (main ? max(0, lag) : max(0, -lag));
  while (timer() < start) __nanosleep(32);
  __syncthreads();
  Tick begin = timer();
  unsigned v;
  if (arithmetic) v = compute(start + peer_ns);
#ifdef WINNERS
  else if (main) v = gather_winners(split);
#endif
  else v = stream(p, main, w);
  // Force completion of every issued vector before recording the end.
  partial[tid] = v;
  __syncthreads();
  if (tid == 0) {
    Tick end = timer();
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    unsigned sum = 0;
    for (int j = 0; j < threads; ++j) sum = (sum * 31u) ^ partial[j];
    tr[block] = {begin, end, sm, sum};
  }
}

struct Span {
  Tick first = ~0ull, last = 0, finish = 0, earliest = ~0ull;
  void add(Trace t) {
    first = std::min(first, t.begin);
    last = std::max(last, t.begin);
    finish = std::max(finish, t.end);
    earliest = std::min(earliest, t.end);
  }
  int ns() const { return finish ? int(finish - first) : 0; }
  void print(Tick epoch) const {
    if (finish) printf(",%llu,%llu,%llu,%llu", first-epoch, last-epoch, earliest-epoch, finish-epoch);
    else printf(",0,0,0,0");
  }
};

uint4 *data;
Tick *clock_base;
Trace *traces;
std::mt19937 rng;
struct Experiment {
  std::string name;
  int split;
  Work i, a;
  std::array<unsigned, sms> expected{};
  std::array<bool, sms> checked{};
  std::array<Span, 2> launch(int mode, int lag, int peer_ns, int rep) {
    void *args[] = {&data, &split, &i, &a, &mode, &lag, &peer_ns, &clock_base, &traces};
    CHECK(cudaLaunchCooperativeKernel((void*)pair, sms, threads, args, reserve));
    std::array<Trace, sms> raw;
    Tick epoch;
    CHECK(cudaMemcpy(raw.data(), traces, sizeof(raw), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&epoch, clock_base, sizeof(epoch), cudaMemcpyDeviceToHost));
    std::array<Span, 2> span;
    std::vector<unsigned> used;
    unsigned digest[2] = {};
    for (int j = 0; j < sms; ++j) {
      bool main = j >= split;
      if (mode < 3 && mode != 1 + main) continue;
      Trace t = raw[j];
      check(t.begin >= epoch && t.end > t.begin, "invalid timestamp");
      used.push_back(t.sm);
      if (mode != (main ? 4 : 5)) {
        if (checked[j]) check(expected[j] == t.sum, "work changed across modes");
        expected[j] = t.sum;
        checked[j] = true;
      }
      digest[main] = digest[main] * 31 + t.sum;
      span[main].add(t);
    }
    std::sort(used.begin(), used.end());
    check(std::adjacent_find(used.begin(), used.end()) == used.end(), "SM collision");
    if (rep >= -3) {
      printf("%s,%d,%d,%d,%d,%zu,%u,%u", name.c_str(), rep, mode, lag, peer_ns,
             used.size(), digest[0], digest[1]);
      for (auto s : span) s.print(epoch);
      puts("");
    }
    return span;
  }
  void run(int repeat, bool controls, std::vector<int> fractions) {
    check(split % 2 == 0 && split >= 0 && split <= sms, "bad split");
    int arms = split == sms ? 1 : 2;
    std::array<int, 2> base{};
    for (int mode = 1; mode <= arms; ++mode) {
      std::array<int, 3> times;
      for (int rep = -5; rep < 0; ++rep) {
        auto s = launch(mode, 0, 0, rep);
        if (rep >= -3) times[rep+3] = s[mode-1].ns();
      }
      std::sort(times.begin(), times.end());
      base[mode-1] = times[1];
    }
#ifdef PROFILE
    CHECK(cudaProfilerStart());
    for (int mode : {1, 2, 3}) launch(mode, 0, 0, 0);
    CHECK(cudaProfilerStop());
    return;
#endif
    std::vector<std::array<int, 3>> jobs{{1, 0, 0}};
    if (arms == 2) {
      jobs.push_back({2, 0, 0});
      for (int f : fractions)
        jobs.push_back({3, int(int64_t(f) * base[f < 0] / 100), 0});
      if (controls) {
        jobs.push_back({4, 0, base[1]});
        jobs.push_back({5, 0, base[0]});
      }
    }
    for (int rep = 0; rep < repeat; ++rep) {
      std::shuffle(jobs.begin(), jobs.end(), rng);
      for (auto job : jobs) launch(job[0], job[1], job[2], rep);
    }
    fflush(stdout);
  }
};

int main(int argc, char **argv) {
  check(argc == 2, "pair SEED < design.txt");
  rng.seed(std::stoul(argv[1]));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  CHECK(cudaFuncSetAttribute(pair, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, pair, threads, reserve));
  fprintf(stderr, "name=%s sms=%d l2=%d coop=%d blocks_per_sm=%d shared=%d\n",
          prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.cooperativeLaunch, resident, reserve);
  check(resident == 1 && prop.multiProcessorCount >= sms && prop.cooperativeLaunch, "require disjoint SMs");
#ifdef WINNERS
  Winners winners;
#else
  check(prop.multiProcessorCount == sms, "use the entire device");
#endif
  CHECK(cudaMalloc(&data, sms * cold));
  CHECK(cudaMalloc(&clock_base, sizeof(Tick)));
  CHECK(cudaMalloc(&traces, sizeof(Trace)*sms));
  init<<<1024, threads>>>(data);
  CHECK(cudaDeviceSynchronize());
  puts("case,rep,mode,lag_ns,control_ns,unique_sm,i_digest,a_digest,i_start,i_last_start,i_first_end,i_end,a_start,a_last_start,a_first_end,a_end");
  std::string line;
  while (std::getline(std::cin, line)) {
    Experiment e;
    int reps, controls, f;
    std::istringstream s(line);
    check(bool(s >> e.name >> e.split >> e.i.layout >> e.i.math >> e.i.passes
                 >> e.a.layout >> e.a.math >> e.a.passes >> reps >> controls), "bad case");
    std::vector<int> fractions;
#ifdef WINNERS
    check(e.split == 42, "expected 42 sources per client");
    for (int j = 0; j < 4; ++j) {
      check(bool(s >> f), "missing release");
      fractions.push_back(f);
    }
    winners.load(s);
#else
    while (s >> f) fractions.push_back(f);
#endif
    for (auto w : {e.i, e.a})
      check((w.layout == 'P' || w.layout == 'H' || w.layout == 'C') &&
            w.math >= 0 && w.math <= 2048 && w.passes > 0 && w.passes <= 8, "bad work");
    check(e.split > 0 && reps > 0 && s.eof(), "bad design");
    e.run(reps, controls, fractions);
  }
  CHECK(cudaFree(data));
  CHECK(cudaFree(clock_base));
  CHECK(cudaFree(traces));
}
