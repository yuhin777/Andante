// Each application replay range contains one cooperative measurement grid.
// Device timestamps and durations are in ns. The grid occupies 84 distinct SMs.
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #expr, cudaGetErrorString(e)); exit(2); } } while (0)
void check(bool ok, const char *why) {
  if (!ok) { fprintf(stderr, "%s\n", why); exit(3); }
}

using Tick = unsigned long long;
constexpr int sms = 84, threads = 512, reserve = 64 * 1024, unroll = 8;
constexpr unsigned units = (1 << 20) / sizeof(uint4), region = 384 * units;
struct Work {
  unsigned mib, laps, slices, stride;
  int math;
};
struct Trace { Tick begin, end; unsigned sm, sum; };
enum Mode { SoloI = 1, SoloA, Joint, Stagger, SerialIA, SerialAI, MathA, MathI };

__device__ __forceinline__ Tick timer() {
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__global__ void init(uint4 *p) {
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < 3 * region;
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

// Sweep a separate 384 MiB region, then prime the entire Main set once.
// Launch in the same stream, before profiler start and the timed grid.
__global__ void sweep(const uint4 *p, unsigned n) {
  __shared__ volatile unsigned sink[threads];
  unsigned sum = 0;
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < n;
       j += gridDim.x * blockDim.x) sum += read4(p + j);
  sink[threadIdx.x] = sum;
}

// Each warp visits a 512-byte record. Each slice has a coprime permutation.
// A slice's laps precede the next slice on each CTA. No inter-lap grid barrier.
__device__ unsigned stream(const uint4 *p, Work w, unsigned block, unsigned blocks) {
  const unsigned warp = (block * threads + threadIdx.x) / 32;
  const unsigned step = blocks * (threads / 32);
  const unsigned count = (w.mib * units / 32) / w.slices;
  unsigned sum = 0;
  float z = 0.125f + threadIdx.x * 0.0001f;
  for (unsigned s = 0; s < w.slices; ++s) {
    for (unsigned lap = 0; lap < w.laps; ++lap) {
      for (unsigned j = warp; j < count; j += step * unroll) {
        unsigned x[unroll];
        #pragma unroll
        for (int k = 0; k < unroll; ++k) {
          unsigned t = j + k * step;
          unsigned r = w.stride == 1 ? t : (t * w.stride) % count;
          x[k] = t < count ? read4(p + r * 32 + threadIdx.x % 32) : 0;
        }
        #pragma unroll
        for (int k = 0; k < unroll; ++k) sum += x[k] ^ (k * 65537u);
        for (int k = 0; k < w.math; ++k) {
          #pragma unroll
          for (int k2 = 0; k2 < unroll; ++k2) z = __fmaf_rn(z, 0.999997f, 0.000003f);
        }
      }
    }
    p += count * 32;
  }
  return sum ^ __float_as_uint(z);
}

__device__ unsigned compute(Tick until) {
  float z = threadIdx.x * 0.001f;
  do {
    #pragma unroll
    for (int j = 0; j < 128; ++j) z = __fmaf_rn(z, 0.999997f, 0.000003f);
  } while (timer() < until);
  return __float_as_uint(z);
}

__global__ void pair(const uint4 *p, int split, Work i, Work a, int mode,
                     int lag, int peer_ns, Tick *epoch, Trace *tr) {
  extern __shared__ unsigned partial[];
  const int block = blockIdx.x, tid = threadIdx.x;
  bool main = block >= split;
  Work w = main ? a : i;
  bool active = mode >= Joint || mode == SoloI + main;
  bool arithmetic = mode == (main ? MathA : MathI);
  bool serial = mode == SerialIA || mode == SerialAI;
  bool second = mode == (main ? SerialIA : SerialAI);
  p += main ? region : 0;
  auto grid = cooperative_groups::this_grid();
  grid.sync();
  if (block == 0 && tid == 0) *epoch = timer() + 30000;
  grid.sync();
  if (!active) return;
  Tick start = *epoch + (main ? max(0, lag) : max(0, -lag));
  while (timer() < start) __nanosleep(32);
  // In both serial modes every CTA reaches exactly one common barrier.
  unsigned v = 0;
  Tick begin = 0, end = 0;
  for (int stage = 0; stage <= int(serial); ++stage) {
    if (stage) grid.sync();
    if (stage == int(second)) {
      __syncthreads();
      begin = timer();
      v = arithmetic ? compute(start + peer_ns)
                     : stream(p, w, main ? block - split : block, main ? sms - split : split);
      partial[tid] = v;
      __syncthreads();
      end = timer();
    }
  }
  if (tid == 0) {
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
bool profile;
using Baseline = std::array<int, 2>;
struct Experiment {
  std::string name;
  int split;
  Work i, a;
  int delay;
  std::array<unsigned, sms> expected{};
  std::array<bool, sms> checked{};

  std::array<Span, 2> launch(int mode, int lag, int peer_ns, int rep) {
    void *args[] = {&data, &split, &i, &a, &mode, &lag, &peer_ns, &clock_base, &traces};
    sweep<<<1024, threads>>>(data + 2 * region, region);
    if (split < sms) sweep<<<1024, threads>>>(data + region, a.mib * units);
    else if (i.laps > 1) sweep<<<1024, threads>>>(data, i.mib * units);
    CHECK(cudaDeviceSynchronize());
    if (profile) CHECK(cudaProfilerStart());
    CHECK(cudaLaunchCooperativeKernel((void*)pair, sms, threads, args, reserve));
    CHECK(cudaDeviceSynchronize());
    if (profile) CHECK(cudaProfilerStop());
    std::array<Trace, sms> raw;
    Tick epoch;
    CHECK(cudaMemcpy(raw.data(), traces, sizeof(raw), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&epoch, clock_base, sizeof(epoch), cudaMemcpyDeviceToHost));
    std::array<Span, 2> span;
    std::vector<unsigned> used;
    unsigned digest[2] = {};
    for (int j = 0; j < sms; ++j) {
      bool main = j >= split;
      if (mode < Joint && mode != SoloI + main) continue;
      Trace t = raw[j];
      check(t.begin >= epoch && t.end > t.begin, "invalid timestamp");
      used.push_back(t.sm);
      if (mode != (main ? MathA : MathI)) {
        if (checked[j]) check(expected[j] == t.sum, "work changed across modes");
        expected[j] = t.sum;
        checked[j] = true;
      }
      digest[main] = digest[main] * 31 + t.sum;
      span[main].add(t);
    }
    std::sort(used.begin(), used.end());
    check(std::adjacent_find(used.begin(), used.end()) == used.end(), "SM collision");
    if (mode == SerialIA) check(span[0].finish <= span[1].first, "I/A overlap");
    if (mode == SerialAI) check(span[1].finish <= span[0].first, "A/I overlap");
    printf("%s,%d,%d,%d,%d,%zu,%u,%u", name.c_str(), rep, mode, lag, peer_ns,
           used.size(), digest[0], digest[1]);
    for (auto s : span) s.print(epoch);
    puts("");
    return span;
  }

  Baseline pilots() {
    Baseline base;
    for (int mode : {SoloI, SoloA}) {
      std::array<int, 3> times;
      for (int rep = -3; rep < 0; ++rep)
        times[rep+3] = launch(mode, 0, 0, rep)[mode-1].ns();
      std::sort(times.begin(), times.end());
      base[mode-1] = times[1];
    }
    return base;
  }

  void run(Baseline base) {
    std::array<int, 8> jobs{SoloI, SoloA, Joint, Stagger, SerialIA, SerialAI, MathA, MathI};
    for (int rep = 0; rep < (profile ? 1 : 21); ++rep) {
      if (!profile) std::shuffle(jobs.begin(), jobs.end(), rng);
      for (int mode : jobs) {
        int lag = mode == Stagger ? int(int64_t(delay) * base[delay < 0] / 100) : 0;
        int peer = mode == MathA ? base[1] : (mode == MathI ? base[0] : 0);
        launch(mode, lag, peer, rep);
      }
    }
    fflush(stdout);
  }
};

void ceilings(std::string suffix) {
  for (auto w : {Work{21, 48, 1, 1, 0}, Work{378, 1, 1, 1, 0}}) {
    Experiment e{(w.laps == 1 ? "DRAM" : "L2") + suffix, sms, w, {}, 0};
    for (int rep = -3; rep < 21; ++rep) e.launch(SoloI, 0, 0, rep);
  }
}

int main(int argc, char **argv) {
  check(argc == 5, "cache BOARD time|pilot|profile SEED design.txt");
  std::string board(argv[1]), pass(argv[2]);
  profile = pass == "profile";
  rng.seed(std::stoul(argv[3]));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  CHECK(cudaFuncSetAttribute(pair, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, pair, threads, reserve));
  fprintf(stderr, "name=%s sms=%d l2=%d coop=%d blocks_per_sm=%d shared=%d\n",
          prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.cooperativeLaunch, resident, reserve);
  check(resident == 1 && prop.multiProcessorCount >= sms && prop.cooperativeLaunch, "require disjoint SMs");
  check(std::string(prop.name).find(board) != std::string::npos, "wrong GPU");
  check(prop.l2CacheSize == (board == "5080" ? 64 : 96) * (1 << 20), "unexpected L2 capacity");
  CHECK(cudaMalloc(&data, 3 * region * sizeof(uint4)));
  CHECK(cudaMalloc(&clock_base, sizeof(Tick)));
  CHECK(cudaMalloc(&traces, sizeof(Trace)*sms));
  init<<<1024, threads>>>(data);
  CHECK(cudaDeviceSynchronize());
  puts("case,rep,mode,lag_ns,control_ns,unique_sm,i_digest,a_digest,i_start,i_last_start,i_first_end,i_end,a_start,a_last_start,a_first_end,a_end");
  std::ifstream input(argv[4]), offsets;
  std::ofstream pilots;
  if (profile) offsets.open("offsets.txt");
  if (pass == "pilot") pilots.open("offsets.txt");
  if (pass == "time") ceilings("_pre");
  Experiment e{};
  int cases = 0;
  while (input >> e.name >> e.split >> e.i.mib >> e.a.mib >> e.a.laps >> e.a.slices
               >> e.a.stride >> e.i.math >> e.a.math >> e.delay) {
    e.i.laps = e.i.slices = e.i.stride = 1;
    e.checked.fill(false);
    check(e.split > 0 && e.split < sms && e.a.laps && e.a.slices, "bad geometry");
    check(e.i.mib <= 384 && e.a.mib <= 384 && (e.a.mib * 2048) % e.a.slices == 0, "bad size");
    check(std::gcd(e.a.mib * 2048 / e.a.slices, e.a.stride) == 1, "not a permutation");
    Baseline base;
    if (profile) {
      std::string name;
      check(bool(offsets >> name >> base[0] >> base[1]) && name == e.name, "missing pilot");
    } else base = e.pilots();
    if (pass == "pilot") pilots << e.name << " " << base[0] << " " << base[1] << "\n";
    else e.run(base);
    ++cases;
  }
  check(input.eof() && cases == 40, "bad design");
  if (pass == "time") ceilings("_post");
  CHECK(cudaFree(data));
  CHECK(cudaFree(clock_base));
  CHECK(cudaFree(traces));
}
