// V11 disjoint-SM trace contract. Layout, mode sets and read patterns are
// specified in README.md. The cooperative placement and timestamps follow
// ../cache/micro/cache.cu, including its 64 KiB per-CTA reservation.
#include <cooperative_groups.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>

#define CHECK(expr) do { auto err = (expr); if (err != cudaSuccess) { \
  fprintf(stderr, "%d %s: %s\n", __LINE__, #expr, cudaGetErrorString(err)); exit(2); } } while (0)
void check(bool ok, const char *why) {
  if (!ok) { fprintf(stderr, "%s\n", why); exit(3); }
}

using Tick = unsigned long long;
constexpr unsigned sms = 84, threads = 512, reserve = 64 * 1024;
constexpr unsigned mib = (1 << 20) / sizeof(uint4);
constexpr unsigned k_pool = 1024 * mib, a_pool = 128 * mib, flush_pool = 384 * mib;
struct Work { unsigned n_i, n_a, k_mib, fan, a_mib, laps, stride; };
struct Trace { Tick begin, end; unsigned sm, sum; };
enum Mode { I, A, IA, AI, Joint, Plus, Minus };
const char *labels[] = {"I","A","IA","AI","joint","plus","minus"};

__device__ __forceinline__ Tick timer() {
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__global__ void init(uint4 *p) {
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < k_pool+a_pool+flush_pool;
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

__global__ void sweep(const uint4 *p, unsigned n) {
  __shared__ volatile unsigned sink[threads];
  unsigned sum = 0;
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < n;
       j += gridDim.x * blockDim.x) sum += read4(p + j);
  sink[threadIdx.x] = sum;
}

// One 512 B read per warp per visit. Laps need not synchronize across CTAs.
// Ceiling controls use the same loop, striped across all 84 SMs.
__device__ unsigned walk(const uint4 *p, Work w, bool main_side) {
  const bool ceiling = w.n_i == sms;
  const unsigned b = main_side ? blockIdx.x - w.n_i : blockIdx.x;
  const unsigned blocks = main_side ? w.n_a : (ceiling ? sms : 1u);
  const unsigned warp = ((blocks == 1 ? 0 : b) * threads + threadIdx.x) / 32;
  const unsigned step = blocks * (threads / 32);
  const unsigned count = (main_side ? w.a_mib : w.k_mib) * 2048;
  const unsigned laps = main_side || ceiling ? w.laps : 1;
  const unsigned stride = main_side ? w.stride : 1;
  p += main_side ? k_pool : (ceiling ? 0 : b / w.fan * w.k_mib * mib);
  unsigned sum = 0;
  for (unsigned lap = 0; lap < laps; ++lap) {
    for (unsigned j = warp; j < count; j += step * 8) {
      unsigned x[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        unsigned t = j + k * step;
        unsigned r = stride == 1 ? t : (t * stride) % count;
        x[k] = t < count ? read4(p + r * 32 + threadIdx.x % 32) : 0;
      }
      #pragma unroll
      for (int k = 0; k < 8; ++k) sum += x[k] ^ (k * 65537u);
    }
  }
  return sum;
}

__global__ void pair(const uint4 *p, Work w, int mode, int lag, Tick *epoch, Trace *tr) {
  extern __shared__ unsigned partial[];
  const unsigned block = blockIdx.x, tid = threadIdx.x;
  bool main_side = block >= w.n_i;
  auto grid = cooperative_groups::this_grid();
  grid.sync();
  if (block == 0 && tid == 0) *epoch = timer() + 30000;
  grid.sync();
  if (mode < IA && mode != int(main_side)) return;
  Tick start = *epoch + (main_side ? max(0, lag) : max(0, -lag));
  while (timer() < start) __nanosleep(32);
  bool serial = mode == IA || mode == AI;
  bool second = mode == (main_side ? IA : AI);
  Tick begin = 0, end = 0;
  for (int stage = 0; stage <= int(serial); ++stage) {
    if (stage) grid.sync();
    if (stage == int(second)) {
      __syncthreads();
      begin = timer();
      partial[tid] = walk(p, w, main_side);
      __syncthreads();
      end = timer();
    }
  }
  if (tid == 0) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    unsigned sum = 0;
    for (unsigned j = 0; j < threads; ++j) sum = (sum * 31u) ^ partial[j];
    tr[block] = {begin, end, sm, sum};
  }
}

struct Span {
  Tick first = ~0ull, last = 0, finish = 0, earliest = ~0ull;
  unsigned digest = 0;
  void add(Trace t) {
    first = std::min(first, t.begin);
    last = std::max(last, t.begin);
    finish = std::max(finish, t.end);
    earliest = std::min(earliest, t.end);
    digest = digest * 31 + t.sum;
  }
  int ns() const { return finish ? int(finish - first) : 0; }
  void print(Tick epoch) const {
    if (finish) printf(",%u,%llu,%llu,%llu,%llu", digest, first-epoch, last-epoch, earliest-epoch, finish-epoch);
    else printf(",0,0,0,0,0");
  }
};

uint4 *data;
Tick *clock_base;
Trace *traces;
std::mt19937 rng;
bool profile;
struct Experiment {
  std::string name;
  Work w;
  std::array<unsigned, sms> expected{};
  std::array<bool, sms> checked{};

  std::array<Span, 2> launch(int mode, int lag, int rep) {
    void *args[] = {&data, &w, &mode, &lag, &clock_base, &traces};
    sweep<<<1024, threads>>>(data + k_pool + a_pool, flush_pool);
    if (w.n_i == sms && w.laps > 1) sweep<<<1024, threads>>>(data, w.k_mib * mib);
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
    std::array<unsigned, sms> used{};
    unsigned count = 0;
    for (unsigned j = 0; j < sms; ++j) {
      bool main_side = j >= w.n_i;
      if (mode < IA && mode != int(main_side)) continue;
      Trace t = raw[j];
      check(t.begin >= epoch && t.end > t.begin, "invalid timestamp");
      used[count++] = t.sm;
      if (checked[j]) check(expected[j] == t.sum, "work changed across modes");
      expected[j] = t.sum;
      checked[j] = true;
      span[main_side].add(t);
    }
    std::sort(used.begin(), used.begin()+count);
    check(std::adjacent_find(used.begin(), used.begin()+count) == used.begin()+count, "SM collision");
    if (mode == IA) check(span[0].finish <= span[1].first, "I/A overlap");
    if (mode == AI) check(span[1].finish <= span[0].first, "A/I overlap");
    printf("%s,%d,%s,%d,%u", name.c_str(), rep, labels[mode], lag, count);
    for (auto s : span) s.print(epoch);
    puts("");
    return span;
  }

  int pilot(int mode) {
    std::array<int, 5> times;
    for (int rep = -5; rep < 0; ++rep)
      times[rep+5] = launch(mode, 0, rep)[mode].ns();
    std::sort(times.begin(), times.end());
    return times[2];
  }
  void run(int pos, int neg) {
    std::array<int, 7> jobs{I, A, IA, AI, Joint, Plus, Minus};
    for (int rep = 0; rep < (profile ? 2 : 21); ++rep) {
      std::shuffle(jobs.begin(), jobs.end(), rng);
      for (int mode : jobs)
        launch(mode, mode == Plus ? pos : (mode == Minus ? neg : 0), rep);
    }
    fflush(stdout);
  }
};

void ceilings(const std::string &suffix) {
  for (auto w : {Work{sms,0,16,1,0,64,1}, Work{sms,0,384,1,0,1,1}}) {
    Experiment e{(w.laps == 1 ? "DRAM" : "L2") + suffix, w};
    for (int rep = -5; rep < 21; ++rep) e.launch(I, 0, rep);
  }
}

int main(int argc, char **argv) {
  check(argc == 3, "pair time|repeat|profile seed");
  std::string pass(argv[1]);
  profile = pass == "profile";
  rng.seed(std::stoul(argv[2]));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  CHECK(cudaFuncSetAttribute(pair, cudaFuncAttributeMaxDynamicSharedMemorySize, reserve));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, pair, threads, reserve));
  fprintf(stderr, "name=%s sms=%d l2=%d coop=%d blocks_per_sm=%d shared=%d\n",
          prop.name, prop.multiProcessorCount, prop.l2CacheSize, prop.cooperativeLaunch, resident, reserve);
  check(resident == 1 && prop.multiProcessorCount == sms && prop.cooperativeLaunch, "require disjoint SMs");
  check(std::string(prop.name).find("5080") != std::string::npos, "wrong GPU");
  check(prop.l2CacheSize == 64 * (1 << 20), "unexpected L2 capacity");
  CHECK(cudaMalloc(&data, (k_pool+a_pool+flush_pool)*sizeof(uint4)));
  CHECK(cudaMalloc(&clock_base, sizeof(Tick)));
  CHECK(cudaMalloc(&traces, sizeof(Trace)*sms));
  init<<<1024, threads>>>(data);
  for (int i=0; i<40; ++i) sweep<<<1024, threads>>>(data+k_pool+a_pool, flush_pool);
  CHECK(cudaDeviceSynchronize());
  puts("case,rep,mode,lag_ns,unique_sm,i_digest,i_start,i_last_start,i_first_end,i_end,a_digest,a_start,a_last_start,a_first_end,a_end");
  std::ifstream input("design.txt"), offsets;
  std::ofstream pilots;
  if (pass == "time") pilots.open("offsets.txt");
  else offsets.open("offsets.txt");
  if (!profile) ceilings("_pre");
  Experiment e{};
  Work &w=e.w;
  int cases = 0;
  while (input >> e.name >> w.n_i >> w.n_a >> w.k_mib >> w.fan >> w.a_mib >> w.laps >> w.stride) {
    e.checked.fill(false);
    check(w.n_i && w.n_a && w.n_i+w.n_a == sms && w.fan && w.n_i%w.fan == 0, "bad geometry");
    check(w.k_mib && w.k_mib <= 1024 && w.k_mib*(w.n_i/w.fan) <= 1024 &&
          w.a_mib > 0 && w.a_mib <= 128 && w.stride <= 1024 &&
          w.laps > 0 && std::gcd(w.a_mib*2048, w.stride) == 1, "bad size");
    int pos, neg;
    if (pass == "time") {
      pos = e.pilot(I)/4;
      neg = -e.pilot(A)/4;
      pilots << e.name << " " << pos << " " << neg << std::endl;
      check(bool(pilots), "pilot output");
    } else {
      std::string name;
      check(bool(offsets >> name >> pos >> neg) && name == e.name, "missing pilot");
    }
    check(pos > 0 && neg < 0, "invalid release");
    e.run(pos, neg);
    ++cases;
  }
  check(input.eof() && cases > 0, "bad design");
  if (!profile) ceilings("_post");
  CHECK(cudaFree(data));
  CHECK(cudaFree(clock_base));
  CHECK(cudaFree(traces));
}
