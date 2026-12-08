// Exercise live descriptor loads, asynchronous indexer traffic, and a
// coherent next-wave consumer. This is a control test, not an attention run.
#include "../markers.cuh"
#include "../../../../model/hybrid/hardware/andante/types.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using andante::Descriptor;

extern "C" __global__ void andante_probe(const Descriptor *tiles, int *consumed,
                                         unsigned *result, unsigned scratch,
                                         unsigned long long first,
                                         unsigned waves, unsigned invalid) {
  extern __shared__ unsigned shared[];
  unsigned *words = shared + scratch / 4;
  unsigned tid = threadIdx.x;
  unsigned j = blockIdx.x;
  for (unsigned w = 0; w < waves; ++w) {
    unsigned status = 0;
    unsigned tile = w * gridDim.x + j;
    if (w + 1 < waves && invalid != 1) {
      if (tid < 32)
        words[tid] = reinterpret_cast<const unsigned *>(tiles + tile)[tid];
      __syncthreads();
      if (tid == 256) words[0] = andante::submit(scratch);
      __syncthreads();
      // Force a 32-bit subtract with a carry in the simulator's register
      // container. The reject case must read back 1 from the original line.
      asm volatile("{ .reg .b32 addr; sub.s32 addr, %1, 4; "
                   "ld.shared.b32 %0, [addr]; }"
                   : "=r"(status) : "r"(scratch + 4) : "memory");
      if (tid == 0) result[tile] = status;
    }
    if (w && status == 0) {
      unsigned previous = tile - gridDim.x;
      auto ids = reinterpret_cast<const volatile int *>(tiles[previous].output);
      for (unsigned i = tid; i < 512; i += blockDim.x)
        consumed[previous * 512 + i] = ids[i];
    }
    unsigned done = andante::sync(first + w + (invalid == 2 && tid == 1));
    if (tid == 0) result[waves * gridDim.x + tile] = done;
    if (done) return;
  }
}

static void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %d\n", int(err));
    std::exit(2);
  }
}

template<class T>
static T *device(const std::vector<T> &v) {
  T *p = nullptr;
  check(cudaMalloc(&p, v.size() * sizeof(T)));
  check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

int main(int argc, char **argv) {
  if (!std::getenv("ANDANTE_MANIFEST") || argc != 2) return 2;
  bool single = !std::strcmp(argv[1], "single");
  bool reject = !std::strcmp(argv[1], "reject");
  bool fault = !std::strcmp(argv[1], "fault");
  unsigned invalid = !std::strcmp(argv[1], "missing") ? 1 :
                     !std::strcmp(argv[1], "divergent") ? 2 : 0;
  if (!single && !reject && !fault && !invalid && std::strcmp(argv[1], "pair")) return 2;
  unsigned n = single ? 1 : 2, panels = single ? 1 : 2;
  constexpr unsigned waves = 3;
  // A paired scan reaches the periodic report at group 16, then stages
  // one partial group. Only the opt-in run should send either report.
  const unsigned count = single ? 17 : 257;
  const unsigned groups = (count + 15) / 16;
  std::vector<uint8_t> key(groups * 1088, 0x22), q(4096, 0x22);
  for (unsigned i = 0; i < groups; ++i)
    std::memset(key.data() + 1088 * i + 1024, 127, 64);
  if (fault) key[1024] = 255;
  auto k = device(key);
  auto query = device(q);
  auto scale = device(std::vector<uint8_t>(256, 127));
  auto weights = device(std::vector<float>(64, 1.0f));
  std::vector<int> host((waves - 1) * n * 512, -2);
  auto ids = device(host);
  auto consumed = device(host);
  std::vector<Descriptor> tiles((waves - 1) * n);
  for (unsigned i = 0; i < tiles.size(); ++i) {
    unsigned j = i % n;
    tiles[i] = {1 + i / n, 7, 8, 9, uint64_t(k), uint64_t(query),
                uint64_t(scale), uint64_t(weights), uint64_t(ids + 512 * i),
                2048, 4 * count - 1 + i, i / n, single ? andante::no_peer : 1 - j,
                count, 1, 8, 6, 0, single ? 0u : 1 + j, 0};
  }
  if (reject) {
    tiles[1].role = 0;
    tiles[1].peer = andante::no_peer;
  }
  auto input = device(tiles);
  std::vector<unsigned> status(2 * waves * n, 99);
  auto result = device(status);
  unsigned smem = panels == 1 ? 67584 : 98304;
  check(cudaFuncSetAttribute(andante_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  andante_probe<<<n, 384, smem>>>(input, consumed, result,
                                 panels == 1 ? 67328 : 98048, 1, waves, invalid);
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(status.data(), result, status.size() * 4, cudaMemcpyDeviceToHost));
  check(cudaMemcpy(host.data(), consumed, host.size() * 4, cudaMemcpyDeviceToHost));
  for (unsigned i = 0; i < waves * n; ++i) {
    unsigned submit = i >= (waves - 1) * n || ((reject || fault) && i >= n)
                          ? 99 : unsigned(reject);
    unsigned sync = (reject || fault) && i >= n ? 99 : unsigned(reject || fault);
    if (status[i] != submit || status[waves * n + i] != sync) {
      std::fprintf(stderr, "Bad control result at %u: %u %u\n", i, status[i], status[waves * n + i]);
      return 1;
    }
  }
  for (unsigned i = 0; i < host.size(); ++i) {
    int expected = reject || fault ? -2 : (i % 512 < count ? int(i % 512) : -1);
    if (host[i] != expected) {
      std::fprintf(stderr, "Bad ID at %u: %d (expected %d)\n", i, host[i], expected);
      return 1;
    }
  }
  std::printf("Andante replay passed (%s)\n", argv[1]);
}
