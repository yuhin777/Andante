// Short simulator fixture. Two scheduled singletons and a consumer-only drain.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tile.h"

using andante::Tile;

extern "C" __global__ void andante_attention(const Tile* const*, unsigned, unsigned,
                                             unsigned long long, unsigned*);

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %d\n", int(status));
    std::exit(2);
  }
}

template <class T>
static T* upload(const std::vector<T>& data) {
  T* p;
  check(cudaMalloc(&p, data.size() * sizeof(T)));
  check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template <class T>
static void fetch(T* p, std::vector<T>& data) {
  check(cudaMemcpy(data.data(), p, data.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

static uint8_t* pool(bool local) {
  constexpr int page = 64 * 584;
  std::vector<uint8_t> bytes((local ? 2 : 1) * page, 0xff);
  auto base = bytes.data() + (local ? page : 0);
  // +1 local and +3 compressed, with alternating rotary signs. Leave all
  // inactive entries and the eighth byte of each scale footer poisoned.
  for (int i = 0; i < (local ? 6 : 1); ++i) {
    auto entry = base + 576 * i;
    std::fill_n(entry, 448, local ? 0x38 : 0x44);
    for (int d = 0; d < 64; ++d) {
      entry[448 + 2 * d] = local ? 0x80 : 0x40;
      entry[449 + 2 * d] = (local ? 0x3f : 0x40) | ((d % 2) << 7);
    }
    std::fill_n(base + 64 * 576 + i * 8, 7, 127);
  }
  return upload(bytes);
}

int main(int argc, char** argv) {
  const bool fault = argc == 2 && !std::strcmp(argv[1], "--fault");
  if (!std::getenv("ANDANTE_MANIFEST") || (argc != 1 && !fault)) return 2;
  constexpr int n = 64 * 512;
  std::vector<uint16_t> output(2 * n, 0xffff);
  std::vector<float> lse(128, -1.f);
  std::vector<int> ids(1024, -2), mapped(1280, -2);
  std::vector<unsigned> status(1, 2);
  auto out = upload(output);
  auto logsum = upload(lse);
  auto winners = upload(ids);
  auto slots = upload(mapped);
  auto code = upload(status);
  auto q = upload(std::vector<uint16_t>(n, 0));
  auto sink = upload(std::vector<float>(64, 0));
  auto main_pages = upload(std::vector<int>{1});
  auto extra_pages = upload(std::vector<int>{0});
  auto main_pool = pool(true), extra_pool = pool(false);
  // The first scan has no visible Key. The second discovers this bad scale
  // only after it has committed the first tile's attention consumer.
  std::vector<uint8_t> keys(1088, 0);
  if (fault) keys[1024] = 255;
  auto key = upload(keys);
  auto index = upload(std::vector<uint8_t>(4096, 0));
  auto scales = upload(std::vector<uint8_t>(256, 127));
  auto weights = upload(std::vector<float>(64, 1));
  std::vector<Tile> host(2);
  for (unsigned i = 0; i < 2; ++i) {
    andante::Descriptor scan{1 + i, 0, 0, 1, uint64_t(key), uint64_t(index), uint64_t(scales),
                             uint64_t(weights), uint64_t(winners + i * 512), 2048, 5 * i,
                             i, andante::no_peer, 1, 1, 8, 6, 0, 0, 0};
    host[i] = {scan, q, main_pages, extra_pages, main_pool, extra_pool, sink,
               slots + i * 640, out + i * n, logsum + i * 64};
  }
  auto tiles = upload(host);
  auto schedule = upload(std::vector<const Tile*>{tiles, tiles + 1, nullptr});
  constexpr bool one = ANDANTE_PANELS == 1;
  constexpr int smem = one ? 67584 : 98304;
  check(cudaFuncSetAttribute(andante_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  andante_attention<<<1, 384, smem>>>(schedule, 3, one ? 67328 : 98048, 1, code);
  check(cudaDeviceSynchronize());
  fetch(code, status);
  if (status[0] != unsigned(fault)) return 1;
  fetch(winners, ids);
  fetch(slots, mapped);
  fetch(out, output);
  fetch(logsum, lse);
  if (fault) {
    // Inspect partial stores only as a drain check. A failed launch has no
    // usable operator output and must never consume the failed second tile.
    if (!std::all_of(mapped.begin() + 640, mapped.end(), [](int i) { return i == -2; }) ||
        !std::all_of(output.begin() + n, output.end(), [](uint16_t x) { return x == 0xffff; }) ||
        !std::all_of(lse.begin() + 64, lse.end(), [](float x) { return x == -1.f; }))
      return 1;
  }
  for (int row = 0; row < (fault ? 1 : 2); ++row) {
    for (int i = 0; i < 512; ++i) {
      int id = row && !i ? 0 : -1;
      if (ids[row * 512 + i] != id || mapped[row * 640 + 128 + i] != id) return 1;
    }
    for (int i = 0; i < 128; ++i)
      if (mapped[row * 640 + i] != (i < 1 + 5 * row ? 64 + i : -1)) return 1;
    // All logits, including the sink, are zero. The two means are 1/2
    // and (6 + 3)/8. LSE in base two is exactly 1 and 3 respectively.
    for (int i = 0; i < n; ++i) {
      uint16_t ref = row ? 0x3f90 : 0x3f00;
      if (i % 512 >= 448 && i % 2) ref |= 0x8000;
      if (output[row * n + i] != ref || lse[row * 64 + i / 512] != 1.f + 2 * row) {
        std::fprintf(stderr, "Wrong attention result at row %d head %d dim %d\n",
                     row, i / 512, i % 512);
        return 1;
      }
    }
  }
  std::puts(fault ? "Andante attention abort replay passed"
                  : "Andante attention tail replay passed");
}
