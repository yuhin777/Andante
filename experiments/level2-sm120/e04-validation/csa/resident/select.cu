// Isolate the pinned resident selector from TMA, MMA, the row iterator and
// inter-warp handoff. This diagnostic starts from scores and cannot time A.
#include "sm120_dsa_indexer.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace flashinfer::sm120_dsa_indexer;
constexpr int n = 1024, k = 512;
struct Output {
  int32_t ids[n];
  uint32_t bitmap[n / 32];
  int bin, rem, count, listed;
  uint32_t hist[256];
};

__global__ void select_one(const float *scores, uint32_t *lists, Output *out) {
  __shared__ uint32_t histogram[256];
  __shared__ SelShared ss;
  const int lane = threadIdx.x;
  uint32_t lo = ~0u, hi = 0;
  for (int i = lane; i < n; i += 32) {
    const auto key = score_order(scores[i]);
    lo = min(lo, key);
    hi = max(hi, key);
  }
  lo = __reduce_min_sync(0xffffffff, lo);
  hi = __reduce_max_sync(0xffffffff, hi);
  ScoreParams p{};
  p.top_k = k;
  p.fin_p.indices = out->ids;
  sel_row<8>(p, 0, scores, n, lo, hi, lists, reinterpret_cast<int32_t *>(lists + kResList),
             out->bitmap, histogram, 8, lane, ss);
  if (!lane) {
    out->bin = ss.bin;
    out->rem = ss.rem;
    out->count = ss.cnt;
    out->listed = ss.m;
  }
  for (int i = lane; i < 256; i += 32) out->hist[i] = histogram[i];
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc != 2) throw std::invalid_argument("usage: select SCORES_F32");
  std::vector<float> x(n);
  std::ifstream input(argv[1], std::ios::binary);
  if (!input.read(reinterpret_cast<char *>(x.data()), n * sizeof(float)) || input.peek() != EOF)
    throw std::runtime_error("expected one 1024-key score row");
  std::vector<int32_t> ids;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) throw std::runtime_error("nonfinite score");
    ids.push_back(i);
  }
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return x[a] == x[b] ? a > b : x[a] > x[b];
  });
  ids.resize(k);
  std::sort(ids.begin(), ids.end());
  float *scores;
  uint32_t *lists;
  Output *device, host;
  check(cudaMalloc(&scores, sizeof(float) * n));
  check(cudaMalloc(&lists, 2 * kResList * sizeof(uint32_t)));
  check(cudaMalloc(&device, sizeof(Output)));
  check(cudaMemset(device, 0xff, sizeof(Output)));
  check(cudaMemcpy(scores, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  select_one<<<1, 32>>>(scores, lists, device);
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(&host, device, sizeof(Output), cudaMemcpyDeviceToHost));
  std::ofstream f("selection.bin", std::ios::binary);
  if (!f.write(reinterpret_cast<const char *>(&host), sizeof(Output)))
    throw std::runtime_error("cannot save selection");
  int mismatches = 0, bits = 0;
  for (int i = 0; i < k; ++i) mismatches += host.ids[i] != ids[i];
  for (auto word : host.bitmap) bits += __builtin_popcount(word);
  std::printf("bin=%d rem=%d count=%d listed=%d bits=%d wrong_positions=%d\n",
              host.bin, host.rem, host.count, host.listed, bits, mismatches);
  return mismatches || bits != k;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
