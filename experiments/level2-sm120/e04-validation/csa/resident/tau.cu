// Isolate the non-fused long-context threshold and prefix launch.
// An increasing row of 8192 scores gives an unambiguous 128th largest.
#include "sm120_dsa_indexer.cuh"
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace flashinfer::sm120_dsa_indexer;
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T>
T* upload(const std::vector<T>& data) {
  T* p;
  check(cudaMalloc(&p, sizeof(T)*data.size()));
  check(cudaMemcpy(p, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template<class T>
T read(const T* p) {
  T result;
  check(cudaMemcpy(&result, p, sizeof(T), cudaMemcpyDeviceToHost));
  return result;
}
}  // namespace

int main() try {
  TauParams p{};
  p.num_rows = 2;
  p.block_q = 2;
  p.num_qblocks = 1;
  p.capacity = 8192;
  p.target = 1024;
  p.top_k = 512;
  p.res_cap = 49152;
  static_assert(kSampleSlots == 8192);
  std::vector<float> scores(2 * kSampleSlots);
  for (int i = 0; i < 2 * kSampleSlots; ++i) scores[i] = float(i - 8192);
  p.sample = upload(scores);
  p.row_ks = upload<int>({0, 0});
  p.row_ke = upload<int>({65536, 65536});
  p.sample_slots = upload<int>({8192, 8192});
  p.count = upload<int>({-1, -1});
  p.tau = upload<float>({-1, -1});
  p.tile_prefix = upload<int>({-1});
  p.fallback_count = upload<int>({-1, -1});
  p.zero_words = p.fallback_count + 1;
  p.num_zero_words = 1;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(3);
  cfg.blockDim = dim3(1024);
  cfg.numAttrs = 1;
  cfg.attrs = &attr;
  check(cudaLaunchKernelEx(&cfg, tau_kernel, p));
  check(cudaDeviceSynchronize());
  const float a = read(p.tau), b = read(p.tau + 1);
  const int prefix = read(p.tile_prefix);
  std::printf("thresholds=%g,%g prefix=%d\n", a, b, prefix);
  if (a != -128 || b != 8064 || prefix != 512 || read(p.count) || read(p.count + 1) ||
      read(p.fallback_count) || read(p.fallback_count + 1)) return 1;
  std::puts("PASS threshold and tile prefix");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
