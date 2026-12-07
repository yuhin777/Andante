// Replay an even prefix of the 128K resident dispatch with the original TMA extents.
#include "sm120_dsa_indexer.cuh"
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace flashinfer::sm120_dsa_indexer;
constexpr int rows = 1024, heads = 64, topk = 512, class_keys = 16384;
using Layout = ScoreSmem<heads, true>;
constexpr int sms = 170;
constexpr int smem = std::max(Layout::kResBytes, Layout::kBytes);
struct State {
  RowsParams row{};
  ScoreParams score{};
  CUtensorMap q{}, w{}, k{}, ks{}, qs{};
  int classes = 0, grid = 0, row_ctas = 0;
};
State state;

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T>
T* allocate(size_t n) {
  T* p;
  check(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template<class T>
T* upload(const T* data, size_t n) {
  auto* p = allocate<T>(n);
  check(cudaMemcpy(p, data, n * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template<class T>
std::vector<T> load(const char* dir, const char* name, size_t n) {
  const std::string file = std::string(dir) + "/" + name + ".bin";
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  if (!f || f.tellg() != static_cast<std::streamoff>(n * sizeof(T)))
    throw std::runtime_error("wrong size or missing file " + file);
  f.seekg(0);
  std::vector<T> data(n);
  if (!f.read(reinterpret_cast<char*>(data.data()), n * sizeof(T)))
    throw std::runtime_error("read failed " + file);
  return data;
}
template<class T>
T* input(const char* dir, const char* name, size_t n) {
  return upload(load<T>(dir, name, n).data(), n);
}
CUtensorMap tmap(void* ptr, CUtensorMapDataType type, uint64_t x, uint64_t y,
                 uint64_t pitch, uint32_t bx, uint32_t by, CUtensorMapSwizzle sw) {
  CUtensorMap map{};
  const uint64_t dims[] = {x, y};
  const uint32_t box[] = {bx, by}, steps[] = {1, 1};
  const auto r = cuTensorMapEncodeTiled(&map, type, 2, ptr, dims, &pitch, box, steps,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled error " + std::to_string(r));
  return map;
}
template<class Kernel, class... Args>
void launch(Kernel kernel, int blocks, int threads, int bytes, const Args&... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = bytes;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  check(cudaLaunchKernelEx(&cfg, kernel, args...));
}
template<int slots>
void configure() {
  auto kernel = score_kernel<heads, Mode::kResident, true, slots>;
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
}

void csa_prepare_index(const char* dir, int prefix) {
  constexpr int nkeys = 32768, first_q = 130048;
  if (state.classes || prefix <= 0 || prefix > rows || prefix % Layout::kBlockQ)
    throw std::invalid_argument("indexer expects one captured resident case per process");
  using namespace flashinfer::sm120_dsa_indexer;
  state.classes = 2;
  state.grid = std::min(prefix / Layout::kBlockQ, sms);
  state.row_ctas = (prefix + 255) / 256;
  auto* q = input<uint8_t>(dir, "q_index", rows * heads * 64);
  auto* k = input<uint8_t>(dir, "k", nkeys * 64);
  auto* qs = input<uint32_t>(dir, "qs", rows * heads);
  auto* ks = input<uint32_t>(dir, "ks", nkeys);
  auto* w = input<float>(dir, "weights", rows * heads);
  int32_t qb[] = {0, prefix}, kb[] = {0, nkeys};
  const int64_t offset = first_q;
  auto& r = state.row;
  r.cu_seqlens_q = upload(qb, 2);
  r.cu_seqlens_k = upload(kb, 2);
  r.q_causal_offsets = upload(&offset, 1);
  r.row_ks = allocate<int32_t>(rows);
  r.row_ke = allocate<int32_t>(rows);
  r.row_classes = state.classes > 1 ? allocate<uint32_t>(state.row_ctas) : nullptr;
  r.class_keys = class_keys;
  r.num_rows = prefix;
  r.num_segments = 1;
  r.ratio = 4;
  auto& p = state.score;
  p.row_ks = r.row_ks;
  p.row_ke = r.row_ke;
  p.row_classes = r.row_classes;
  p.res_class_ctas = state.row_ctas;
  p.k_scale = ks;
  p.capacity = 8192;
  p.sample_target = 1024;
  p.kv_splits = 1;
  p.top_k = topk;
  p.num_rows = prefix;
  p.num_keys = nkeys;
  p.num_units = prefix / Layout::kBlockQ;
  int64_t max_words = 0;
  for (int c = 0; c < state.classes; ++c) {
    int stride = std::min((nkeys + 31) / 32 * 32, class_keys * res_class_cap(c));
    max_words = std::max(max_words, res_cta_words(Layout::kBlockQ, stride, res_class_slots(c)));
  }
  p.res_scratch = allocate<float>(state.grid * max_words);
  state.q = tmap(q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, rows*heads, 64, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  state.k = tmap(k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, nkeys, 64, 64, kBlockKV, CU_TENSOR_MAP_SWIZZLE_64B);
  state.ks = tmap(ks, CU_TENSOR_MAP_DATA_TYPE_UINT32, nkeys, 1, (nkeys * 4 + 15) / 16 * 16,
                  kBlockKV, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  state.w = tmap(w, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, heads, rows, heads*4, heads, Layout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);
  state.qs = tmap(qs, CU_TENSOR_MAP_DATA_TYPE_UINT32, heads, rows, heads*4, heads, Layout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);
  configure<kResSlots>();
  if (state.classes > 1) configure<kResSlots / 2>();
}
void csa_launch_index(int32_t* device_ids) {
  using namespace flashinfer::sm120_dsa_indexer;
  launch(rows_kernel, state.row_ctas, 256, 0, state.row);
  auto p = state.score;
  p.fin_p.indices = device_ids;
  for (int c = 0; c < state.classes; ++c) {
    p.res_stride = std::min((p.num_keys + 31) / 32 * 32, class_keys * res_class_cap(c));
    p.res_cta_words = res_cta_words(Layout::kBlockQ, p.res_stride, res_class_slots(c));
    p.res_cap = c + 1 < state.classes || p.num_keys > p.res_stride ? p.res_stride : 0;
    p.res_lo = c > 0 ? class_keys * res_class_cap(c - 1) : 0;
    p.res_class = c;
    auto kernel = c == 0 ? score_kernel<heads, Mode::kResident, true, kResSlots>
                         : score_kernel<heads, Mode::kResident, true, kResSlots / 2>;
    launch(kernel, state.grid, kNumWsThreads, smem, p, state.q, state.w, state.k, state.ks, state.qs);
  }
}

void csa_verify_metadata() {
  using namespace flashinfer::sm120_dsa_indexer;
  const int rows = state.row.num_rows, row_ctas = state.row_ctas;
  std::vector<int> lo(rows), hi(rows);
  std::vector<uint32_t> masks(row_ctas);
  check(cudaMemcpy(lo.data(), state.row.row_ks, lo.size()*sizeof(int), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(hi.data(), state.row.row_ke, hi.size()*sizeof(int), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(masks.data(), state.row.row_classes, masks.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < rows; ++i) {
    if (lo[i] != 0 || hi[i] != (130048 + i + 1) / 4)
      throw std::runtime_error("row bounds mismatch at " + std::to_string(i));
  }
  for (auto mask : masks) {
    if (mask != 2) throw std::runtime_error("resident class mask mismatch");
  }
  std::printf("PASS %d causal row bounds and %d resident class masks\n", rows, row_ctas);
}
