// Standalone launch adapter for the single-segment, 64-head, D128 MXFP4
// captures. The kernels and their parameter types come from pinned FlashInfer.
// Resident routing, scratch sizing and TMA boxes follow _api.py and binding.cu.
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
constexpr int rows = 1, heads = 64, topk = 512, class_keys = 16384;
constexpr bool fp4 = true;
constexpr int row_bytes = fp4 ? 64 : 128;
constexpr auto swizzle = fp4 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
using Layout = ScoreSmem<heads, fp4>;
constexpr int grid = (rows + Layout::kBlockQ - 1) / Layout::kBlockQ;
constexpr int smem = std::max(Layout::kResBytes, Layout::kBytes);
struct State {
  RowsParams row{};
  ScoreParams score{};
  CUtensorMap q{}, w{}, k{}, ks{}, qs{};
  int classes = 0;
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
  auto kernel = score_kernel<heads, Mode::kResident, fp4, slots>;
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}
}

void csa_prepare_index(const char* dir, int first_q, int nkeys) {
  if (state.classes || nkeys <= 0 || nkeys > class_keys * 2)
    throw std::invalid_argument("indexer expects one captured resident case per process");
  using namespace flashinfer::sm120_dsa_indexer;
  state.classes = nkeys > class_keys ? 2 : 1;
  auto* q = input<uint8_t>(dir, "q", rows * heads * row_bytes);
  auto* k = input<uint8_t>(dir, "k", nkeys * row_bytes);
  auto* qs = fp4 ? input<uint32_t>(dir, "q_scales", rows * heads) : nullptr;
  auto* ks = input<uint32_t>(dir, "k_scales", nkeys);
  auto* w = input<float>(dir, "weights", rows * heads);
  int32_t qb[] = {0, rows}, kb[] = {0, nkeys};
  const int64_t offset = first_q;
  auto& r = state.row;
  r.cu_seqlens_q = upload(qb, 2);
  r.cu_seqlens_k = upload(kb, 2);
  r.q_causal_offsets = upload(&offset, 1);
  r.row_ks = allocate<int32_t>(rows);
  r.row_ke = allocate<int32_t>(rows);
  r.row_classes = state.classes > 1 ? allocate<uint32_t>(1) : nullptr;
  r.class_keys = class_keys;
  r.num_rows = rows;
  r.num_segments = 1;
  r.ratio = fp4 ? 4 : 1;
  auto& p = state.score;
  p.row_ks = r.row_ks;
  p.row_ke = r.row_ke;
  p.row_classes = r.row_classes;
  p.res_class_ctas = 1;
  p.k_scale = ks;
  p.capacity = 8192;
  p.sample_target = 2 * topk;
  p.kv_splits = 1;
  p.top_k = topk;
  p.num_rows = rows;
  p.num_keys = nkeys;
  p.num_units = grid;
  int64_t max_words = 0;
  for (int c = 0; c < state.classes; ++c) {
    int stride = std::min((nkeys + 31) / 32 * 32, class_keys * res_class_cap(c));
    max_words = std::max(max_words, res_cta_words(Layout::kBlockQ, stride, res_class_slots(c)));
  }
  p.res_scratch = allocate<float>(grid * max_words);
  state.q = tmap(q, CU_TENSOR_MAP_DATA_TYPE_UINT8, row_bytes, rows*heads, row_bytes, row_bytes, 128, swizzle);
  state.k = tmap(k, CU_TENSOR_MAP_DATA_TYPE_UINT8, row_bytes, nkeys, row_bytes, row_bytes, kBlockKV, swizzle);
  state.ks = tmap(ks, CU_TENSOR_MAP_DATA_TYPE_UINT32, nkeys, 1, (nkeys * 4 + 15) / 16 * 16,
                  kBlockKV, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  state.w = tmap(w, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, heads, rows, heads*4, heads, Layout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE);
  state.qs = fp4 ? tmap(qs, CU_TENSOR_MAP_DATA_TYPE_UINT32, heads, rows, heads*4, heads, Layout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE) : state.w;
  configure<kResSlots>();
  if (state.classes > 1) configure<kResSlots / 2>();
}
void csa_launch_index(int32_t* device_ids) {
  using namespace flashinfer::sm120_dsa_indexer;
  launch(rows_kernel, 1, 256, 0, state.row);
  auto p = state.score;
  p.fin_p.indices = device_ids;
  for (int c = 0; c < state.classes; ++c) {
    p.res_stride = std::min((p.num_keys + 31) / 32 * 32, class_keys * res_class_cap(c));
    p.res_cta_words = res_cta_words(Layout::kBlockQ, p.res_stride, res_class_slots(c));
    p.res_cap = c + 1 < state.classes || p.num_keys > p.res_stride ? p.res_stride : 0;
    p.res_lo = c > 0 ? class_keys * res_class_cap(c - 1) : 0;
    p.res_class = c;
    auto kernel = c == 0 ? score_kernel<heads, Mode::kResident, fp4, kResSlots>
                         : score_kernel<heads, Mode::kResident, fp4, kResSlots / 2>;
    launch(kernel, grid, kNumWsThreads, smem, p, state.q, state.w, state.k, state.ks, state.qs);
  }
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: index_harness INPUT_DIRECTORY FIRST_Q NKEYS");
    csa_prepare_index(argv[1], std::stoi(argv[2]), std::stoi(argv[3]));
    auto* ids = allocate<int32_t>(rows * topk);
    std::vector<int32_t> poison(rows * topk, -77);
    check(cudaMemcpy(ids, poison.data(), rows * topk * sizeof(int32_t), cudaMemcpyHostToDevice));
    csa_launch_index(ids);
    check(cudaDeviceSynchronize());
    // One CTA, one iteration. The first resident slot still contains the
    // raw scores. Recover them only after the unmodified selector retires.
    std::vector<float> scores(state.score.num_keys);
    check(cudaMemcpy(scores.data(), state.score.res_scratch, scores.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    std::ofstream dump("observed-scores.bin", std::ios::binary);
    if (!dump.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(float)))
      throw std::runtime_error("cannot save scores");
    std::vector<int32_t> got(rows * topk);
    check(cudaMemcpy(got.data(), ids, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::ofstream("observed-ids.bin", std::ios::binary).write(reinterpret_cast<const char*>(got.data()), got.size() * sizeof(int32_t));
    auto expected = load<int32_t>(argv[1], "ids", got.size());
    auto counts = load<int32_t>(argv[1], "counts", rows);
    for (int r = 0; r < rows; ++r) {
      const auto begin = got.begin() + r * topk;
      int valid = std::count_if(begin, begin + topk, [](int id){ return id >= 0; });
      if (valid != counts[r]) throw std::runtime_error("count mismatch at row " + std::to_string(r));
      for (int j = 0; j < topk; ++j) {
        int i = r * topk + j;
        if (got[i] != expected[i]) throw std::runtime_error("ID mismatch row " + std::to_string(r) +
            " slot " + std::to_string(j) + " expected " + std::to_string(expected[i]) + " got " +
            std::to_string(got[i]));
      }
    }
    std::printf("PASS %d IDs and %d valid counts from simulated/native index output\n", rows * topk, rows);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
