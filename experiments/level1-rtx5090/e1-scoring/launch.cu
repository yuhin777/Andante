// Host launch of the instrumented pinned FlashInfer ragged scoring kernel.
#include "sm120_dsa_indexer.cuh"
#include <cstdio>
#include <memory>

using namespace flashinfer::sm120_dsa_indexer;
using Layout = ScoreSmem<64, true>;

struct Launch {
  ScoreParams params{};
  CUtensorMap query{}, weight{}, key{}, key_scale{}, query_scale{};
  int blocks;
};

static bool make_map(CUtensorMap& map, void* address, CUtensorMapDataType type,
                     uint64_t width, uint64_t height, uint64_t stride,
                     uint32_t box_width, uint32_t box_height, CUtensorMapSwizzle swizzle) {
  uint64_t dims[]{width, height};
  uint32_t box[]{box_width, box_height}, element_stride[]{1, 1};
  CUresult status = cuTensorMapEncodeTiled(&map, type, 2, address, dims, &stride, box,
      element_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) std::fprintf(stderr, "Tensor map error %d\n", int(status));
  return status == CUDA_SUCCESS;
}

extern "C" Launch* prepare(void* q, void* w, void* k, void* ks, void* qs,
                           int* start, int* end, int* prefix, uint64_t* checksum,
                           int rows, int total_keys, int blocks, bool on_chip) {
  auto launch = std::make_unique<Launch>();
  auto& p = launch->params;
  p.row_ks = start;
  p.row_ke = end;
  p.tile_prefix = prefix;
  p.checksum = checksum;
  p.num_rows = rows;
  p.num_keys = total_keys;
  p.kv_splits = p.sample_unit_tiles = 1;
  p.num_units = p.num_qblocks = rows / 2;
  p.on_chip = on_chip;
  launch->blocks = blocks;

  const auto sw = CU_TENSOR_MAP_SWIZZLE_64B, plain = CU_TENSOR_MAP_SWIZZLE_NONE;
  if (!make_map(launch->query, q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, rows*64, 64, 64, 128, sw) ||
      !make_map(launch->weight, w, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 64, rows, 256, 64, 2, plain) ||
      !make_map(launch->key, k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, total_keys, 64, 64, 128, sw) ||
      !make_map(launch->key_scale, ks, CU_TENSOR_MAP_DATA_TYPE_UINT32, total_keys, 1,
                uint64_t(total_keys)*4, 128, 1, plain) ||
      !make_map(launch->query_scale, qs, CU_TENSOR_MAP_DATA_TYPE_UINT32, 64, rows, 256, 64, 2, plain))
    return nullptr;
  auto kernel = score_kernel<64, Mode::kScan, true>;
  cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            Layout::kBytes);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaFuncSetAttribute: %s\n", cudaGetErrorString(status));
    return nullptr;
  }
  return launch.release();
}

extern "C" int submit(Launch* a, cudaStream_t stream) {
  score_kernel<64, Mode::kScan, true><<<a->blocks, kNumWsThreads, Layout::kBytes, stream>>>(
      a->params, a->query, a->weight, a->key, a->key_scale, a->query_scale);
  return int(cudaGetLastError());
}

extern "C" void destroy(Launch* a) { delete a; }
