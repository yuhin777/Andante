// Direct launch of the resident MXFP4 and DSv4 dual-cache specializations.
#include "sm120_dsa_indexer.cuh"
#include "prefill_mg.cuh"
#include <algorithm>

namespace ix = flashinfer::sm120_dsa_indexer;
using IndexLayout = ix::ScoreSmem<64, true>;
constexpr int rows = 128, heads = 64, keys = 8192, topk = 512, page = 64;
constexpr int groups = rows / IndexLayout::kBlockQ;
constexpr int index_smem = std::max(IndexLayout::kResBytes, IndexLayout::kBytes);
constexpr int attn_smem = SmemLayoutMG<ModelType::DSV4, QkComputeMode::BF16>::TOTAL;
const auto score = ix::score_kernel<heads, ix::Mode::kResident, true, ix::kResSlots>;
const auto attend = sparse_mla_prefill_mg_dual_kernel<ModelType::DSV4, QkComputeMode::BF16,
                                                      heads, 0, 0, 2>;
struct IndexInput {
  void *q, *k, *qs, *ks, *w;
  int *start, *end, *ids;
  float *scratch;
};
struct AttentionInput {
  bf16 *q;
  uint8_t *main, *compressed;
  int *window_slots, *compressed_slots, *window_lengths, *compressed_lengths;
  bf16 *out;
  float *lse;
};

ix::ScoreParams sp{};
CUtensorMap tq{}, tk{}, tqs{}, tks{}, tw{};
PrefillColdParams cold{};
AttentionInput a{};

#define CUDA_RETURN(expr) do { auto err = (expr); if (err != cudaSuccess) return err; } while (false)
static int tensor_map(CUtensorMap &map, void *ptr, CUtensorMapDataType type,
                      uint64_t nx, uint64_t ny, uint64_t stride, uint32_t bx,
                      uint32_t by, CUtensorMapSwizzle swizzle) {
  uint64_t dims[] = {nx, ny};
  uint32_t box[] = {bx, by}, steps[] = {1, 1};
  return cuTensorMapEncodeTiled(&map, type, 2, ptr, dims, &stride, box, steps,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

extern "C" long long scratch_words() {
  return groups * ix::res_cta_words(IndexLayout::kBlockQ, keys, ix::kResSlots);
}

extern "C" int prepare(IndexInput x, AttentionInput attn) {
  a = attn;
  sp.row_ks = x.start;
  sp.row_ke = x.end;
  sp.k_scale = static_cast<uint32_t *>(x.ks);
  sp.fin_p.indices = x.ids;
  sp.res_scratch = x.scratch;
  sp.top_k = topk;
  sp.num_rows = rows;
  sp.num_keys = sp.res_stride = keys;
  sp.num_units = groups;
  sp.kv_splits = 1;
  sp.capacity = 8192;
  sp.sample_target = 1024;
  sp.res_cta_words = ix::res_cta_words(IndexLayout::kBlockQ, keys, ix::kResSlots);
  if (tensor_map(tq, x.q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, rows * heads, 64, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
      || tensor_map(tk, x.k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, keys, 64, 64, ix::kBlockKV, CU_TENSOR_MAP_SWIZZLE_64B)
      || tensor_map(tqs, x.qs, CU_TENSOR_MAP_DATA_TYPE_UINT32, heads, rows, heads * 4, heads, IndexLayout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE)
      || tensor_map(tw, x.w, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, heads, rows, heads * 4, heads, IndexLayout::kBlockQ, CU_TENSOR_MAP_SWIZZLE_NONE)
      || tensor_map(tks, x.ks, CU_TENSOR_MAP_DATA_TYPE_UINT32, keys, 1, keys * 4, ix::kBlockKV, 1, CU_TENSOR_MAP_SWIZZLE_NONE))
    return cudaErrorInvalidValue;

  cold.sm_scale = 1.0f / std::sqrt(512.f);
  cold.num_tokens = rows;
  cold.kv_stride_bytes = cold.extra_page_stride_bytes = page * 584;
  cold.out_lse_stride_elems = heads;
  cold.topk = 128;
  cold.extra_topk = topk;
  cold.topk_length = a.window_lengths;
  cold.extra_topk_length = a.compressed_lengths;
  cold.extra_kv = a.compressed;
  cold.extra_indices = a.compressed_slots;
  cold.page_block_size = cold.extra_page_block_size = page;
  cold.main_div = cold.extra_div = flashinfer::uint_fastdiv(page);
  CUDA_RETURN(cudaFuncSetAttribute(score, cudaFuncAttributeMaxDynamicSharedMemorySize, index_smem));
  CUDA_RETURN(cudaFuncSetAttribute(score, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  CUDA_RETURN(cudaFuncSetAttribute(attend, cudaFuncAttributeMaxDynamicSharedMemorySize, attn_smem));
  return cudaSuccess;
}

extern "C" int configure_trace(void *index_records, void *attention_records) {
#ifdef TRACE
  CUDA_RETURN(cudaMemcpyToSymbol(index_trace, &index_records, sizeof(index_records)));
  CUDA_RETURN(cudaMemcpyToSymbol(attn_trace, &attention_records, sizeof(attention_records)));
#endif
  return cudaSuccess;
}

extern "C" int resources(int *values) {
  cudaFuncAttributes ix_attr{}, attn_attr{};
  cudaDeviceProp device{};
  CUDA_RETURN(cudaGetDeviceProperties(&device, 0));
  CUDA_RETURN(cudaFuncGetAttributes(&ix_attr, score));
  CUDA_RETURN(cudaFuncGetAttributes(&attn_attr, attend));
  values[0] = index_smem;
  values[1] = ix_attr.sharedSizeBytes;
  values[2] = ix_attr.numRegs;
  values[3] = attn_smem;
  values[4] = attn_attr.sharedSizeBytes;
  values[5] = attn_attr.numRegs;
  values[6] = device.sharedMemPerMultiprocessor;
  values[7] = device.regsPerMultiprocessor;
  return cudaSuccess;
}

extern "C" int launch_index(cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(groups);
  config.blockDim = dim3(ix::kNumWsThreads);
  config.dynamicSmemBytes = index_smem;
  config.stream = stream;
  return cudaLaunchKernelEx(&config, score, sp, tq, tw, tk, tks, tqs);
}
extern "C" int launch_attention(cudaStream_t stream) {
  const float *sink = nullptr;
  void *args[] = {&a.q, &a.main, &a.window_slots, &a.compressed, &a.compressed_slots,
                  &a.out, &a.lse, &sink, &cold};
  return cudaLaunchKernel(reinterpret_cast<const void *>(attend), 2 * rows, BLOCK_THREADS,
                          args, attn_smem, stream);
}
