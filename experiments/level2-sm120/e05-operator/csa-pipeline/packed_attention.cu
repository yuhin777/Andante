// Same DSv4 device specialization and cold parameters as E4 sparse/attention.cu.
// The grid and pointers here select the ready group within the packed batch.
#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>

cudaError_t launch_packed_attention(
    uint16_t *query, uint8_t *main_pool, int32_t *local, uint8_t *extra_pool,
    int32_t *extra, int32_t *lengths, int32_t *counts, float *sink,
    uint16_t *output, float *lse, int rows, cudaStream_t stream) {
  constexpr auto model = ModelType::DSV4;
  constexpr auto mode = QkComputeMode::BF16;
  constexpr size_t smem = SmemLayoutMG<model, mode>::TOTAL;
  static_assert(BLOCK_THREADS == 384 && smem == 97936);
  PrefillColdParams cold{};
  cold.sm_scale = 1.f / std::sqrt(512.f);
  cold.num_tokens = rows;
  cold.kv_stride_bytes = cold.extra_page_stride_bytes = 64 * 584;
  cold.out_lse_stride_elems = 64;
  cold.topk = 128;
  cold.extra_topk = 512;
  cold.attn_sink = sink;
  cold.topk_length = lengths;
  cold.extra_topk_length = counts;
  cold.extra_kv = extra_pool;
  cold.extra_indices = extra;
  cold.page_block_size = cold.extra_page_block_size = 64;
  cold.main_div = cold.extra_div = flashinfer::uint_fastdiv(64);
  const auto kernel = sparse_mla_prefill_mg_dual_kernel<model, mode, 64, 0, 0, 2>;
  cudaError_t rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (rc != cudaSuccess) return rc;
  void *args[] = {&query, &main_pool, &local, &extra_pool, &extra, &output, &lse, &sink, &cold};
  return cudaLaunchKernel(reinterpret_cast<const void *>(kernel), 2 * rows,
                          BLOCK_THREADS, args, smem, stream);
}
