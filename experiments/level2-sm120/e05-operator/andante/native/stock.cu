// One B32 grid of the unchanged pinned kernel. Export LSE as well as BF16.
#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>

extern "C" int stock(void** args, cudaStream_t stream, int* info) {
  constexpr auto model = ModelType::DSV4;
  constexpr auto mode = QkComputeMode::BF16;
  constexpr int rows = 32 * 1024, heads = 64, page_size = 64;
  constexpr size_t shared = SmemLayoutMG<model, mode>::TOTAL;
  const auto kernel = sparse_mla_prefill_mg_dual_kernel<model, mode, heads, 0, 0, 2>;
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (err != cudaSuccess) return int(err);
  cudaFuncAttributes attributes;
  err = cudaFuncGetAttributes(&attributes, kernel);
  if (err != cudaSuccess) return int(err);
  info[0] = attributes.numRegs;
  info[1] = attributes.localSizeBytes;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(info + 2, kernel, BLOCK_THREADS, shared);
  if (err != cudaSuccess) return int(err);
  PrefillColdParams cold{};
  cold.sm_scale = 1.0f / std::sqrt(512.0f);
  cold.num_tokens = rows;
  cold.kv_stride_bytes = cold.extra_page_stride_bytes = page_size * 584;
  cold.out_lse_stride_elems = heads;
  cold.topk = 128;
  cold.extra_topk = 512;
  cold.attn_sink = static_cast<float*>(args[7]);
  cold.topk_length = static_cast<const int32_t*>(args[5]);
  cold.extra_topk_length = static_cast<const int32_t*>(args[6]);
  cold.extra_kv = static_cast<uint8_t*>(args[3]);
  cold.extra_indices = static_cast<int32_t*>(args[4]);
  cold.page_block_size = cold.extra_page_block_size = page_size;
  cold.main_div = cold.extra_div = flashinfer::uint_fastdiv(page_size);
  void* argv[] = {args, args + 1, args + 2, args + 3, args + 4,
                  args + 8, args + 9, args + 7, &cold};
  return int(cudaLaunchKernel(reinterpret_cast<const void*>(kernel), 2 * rows, BLOCK_THREADS,
                              argv, shared, stream));
}
