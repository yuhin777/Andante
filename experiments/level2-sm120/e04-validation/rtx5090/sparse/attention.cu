#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>

#include <cstdio>
#include <cstdlib>

constexpr int rows = 1024, heads = 64, dimension = 512, page_size = 64;
constexpr size_t page_bytes = page_size * 584;

static void checked(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(2);
    }
}

void csa_launch_attention(bf16* q, uint8_t* main, int32_t* local_slots,
                          uint8_t* extra, int32_t* extra_slots, int32_t* local_lens,
                          int32_t* extra_lens, const float* sink, bf16* out, float* lse) {
    constexpr auto model = ModelType::DSV4;
    constexpr auto mode = QkComputeMode::BF16;
    constexpr size_t smem = SmemLayoutMG<model, mode>::TOTAL;
    static_assert(BLOCK_THREADS == 384);
    PrefillColdParams cold{};
    cold.sm_scale = 1.0f / std::sqrt(float(dimension));
    cold.num_tokens = rows;
    cold.kv_stride_bytes = cold.extra_page_stride_bytes = page_bytes;
    cold.out_lse_stride_elems = heads;
    cold.topk = 128;
    cold.extra_topk = 512;
    cold.attn_sink = sink;
    cold.topk_length = local_lens;
    cold.extra_topk_length = extra_lens;
    cold.extra_kv = extra;
    cold.extra_indices = extra_slots;
    cold.page_block_size = cold.extra_page_block_size = page_size;
    cold.main_div = cold.extra_div = flashinfer::uint_fastdiv(page_size);
    const auto kernel = sparse_mla_prefill_mg_dual_kernel<model, mode, heads, 0, 0, 2>;
    checked(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), "opt-in SMEM");
    void *args[] = {&q, &main, &local_slots, &extra, &extra_slots, &out, &lse, &sink, &cold};
    std::printf("Launching real DSv4 kernel: grid=%d block=%d shared=%zu\n", 2*rows, BLOCK_THREADS, smem);
    std::fflush(stdout);
    checked(cudaLaunchKernel(reinterpret_cast<const void *>(kernel), 2*rows, BLOCK_THREADS, args, smem, nullptr), "launch");
}
