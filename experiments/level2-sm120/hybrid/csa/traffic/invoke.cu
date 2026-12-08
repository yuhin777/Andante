
// The kernel definitions above are emitted by retain.py.
extern "C" int attn(int variant, const bf16* q, const uint8_t* main_pool, const int* local,
                   const uint8_t* extra_pool, const int* extra, bf16* output, float* lse,
                   const float* sink, const int* lens, const int* counts, cudaStream_t stream) {
    constexpr auto mt = ModelType::DSV4;
    constexpr auto md = QkComputeMode::BF16;
    constexpr int bytes = SmemLayoutMG<mt,md>::TOTAL;
    const auto original=sparse_mla_prefill_mg_dual_kernel<mt,md,64,0,0,2>;
    const auto modified=retained_dual_kernel<4,mt,md,64,0,0,2>;
    auto kernel = variant ? modified : original;
    cudaError_t e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return int(e);
    PrefillColdParams cold{};
    cold.sm_scale=1.f/std::sqrt(512.f);
    cold.num_tokens=32768;
    cold.kv_stride_bytes=cold.extra_page_stride_bytes=64*584;
    cold.out_lse_stride_elems=64;
    cold.topk=128; cold.extra_topk=512; cold.attn_sink=sink;
    cold.topk_length=lens; cold.extra_topk_length=counts;
    cold.extra_kv=extra_pool; cold.extra_indices=extra;
    cold.page_block_size=cold.extra_page_block_size=64;
    cold.main_div=cold.extra_div=flashinfer::uint_fastdiv(64);
    void* args[]={&q,&main_pool,&local,&extra_pool,&extra,&output,&lse,&sink,&cold};
    return int(cudaLaunchKernel(reinterpret_cast<const void*>(kernel),65536,384,args,bytes,stream));
}
