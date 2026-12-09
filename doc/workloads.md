# Andante 稀疏注意力工作负载

本文整理长上下文推理中与“低精度评分、动态筛选、较高精度 attention”相关的 kernel。比较的核心是**一个入选索引最终触发多少次 KV 读取，以及同一份索引能被多少个 Query、head 或层复用**。下文的评分精度指点积输入精度，KV 缓存格式、主 attention 的运算精度和累加精度分别说明。

## Prefill 工作负载一览

| 工作负载 | 筛选机制 | 一个入选索引在主 attention 中代表什么 | 适合验证的架构问题 |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next QSA | FP8 indexer，每个 Query 对压缩 key 取 Top‑k | 4 个原始 token 的 KV；最多 512 个完整块，另处理可见尾部 | 小块多、索引长时，地址生成与搬运合并的开销 |
| MiniMax M3 MSA | 各 GQA 组独立选块；有 FP8 prefill 路径，也有独立 SM100 FP4 评分 kernel | 128 个原始 token 的 KV；典型总预算 16 块 | 大块搬运，以及按 KV 块调度多个 Query 的数据复用 |
| SALE | INT4 QK 估计相关性，按 head 的阈值生成块掩码 | 一个 Query tile 对应的 KV tile；官方示例为 64 行 Query × 32 个 Key | 阈值导致的候选数量波动、队列占用和流水等待 |
| DeepSeek‑V3.2 DSA | FP8 Lightning Indexer 按 Query 选择历史 token | 一个历史 token 对应的 KV 条目 | 单 token 粒度下离散 gather 的代价 |
| DeepSeek‑V4‑Flash CSA | FP4 indexer 在 4 倍压缩的历史上取 Top‑k | 一个压缩 KV 向量；Flash 配置最多选 512 项，另有 128-token 局部窗口 | 压缩条目和连续局部窗口混合读取时的搬运效率 |
| DeepSeek‑V4.1‑Flash CSA2 | 索引生成层以低精度打分；后续层可直接复用 Top‑k | Encoder 的全局条目为 2:1 压缩 KV；每个 Query 最多 512 项，另有 128-token 局部窗口 | 一次选取、多层消费时，评分成本如何摊薄，索引是否值得驻留片上 |

## Kernel 入口与实验边界

### Qwen QSA

在 vLLM 显式设置 `indexer_kv_dtype=fp8`，主 Q/K/V 取 BF16。Triton 的 `_qsa_mqa_paged_prefill_kernel` 用 4 个 128 维 index head 对每个可见块评分，SM100 路径用 FP32 累加。`qsa_select_paged_prefill` 生成逐 Query 的 `block_indices`；FlashInfer 的 `QTokenKvBlockSparsePagedTSWrapper` 消费同一份索引，在原始 K/V 上做 attention。跟踪索引时需保留不足 4 个 token 的可见尾部。[模型配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/main/config.json) · [精度开关](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/qsa_indexer.py#L163-L179) · [块评分与 Top‑k](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L704-L779) · [SM100 attention 调用](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py#L205-L238)

### MiniMax M3 MSA

官方 SM100 的 `fp4_indexer_block_scores` 支持 NVFP4 和 MXFP4，输出每个 Query、head、KV 块的最大分数。要测完整路径，调用方还需选出 Top‑k，把“每个 Query 选哪些块”转换成“每个块服务哪些 Query”的 CSR，再调用 BF16 `sparse_atten_func`。vLLM 另有已经接入的 Q8KV8 prefill indexer；即便 index cache 以 NVFP4 存储，该后端的 prefill 也会先转入 FP8 工作区。记录实验时应注明选用哪一条路径，并计入转换、Top‑k 和生成 CSR 的成本。[FP4 kernel](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fp4_indexer.py#L201) · [索引与 CSR 接口](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md) · [SM100 稀疏前向](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fwd/atten_fwd.py) · [vLLM prefill 精度路径](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/minimax_m3/nvidia/indexer_nvfp4.py#L3-L24)

### SALE

选择 `flash_attn_func_int4_skip` 的 FP16 精算路径。先用 INT4 估计 QK，按阈值决定保留哪些 tile，再在这些 tile 上计算 attention。官方示例保留 128-token 局部窗口。作者发布的 CUDA 实现面向 Ada，且当 `q_len <= 1024` 时入口直接调用 dense attention。因此现有 1,024-token 用例无法触发 SALE 的稀疏路径；在 SM100 上做同平台性能比较还需要移植和数值验收。[入口与短序列分支](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L228-L306) · [INT4 评分](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h) · [FP16 精算](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_fp16_sparse_kernel_v2.h) · [支持平台](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/README.md)

### DeepSeek‑V3.2 DSA

用 DeepGEMM 的 FP8 MQA logits 路径描述评分，逐 Query 选择 token 下标，再由 FlashMLA 的 BF16 sparse prefill kernel 读取这些条目。这个用例能检验候选地址分散时的实际总线事务数。即使硬件按页取数，正确性仍应按**入选 token** 核对。[SM100 评分](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh) · [SM100 sparse prefill](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh)

### DeepSeek‑V4‑Flash CSA

每推进 4 个历史 token，产生一个压缩 KV 条目。官方参考 `Indexer` 模拟 FP4 Q/K 评分，主 `sparse_attn_kernel` 按全局入选条目和局部窗口索引做 gather，采用 BF16 输入、FP32 累加。与 QSA 同样选择 512 项时，CSA 读取 512 个压缩向量，QSA 则展开最多 512 个原始 KV 块。测原生 FP4 指令性能时需要使用优化后端。V4 的 HCA 是另一条路径：它做 128 倍压缩并关注全部可见压缩条目，可用于观察省去动态 Top‑k 后的开销。[参考 Indexer 与 CSA/HCA 分支](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py) · [attention kernel](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/kernel.py) · [发布配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/config.json)

单 SM 的双单元配置、容量–流量前沿、RTX 5080 gather 计数与逐组交付节拍见 2026-11-30 本地实验归档中的《V4 CSA 的 Orojenesis 分析》。

### DeepSeek‑V4.1‑Flash CSA2

长 prompt 的 prefill 以 encoder 为主。按从 0 开始的层号，encoder 的第 2、8、14 层生成索引。可选第 2–7 层作为一组：第 2 层用 FP4 量化的 index Q/K 选出 Top‑k，第 3–7 层复用这些索引。六层分别执行 attention，一组只计一次选取。官方参考 attention kernel 按 `topk_idxs` 读取 BF16 Q/KV，以 FP32 累加；发布模型的全局主 KV 缓存采用 FP4 存储。实验记录需分别注明缓存格式和计算精度。[模型与缓存说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [各层配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) · [Indexer 与复用逻辑](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) · [attention kernel](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/kernel.py#L305-L361)

Decoder 可另做层级筛选实验。第 20 层按每 8 个历史位置的最高分选出最多 2,048 个候选块，后续 Reindex 层在候选池内选出最终 512 个位置。8 个位置是粗筛粒度，主 attention 消费的是最终位置。[技术报告 §2.3](https://arxiv.org/html/2609.19969v1)

## 如何比较架构收益

1. **先比较 QSA 和 MSA 的块粒度。** 长历史下，两者覆盖的原始 token 预算都约为 2,048，但分别来自 `512 × 4` 和 `16 × 128`。各自固定 Query、KV、候选规则和页布局，对照本算法的基线与优化实现；统计事务数、实际传输字节、有效 KV 字节和等待周期。保留各自的尾部及强制可见块规则。
2. **分开测评分和搬运。** 回放同一候选列表可单测地址映射、TMA 与精算。测完整算子时，由各配置自行评分并选取，计入量化、归并、索引格式转换和必要的数据搬运。先核对候选与输出，再比较吞吐、延迟和能耗。
3. **用不同模型检验收益边界。** SALE 改变候选数量，DSA 把读取粒度缩至单 token，V4 改为读取压缩 KV，V4.1 进一步复用跨层索引。分别记录收益来自评分、传输或等待的哪一部分；V4.1 同时报告生成索引层与整组复用层的结果。

---

## Workload maturity

Maturity levels follow the definitions in `doc/workload_coverage.md`. The revised L2 (2026-12-09) requires prediction through the shared base: `BoardConfig`, the standard calibration card, the `core.py` request and prediction protocol, and the estimators in `services.py`. A workload can reach L2 through `execute_dag` or through its own model, but that model must use the shared base and must not carry its own hardware parameters or its own calibration format.

| Workload | Target | Current | Gap |
|----------|--------|---------|-----|
| **CSA** | L3 | Below the revised L2 | Its own model predicts through `service.py` with a private calibration card; `validate_calibration_card` would reject that card. The serial schedule runs through `execute_dag` with `compute_cycles_override`, but the overlap arms use `architecture.py` and are not on the engine. Bring-up path: migrate calibration to the standard card, replace `service.py` timing with `services.py` estimators, then run against real hardware. |
| **Copy** | L3 | Below the revised L2 | Predicts through one `transfer()` call with its own calibration card (`logical_gbs`, `calibration_bytes`). Bring-up path: express as an `OperatorStage` with `read_bytes` and `write_bytes`, use the standard card's `dram_copy_gbs`, then validate against hardware. |
| **GEMM** | L1 | L1 | Synthetic onboarding test with fixed problem sizes and a fixed tile. Not a real workload; not targeted for further maturity promotion. |
| **DSA** | L3 | L2 | Predicts through `execute_dag` with the standard calibration card. Not yet validated against real hardware. Frozen protocol is a prerequisite for L3. |
| **QSA** | L2 | L2 | Predicts through `execute_dag` with the standard calibration card, added in round 09. Not hardware-validated. L3 requires hardware measurements on the frozen protocol. |
| **MSA** | L2 | L2 | Predicts through `execute_dag` with the standard calibration card, added in round 09. Not hardware-validated. L3 requires hardware measurements on the frozen protocol. |
| **SALE** | L1 | L0 | Description only. Blocker: the reference implementation targets Ada Lovelace; at `q_len <= 1024` its entry point falls through to dense attention, so the existing 1,024-token test cases never trigger the sparse path. SM100 porting and numerical acceptance are prerequisites for L1. |
| **CSA2** | L2 | L0 | Description only. Next step: implement the indexer (FP4 scoring, Top-k, one round of index reuse across six layers) using the shared base, then add correctness tests for L1. L2 follows once the per-layer cost is predicted through `execute_dag`. |

**Last Updated:** 2026-12-09
