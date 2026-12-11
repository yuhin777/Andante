# Andante sparse-attention workloads

These workloads define the inputs, eligible candidates, score arithmetic and attention outputs shared by Andante architectures. Compare implementations of a given workload using the same inputs and numerical profile.

## Cached prefill

Each request appends `C = 1,024` causal queries to its own resident prefix of `L − C` tokens. The target final contexts `L` are 128 Ki, 256 Ki and 512 Ki tokens. Row `r` of the suffix, numbered from zero, sees `n = L − C + r + 1` tokens including itself. At each `L`, the large-batch steady-state scenario uses one active-request count at which all compared models, architectures and execution paths have reached their throughput plateau. Replenish completed requests. Each request owns its index and main KV history. Adjacent rows in the same request share that history up to their respective causal frontiers.

A completed output is one original query row with all required attention heads and any model-defined gating or log-sum-exp output. The CSA2 group completes at layer 7. M4 completes at its target layer after the intervening layer work. A shard, a head and an intermediate index list each represent partial work.

| Workload | Index Q/K and D128 heads × centers per item | Selected unit and budget | Attention reads |
| --- | --- | --- | --- |
| GLM-5.3-Flash pooled DSA | MXFP4 or FP8, 32 × 1 | Up to 512 four-token groups | Expanded groups and the visible tail |
| ERNIE-5.5-Flash-Preview DSA | MXFP4, 64 × 1 | Up to 2,048 remote tokens | Selected tokens and a separate 128-token local window |
| Kimi K3.1 Pro DSA | MXFP4 or FP8, 32 × 1 | Up to 2,048 visible tokens | One list shared by 96 attention heads |
| Qwen4-35B-A3B QSA | FP8, 4 × 1 | Up to 512 four-token groups | Expanded groups and the visible tail, with NVFP4 main KV |
| DeepSeek-V4.1-Flash CSA2 encoder | FP4-quantized Q/K, 32 × 1 | Up to 512 entries at 2:1 compression | Six layers share compressed global KV and IDs, each with its own local window |
| MiniMax-M4 MSA2 | NVFP4 Q4KV4, 16 × 4 | Up to 128 sixteen-token blocks including forced blocks | One list shared by 128 attention heads |
| DeepSeek-V4-Flash CSA (reference) | MXFP4, 64 × 1 | Up to 512 entries at 4:1 compression | One vector per selected entry and a separately paged local window |

## Four-token groups

GLM and Qwen rank the `floor(n/4)` complete groups and append the `n mod 4` remaining tokens. Group `b` expands to original tokens `4b` through `4b+3`. With 2,051 visible tokens the row includes all 512 groups and three tail tokens. With 2,052, 513 groups compete for 512 slots. When all candidates qualify, the result contains every group in the prescribed order. [cuDNN expansion contract](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#index-expansion)

**GLM.** Combine 32 rectified dots using signed query-head weights. The published vLLM path scores FP8. The MXFP4 profile applies to matched MXFP4 inputs. In the cuDNN BF16-weight profile each rectified dot rounds to BF16, four interleaved BF16 FMA chains accumulate the weighted scores, and their documented merge produces the stored BF16 logit. FP32 weights select a different reduction. The chosen arithmetic profile determines the score used for ranking. [Model configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) · [vLLM indexer](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/vllm/models/glm5next/common/attention.py#L373-L410) · [cuDNN score arithmetic](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#indexer-forward)

**Qwen4.** Each sparse call in long prefill produces a fresh list. The model reference sums four rectified dots and divides by `sqrt(128)`. The pinned vLLM prefill loop writes the unweighted sum. Each profile fixes input scaling, the point where the positive factor is applied and the stored-score rounding used at the cutoff. Attention uses 16 query heads, two KV heads and a gated output. [Configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) · [Qwen4 reference score](https://github.com/huggingface/transformers/blob/62de98cebec5c711df6a4286c052b12419661d11/src/transformers/models/qwen4/modeling_qwen4.py#L336-L340) · [Deployment precision and architecture](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) · [vLLM FP8 score loop](https://github.com/vllm-project/vllm/blob/a1c1b8a0166baf6364a48a3df705a2cabd86bb70/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L185-L245)

## Individual tokens

**ERNIE.** The target uses all 64 index heads and signed weighted-ReLU scores. Rank token IDs in `[0,max(0,n−128))` and append the last `min(n,128)` through the local-window path. At `n=128` the remote list is empty and at `n=129` it contains token zero. Preserve the attention sink and the BF16 main attention arithmetic. The optional eight-head routed scorer has a separate arithmetic profile. [Configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/config.json) · [Scorer and window](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py) · [Routed heads](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/flashindexer.py#L276-L321)

**Kimi.** Use signed weighted-ReLU scores over `[0,n)`. The current token competes for one of `min(n,2048)` entries. The MXFP4 and FP8 profiles each select their own list from the same prequantization inputs and absolute positions. The consumer uses BF16 sparse MLA. [Model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) · [MXFP4 packing](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4/) · [Kimi serving path](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

## Compressed KV

**DeepSeek-V4.1-Flash CSA2.** The 1017 encoder generates indices at zero-based layers 2, 8 and 14. In the target group, layer 2 scores `floor(n/2)` complete compressed entries using FP4-quantized Q/K and weighted head reduction. Layers 2–7 reuse those IDs and the FP4 global KV cache. Each layer produces its own query, sink contribution and 128-token local KV from that layer's state. The reference attention uses BF16 inputs and FP32 accumulation. The same list must remain available through its last use in layer 7. [1017 configuration and kernels](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518/inference) · [Cross-layer reuse](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS1)

**DeepSeek-V4-Flash CSA.** Score `min(prepared_entries,floor(n/4))` compressed keys using the 64-head MXFP4 profile. Larger logical ID wins a cutoff tie. Emit up to 512 winners in ascending logical order with `−1` padding. Each winner addresses one compressed vector. Local positions in the 128-token window use a separate mapping from compressed-entry IDs. The reference precision profile pairs MXFP4 indexing with an FP8 main KV cache. [Reference model](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py)

## Sixteen-token blocks

**MiniMax-M4.** Quantize BF16 index queries to NVFP4 with the Q4KV4 scales. For each 16-token block take the maximum across 16 heads and four D128 compressed key centers, then apply `sm_scale × log2(e)` and round once to the configured score type. Let `V = ceil(n/16)`. Force the union `F` of the first visible block and the last nine visible blocks including the frontier. Deduplicate this set and reserve its slots. Select `min(128,V) − |F|` other blocks by stored score, breaking ties toward smaller IDs. Emit ascending IDs with the frontier last and `−1` padding. Clip the final block's KV reads at the query position. [Q4KV4 profile and checkpoint defaults](https://github.com/MiniMax-AI/MSA/blob/04d9606cd7ff856437106638664dc976bc338930/inference/msa_v2/indexer/README.md) · [Score and selection oracle](https://github.com/MiniMax-AI/MSA/blob/04d9606cd7ff856437106638664dc976bc338930/tests/inference/msa_v2/unified/indexer_oracle.py)

Layer `l ≥ 2` can start its index projections when the pre-MoE state from `l−2` is available. Selected-KV prefetch requires both the list and the relevant KV source. The target attention also depends on the actual intervening layer states. These dependencies apply to every implementation. [M4 cross-layer lookahead](https://arxiv.org/html/2612.07395v1#S3.SS3.SSS1)

## Ranking and output format

Each workload profile specifies dot and reduction order, stored score type, cutoff tiebreak, output order, count, padding and the meaning of each logical ID. If the source leaves ties open, the implementation must retain every strict winner and fill the remaining slots with distinct eligible ties. Use the same deterministic logical-ID tiebreak for all implementations compared under one profile. The reference output uses 32-bit logical IDs and counts. Translate valid IDs according to the workload's mapping and skip padding.
