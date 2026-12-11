# Andante sparse-attention workloads

The five cached-prefill workloads below share the same evaluation rules across Andante architectures. For each workload, compare native and offloaded execution on the same inputs and MXFP4 index profile. GLM, Kimi and Mistral also have published FP8 index paths for separate precision comparisons.

## Cached prefill

Each request appends `C = 1,024` causal queries to its own resident prefix of `L − C` tokens. The target final contexts `L` are 128 Ki, 256 Ki and 512 Ki tokens. Row `r` of the suffix, numbered from zero, sees `n = L − C + r + 1` tokens including itself. At each `L`, the large-batch steady-state scenario uses one active-request count at which all compared models, architectures and execution paths have reached their throughput plateau. Replenish completed requests. Each request owns its index and main KV history. Adjacent rows in the same request share that history up to their respective causal frontiers.

A row completes when all its attention heads and any required log-sum-exp output are ready. Measure steady-state throughput in completed original query rows per second.

| Workload | Index Q/K and D128 heads | Selected unit and budget | Attention reads |
| --- | --- | --- | --- |
| GLM-5.3-Flash pooled DSA | MXFP4, 32 heads | Up to 512 four-token groups | Expanded groups and the visible tail |
| ERNIE-5.5-Flash-Preview DSA | MXFP4, 64 heads | Up to 2,048 remote tokens | Selected tokens and a separate 128-token local window |
| Kimi K3.1 Pro DSA | MXFP4, 32 heads | Up to 2,048 visible tokens | One list shared by 96 attention heads |
| Mistral Large 4 DSA | MXFP4 (assumed), 32 heads | Up to 2,048 visible tokens per fresh selection | Sparse MLA at the selected positions. 44 layers produce IDs and 28 reuse them |
| DeepSeek-V4-Flash CSA | MXFP4, 64 heads | Up to 512 entries at 4:1 compression | One vector per selected entry and a separately paged 128-token local window |

## Four-token groups

GLM ranks the `floor(n/4)` complete groups and appends the `n mod 4` remaining tokens. Group `b` expands to original tokens `4b` through `4b+3`. With 2,051 visible tokens the row includes all 512 groups and three tail tokens. With 2,052, 513 groups compete for 512 slots. When all candidates qualify, the result contains every group in the prescribed order. [cuDNN expansion contract](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#index-expansion)

**GLM.** Combine 32 rectified dots using signed query-head weights. The published vLLM path scores FP8. The MXFP4 profile applies to matched MXFP4 inputs. In the cuDNN BF16-weight profile each rectified dot rounds to BF16, four interleaved BF16 FMA chains accumulate the weighted scores, and their documented merge produces the stored BF16 logit. FP32 weights select a different reduction. The chosen arithmetic profile determines the score used for ranking. [Model configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) · [vLLM indexer](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/vllm/models/glm5next/common/attention.py#L373-L410) · [cuDNN score arithmetic](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#indexer-forward)

## Individual tokens

**ERNIE.** The target uses all 64 index heads and signed weighted-ReLU scores. Rank token IDs in `[0,max(0,n−128))` and append the last `min(n,128)` through the local-window path. At `n=128` the remote list is empty and at `n=129` it contains token zero. Preserve the attention sink and the BF16 main attention arithmetic. The optional eight-head routed scorer has a separate arithmetic profile. [Configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/config.json) · [Scorer and window](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py) · [Routed heads](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/flashindexer.py#L276-L321)

**Kimi.** Use signed weighted-ReLU scores over `[0,n)`. The current token competes for one of `min(n,2048)` entries. The MXFP4 and FP8 profiles each select their own list from the same prequantization inputs and absolute positions. The consumer uses BF16 sparse MLA. [Model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) · [MXFP4 packing](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4/) · [Kimi serving path](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

**Mistral Large 4.** The published vLLM path scores FP8 index Q/K. For this study the stock GPU and Andante use identical MXFP4 index Q/K. Pack after the model's normalization, learned per-head SSMax query scaling and any interleaved RoPE prescribed by the layer. Each of the 32 D128 query heads scores one shared index key per visible token in `[0,n)`. Combine rectified dots with the model's signed head weights and scaling. Both paths use the SM120 ragged MXFP4 scoring and selection contract. Larger token ID wins a cutoff tie. Return the `min(n,2048)` valid IDs in ascending position and pad remaining slots with `−1`. [Model scorer](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/mistral_large4/modeling_mistral_large4.py#L188-L279) · [Published FP8 path](https://github.com/vllm-project/vllm/blob/4b924cae38be8bc3c8e88b07a27ebd3e81de8471/vllm/models/mistral/nvidia/indexer.py#L147-L284) · [MXFP4 comparison contract](https://github.com/flashinfer-ai/flashinfer/blob/785218e74a1e70f9a32014d720b5fbac735ee46f/flashinfer/experimental/sm120_dsa_indexer/README.md#L9-L23)

Of the 72 attention layers, 44 select IDs and 28 reuse the nearest preceding producer's IDs for the same query. Each layer gathers from its configured latent KV source using those token positions. For example, layer 39 computes fresh IDs and reads layer 35's latent KV (zero-based layers). Both paths run the full attention schedule with the same main-attention arithmetic and the published FP8 latent KV layout. Include all 44 selections, all 72 attention operations and any cost of retaining or moving IDs. Count each original query row once when its final-layer attention output is ready. Report isolated producer-layer timing separately. [Checkpoint configuration](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/9bc535781e2938f0cc827614ba863070ccf44591/config.json) · [Layer schedule and KV sharing](https://vllm.ai/blog/2026-10-29-mistral-large-4#model-architecture)

## Compressed KV

**DeepSeek-V4-Flash CSA.** Score `min(prepared_entries,floor(n/4))` compressed keys using the 64-head MXFP4 profile. Larger logical ID wins a cutoff tie. Emit up to 512 winners in ascending logical order with `−1` padding. Each winner addresses one compressed vector. Local positions in the 128-token window use a separate mapping from compressed-entry IDs. Both paths use an FP8 main KV cache. [Model implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py)

## Ranking and output format

Each workload profile specifies dot and reduction order, stored score type, cutoff tiebreak, output order, count, padding and the meaning of each logical ID. If the source leaves ties open, the implementation must retain every strict winner and fill the remaining slots with distinct eligible ties. Use the same deterministic logical-ID tiebreak for all implementations compared under one profile. The reference output uses 32-bit logical IDs and counts. Translate valid IDs according to the workload's mapping and skip padding.
