# Andante sparse-attention workloads

The original five cached-prefill workloads share numerical and consumer rules across Andante architectures. Match the workload size within each comparison. For each workload, compare native and offloaded execution on the same inputs and MXFP4 index profile. The comparison uses signed FP32 head weights and the same ordered MXFP4 scorer in both paths. GLM, Kimi and Mistral also have published FP8 index paths for separate precision comparisons.

[Andante-SM120](sm120/README.md#workload-boundary) uses one asynchronous SRAM-CIM indexer per SM for the five shared workloads and two SM120 extensions. GLM and DeepSeek use Top-512. The other profiles use Top-2048.

The [OpenBPU4 baseline schedule](openbpu4/sparse-attention.md) assigns the scan to native software. The [Andante-OpenBPU4 target](openbpu4/folded/README.md) adapts the SM120 algorithm to two query rows per tile. The [OpenBPU4 protocols](openbpu4/folded/experiments.md) distinguish the partial-head E6 and E7 workloads from full-head E8 runs. Its BF16 diagnostic reuses the dots3 numerical contract below. Only full-head runs can count completed rows.

## Cached prefill

Each request appends C causal queries to its own resident prefix of `L − C` tokens. Row `r` of the suffix, numbered from zero, sees `n = L − C + r + 1` tokens including itself. Each request owns its index and Main KV history. Adjacent rows share that history up to their respective causal frontiers.

[E4](../experiments/level2-sm120/e4-operator/README.md) and
[E5](../experiments/level2-sm120/e5-projection/README.md) use C=1,024
at 128 Ki, 256 Ki, 512 Ki and 1 Mi. E5 uses B=8 at every length. E4
includes B=1 and four-policy anchors at B=4 for 128 Ki or B=8 otherwise.
The four-row OpenBPU4 comparison uses C=4. Identify partial Main head sets explicitly.

Use [Prepared-input Sparse Attention Batch Speedup](../experiments/README.md#prepared-input-sparse-attention-batch-speedup)
on both platforms. Start with all queries and history ready, compute
fresh indices and time through the final visible attention output and
batch completion. Include recurring layout conversion, submission,
scoring, Top-K selection, ID writeback, visibility, Mapping, KV Gather,
Attention, synchronization, fill and drain. Exclude Preparation, cache
updates and Output Projection. In the core comparison, Native uses the
original units and Andante Serial uses dedicated indexing. Both finish
indexing, mapping and attention for request 1 before starting request 2.
Andante Async may overlap the next independent scan with the previous
consumer. Compare Native / Serial, Serial / Async and Native / Async
at matched work and batch size. Separately report the minimum eligible
Native time divided by Async. Do not replenish the batch. The earlier fixed-concurrency series replenishes completed requests
to estimate steady throughput separately.

| Workload | Index Q/K and D128 heads | Selected unit and budget | Attention reads |
| --- | --- | --- | --- |
| GLM-5.3-Flash pooled DSA | MXFP4, 32 heads | Up to 512 four-token groups | Expanded groups and the visible tail |
| ERNIE-5.5-Flash-Preview DSA | MXFP4, 64 heads | Up to 2,048 remote tokens | Selected tokens and a separate 128-token local window |
| Kimi K3.1 Pro DSA | MXFP4, 32 heads | Up to 2,048 visible tokens | One list shared by 96 attention heads |
| Mistral Large 4 DSA | MXFP4 (assumed), 32 heads | Up to 2,048 visible tokens | Selected FP8 latent KV for sparse MLA |
| DeepSeek-V4-Flash CSA | MXFP4, 64 heads | Up to 512 entries at 4:1 compression | One vector per selected entry and a separately paged 128-token local window |

### Additional SM120 fixtures

The earlier [fixed-concurrency extension](https://github.com/yuhin777/Andante/blob/d08a910e6520105e245ec6c4ea09d181f8707a3c/experiments/level2-sm120/e05-operator/prefill/native/extension.md) measures stages at B=1 and uses the common B for sustained throughput. The original two fixtures ran at B=8. The four-length sweep uses the same layer geometry throughout. Both layers rank all n visible tokens, including the current one, with 64 D128 MXFP4 index heads and signed FP32 weights. They share a single ordered Top-2048 token list across all main heads. Both use a 512-component latent value and 64 rotary channels. These synthetic fixtures model fresh indexing in a single layer. The shared OpenBPU4 workload matrix stays unchanged.

| Workload | Original extension length | Hidden width / Q rank | Main heads | Main KV and consumer |
| --- | ---: | ---: | ---: | --- |
| A.X-K2 | 256 Ki | 7,168 / 1,536 | 64 | FP8 latent records, one FlashInfer prefill call |
| dots3-note-prev | 512 Ki | 5,120 / 1,024 | 128 | BF16 latent records, four SGLang passes of 32 heads with layout copies |

The historical preparation-inclusive [A.X-K2 fixture](https://huggingface.co/skt/A.X-K2/blob/main/config.json) charges a fused Q and gate projection and uses the synthetic E4 rotary convention. The [dots3-note-prev fixture](https://huggingface.co/dots-studio/dots3-note-prev/blob/main/config.json) rescales Q and normalizes the rotary part of K. Its scope excludes sliding-window layers. Both use generated parameters and histories. Long synthetic contexts, including A.X-K2 beyond its default 256 Ki, test the operator and make no statement about supported checkpoint lengths. The fixtures support operator comparisons without establishing checkpoint equivalence.

## Four-token groups

GLM ranks the `floor(n/4)` complete groups and appends the `n mod 4` remaining tokens. Group `b` expands to original tokens `4b` through `4b+3`. With 2,051 visible tokens the row includes all 512 groups and three tail tokens. With 2,052, 513 groups compete for 512 slots. When all candidates qualify, the result contains every group in the prescribed order. [cuDNN expansion contract](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#index-expansion)

**GLM.** Combine 32 rectified dots using signed query-head weights. The published vLLM path scores FP8. The matched SM120 profile uses MXFP4 index inputs, FP32 weights and a 64-head sparse MLA consumer with FP8 latent KV and BF16 output. In the separate cuDNN BF16-weight profile each rectified dot rounds to BF16, four interleaved BF16 FMA chains accumulate the weighted scores, and their documented merge produces the stored BF16 logit. FP32 weights select a different reduction. The chosen arithmetic profile determines the score used for ranking. [Model configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) · [vLLM indexer](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/vllm/models/glm5next/common/attention.py#L373-L410) · [cuDNN score arithmetic](https://docs.nvidia.com/cudnn/operations/sparse_attention/pooled_dsa#indexer-forward)

## Individual tokens

**ERNIE.** The target uses all 64 index heads and signed weighted-ReLU scores. Rank token IDs in `[0,max(0,n−128))` and append the last `min(n,128)` through the local-window path. At `n=128` the remote list is empty and at `n=129` it contains token zero. Preserve the attention sink and the BF16 main attention arithmetic. The optional eight-head routed scorer has a separate arithmetic profile. [Configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/config.json) · [Scorer and window](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py) · [Routed heads](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/flashindexer.py#L276-L321)

**Kimi.** Use signed weighted-ReLU scores over `[0,n)`. The current token competes for one of `min(n,2048)` entries. The MXFP4 and FP8 profiles each select their own list from the same prequantization inputs and absolute positions. The consumer uses BF16 sparse MLA. [Model configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) · [MXFP4 packing](https://docs.vllm.ai/en/v0.34.0/api/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4/) · [Kimi serving path](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)

**Mistral Large 4.** The published vLLM path scores FP8 index Q/K. For this study the stock GPU and Andante use identical MXFP4 index Q/K. Pack after the model's normalization, learned per-head SSMax query scaling and any interleaved RoPE prescribed by the layer. Each of the 32 D128 query heads scores one shared index key per visible token in `[0,n)`. Combine rectified dots with the model's signed head weights and scaling. Both paths use the SM120 ragged MXFP4 scoring and selection contract. Larger token ID wins a cutoff tie. Return the `min(n,2048)` valid IDs in ascending position and pad remaining slots with `−1`. [Model scorer](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/mistral_large4/modeling_mistral_large4.py#L188-L279) · [Published FP8 path](https://github.com/vllm-project/vllm/blob/4b924cae38be8bc3c8e88b07a27ebd3e81de8471/vllm/models/mistral/nvidia/indexer.py#L147-L284) · [MXFP4 comparison contract](https://github.com/flashinfer-ai/flashinfer/blob/785218e74a1e70f9a32014d720b5fbac735ee46f/flashinfer/experimental/sm120_dsa_indexer/README.md#L9-L23)

Use the same checkpoint layer with indexer type `full` on both paths. Its sparse MLA consumes the IDs it just selected and gathers from its configured FP8 latent KV cache using the same main-attention arithmetic. [Checkpoint configuration](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/9bc535781e2938f0cc827614ba863070ccf44591/config.json) · [Sparse MLA and KV layout](https://vllm.ai/blog/2026-10-29-mistral-large-4#model-architecture)

## Compressed KV

**DeepSeek-V4-Flash CSA.** Score `min(prepared_entries,floor(n/4))` compressed keys using the 64-head MXFP4 profile. Larger logical ID wins a cutoff tie. Emit up to 512 winners in ascending logical order with `−1` padding. Each winner addresses one compressed vector. Gather original tokens in `[max(0,n−128), n)` through the local window. [Model implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py)

### CSA page layout

The [CSA operator](../sm120/kernels/csa/batch.py) uses separate page tables for local positions and compressed IDs. Skip padding before lookup. In the corresponding table, index `i` selects physical page `page[i // 64]` and slot `x = i % 64`. Each page contains 64 contiguous 576 B payloads followed by 64 eight-byte footers. Byte offsets below are relative to the page base.

| Offset | Bytes | Contents |
| --- | ---: | --- |
| `576 × x` | 448 | E4M3 components in seven groups of 64 |
| `576 × x + 448` | 128 | 64 BF16 rotary components |
| `36,864 + 8 × x` | 8 | One UE8M0 scale per E4M3 group, followed by one ignored byte |

The same 512 components supply both K and V. Both execution paths use this layout.

### CSA consumer arithmetic

The matched SM120 consumer processes 64 attention heads in two passes of 32. In each pass visit the local window first, then the compressed list, as separate sequences of 64-entry tiles. Skip empty lists and mask absent lanes before lookup. Compute [one softmax per head](../sm120/kernels/csa/reference.py#L315-L334) across both lists with logits `QKᵀ/√512`. Include the sink once in the denominator. It contributes no value to the numerator.

Use dequantized BF16 keys for QK. For the weighted value product, use tile-local FP8 weights and FP8 values for the first 448 components and BF16 arithmetic for the rotary 64. Match the [pinned consumer](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh) for scaling, masking, rounding and the `−1e30f` floor on the running base-2 maximum. Return BF16 output and FP32 base-2 log-sum-exp (LSE) including the sink. If every valid token weight underflows to zero, return zero output and the sink logit converted to base two.

## Ranking and output format

For all matched MXFP4 profiles use two dependent native SM120 K64 operations per D128 dot and the [ordered FP32 weighted-ReLU reduction](sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue). Normalize signed zero to +0. Rank by descending finite FP32 score, then by descending logical ID. Return the retained IDs in ascending order. A row with exclusive bound V has exactly `min(k,V)` valid signed 32-bit IDs, followed by `−1` through slot k−1. Zero is a valid ID. The [runtime](sm120/programming-model.md#from-ready-tiles-to-native-attention) derives the 32-bit count and performs mapping and expansion after selection.

Check the raw score bits, exact ID sequence, padding and mapped entries before comparing throughput. Pin the same native attention implementation, arithmetic, list order and output contract on both paths. Verify all attention heads and required log-sum-exp values against the matched consumer. Report alternative reduction orders, precisions and their error criteria separately.

## Numerical checks

### Fused FP32 ranking

Use `k+1` visible IDs and two active heads with weights `1+2^−23` and `−2^−100`. Give IDs 0 through k−1 dots `(1.5, 0)` and ID k dots `(1.5, 1)`. The fused FP32 result must be `0x3fc00002` for the first k IDs and `0x3fc00001` for the last. Retain IDs 0 through k−1. Rounding an FP64 intermediate again can collapse the difference and shift the winners to IDs 1 through k.

### CSA sink-only underflow

Use one local entry at position zero with no compressed entries. Set one rotary component of Q to `2^54`, the corresponding K and V component to `−2^54`, all other components to zero and the sink to `−2^110`. The token logit exceeds the sink but falls below the [running maximum floor](#csa-consumer-arithmetic). Its weight underflows. Check for zero output and the sink-only base-2 LSE.
