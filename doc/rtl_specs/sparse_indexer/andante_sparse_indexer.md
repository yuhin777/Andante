# Andante sparse indexer SM (proposed)

The SM can score candidates on its existing Tensor Core/SIMT path or on a new digital SRAM compute-in-memory (CIM) array. Both producers submit **one reduced score per logical candidate** to a shared exact Top-K engine. A second path accepts previously selected IDs or a tile mask directly. All six prefill workloads share result delivery and execute attention on the existing compute path.

## SM architecture

```mermaid
flowchart TB
    MEM["Global memory: Q, index Keys and main KV"] --> TMA["Existing TMA"]
    TMA --> SMEM["CTA SMEM and shared arbitration"]
    SMEM --> COMPUTE["Existing compute: 4 Tensor Cores, TMEM and SIMT"]
    SMEM --> LOAD["New CIM loader: Query buffer and double-buffered Keys"]
    LOAD --> CIM["Digital SRAM-CIM and local score reduction"]
    CIM -->|Reduced scores| SELECT["Shared exact Top-K: independent contexts and pooled winner pages"]
    COMPUTE -->|Reduced scores| SELECT
    SELECT -->|Selected IDs| PUB["Shared result buffer and publication"]
    COMPUTE -->|Preselected IDs or tile mask| PUB
    PUB -->|Save IDs| SAVED["Reusable index list in memory"]
    SAVED -->|Reload for another layer| PUB
    PUB -->|IDs or mask guide main KV accesses| COMPUTE
```

- **Scoring.** The CIM loader competes for SMEM service alongside the existing clients. Scale application and head reduction stay near the dot products. Existing compute can instead perform the workload's native scoring and reduction, then submit the resulting scores. CIM scoring for one Query group can overlap attention for a previous group when SMEM and main KV service permit. [SMEM fabric](../smem/blackwell_smem_fabric.md)
- **Selection.** Each logical context owns one candidate stream for a Query or a Query and KV-head group. Contexts share the selection datapath and draw winner pages from one pool. Model small K, 512 and 2,048. A deeper row can trade concurrent contexts for more pages.
- **Delivery.** Preserve the owner, index meaning and valid range for each list or mask. Attention consumes it once both the result and its main KV are visible. SMEM staging can be reused after input capture, a CIM bank after its last scoring use, and result storage after consumption or a completed copy for later use.

## Prefill data flows

| Workload | Score producer and selection | Published result and KV consumption |
| --- | --- | --- |
| Qwen QSA | Existing compute scores FP8 Q/K, applies ReLU and sums four head scores per complete block. Shared Top-K selects up to 512 blocks per Query. | Expand each block ID to four original KV tokens and append the visible tail of 0–3 tokens for BF16 attention. [QSA scoring and expansion](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py) |
| MiniMax M3 MSA | Use the integrated FP8 scoring path on existing compute. The standalone FP4 path is a CIM experiment. Preserve per-head block maxima and select independently per GQA group, reserving forced blocks within the typical 16-block budget. | Publish Query-to-block IDs. Software builds block-to-Query CSR so BF16 attention can service multiple Queries from a 128-token KV block. [MSA scoring and CSR](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md) |
| SALE | Compute INT4 QK estimates and apply the per-head threshold on the compute path. Publish the resulting tile mask directly. | FP16 attention visits retained tiles and preserves the local window. Mask density determines work per Query tile. Use a sparse case above 1,024 tokens and validate the SM100 port. [SALE dispatch](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py) |
| DeepSeek-V3.2 DSA | Existing compute reduces FP8 index scores over 64 heads. Shared Top-2,048 allocates pages to the same Query across the whole row. | Each ID selects one original token for BF16 sparse attention. Preserve this granularity when coalescing gathers. [DSA configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) |
| DeepSeek-V4-Flash CSA | CIM combines scaled FP4 partial dots per head, applies ReLU and sums 64 weighted heads. Shared Top-512 selects global IDs per Query. | Each ID selects one 4:1 compressed KV vector. BF16 attention also consumes its separate 128-token local window. [CSA indexer and attention](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py) |
| DeepSeek-V4.1-Flash CSA2 encoder | In layer 2, model FP4 CIM scoring with 32 index heads and shared Top-512. Publish and save that row's IDs. Layers 3–7 reload them through the direct path. | Each of the six layers uses the IDs for 2:1 compressed KV entries plus its local window. Count one selection, six attention uses and the index traffic between them. [CSA2 layer configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) |

## Configuration decisions for experiments

| Decision | Starting comparison | Evidence needed |
| --- | --- | --- |
| CIM precision and reduction | Start with MXFP4 and head sums with optional weights. Compare native FP8 against FP8 scoring on existing compute. Evaluate NVFP4 and a block maximum for MSA, and native INT4 for SALE. | Match reference scores and selected sets near the selection boundary. Measure score transfer, scale traffic, contention and end-to-end time at matched area or power. |
| Array and refill size | CSA reference point: four partitions × 32 Keys × two K64 lanes, four interleaved Queries, 128 Keys per tile and a 64 B/cycle local refill target. The MXFP4 scorer budgets 38.5 KiB including double buffering. | Measure sustained complete scores and SMEM service with attention active. Compare CIM with ordinary SRAM and the same dot lanes, capacity and schedule. |
| Winner capacity and selection throughput | Start with four logical contexts and a 64 KiB page pool. Compare a small-K winner table, four 512-winner rows and one 2,048-winner row. Physical scan width and concurrency are open. | Replay native score bursts and measure page occupancy and backpressure. At one head issue per cycle the reference tile delivers 512 candidates per row every 1,024 cycles for CSA or 512 for CSA2. The candidate nine-pass scan takes 576 cycles at 16 records/cycle. |
| KV access and index lifetime | Start with native ID lists or masks, software CSR for MSA and memory-backed reuse for CSA2. Compare gather coalescing, CSR acceleration or on-chip ID retention where traces show a cost. | Replay fixed selections and compare useful KV bytes, transferred bytes, transactions and stalls. QSA and MSA can both cover 2,048 tokens with very different access patterns. |

For each workload, compare its native baseline, shared selection/publication on the existing compute path, and the applicable CIM configuration. Check selected IDs or masks and attention outputs before comparing whole-operator latency, throughput and energy. Include quantization, layout conversion and index traffic. For CSA, use SM100 combined MXFP4 scoring and Top-K as the GPU baseline. [cuDNN sparse attention](https://docs.nvidia.com/cudnn/operations/sparse_attention/dsa)
