# Andante CIM sparse indexer (proposed)

Andante uses DeepSeek-V4-Flash CSA prefill to size a digital SRAM compute-in-memory (CIM) scorer and four selectors per SM. Its four existing Tensor Cores would execute BF16 sparse attention on the selected positions. The sizing target matches Blackwell's published dense FP4 peak of 16,384 MACs/SM cycle. Blackwell's corresponding dense BF16 peak is 4,096. [NVIDIA Hot Chips 2024](https://hc2024.hotchips.org/assets/program/conference/day1/64_HC2024.NVIDIA.TirumalaWong.pdf)

| Per-SM design point | Proposed configuration or budget |
| --- | --- |
| CIM array | 4 partitions × 32 distinct Keys × 2 K64 lanes = 256 K64 dots per issue |
| Tile | 4 adjacent Queries share 128 compressed Keys. Each Query has 64 index heads of dimension 128. |
| Scoring rate | 512 position scores per 256 issues, averaging 2 scores/cycle at one issue/cycle |
| Scorer storage | Double-buffered Keys (16 KiB FP4 elements + 1 KiB scales), Queries with scales (17 KiB), BF16 head weights (0.5 KiB), two FP32 accumulation/drain buffers (4 KiB total) |
| Selector storage | 4 Queries × 4 pages × 512 records × 8 B (FP32 score and 32-bit ID) = 64 KiB |
| Logical data capacity | 38.5 KiB scorer + 64 KiB selectors = 102.5 KiB. Control, histograms, FIFOs, ECC, CTA staging and physical peripherals are budgeted separately. |
| Local refill target | 64 B/cycle from SMEM to CIM when four 16 B atoms receive service in distinct groups |

## Workload coverage and data flow

Review the scorer, selector and KV consumer separately for each prefill workload. The design table and diagram describe the CSA sizing case. The other rows identify candidate reuse and the conditions an extension would have to meet.

| Workload | Fit of the proposed scorer and selector | Selected data and experiment |
| --- | --- | --- |
| Qwen QSA | The 512-entry budget fits. Four FP8 index heads require a different scoring path. Test feeding its block scores to the selector and charge the transfer. | Each full block expands to four original KV tokens. Preserve the visible tail and measure address generation and actual transfer bytes. [QSA prefill](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py) |
| MiniMax M3 MSA | The standalone MXFP4 path could reuse dot arithmetic. It needs per-head block maxima, independent GQA group selection and a smaller block budget. The integrated FP8 path needs its own comparison. | A typical budget of 16 blocks covers 16 × 128 tokens. Include forced blocks, conversion to block-to-Query CSR and KV reuse across Queries. [SM100 kernels and CSR](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md) |
| SALE | INT4 scoring and per-head threshold masks have no direct path through the MXFP4 scorer or fixed Top-512. Evaluate the existing compute path as a bypass. | A retained tile can serve 64 Queries × 32 Keys in the example. Track variable mask density and stalls. Use a sparse case above 1,024 tokens and validate an SM100 port before comparing against the Ada implementation. [SALE dispatch](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py) |
| DeepSeek-V3.2 DSA | FP8 scoring and exact Top-2,048 exceed the proposed format and per-Query winner capacity. A long row with 2,048 eligible tokens already needs four times the available winners. | Each ID selects one token. Replay scattered IDs to measure bus transactions per useful KV byte. [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) |
| DeepSeek-V4-Flash CSA | Direct sizing case for weighted MXFP4 scoring and exact per-Query Top-512. | Each global ID selects one 4:1 compressed KV vector alongside the independently generated local window. Measure refill contention during BF16 attention. |
| DeepSeek-V4.1-Flash CSA2 | Encoder selection depth fits. With 32 heads, four interleaved Queries and one issue/cycle, a selector gets 512 candidates every 512 cycles. Its 576-cycle full scan would eventually stall scoring. | Each ID selects one 2:1 compressed entry. For layers 2–7 measure one index generation and six attention consumers, including ID retention or reload through the final use. Decoder coarse selection of 2,048 blocks is a separate capacity case. [Layer configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) |

**CSA data flow**

```mermaid
flowchart LR
    TMA --> SMEM["CTA shared memory"] --> CIM["MXFP4 index scoring"]
    CIM --> SEL["Exact Top-512 per Query"] --> IDS["Global compressed KV IDs"]
    IDS --> ATT["BF16 QK and PV on Tensor Cores, online softmax on SIMT"]
    WIN["Local 128-token window indices"] --> ATT
    KV["Visible main KV"] --> ATT
```

Projection and compression run on the existing compute path. The index Key is shared across heads. Each selected global ID addresses one compressed main KV entry. Generate local window positions independently. The target schedule scores Query group g+1 while attention consumes group g. Specify how each row's causal length and cache offset map the IDs to the reference kernel. [Model configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/config.json) · [Reference indexer and attention](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py)

## CIM scoring and storage

Broadcast one Query head across all 128 Keys per issue. Combine four K32 partial sums with their respective Query and Key scales before ReLU, then apply the head weight and accumulate across heads. Issue Q0 through Q3 for each head in turn. Peak issue requires the periphery to accept 128 head dots each cycle and the same Query's accumulator to accept its next update four cycles later.

Specify rounding at the scale, reduction and accumulation steps, feedback timing, and result-buffer handoff. The final four issues complete 128 scores per Query on successive pipeline outputs. One 2 KiB buffer must drain those results while the other accumulates the next tile.

## Rolling Top-512

Each Query merges up to 512 old winners and 512 new candidates. Eight 4-bit radix scans locate the FP32 score threshold and count scores above it. The ninth scan compacts winners in ascending ID order, using the remaining quota for threshold ties. With 511 scores above threshold, keep only the smallest tied ID even when several ties arrive before the higher scores. Treat signed zeros as equal and mask invalid positions per Query.

At 16 records/cycle, nine full scans take 576 cycles. At peak tile throughput each Query receives 512 new records every 1,024 cycles, leaving 448 cycles for overhead and stalls. Specify page ownership under backpressure, non-finite score handling, short rows, final partial batches and consumer-visible ID order.

## Integration and resource release

| Event | Producer → consumer | Proposed meaning |
| --- | --- | --- |
| `input_ready` | TMA completion via mbarrier → CIM loader | The identified CTA input tile is visible to the loader. |
| `bank_free` | CIM scorer → loader | All active Queries have finished using this Key bank. The loader may refill it. |
| `ids_ready` | Selector/output writer → attention | The row's final IDs and valid length are visible. Attention also needs the corresponding main KV. |

Define separate release points for TMA to overwrite the SMEM source after safe read capture, the loader to overwrite a CIM bank, and the selector to reuse ID storage after consumption. Specify event identity, sampling edges, channel encoding and arbitration in the detailed contract.

Each Key tile requires 128 × 68 B = 8,704 B. Hiding refill within 256 compute cycles requires 34 B/cycle of Key writes into SMEM and 34 B/cycle of reads out. The ideal local transfer takes 136 cycles at 64 B/cycle. Quantify service during concurrent attention using the fabric's per-group grants and return credits. [SMEM fabric](../smem/blackwell_smem_fabric.md)

## Acceptance and comparisons

- For each workload, replay identical selections to isolate KV transactions, useful and transferred bytes, and wait cycles. Then run each variant against its own baseline with identical inputs, precision, visibility and layout. Check the selected set or mask and attention output before reporting end-to-end latency, throughput and energy, including conversion and index traffic.
- Check scaled head dots and weighted row scores against a numerical reference. Exercise 511/512/513 valid Keys, boundary ties, causal tails and partial four-Query groups.
- Stall the selector across the four 128-score bursts and contend for SMEM during refill. Check lossless drain, source and bank reuse, and final ID visibility before attention consumes a row.
- Measure achieved K64 issue interval and complete scores/SM cycle with attention active. At a 128 Ki-token tail, 32,768 compressed Keys at an assumed 1.6 scores/cycle give 20,480 cycles/row. BF16 QK and PV over 640 positions, 64 heads and 512 dimensions at an assumed 2,048 MACs/cycle give the same amortized service time. Measure single-group latency and end-to-end throughput separately, including selection, KV gather and softmax.
- Compare scoring and selection with SM100 cuDNN combined MXFP4 indexer + Top-K on matching inputs, causal masks and tie policy. For CIM area and energy, compare ordinary SRAM plus 256 K64 units at matched capacity, scheduling, selectors and implementation conditions. [cuDNN sparse attention](https://docs.nvidia.com/cudnn/operations/sparse_attention/dsa)
