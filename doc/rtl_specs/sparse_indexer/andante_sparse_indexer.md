# Andante CIM sparse indexer (proposed)

For DeepSeek-V4-Flash prefill layers with 4:1 KV compression, Andante would add a digital SRAM compute-in-memory (CIM) scorer and four selectors to each SM. Its four existing Tensor Cores would execute BF16 sparse attention on the selected positions. The sizing target matches Blackwell's published dense FP4 peak of 16,384 MACs/SM cycle. Blackwell's corresponding dense BF16 peak is 4,096. [NVIDIA Hot Chips 2024](https://hc2024.hotchips.org/assets/program/conference/day1/64_HC2024.NVIDIA.TirumalaWong.pdf)

| Per-SM design point | Proposed configuration or budget |
| --- | --- |
| CIM array | 4 partitions × 32 distinct Keys × 2 K64 lanes = 256 K64 dots per issue |
| Tile | 4 adjacent Queries share 128 compressed Keys. Each Query has 64 index heads of dimension 128. |
| Scoring rate | 512 position scores per 256 issues, averaging 2 scores/cycle at one issue/cycle |
| Scorer storage | Double-buffered Keys (16 KiB FP4 elements + 1 KiB scales), Queries with scales (17 KiB), BF16 head weights (0.5 KiB), two FP32 accumulation/drain buffers (4 KiB total) |
| Selector storage | 4 Queries × 4 pages × 512 records × 8 B (FP32 score and 32-bit ID) = 64 KiB |
| Logical data capacity | 38.5 KiB scorer + 64 KiB selectors = 102.5 KiB. Control, histograms, FIFOs, ECC, CTA staging and physical peripherals are budgeted separately. |
| Local refill target | 64 B/cycle from SMEM to CIM when four 16 B atoms receive service in distinct groups |

## Workload and data flow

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

- Check scaled head dots and weighted row scores against a numerical reference. Exercise 511/512/513 valid Keys, boundary ties, causal tails and partial four-Query groups.
- Stall the selector across the four 128-score bursts and contend for SMEM during refill. Check lossless drain, source and bank reuse, and final ID visibility before attention consumes a row.
- Measure achieved K64 issue interval and complete scores/SM cycle with attention active. At a 128 Ki-token tail, 32,768 compressed Keys at an assumed 1.6 scores/cycle give 20,480 cycles/row. BF16 QK and PV over 640 positions, 64 heads and 512 dimensions at an assumed 2,048 MACs/cycle give the same amortized service time. Measure single-group latency and end-to-end throughput separately, including selection, KV gather and softmax.
- Compare scoring and selection with SM100 cuDNN combined MXFP4 indexer + Top-K on matching inputs, causal masks and tie policy. For CIM area and energy, compare ordinary SRAM plus 256 K64 units at matched capacity, scheduling, selectors and implementation conditions. [cuDNN sparse attention](https://docs.nvidia.com/cudnn/operations/sparse_attention/dsa)
