# Software-tiled indexing for RTX 5090

This proposal adds a warp-accessible reduction and selection unit to each SM. The kernel retains its native matrix multiply, its choice of query and key tiles, its quantization and its cache layout. Software gives the unit completed dot-product fragments and the row to which they belong, or supplies final FP32 scores. The unit returns exact local winners. The existing sparse attention kernel consumes the published logical IDs after any required merge and address mapping.

```mermaid
flowchart LR
    QK["Native query and key tiles"] --> MMA["Warp-issued Tensor Core MMA"]
    MMA -->|"FP32 fragments via fold8"| Fold["Per-query weighted sum or maximum"]
    MMA --> SW["Native scoring epilogue"]
    SW -->|"FP32 scores via score16"| Select["Per-query exact Top-K"]
    Fold --> Select
    Select -->|"Scores and IDs via read16"| Merge["Warp readout and optional shard merge"]
    Merge --> Publish["Publish complete list"]
    Publish --> Attention["Map IDs, gather KV, run attention"]
```

On one SM the same native `m16n8k64` can score a 32-head or 64-head query in four or eight eight-column fragments, respectively, with two K steps per fragment for D128. A kernel can also tile more queries or divide the history across CTAs. It identifies each logical query separately at reduction and selection. Two 32-head queries sharing keys produce two independently masked score streams and two independent lists. Native FP8 scoring and NVFP4 scoring use their own instructions, scales and epilogues. [Native FlashInfer query tiling](https://github.com/flashinfer-ai/flashinfer/blob/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L939-L946)

| Design question | Contract |
| --- | --- |
| Which work can a kernel submit, and when may attention consume it? | [Warp operations, exact merging and publication](programming-model.md) |
| What state and bandwidth does one SM need? | [Fragment reduction, winner storage and service](datapath.md) |
| Which precision, candidate unit and output does each model require? | [Six primary workloads and the V4 CSA reference](workloads.md) |
| How can a speedup be attributed to hardware, tiling or overlap? | [Matched baselines and acceptance tests](evaluation.md) |

### Relationship to the V4 CSA design

The earlier `idx.submit` describes one autonomous 64-head CSA scan with a private key path, Top512 and a wave-wide handoff. The proposed `pidx.*` interface uses native warp issue for scoring, explicitly delimits each query's reduction, supports selection budgets through 2,048 and publishes each finished list through ordinary CUDA synchronization. The reducer and heap can progress alongside other warp work. Scoring and attention now compete for native MMA issue as well as device memory. Measure the cost of giving up the autonomous scoring path on V4 alongside any gains on the other workloads.

The checked-in CSA model and simulator target retain the older interface. Its timing results and service guarantees apply to that profile. The programmable operations, storage budgets and evaluation plan are proposed work. The stock GPU path remains available to the dispatcher on every workload. [CSA machine specification](rtx5090.md) · [CSA simulator interface](supported_ptx.md) · [CSA timing analysis](analysis.md) · [Existing hybrid model](../../model/hybrid/workloads/csa/README.md)
