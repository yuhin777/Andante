# SM120 minimal MXFP4 streaming indexer

One fused per-SM asynchronous MXFP4 indexer pipeline (`DMA → Unified Input SRAM → Tandem FP4 K64 Dot → Ordered Weighted-ReLU Epilogue → Cutoff-Filtered Flat-SRAM Batch-Radix Top-K → Ascending-ID Writer`) serves all five cached-prefill sparse-attention workloads (`GLM-5.3-Flash`, `ERNIE-5.5-Flash-Preview`, `Kimi K3.1 Pro`, `Mistral Large 4`, `DeepSeek-V4-Flash CSA`) while native warps run BF16 K16 / FP8 K32 sparse attention on a previously published tile. The datapath eliminates warp-register writeback, CTA-SMEM port sharing, standalone primitive cuts and post-export software ID sorting. [Software submission and scheduling](programming-model.md) · [Workload profiles](../workloads.md)

```mermaid
flowchart TB
    DMA["Async Indexer DMA + 128 B page-table prefetch FIFO"] --> ISRAM["48 KiB Unified 1P 128 B Input SRAM (Resident Q/scales/weights + Circular 16-Key Ring)"]
    ISRAM --> KL["Ping-pong 1,088 B K latches"]
    ISRAM --> DOT["Tandem M=8xN=2xD=128 MXFP4 Dot (16 low K64 → 16 high K64, 0 B acc SRAM)"]
    KL --> DOT
    ISRAM -. weights .-> EPI["Fixed 16-dot/clk Ordered Weighted-ReLU Epilogue"]
    DOT --> EPI
    EPI --> PACE["64 B Score Pacer (≤ 1 score / 2 clk)"]
    PACE --> FLT["1-Comparator Cutoff Filter"]
    FLT --> SSRAM["Flat 1P 128 B Selector SRAM (64/80 KiB SoA)"]
    SSRAM <--> RDX["Feed-Forward 5-Pass Batch-Radix Engine"]
    RDX -. committed cutoff .-> FLT
    SSRAM --> WR["Ascending-ID DMA Writer"]
    WR --> OUT["Device Tile Output"]
    OUT --> ATTN["Native Attention Consumer Prologue (BF16 K16 / FP8 K32)"]
```

## Hardware organization and storage

| Stage | Responsibility and state |
| --- | --- |
| Async Indexer DMA | Autonomous translated reads from prepared Q/weights/scales and canonical interleaved 16-Key blocks (`1,088 B = 1,024 B E2M1 + 64 B UE8M0`), a `256 B` DMA FIFO split into an optional `128 B` (32-entry) page-table prefetch FIFO for paged caches and a `128 B` return FIFO, and ascending-ID export stores. Shares TLB, L2, interconnect and DRAM with native loads. |
| Unified Input SRAM | One flat `48 KiB` single-port `128 B` SRAM dynamically partitioned into resident Q/scales/weights (`6.75–36.0 KiB`) and a circular `16`-Key panel ring (`10–36` slots of `1,152 B`). |
| Tandem MXFP4 Dot | `16` low-half K64 (`dims 0..63`, `C = +0`) + `16` high-half K64 (`dims 64..127`, `C = u`) = `32` K64 (`64` block-32 units) = `2,048` MACs/SM/clk, matching stock SM120 dense FP4 K64 peak. Runs concurrently with native **BF16 K16 and FP8 K32** attention; does not promise concurrent native FP4 K64. Zero accumulator SRAM (`0 B` vs `4,096 B` warp-MMA accumulators). |
| Fixed Ordered Epilogue | `16` head-dots/clk ReLU + signed-weight FP32 ordered reduction (FlashInfer order), with optional GLM cuDNN BF16 4-chain mode zero-extended losslessly to FP32. No `max`/`absmax`/`sum-of-squares`, no bypass route and no warp-RF or CTA-SMEM writeback. |
| Flat-SRAM Top-K (CF-BRS) | `1` 32-bit cutoff comparator, one flat `64 KiB` (or `80 KiB`) single-port `128 B` SoA SRAM and a purely feed-forward 5-pass `[7,7,6,6,6]` radix engine (`192 B` counters). Exports ascending logical IDs directly. |

Dedicated per-SM storage totals two flat single-port `128 B` SRAMs (`48 KiB` Input + `64 KiB` Selector = `112 KiB` baseline; or `48 + 80 = 128 KiB` for `R = 4` Top-2048) plus **`6,548 B` (`6.39 KiB`)** of local registers and latches at `L_k64 = 5` (down from `10.00 KiB` in the [RTX 5090 CSA profile](rtx5090.md#per-sm-allocation)). All area and timing advantages over banked heaps or full Tensor Core duplication are **predictions** pending RTL synthesis with target single-port SRAM macros.

### Input DMA, resident queries and key ring

Each 16-head block of a query row packs into `9` aligned `128 B` lines (`8` lines holding 2 head vectors each + `1` metadata line `[64 B scales | 64 B weights]`), giving zero cross-row wrap and zero alignment splits for `H ∈ {32, 64}`. Reading a block occupies `9` of every `16` cycles (`54/96` cycles per frame at `R = 3, H = 32`).

Each `16`-Key group occupies a `9 × 128 B` (`1,152 B`) ring slot for its `1,088 B` payload. Staging reads `9` lines into ping-pong `K_latch[g mod 2]` (`2 × 1,088 B`). Requiring `≥ 64 B` (two-sector) or `128 B` L2 return-beat delivery (or same-line return pairing into the `128 B` return FIFO) bounds refill writes to `≤ 17` (`64 B`) or `≤ 10` (`128 B`) per group, capping single-port Input SRAM demand at **`≤ 80/96` or `≤ 73/96` cycles** at the tightest frame `F = R × H = 96` (`R = 3, H = 32`). An interface returning arbitrary cross-group interleaved `32 B` sectors (`34` writes, `54 + 9 + 34 = 97 > 96`) either splits Q and the K-ring into separate single-port banks or runs `R ≥ 4` at `H = 32` (`F = 128`, `72 + 9 + 34 = 115 ≤ 128`).

DMA performs one union scan over `[start_id, max_r V[r])` for the tile; hardware enforces `start_id ≤ id < V[r]` per row without awareness of pooling, 4:1 compression or local windows. Ownership transitions follow strict `e → e+1` edges: `K_latch[g mod 2]`'s last Stage B read at `e = t_g + F + L_k64 − 1` permits staging group `g+2` at `e+1` (completing `9` reads well before `t_g + 2F`, with `F − L_k64` cycles available, e.g. `91` cycles and `≥ 37` non-Q cycles at `F = 96, L_k64 = 5`, vs `t_g + F + L_k64 + 9` uninterrupted); `K_ring[g mod d]`'s 9th staging read at `e` frees that slot for group `g+d` refill at `e+1`. Dynamic partitioning in `48 KiB` provides `d ∈ [10, 36]` slots (`d_min = 13` at `R = 3, H = 32`, `10` at `R = 4, H = 32`, `4–8` elsewhere), yielding conservative latency hiding `L_cons = (d − 2) × F ≥ 1,024` cycles (`3,264–6,144` cycles) across all five workloads.

### Tandem FP4 dot and ordered epilogue

Over each `16`-Key stationary panel, rows `r ∈ 0..R−1` execute beats `c = 0..H−1`, holding head pair `(2k, 2k+1)` (`k = floor(c/2)`) for 2 beats (`Keys[0..7]` then `Keys[8..15]`). Stage A (`dims 0..63`, `C = +0`) streams `16` FP32 partials directly over wires to Stage B (`dims 64..127`, `C = u`) after `L_k64` pipeline stages (`0 B` accumulator SRAM; `L_k64 × 68 B` `Q_hi` shift register, `340 B` at `L_k64 = 5`; `0 B` `K_hi` delay since Stage B reads `K_latch[g_B mod 2]`). The two-bank `128 B` weight latch requires `L_k64 ≤ 7`; `L_k64 ≥ 8` uses a 3-slot `192 B` ring.

In ordered FP32 mode (exact FlashInfer / [CSA ordered reduction](rtx5090.md#ordered-reduction)), beat `c` delivers `8` Keys × head pair `(8g+2l, 8g+2l+1)`, producing an exact **8-cycle** lane-sum recurrence gap (`L_add ≤ 8` with bypass / `≤ 7` registered). The stage uses `16` ReLUs, `8` FP32 multiplies, `8` FP32 FMAs, `8` FP32 lane adders, `4` time-shared final-tree adders and `256 B` of lane partial registers. In optional GLM cuDNN BF16 4-chain mode (`h mod 4`), head pair `(2k, 2k+1)` updates two distinct chains every beat with an exact **4-cycle** recurrence gap (`L_bf16_fma ≤ 4`), ping-ponging the existing `256 B` register file as two `128 B` BF16 banks (`row mod 2`, `0 B` extra storage) to prevent row-boundary overwrite before losslessly zero-extending each stored BF16 logit (`bf16 << 16`) to IEEE binary32.

Numeric faults are checked on eligible candidates `(r < valid_rows, start_id ≤ id < V[r])` only: trap UE8M0 code `0xFF`, nonfinite weights, nonfinite dots **before** ReLU clamping and nonfinite final scores **before** canonicalization; masked candidates never fault. Completed row scores (`16` scores per `H` cycles) drain out of a `64 B` (or `128 B` ping-pong) score pacer at strictly **`≤ 1` score every 2 cycles (`H = 32`) or every 4 cycles (`H = 64`)**, eliminating wide filters, compactors and per-row pending FIFOs.

## Exact Top-K with flat-SRAM batch radix

Canonicalize `−0.0 → +0.0` and map each finite FP32 score to a monotonic unsigned 32-bit rank (flip sign bit if nonnegative; bitwise complement if negative). Because candidates arrive in strictly ascending logical ID order, larger-ID-wins filters on `rank ≥ cutoff[r]` and smaller-ID-wins filters on `rank > cutoff[r]`. While `win_cnt[r] < k`, hold `cutoff_valid[r] = 0`, stream eligible tuples directly into `win[r]` in ascending ID order and track `min_init_rank[r]`. Upon reaching `k`, commit `cutoff[r] = min_init_rank[r]` and assert `cutoff_valid[r] = 1` on edge `e` (active at `e+1`) with zero build-heap latency.

The flat single-port `128 B` Selector SRAM stores Structure-of-Arrays (SoA) `win_rank` and `win_id` tables (`k/32` lines each per row) plus `(R+1)` survivor slices (`R` active + `1` shared spare, `B_max/32` rank + `B_max/32` ID lines each) in ascending ID order. Per-row 32-entry coalescers write `2` lines per `32` survivors (`1` rank + `1` ID).

The purely feed-forward 5-pass `[7,7,6,6,6]` radix engine (`128` max bins = `192 B` of 12-bit counters, `W_walk = 16` bins/clk, `32` ranks/clk) reads only rank lines (`5 × (k + B_max)/32` reads) to find the exact threshold `thresh`, strict-greater count `gt_total` and tie count `eq_total`. One zero-bubble registered in-place SoA compaction pass (`2×(k+B_max)/32 + 2×k/32 + 2` cycles, `512 B` 64-entry buffer) then preserves ascending ID order and retains the largest `k − gt_total` tied IDs (or smallest under smaller-ID tiebreak). Because `w_idx ≤ r_idx` holds across the pass, every winner line is read strictly before overwrite even on 0-drop stale-cutoff merges.

Work-conserving fullest-row eager scheduling seals and merges the fullest row whenever the radix engine is idle and that row holds `≥ B_eager` buffered survivors (`B_eager = 128` for `k = 2048, B_max = 512`; `64` for `k = 2048, B_max = 384` or `k = 512, B_max = 256`), using a `32`-aligned slice seal that leaves `0..31` residual items in its coalescer for the swapped spare slice. Isolated 5-pass merges take `730` cycles (`k = 2048, B_max = 512`), `702` cycles (`k = 2048, B_max = 384`) and `242` cycles (`k = 512, B_max = 256`) — all strictly below the `H = 32` worst-case 100%-rising arrival intervals (`1,024`, `768` and `512` cycles) even after charging `32`-entry survivor writes (`32`, `24` and `16` cycles). Cycle-level verification yields zero stalls across 100%-rising, adversarial park-and-burst and random streams, and only `~1.2%–3.8%` Selector SRAM duty at `~2.43%` seeded ERNIE/Kimi survival rates (measured on RTX 5080 captures).

Clear `cutoff_valid[r] = 0` at activation and on row end-of-input, retirement or abort on edge `e` (active at `e+1`). A stale `cutoff_old` during an in-flight merge only admits a safe superset; a retired spare slice on edge `e` becomes reusable at `e+1`. At end-of-scan, Config A (`R = 3, k = 2048, B_max = 512` and `R = 8, k = 512, B_max = 256`) drains at most `1` active + `R` final partial slices plus `2R` coalescer flush writes (`≤ 2,926` cycles for `R = 3, k = 2048`; `≤ 2,194` for `R = 8, k = 512`). In Config B (`R = 4, k = 2048, B_max = 384`), a row holding a full `384`-entry active slice plus `1..15` residual coalescer entries merges its full slice first to free a slice, then flushes its residual coalescer entries into that freed slice for one additional final merge (up to `1` active + `R + 1` final merges; observed adversarial peak `3,381` cycles, conservative sum-of-maxima bound `4,143` cycles). Export then streams already-sorted `win_ids[r]` to `output_base + r × stride` (`k/32` reads/row; `stride ≥ k × 4 B`), and when `export_scores = 1` (`stride ≥ 2 × k × 4 B`), writes lossless inverse rank-to-FP32 `win_scores[r]` to `output_base + r × stride + k × 4 B` regardless of `count[r]`. Short rows (`0 < V[r] − start_id < k`) and empty rows (`V[r] ≤ start_id`) bypass radix merges and export `V[r] − start_id` (or `0`) IDs directly; exact-budget rows (`V[r] − start_id = k`) also perform zero merges.

## Service, sizing and design trade-offs

At full dot service `P = 2,048` MACs/SM-clk, `D = 128` and `b = 68` B/Key, per-SM useful Key bandwidth is `B_SM = P × b / (D × H × R) = 1,088 / F` B/clk; hiding loaded return latency `L` at delivered bandwidth `B` requires at least `B × L` useful bytes in flight. The table below lists unshared 170-SM peak Key demand at `2.407 GHz` (100% continuous issue, zero L2 sharing); 2-SM L2 sharing halves unique streams, and attention-matched indexer duty scales steady demand proportionally (e.g., **prediction** for Kimi 512 Ki: `~59.1%` duty derived from the `2.629 ms` dense K64 floor within the `4.447 ms` target window (`4.002 ms / 0.90`, corresponding to `90%` of measured RTX 5090 B1 attention-limited throughput) at `2.407 GHz`, yielding predicted steady demand `2.74 TB/s` at `R = 3` and `2.06 TB/s` at `R = 4`). [Workload comparison boundary](../workloads.md#cached-prefill)

| Workload (Config) | `(H, k, R)` | `F` | `Q` (KiB) | `d` (`L_cons` clk) | Selector (KiB) | `B_SM` (B/clk) | 170-SM peak (TB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-5.3-Flash (A, B) | `(32, 512, 8)` | 256 | 18.00 | 26 (6,144) | 50 | 4.250 | 1.74 |
| DeepSeek-V4-Flash CSA (A, B) | `(64, 512, 8)` | 512 | 36.00 | 10 (4,096) | 50 | 2.125 | 0.87 |
| ERNIE-5.5-Flash-Preview (A) | `(64, 2048, 3)` | 192 | 13.50 | 30 (5,376) | 64 | 5.667 | 2.32 |
| ERNIE-5.5-Flash-Preview (B) | `(64, 2048, 4)` | 256 | 18.00 | 26 (6,144) | 79 | 4.250 | 1.74 |
| Kimi K3.1 Pro, Mistral Large 4 (A) | `(32, 2048, 3)` | 96 | 6.75 | 36 (3,264) | 64 | 11.333 | 4.64 |
| Kimi K3.1 Pro, Mistral Large 4 (B) | `(32, 2048, 4)` | 128 | 9.00 | 34 (4,096) | 79 | 8.500 | 3.48 |

- **Config A (`48 KiB` Input + `64 KiB` Selector = `112 KiB` SRAM + `6.39 KiB` regs)**: fits `R = 3` Top-2048 (`64 KiB` exact, `B_max = 512`), `R = 8` Top-512 (`50 KiB`, `B_max = 256`) and `L ≥ 1,024` across all five workloads.
- **Config B (`48 KiB` Input + `80 KiB` Selector = `128 KiB` SRAM + `6.39 KiB` regs)**: upgrades Kimi, Mistral and ERNIE to `R = 4` Top-2048 (`79 KiB`, `B_max = 384`, cutting Kimi/Mistral Key demand by 25%) using the identical 5-pass `[7,7,6,6,6]` engine without pipeline redesign.
- **Shared-TC counterfactual (zero extra MACs)**: **analytical predictions** obtained by applying the [TC dispatch occupancy methodology](analysis.md#tensor-competition) (which models DeepSeek-V4-Flash CSA in `analysis.md`) to measured RTX 5090 B1/B32 attention timings across the workloads indicate that native sparse attention leaves `48%–74%` of TC dispatch cycles idle, so injecting indexer K64 into idle native TC slots loses a predicted `0%` ceiling speedup at `128 Ki` (and at `256 Ki` on GLM, ERNIE and Kimi) and `15%–22%` at `512 Ki`. Weigh both the dedicated 64-unit block-32 MXFP4 array (**prediction**: `~2%–3%` SM area) and shared-TC injection after RTL synthesis with real single-port SRAM macros.

| Open parameters | Evidence required to settle |
| --- | --- |
| Exact area and clock closure for `48 + 64/80 KiB` SRAM, 64 block-32 MXFP4 units and 5-pass 32-wide popcount pipeline | Post-synthesis / post-route area, power and timing with target single-port `128 B` SRAM macros (comparing dedicated vs shared-TC K64) |
| Config A (`R = 3`) vs Config B (`R = 4`) Selector SRAM sizing | Concurrent Kimi/Mistral L2 and DRAM bandwidth closure under active sparse attention |
| Real-workload cutoff survival dynamics and eager-merge duty | Layer-7+ checkpoint activation traces across all five models beyond seeded RTX 5080 captures |

The fixed [RTX 5090 CSA simulation profile](rtx5090.md) defines the legacy CSA persistent-wave simulator geometry and cycle counts.
