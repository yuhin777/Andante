# Andante cluster-level sparse indexer microarchitecture brief

Andante v1 pairs a two-core RV32F Vortex v3.0 cluster (`Core 0`, `Core 1`) with one shared cluster-level sparse indexer and streaming Top-K engine, directly contrasting with the two-core [Allegro-Lite baseline](../vortex_blackwell/proposal.md). Each SIMT core serves one active CTA (4 warps × 32 threads, 64 KiB banked local SMEM with a 128 B/cycle DMA port, 64 KiB TMEM, DXA, and 8 CTA transaction barriers) and retains a streamlined **BF16-only M32N64K16** Tensor Core, removing all 32 `blackwell_fp4_dot` MXFP4 K64 lanes, the 160 B scale attachments, and TMEM scale prefetch per core. Across the two-core cluster, the 64 removed [MXFP4 K64 dot units](../allegro/rtl_specs/dot/blackwell_fp4_dot.md) are reallocated to the cluster indexer as **32 tandem D=128 lanes** (64 K64 dots/cycle = 32 complete D=128 MXFP4 dot products/cycle), alongside private Q/Key SRAM, dual-mode score reduction, and a 2,048-entry streaming Top-K selector. See the [supported instructions](supported_instructions.md) for the software contract and [target workloads](../workloads.md) for workload parameters.

## 1. Top-level organization and resources

Each SIMT core executes projection and sparse-attention matrix products on its local BF16 Tensor Core and TMEM while offloading MXFP4 index scoring and candidate selection to the shared Cluster Indexer. The indexer fetches compressed Queries, Keys, scales, and head weights (or precomputed FP32 scores in `SELECT_ONLY` mode) directly from global memory, reduces candidate scores in flight, maintains per-row Top-K min-heaps in pooled SRAM, and writes compact winner IDs (or raw scores in `SCORE_ONLY` mode) into one or both cores' banked SMEM before settling per-core CTA transaction barriers. Solid arrows show commands and data; dashed arrows show write grants, acknowledgements, and barrier completion events.

```mermaid
flowchart LR
    GMEM["Cluster GMEM / L2"] --> DXA0["Core 0/1 DXA"]
    GMEM --> Loader["Indexer GMEM Loader (64 B/cycle)"]

    Issue0["Core 0 Warp Issue"] --> TC0["Core 0 BF16 TC (M32N64K16)"]
    Issue1["Core 1 Warp Issue"] --> TC1["Core 1 BF16 TC (M32N64K16)"]
    DXA0 --> SMEM["Core 0 / Core 1 SMEM (64 KiB each)"]
    SMEM --> TC0 & TC1
    TC0 --> TMEM0["Core 0 TMEM (64 KiB)"]
    TC1 --> TMEM1["Core 1 TMEM (64 KiB)"]

    Issue0 & Issue1 --> Ing["Decoupled Slices + RR Ingress Arbiter"]
    Ing --> CQ["Cluster Command Queue (4 records)"]
    Ing --> JF["Join FIFOs join_fifo[0..1] (2 x 2 entries)"]
    JF --> CQ

    CQ --> Loader
    Loader --> QSRAM["Private Q/Scale/Weight SRAM (18 KiB)"]
    Loader --> KBanks["Ping-Pong Key/Scale Banks (2 x 8.5 KiB)"]
    QSRAM & KBanks --> Dot["32-Lane Tandem D=128 MXFP4 Dot Array"]
    Dot --> Red["Mode Reducer (BLOCK_MAX / WEIGHTED_RELU)"]
    Red --> SFIFO["Score FIFO (16 batch entries)"]
    KBanks -->|"SELECT_ONLY scores"| SFIFO
    SFIFO --> TopK["Streaming Top-K + Winner SRAM (16 KiB)"]
    SFIFO -->|"SCORE_ONLY bypass"| WB["Per-Core SMEM Result Writeback"]
    TopK --> WB
    WB -->|"Core 0, Core 1, or broadcast"| SMEM

    SMEM -.->|"Write grants"| Done["Per-Core Completion"]
    Done -.-> Bar["Core 0 / Core 1 CTA Barriers"]
    TMEM0 & TMEM1 -.->|"D write ACKs"| Bar
    DXA0 -.->|"Copy completion"| Bar
```

### Resource reallocation and storage

Moving MXFP4 dot hardware out of the per-core Tensor Cores decouples index-scoring storage and scale traffic from each core's dense BF16 attention datapath ([`blackwell_f16tf32_dot`](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md)).

| Component | Removed from 2 per-core Tensor Cores | Added in shared Cluster Indexer |
| --- | --- | --- |
| MXFP4 dot datapath | `2 × 32 = 64` `blackwell_fp4_dot` K64 lanes and per-lane BF16/FP4 result muxing | `32` tandem `D = 128` MXFP4 lanes (`64` `blackwell_fp4_dot` units wired `2`-deep per lane) |
| Scale storage and fetch | `2 × 160 B = 320 B` attached A/B scale slots and per-core TMEM scale prefetch ports | `1 KiB` Q-scale SRAM + `2 × 512 B` Key-scale SRAM fed directly by the cluster GMEM loader |
| Command and sync state | MXFP4 descriptor decode and cross-command TMEM scale-overlap interlocks | Decoupled ingress slices, RR arbiter, `4`-record Cluster Command Queue, and `2 × 2` `join_fifo[0..1]` |
| Operand and selection SRAM | None (Allegro-Lite staged Q/K in SMEM/TMEM and selected Top-K on SIMT warps) | `17 KiB` Q/weight payload (`18 KiB` with Q scales), `16 KiB` Key payload (`17 KiB` with Key scales), `16`-entry Score FIFO, dual-mode reducer, and `16 KiB` Winner SRAM |

All resource releases inside the Cluster Indexer are registered. A structure or credit last consumed or retired on rising edge `e` becomes eligible for refill, pairing, or reuse no earlier than `e+1`, with zero combinational paths from dot issue, heap dequeue, or SMEM write grant back to ingress, GMEM refill, or issue arbiters.

| Storage | Capacity | Use and release |
| --- | --- | --- |
| Cluster command queue | `4` ordered records | Accepts `SUBMIT` when fewer than `4` records are live. A 5th `SUBMIT` (legal or malformed) stalls only the issuing core's Andante dispatch channel, never blocking `EX_TCU`, TMEM windows, DXA, LSU, or ALU on other warps of that core. A record whose final target barrier event transfers on `e` is reusable on `e+1`. |
| Per-core join FIFOs | `2 × 2` entries (`join_fifo[0]`, `join_fifo[1]`) | Buffers peer-core `JOIN` descriptors for `broadcast = 1` commands. A 3rd unmatched `JOIN` on `Core c` stalls only `Core c`'s Andante channel until pairing consumes the head entry on `e`, freeing that slot for `e+1`. |
| Query and weight buffer | `18 KiB` single active context (`16 KiB` E2M1 Q + `1 KiB` UE8M0 Q scales + `1 KiB` FP32 head weights) | Holds up to `256` `D = 128` query-head vectors (`R ∈ {1,2,4}`, `H ∈ {1,2,4,8,16,32,64}`, `R × H ≤ 256`). Sampled on dot issue edges and released on `e+1` after the active command's final dot issue `e`, allowing Q refill for the next queued `SCORE_*` command while the older command drains through reduction, Top-K, and writeback. |
| Ping-pong Key / score banks | `2 × 8.5 KiB = 17 KiB` (`Bank 0`, `Bank 1`) | Each bank holds `8 KiB` for `128` `D = 128` E2M1 Keys plus `512 B` for `128 × 4 B` UE8M0 scales; in `SELECT_ONLY` mode each bank buffers up to `512` FP32 candidate scores (`2 KiB`). A bank last read on issue edge `e` is eligible for GMEM refill on `e+1`. Once the active command reserves its final Key (or score) tile, the free bank can prefetch the first tile of the next queued command. |
| Score FIFO | `16` batch entries | Each entry holds up to `4` per-row FP32 candidate scores, `cand_id`, an `R`-bit row-valid mask, and the owning record tag. Credit-controlled: issue the final beat of a candidate batch only when `free_entries − batches_in_flight ≥ 1`; a batch dequeued by Top-K (or `SCORE_ONLY` writeback) on `e` returns its credit for `e+1`. |
| Pooled winner SRAM | `16 KiB` (`4` banks of `512 × 64` bits `{score_fp32, id_u32}`) + `4` root registers | Dynamically partitioned across `R` rows (`2,048` entries total, `R × K ≤ 2,048`: `4 × 512`, `2 × 1,024`, or `1 × 2,048`) with registered `(min_score[r], min_id[r])`. Held through heap updates, ascending-ID drain, and SMEM writeback; released on `e+1` after `e`, the final SMEM write grant across all target cores of that command. |

### Cluster and core memory arbitration

The Cluster Indexer GMEM loader issues aligned `64 B` cache-line read bursts with up to `16` outstanding tagged requests and accepts up to `64 B/cycle` of returning data. It shares cluster L2/memory bandwidth via work-conserving round-robin arbitration alongside the two per-core DXA engines and LSU caches. Request issue halts only when all `16` read tags are occupied or no target Q/Key bank slot is reserved and free; in-flight GMEM returns never stall.

On each SIMT core, local SMEM (`64 KiB`, `32 banks × 4 B = 128 B/cycle` DMA port) arbitrates per cycle through `lmem_dma_arb` under strict deterministic priority:

1. **Priority 0 — Local BF16 Tensor Core operand refills (`A` and `B` panels):** Preserves uninterrupted 1-slice/cycle BF16 dot cadence whenever TC buffer slots require SMEM data.
2. **Priority 1 — Cluster Indexer SMEM result writes:** Transfers `128 B` beats with per-word (`4 B`) byte enables into `dst_smem_offset`.
3. **Priority 2 — Vortex DXA panel writes:** Stages incoming global-to-local KV and projection panels in remaining DMA cycles.

Warp LSU accesses sit below the DMA port as in the Vortex v3.0 baseline. Because per-core Tensor Cores no longer read MXFP4 scales from TMEM, each core's `64 KiB` TMEM serves only BF16 `A` halves, old `C` slices, `D` writebacks, and warp register windows.

## 2. Arithmetic, selection and scheduling

### 2.1 Tandem D=128 dot array and reduction modes

Each of the `32` tandem lanes (`p = 0..31`) chains two unmodified [`blackwell_fp4_dot`](../allegro/rtl_specs/dot/blackwell_fp4_dot.md) pipelines (`P = 5`, `II = 1`, `CANONICAL_ZERO = 0`) in feed-forward order:

- **Lower K64 stage (`e` to `e+5`):** On issue edge `e`, Q SRAM and the active Key bank supply the full `D = 128` vector pair (`64 B` E2M1 + `4 B` UE8M0 scales per side). The lower unit captures `K = 0..63`, `sa[0..1]`, `sb[0..1]`, and `C = +0.0f` (`0x00000000`) into `S0_lo`, producing the exact FP32 intermediate `mid[p]` in `S4_lo` after `e+4`. Five parallel delay stages carry `K = 64..127`, `sa[2..3]`, and `sb[2..3]`, so neither Q SRAM nor Key SRAM is re-read after `e`.
- **Upper K64 stage (`e+5` to `e+10`):** On edge `e+5`, the upper unit captures the delayed `K = 64..127` elements, `sa[2..3]`, `sb[2..3]`, and `C = mid[p]` into `S0_hi`, presenting the complete `D = 128` FP32 result `dot128[p]` in `S4_hi` after `e+9` (sampled by the reducer on `e+10`).

Wiring `mid[p]` directly into `C` eliminates Allegro-Lite's intermediate TMEM `D` writeback, bank-acknowledge wait, and `C` readback FIFO while reproducing Allegro-Lite's two-command MXFP4 overwrite-then-accumulate arithmetic bit-for-bit, including group `emax` alignment, RZ truncation, signed zero underflow, and canonical `NaN` propagation.

Two registered reducer stages (`R0` captured on `e+10`, `R1` captured on `e+11`) fold `dot128[0..31]` according to `reduce_mode`, enqueuing each completed candidate batch into the Score FIFO on `e_final_beat + 12`:

- **`BLOCK_MAX` (`reduce_mode = 0`, `H = 1`, `B = 2^block_log2` with `block_log2 ∈ 0..7`):** Scores `B`-Key blocks against `R` single-head queries `q[0..R−1]`. Each dot beat pairs `M = min(B, 32/R)` (`32`, `16`, or `8` when `B ≥ 32/R`) consecutive Keys of the current block with every row `q[0..R−1]` across `R × M` lanes (supplying quiet `NaN` on unused lanes when `B < 32/R`). A fixed-topology IEEE-754 `maxNum` binary tree (`max(+0.0, −0.0) = +0.0`, numeric values preferred over `NaN`, canonical `0x7FC00000` if all inputs are `NaN`) reduces each row's `32/R` subtree and folds across the block's `ceil(B / (32/R))` beats into `acc_max[r]` (seeded to `−Inf = 0xFF800000` per `B`-Key block, with an `all_nan[r]` tracker emitting `0x7FC00000` if all `B` Keys produce `NaN`). A `128`-token MSA block (`B = 128`) therefore takes `4`, `8`, or `16` dot beats for `R = 1, 2, 4`.
- **`WEIGHTED_RELU` (`reduce_mode = 1`, `B = 1`, `H = 2^head_log2` with `head_log2 ∈ 0..6`):** Scores individual candidate Keys `k` (`k < max_r(visible_count[r])`) across `H` index heads per query row. Each active lane computes `d_{r,h} = dot128(q[r,h], k)`, applies `relu(d)` (`NaN` → canonical `0x7FC00000`; `sign == 1` including `−0.0f` and `−Inf` → `+0.0f`; positive finite and `+Inf` unchanged), and multiplies by FP32 `weight[r,h]` under IEEE-754 RNE (`0 × ±Inf` → `0x7FC00000`). A fixed pairwise IEEE-754 RNE binary adder tree reduces across `h = 0..H−1` per row, accumulating from `+0.0f` across `ceil(H / 32)` 32-head sub-beats when `H = 64`. Each candidate Key takes `max(1, (R × H) / 32)` dot beats; for CSA (`R = 4, H = 64`), one Key takes `8` dot beats (`1` four-row batch every `8` cycles, or `0.5` row-scores/cycle = `2` cycles per row-score), and row `r`'s sum uses the identical tree topology regardless of `R`.

### 2.2 Streaming Top-K, tie-breaking and SMEM writeback

Let `num_candidates = num_keys >> block_log2`. Valid `SUBMIT` descriptors require `visible_count[r] ≤ num_candidates` for `0 ≤ r < R` and `visible_count[r] == 0` for `r ≥ R` (out-of-bounds or non-zero inactive counts are rejected as malformed). Candidate `cand_id` (`0 ≤ cand_id < num_candidates`) is causally eligible for row `r` (`0 ≤ r < R`) iff `cand_id < visible_count[r]`, giving `active_cands = max_{0 ≤ r < R} visible_count[r]`. The GMEM loader and dot scheduler fetch and score Keys only for `0 ≤ cand_id < active_cands` (`active_cands × B` Keys; zero Keys when `active_cands == 0`), tagging each Score FIFO batch with `row_valid[r] = (cand_id < visible_count[r])`. In `SELECT_ONLY` mode with `R > 1`, `num_keys` (`num_candidates`) must be a multiple of `16` (`64 B` row stride) so each row `r`'s base `k_addr + 4 × r × num_candidates` aligns to a `64 B` GMEM burst boundary.

For Top-K selection (`SCORE_SELECT` and `SELECT_ONLY`), each score first canonicalizes `−0.0f` to `+0.0f`. Define the strict total order `better(a, b)` over `(score, id)` pairs by ranking `NaN` strictly below `−Inf` (`NaN < −Inf < finite < +Inf`) and breaking exact score ties (including tied `NaN`s or tied `−Inf`s) toward the larger logical candidate ID (recency preference):

`better(a, b) <=> (rank(score_a) > rank(score_b)) || (rank(score_a) == rank(score_b) && id_a > id_b)`

The `4` Winner SRAM banks (`512 × 64` bits each) operate as `4` independent min-heaps of up to `512` entries for `R = 4`, `2` paired min-heaps of up to `1,024` entries for `R = 2`, or `1` pooled min-heap of up to `2,048` entries for `R = 1` (`R × K ≤ 2,048`), keeping the worst retained winner at the registered root `(min_score[r], min_id[r])`. While `Score FIFO` is non-empty, Top-K inspects the head batch across all `R` rows in parallel (ignoring rows with `row_valid[r] == 0` or `K == 0`) and pops the FIFO head on the final cycle of the slowest active row's operation:

- **Fast reject (`count[r] == K` and `!better(cand, root[r])`):** Completes in **1 cycle** against the registered root with zero Winner SRAM writes.
- **Heap fill (`count[r] < K`) or root replacement (`count[r] == K` and `better(cand, root[r])`):** Appends or replaces the root and sifts in `1 + ceil(log2(max(1, current_size))) ≤ 1 + ceil(log2(K))` cycles (`current_size = count[r]` before insertion, `K` when full).

After the command's final batch pops from the Score FIFO, the selector sorts each row's `valid_count[r] = min(K, visible_count[r])` retained winners into **ascending `id` order**, pads slots `valid_count[r] .. K−1` with `−1` (`0xFFFFFFFF`), and streams `128 B` beats to target SMEM starting at 16-byte-aligned `dst_smem_offset`:

- **Bytes `0..15` (`int32_t valid_count[4]`):** `valid_count[r]` for `0 ≤ r < R` (`min(K, visible_count[r])` in `SCORE_SELECT` / `SELECT_ONLY`; `visible_count[r]` in `SCORE_ONLY`), and `0` for `r ≥ R`.
- **Bytes `16 .. 16 + 4 × R × K − 1` (`SCORE_SELECT` and `SELECT_ONLY`):** Row-major `int32_t ids[R][K]`, ascending in `0 .. valid_count[r]−1` and `−1` in `valid_count[r] .. K−1`.
- **Bytes `16 .. 16 + 4 × R × num_candidates − 1` (`SCORE_ONLY`):** Row-major `float scores[R][num_candidates]`, bypassing Top-K and Winner SRAM; entries with `cand_id ≥ visible_count[r]` (including un-scored tail columns `active_cands .. num_candidates − 1`) are written as `−Inf` (`0xFF800000`).

### 2.3 Dual-core command admission, broadcast rendezvous and completion

Each core's Andante custom instructions enter a decoupled per-core issue slice (`andante_cmd_valid[c]` / `andante_cmd_ready[c]`). A round-robin cluster ingress arbiter alternates priority between `Core 0` and `Core 1`: `SUBMIT` requires a free slot in the `4`-record Cluster Command Queue, whereas `JOIN` enters the issuing core's `2`-entry `join_fifo[c]`. Commands execute dot scoring and selection in Cluster Command Queue acceptance order.

- **Unicast (`broadcast = 0` on `Core c`):** Targets only `Core c`, never inspects or consumes `join_fifo[1−c]`, writes SMEM only on `Core c`, and delivers one completion event to `Core c`'s CTA barrier.
- **Broadcast (`broadcast = 1` on `Core c`):** Pairs in FIFO order with the oldest unmatched `JOIN` in `join_fifo[1−c]` (see [broadcast rendezvous](supported_instructions.md#issue-and-visibility)). In `JOIN`-before-`SUBMIT`, `Core 1−c`'s descriptor waits in `join_fifo[1−c]` until `Core c`'s `SUBMIT` arrives and pops `join_fifo[1−c]` on edge `e` (freeing that slot for `e+1`). In `SUBMIT`-before-`JOIN`, `Core c`'s command proceeds immediately through GMEM fetch, dot scoring, reduction, Top-K, ascending-ID drain, `Core c` SMEM writeback, and `Core c` barrier delivery while holding Winner SRAM (or score writeback state) and its command record until `Core 1−c`'s `JOIN` arrives, pairs on `e`, and starts `Core 1−c` SMEM writeback on `e+1`.
- **Deadlock-free malformed and mismatch handling:** A malformed unicast `SUBMIT` returns `UINT32_MAX`, performs no GMEM, dot, or SMEM access, and settles `Core c`'s barrier event in Cluster Command Queue acceptance order. A malformed `broadcast = 1` `SUBMIT` likewise performs no operand or SMEM access on either core, settles `Core c`'s barrier, and still pairs with one `JOIN` from `join_fifo[1−c]`, suppressing `Core 1−c` SMEM writes and settling `Core 1−c`'s barrier so the peer CTA never deadlocks. Conversely, if a valid `broadcast = 1` `SUBMIT` pairs with a malformed `JOIN` or a `JOIN` whose `expected_bytes` disagrees with the command's output byte count (`16 + 4 × R × K`, or `16 + 4 × R × num_candidates` in `SCORE_ONLY`), `Core c` still receives its normal SMEM writes and barrier completion, while `Core 1−c` suppresses all SMEM writes and settles `Core 1−c`'s barrier before releasing Winner SRAM and retiring the record.

Completion events to `Core c` transfer strictly in **Cluster Command Queue acceptance order** across records targeting `Core c` (`Core c`'s `SUBMIT`s and paired `broadcast = 1` records from `Core 1−c`), on or after the edge following the final SMEM write grant for that record on `Core c`, and stay stable until accepted by `Core c`'s barrier unit. An unpaired `JOIN` waiting in `join_fifo[c]` never blocks barrier delivery or record retirement of already-queued `Core c` records. Per-core activity flags `andante_busy[1:0]` track CTA lifetime independently: `andante_busy[c]` asserts iff `Core c` has an unaccepted ingress slice entry, an unmatched entry in `join_fifo[c]`, or a live command record whose `Core c` SMEM writes or `Core c` barrier event have not yet transferred. An idle core (`andante_busy[c] == 0`) can retire its CTA while its peer continues running commands on the shared indexer.

### 2.4 Ablation modes and traffic summary

All four evaluation configurations execute on the identical cluster RTL without recompiling hardware. Let `N_cand = num_keys >> block_log2` and `N_vis = active_cands = max_{0 ≤ r < R} visible_count[r]` (with `visible_count[r] ≤ N_cand`; in `SELECT_ONLY` with `R > 1`, `N_cand` is a multiple of `16` for `64 B` per-row GMEM alignment).

| Mode | Active Cluster Indexer blocks | GMEM read payload bytes | SMEM write bytes per target core |
| --- | --- | --- | --- |
| `P1` (`SCORE_ONLY`) | GMEM loader, Q/Key SRAM, 32 tandem lanes, reducer, Score FIFO, SMEM writeback (SIMT runs Top-K) | `68 × R × H` (`BLOCK_MAX`, `H=1`) or `72 × R × H` (`WEIGHTED_RELU`) + `68 × B × N_vis` | `16 + 4 × R × N_cand` |
| `P2` (`SCORE_SELECT`, serialized) | Full pipeline + streaming Top-K + Winner SRAM + ascending-ID drain; CTA waits before group gather/BF16 MMA | Same as `P1` | `16 + 4 × R × K` |
| `P3` (`SCORE_SELECT`, overlapped) | Same datapath as `P2`, pipelined across groups (`g+1` indexing + `g+2` Q/Key prefetch concurrent with group `g` DXA + two-core BF16 TC) | Same as `P1` (shared once across both cores when `broadcast = 1`) | `16 + 4 × R × K` |
| `SELECT_ONLY` | GMEM loader → Key/score banks (`512` FP32/bank) → Score FIFO → Top-K → Winner SRAM → SMEM writeback | `4 × R × N_vis` | `16 + 4 × R × K` |

Instantiating the payload formulas on the primary [target workloads](../workloads.md) illustrates the SMEM traffic compression of in-engine selection:

- **MiniMax M3 MSA (`BLOCK_MAX`, `R = 1, H = 1, B = 128, K = 16`):** Reads `68 B` of `Q` + scales (`128 B` across two `64 B` bursts) plus `8,704 × N_vis` B (`8.5 KiB` per visible `128`-token block). `P2`/`P3` write fixed **`80 B`** (`1` SMEM beat; broadcast to both GQA-group cores in `P3`), whereas `P1` writes `16 + 4 × N_cand` B (`272 B` at `8,192` tokens, `1,040 B` at `32,768` tokens) plus SIMT selection overhead.
- **DeepSeek CSA (`WEIGHTED_RELU`, `R = 4, H = 64, B = 1, K = 512`):** Reads `18,432 B` (`18 KiB` = `16 KiB` Q + `1 KiB` scales + `1 KiB` weights) plus `68 × N_vis` B (`290 KiB` total at `N_vis = 4,096` compressed entries). `P2`/`P3` write fixed **`8,208 B`** (`65` SMEM beats), whereas `P1` writes `16 + 16 × N_cand` B (`65,552 B` at `N_cand = 4,096`, exceeding a core's `64 KiB` SMEM without software tiling).

<a id="issue-traces"></a>

### 2.5 Edge-by-edge examples

**Example 1: Cross-command prefetch and broadcast `SUBMIT`/`JOIN` overlap (`P3`).** Let `X` (`Record 0`, `broadcast = 1` from `Core 0`, `SCORE_SELECT`, `R = 1, H = 1, B = 128, K = 32`, `num_keys = 6,144`, `visible_count[0] = 48`, `expected_bytes = 144`) have already filled `count[0] = 32 == K` across blocks `0..45`, with its penultimate `128`-Key block (`cand_id = 46`) in `Bank 1` and its final `128`-Key block (`cand_id = 47`) already resident in `Bank 0`. Queued behind `X` is `Y` (`Record 1`, `broadcast = 0` from `Core 0`, `SCORE_SELECT`, `R = 1, H = 1, B = 32, num_keys = 32, K = 16`, `visible_count[0] = 1`). `Core 1` has not yet issued `JOIN`, and both cores are running BF16 `M32N64K16` MMAs. Assume no L2 contention, `64 B/edge` GMEM read issue, and GMEM data arriving `2` edges after request grant (usable on the 3rd edge). `X`'s `144 B` output spans two SMEM beats (`128 B` Beat `0`, `16 B` Beat `1`).

| Edge | Dot / Top-K / GMEM activity | SMEM DMA (`TC > Indexer > DXA`), barriers and releases |
| --- | --- | --- |
| `0–3` | `X` issues block `46` (`4` beats) from `Bank 1`. Edge `3` is `Bank 1`'s final read (`e_last_read = 3`). | `Bank 1` releases after `3`; earliest refill grant for `Y` is `4`. |
| `4–7` | `X` issues final block `47` (`4` beats) from `Bank 0` (`e_last_dot = 7`). GMEM loader grants `Y`'s first `4` `Bank 1` bursts (`0..3`). | `Q` SRAM and `Bank 0` release after `7`; earliest `Q` refill grant for `Y` is `8`. |
| `8–9` | GMEM loader grants `Y`'s `2` `Q` bursts (`64 B` Q + `64 B` Q scales, returning `10–11`). | `X`'s dots are all in flight; `Core 0`/`Core 1` BF16 TCs run undisturbed. |
| `10–15` | GMEM grants `Y` `Bank 1` bursts `4..9`. On `15` (`3 + 12`), `X` block `46` enqueues into Score FIFO. | — |
| `16–19` | On `16`, `X` block `46` (`count[0] == 32`, `!better(cand_46, root[0])`) fast-rejects in `1` cycle and pops Score FIFO. On `19` (`7 + 12`), `X` block `47` (`better(cand_47, root[0])`) enqueues. GMEM grants `Y` bursts `10..13`. | — |
| `20–25` | `X` block `47` replaces the root and sifts down in `1 + ceil(log2(32)) = 6` cycles, popping Score FIFO on `25`. GMEM grants `Y` bursts `14..19`. | — |
| `26–34` | `X` sorts its `32` winners in ascending `id` order (`9` cycles), staging Beat `0` (`128 B`) and Beat `1` (`16 B`). GMEM grants `Y` bursts `20..28`. | `X` writeback ready for `Core 0` after `34`; `Core 1` still unjoined. |
| `35` | GMEM grants `Y` burst `29`. | `Core 0` `lmem_dma_arb` grants `X` Beat `0` (`Priority 1`, preempting `Core 0` DXA `Priority 2`). |
| `36` | GMEM grants `Y` burst `30`. | `Core 0` BF16 TC requests `128 B` refill (`Priority 0`), preempting `X` Beat `1` with zero BF16 dot bubbles. |
| `37` | GMEM grants `Y` burst `31`. | `Core 0` grants `X` Beat `1` (`16 B`, `Priority 1`), completing `X`'s `Core 0` writes. |
| `38–39` | GMEM grants `Y`'s final `Bank 1` bursts `32..33` (`32` Key + `2` scale bursts total; last return arrives on `41`). | On `38`, `X` settles `Core 0`'s CTA barrier. `X` retains Winner SRAM and `Record 0` awaiting `Core 1`'s `JOIN`. |
| `40–41` | `Y`'s final `Bank 1` bursts return (`41`), completing `Y`'s resident `Q` and `Bank 1` for `42`. | — |
| `42–43` | On `42`, `Y` issues its `32`-Key dot beat (`Y0`, `S0_lo`; `S1_lo` on `43`) using `1` of `16` free Score FIFO credits. | `Y` scores in flight while `X` still holds Winner SRAM. |
| `44` | `Y0` advances (`S2_lo`). `Core 1` issues `JOIN` (`expected_bytes = 144`), pairing with `X` (`Record 0`) on `44`. | `X`'s `Core 1` SMEM writes become eligible on `45` (`e_join + 1`). |
| `45` | `Y0` advances in tandem dot (`S3_lo`). | `Core 1` grants `X` Beat `0` (`128 B`, `Priority 1`). |
| `46` | `Y0` advances in tandem dot (`S4_lo`). | `Core 1` BF16 TC requests `128 B` refill (`Priority 0`), preempting `X` Beat `1` on `Core 1`. |
| `47` | `Y0` enters upper K64 stage (`S0_hi`). | `Core 1` grants `X` Beat `1` (`16 B`, `e_last_wr = 47`), finishing all writes for `X`. |
| `48` | `Y0` advances (`S1_hi`). | Winner SRAM releases (`47 + 1 = 48`) for `Y`. `X` settles `Core 1`'s CTA barrier and retires `Record 0` (reusable on `49`). |
| `49–53` | `Y0` traverses `S2_hi..S4_hi` (`49–51`) and reducer stages `R0..R1` (`52–53`). | — |
| `54–55` | On `54` (`42 + 12`), `Y0` enqueues into Score FIFO; on `55`, `Y0` enters Winner SRAM with zero wait. | — |

Had `Core 1`'s `JOIN` arrived past edge `54`, `Y`'s batches would still score and buffer safely inside the `16`-entry Score FIFO until `e_last_wr + 1` freed Winner SRAM.

**Example 2: Score FIFO credit stall under adversarial heap sifts.** Consider `BLOCK_MAX` with `R = 1, H = 1, B = 1, K = 16`, starting Tile `1` (`Bank 1`, `128` candidates labeled `0..127` below) after Tile `0` has already filled `count[0] = 16` and drained completely, so before edge `0` the `12`-stage dot+reducer pipeline (`e → e+12`) and `16`-entry Score FIFO are empty (`free_entries = 16`, `batches_in_flight = 0`, credits `= 16`). Let Tile `1` carry strictly increasing finite scores above `min_score[0]`, forcing every batch `b` through a full `1 + log2(16) = 5`-cycle root-replacement sift-down that pops the Score FIFO head on its 5th cycle:

| Edge | Dot issue and pipeline enqueue | Top-K heap activity | Score FIFO after edge | In flight after edge | Credits for next edge |
| --- | --- | --- | --- | ---: | ---: |
| `0–11` | Issue `0–11` (`1` batch/edge). | Idle (FIFO empty). | Empty (`free = 16`) | `12` (`0..11`) | `4` |
| `12` | Issue `12`. Enqueue `0`. | Idle (`0` visible at head after `12`). | `0` (`free = 15`) | `12` (`1..12`) | `3` |
| `13–15` | Issue `13–15`. Enqueue `1–3`. | Sift `0` (cycles `1–3` of `5`). | `0..3` (`free = 12`) | `12` (`4..15`) | `0` |
| `16` | Stall (no credit). Enqueue `4`. | Sift `0` (cycle `4` of `5`). | `0..4` (`free = 11`) | `11` (`5..15`) | `0` |
| `17` | Stall (no credit). Enqueue `5`. | Sift `0` completes (cycle `5`); **pop `0`**. | `1..5` (`free = 11`) | `10` (`6..15`) | `1` |
| `18` | **Issue `16`** (with `0`'s credit). Enqueue `6`. | Sift `1` (cycle `1` of `5`). | `1..6` (`free = 10`) | `10` (`7..16`) | `0` |
| `19–21` | Stall. Enqueue `7–9`. | Sift `1` (cycles `2–4` of `5`). | `1..9` (`free = 7`) | `7` (`10..16`) | `0` |
| `22` | Stall. Enqueue `10`. | Sift `1` completes (cycle `5`); **pop `1`**. | `2..10` (`free = 7`) | `6` (`11..16`) | `1` |
| `23` | **Issue `17`** (with `1`'s credit). Enqueue `11`. | Sift `2` (cycle `1` of `5`). | `2..11` (`free = 6`) | `6` (`12..17`) | `0` |
| `24–26` | Stall. Enqueue `12–14`. | Sift `2` (cycles `2–4` of `5`). | `2..14` (`free = 3`) | `3` (`15..17`) | `0` |
| `27` | Stall. Enqueue `15`. | Sift `2` completes (cycle `5`); **pop `2`**. | `3..15` (`free = 3`) | `2` (`16, 17`) | `1` |
| `28` | **Issue `18`** (with `2`'s credit). No enqueue (`16` stalled). | Sift `3` (cycle `1` of `5`). | `3..15` (`free = 3`) | `3` (`16..18`) | `0` |
| `29` | Stall. No enqueue (`17` stalled). | Sift `3` (cycle `2` of `5`). | `3..15` (`free = 3`) | `3` (`16..18`) | `0` |
| `30` | Stall. Enqueue `16` (`18 + 12`). | Sift `3` (cycle `3` of `5`). | `3..16` (`free = 2`) | `2` (`17, 18`) | `0` |
| `31–32` | Stall. No enqueue. | Sift `3` finishes on `32`; **pop `3`**. | `4..16` (`free = 3`) | `2` (`17, 18`) | `1` |
| `33` | **Issue `19`** (with `3`'s credit). | Sift `4` (cycle `1` of `5`). | `4..16` (`free = 3`) | `3` (`17..19`) | `0` |

For every `m ≥ 0`, batch `m` pops on edge `17 + 5m` and authorizes batch `16 + m` on `18 + 5m`, matching the 1-batch-per-5-cycles adversarial sift rate while `occupied + in_flight ≤ 16` prevents any stall or drop inside the non-stalling dot and reducer stages. The identical `free_entries − batches_in_flight ≥ 1` rule governs `SELECT_ONLY` (`1`-stage SRAM read, `in_flight ≤ 1`).

## 3. RTL acceptance

Run all RTL lint, simulation, and kernel-replay acceptance checks exclusively on the RTX 5080 RTL host. Record GMEM burst latency, `lmem_dma_arb` per-client grants on both cores, Score FIFO occupancy, cycles stalled on credits or Winner SRAM, and end-to-end command cycles from `SUBMIT` acceptance through per-core barrier delivery.

1. **Verify tandem arithmetic and dual reduction modes.** Compare the 32-lane tandem `D = 128` pipeline bit-for-bit against Allegro-Lite's two-pass `blackwell_fp4_dot` overwrite-then-accumulate reference and golden `BLOCK_MAX` / `WEIGHTED_RELU` models across unequal K32 UE8M0 scales (`0x00` subnormal, normal, `0xFF` `NaN`), E2M1 zeros/extremes, `−0.0f`, `±Inf`, and `NaN` weights/scores. Sweep all legal powers of two (`B = 1..128` for `BLOCK_MAX`; `H = 1..64` and `R ∈ {1, 2, 4}` with `R × H ≤ 256` for `WEIGHTED_RELU`), row-varying `visible_count[r]` causal truncation (`0`, partial `< num_candidates`, and `== num_candidates`), and both `SCORE_ONLY` and `SELECT_ONLY` paths (including `64 B` row-stride alignment when `R > 1`). Verify that `visible_count[r] > num_candidates` or non-zero inactive `visible_count[r]` (`r ≥ R`) is rejected with `UINT32_MAX` and performs no operand access, and check that row `r`'s FP32 score in `WEIGHTED_RELU` is invariant across `R ∈ {1, 2, 4}`.
2. **Verify streaming Top-K, tie-breaking and ascending-ID drain.** Exercise `R × K ≤ 2,048` across all three Winner SRAM partitionings (`4 × 512`, `2 × 1,024`, `1 × 2,048`), `K > visible_count[r]` `−1` (`0xFFFFFFFF`) padding, `−0.0f` vs. `+0.0f` equivalence, `NaN` ranked below `−Inf`, and all-tied inputs verifying recency selection of the largest `cand_id` followed by ascending-ID SMEM output order. Run the strictly increasing adversarial score stream from [section 2.5](#issue-traces) to verify `free_entries − batches_in_flight ≥ 1` credit stalling, zero pipeline drops, and exact `e+1` issue resumption upon FIFO head pop.
3. **Stress cluster and core memory arbitration.** Drive concurrent `Core 0` and `Core 1` BF16 `M32N64K16` MMAs, DXA global-to-SMEM panel copies, and Cluster Indexer SMEM result writebacks (unicast and broadcast) under randomized L2 read delays. Verify `lmem_dma_arb` strict `TC (0) > Indexer (1) > DXA (2)` priority with zero BF16 dot bubbles whenever TC operand panels are producer-ready, exact per-word byte enables on partial `128 B` indexer beats, and registered `≥ e+1` reuse of `Q` SRAM, `Bank 0`/`Bank 1`, and Winner SRAM.
4. **Check dual-core broadcast rendezvous and cross-group `P3` overlap.** Test `SUBMIT`-before-`JOIN` and `JOIN`-before-`SUBMIT` from both cores, reproducing Example 1 where delayed `JOIN` on `Core 1` holds Winner SRAM while younger command `Y` prefetches `Q`/`Bank 1` and begins dot issue. Inject `malformed SUBMIT + valid JOIN`, `valid SUBMIT + malformed JOIN`, and `valid SUBMIT + expected_bytes-mismatched JOIN`, verifying `UINT32_MAX` rejection where applicable, zero wild SMEM writes, consumed `join_fifo` entries, and deadlock-free in-order barrier settlement on both cores. Verify independent `andante_busy[1:0]` CTA retirement and confirm that a 5th `SUBMIT` stalling on a full `4`-record queue never blocks BF16 MMA issue, TMEM windows, DXA, or ALU execution on other warps of that core.
5. **End-to-end two-core sparse attention replay.** Execute paired `Allegro-Lite` vs. `Andante` `P1`, `P2`, and `P3` replays on MiniMax M3 MSA (`B = 128, K = 16`, GQA broadcast across `Core 0` and `Core 1`) and reduced DeepSeek CSA (`R = 4, H = 64, B = 1, K = 512`) fixtures on the two-core Vortex cluster. Verify bit-identical selected candidate IDs, bit-identical BF16 attention outputs, expected SMEM write byte counts, and measured cross-group overlap intervals between Cluster Indexer `SCORE_SELECT` execution and two-core BF16 Tensor Core attention.
