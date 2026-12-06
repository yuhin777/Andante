# RTX 5090 Cluster Andante Engine (CAE) on GB202 / SM120

This proposal defines a **GPC-shared Cluster Andante Engine (CAE)** architecture extension for the **NVIDIA GeForce RTX 5090 (GB202, compute capability 12.0 / SM120)**. The design instantiates **11 active CAEs** across the 11 enabled Graphics Processing Clusters of the RTX 5090 (**12 physical CAEs** on the unharvested 192-SM GB202 die), each integrating a **dual-mode foldable MXFP4/FP8 dot-and-reduction array**, a **two-stage mathematically lossless FP32 streaming Top-K engine**, and a **deduplicating, page-aware Sparse Gather-DMA**, supported chip-wide by **L2 elastic wave-front multicast**, **three-class L2 anti-pollution quotas**, and **16-channel GDDR7 three-tier QoS with closed-loop backpressure**. Unlike the Level 3 two-core RV32F Vortex cluster indexer ([`doc/andante/proposal.md`](../andante/proposal.md)), this Level 2 GPU architecture publishes ordered logical indices to device-memory result rings across kernel boundaries, preserves native SM120 CTA semantics without multi-CTA DSMEM or `tcgen05`, and co-schedules coarse Two-Batch Overlap (TBO) halves into O-Proj and MoE layers. See the companion [PTX and descriptor specification](supported_instructions.md) for instruction encodings, 64-byte descriptors, and kernel skeletons. All timing budgets, speedup ceilings, and TSMC 4NP PPA figures below are **analytical bounds or first-order engineering predictions** pending Level 2 FlashGPU-Sim replay ([E4–E8](../../experiments/README.md#level-2-evaluate-andante-on-an-rtx-5080-calibrated-sm120-model)) and Level 3 RTL synthesis on the RTX 5080 host ([E13](../../experiments/level3-rtl/e13-ppa/README.md)).

## 1. Target Silicon Baseline, Workloads, and Speedup Ceiling

### 1.1 GB202 / GeForce RTX 5090 (SM120) hardware and simulator baseline

The GeForce RTX 5090 is built on a harvested **GB202** die fabricated on TSMC 4NP (~750 mm², published range 744–761 mm², 92.2 billion transistors, 575 W TGP). The full GB202 silicon comprises 12 GPCs × 8 TPCs × 2 SMs = 192 SMs and 128 MiB L2; the RTX 5090 enables **170 SMs** (11 active GPCs, 85 active TPCs), **96 MiB L2**, and **32 GB GDDR7** across a 512-bit interface. All Level 2 simulation parameters below align with the checked-in [RTX 5090 model](../../model/rtx5090/README.md) and [`gpgpusim.config`](../../model/rtx5090/gpgpusim.config).

| Domain | Hardware specification (GB202 / RTX 5090) | Level 2 SM120 simulator baseline (`sparse-5090` / `nominal`) |
| --- | --- | --- |
| Die & SM hierarchy | 11 active GPCs, 85 active TPCs, **170 SMs** (12 GPCs / 192 SMs on full GB202); 21,760 CUDA cores; 680 5th-gen Tensor Cores | `170` one-SM simulator clusters; 4 warp schedulers, 4 Tensor Cores, 48 warps (1,536 threads), 24 CTAs, 65,536 32-bit registers (256 KiB RF) per SM |
| Clock profiles | 2,407 MHz reference boost; board-dependent locked/unlocked clocks; 28 Gbit/s/pin GDDR7 | `sparse-5090`: **2,895 / 2,895 / 2,317 / 13,801 MHz** (core/fabric/L2/DRAM) with 5,500-cycle launch cost; `nominal`: `2580 / 2580 / 2317 / 14001`; `paper-e3`: `2580 / 2580 / 2580 / 14001`; `paper-e5`: `1800 / 1800 / 1800 / 14001` |
| On-chip SMEM / L1 | 128 KiB unified L1/SMEM per SM; **99 KiB (`101,376` B) opt-in SMEM/CTA** | `102,400` B SMEM/SM, `49,152` B default/CTA, **`101,376` B** opt-in/CTA, 32 banks, `63 / 64 / 128` B/SM-cycle caps (`23` / `32` cycle scalar / v4 word latency) |
| Shared L2 cache | **96 MiB** unified L2 (128 MiB full die) | 16 channels × 3 slices = **48 slices** (per slice: 256 sets × 64 ways × 128 B = `2 MiB`; 48-slice total = `100,663,296` B / 96 MiB), 256 MSHRs, IPoly hash; `322`-cycle ROP frontend |
| External memory | **32 GB GDDR7**, 512-bit bus, **1,792 GB/s** peak | 16 channels × 32 B atom every 4 DRAM ticks: `1,792.128 GB/s` at 14,001 MHz; **`1,766.528 GB/s`** useful 32 B sector ceiling at 13,801 MHz (`16 × 32 × 13.801 / 4`); `500`-cycle DRAM path delay |
| MXFP4 K64 (`m16n8k64`) | Native block-scaled `OMMA.SF.16864` | Latency `25` cycles, `II = 16` (`17` in integrated preset): `2,048` MACs/SM-cyc = `16` D=128 dots/SM-cyc (**2,720** chip-wide; `1,676.0` TFLOPS @ 2,407 MHz, **`2,015.8` TFLOPS** @ 2,895 MHz) |
| FP8 E4M3 K32 (`m16n8k32`) | Native `QMMA.16832` (FP32 or FP16 accum) | Dispatch `16`, recovery `32`, lat `32`: `512` MACs/SM-cyc FP32-acc = `4` D=128 dots/SM-cyc (**680** chip-wide; **`504.0` TFLOPS** FP32-acc / **`1,007.9` TFLOPS** FP16-acc @ 2,895 MHz) |
| BF16 K16 (`m16n8k16`) | Native `HMMA.16816` (FP32 accum) | Latency `32`, `II = 32`: `256` MACs/SM-cyc (**`252.0` TFLOPS** @ 2,895 MHz; `209.5` TFLOPS @ 2,407 MHz) |

Four SM120 hardware realities govern every downstream microarchitectural decision relative to datacenter SM100/HBM3e proposals:

1. **No TMEM / `tcgen05` and no multi-CTA DSMEM / TMA Multicast (`ClusterShape_1x1x1` on SM120)**: SM120 keeps Tensor Core accumulation in the 65,536-register file (`mma.sync.aligned`) and restricts consumer CTA launches to trivial single-CTA clusters without cross-CTA DSMEM or TMA multicast. Accordingly, CAEs reside in the physical **GPC shared domain** (sharing the GPC MMU/TLB and crossbar ports) **without requiring CUDA cluster launches**. CAEs publish exact Top-K results into **device-memory result rings** that persist across independent kernel boundaries, and Gather-DMA targets the shared **L2 cache by default**.
2. **Hard `101,376` B CTA SMEM ceiling**: The checked-in [FlashInfer CSA attention kernel](../../experiments/level2-sm120/e04-validation/rtx5090/sparse/attention.cu) already consumes **`97,936` B** of dynamic SMEM per CTA (384 threads, 1 CTA/SM, [holdout protocol](../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-holdout/protocol.md)), leaving only `3,440` B before the `101,376` B opt-in ceiling. Optional CTA-local SMEM Gather-DMA therefore **cannot add** dual panels on top; it is permitted only when a co-designed kernel explicitly replaces its own staging buffers.
3. **32 GB GDDR7 capacity and 96 MiB L2 footprint pressure**: At `132 B/key` (128 B FP8 + 4 B scale), a 128K DSA prefix `K_idx` stream occupies `16.50 MiB` (17.2% of L2), whereas a **512K DSA** prefix expands to **`66.00 MiB` (68.8% of the entire 96 MiB L2)**. Unbounded streaming scans would evict foreground weights and confirmed KV unless fenced by L2 wave-front multicast and strict L2 stream quotas. Furthermore, the 32 GB board memory limits single-GPU MoE TBO experiments to single-layer or quantized fixtures (a full 256-routed + 1-shared expert DeepSeek-V3.2 layer in FP8 requires ~11.32 GB of weights).
4. **Single-GPU GDDR7 MoE roofline ridge point (no NVLink EP All-to-All)**: On a single RTX 5090 under `sparse-5090` (`2,895 MHz`, `1,766.528 GB/s`), the arithmetic-intensity ridge points are **`142.6` FLOPs/B** for BF16 (FP32-accum) and **`285.3` FLOPs/B** for FP8 (FP32-accum). Weight-bound SwiGLU MoE GEMMs only cross into the compute-bound regime above **~143 tokens/expert** (FP8 weights + FP8 compute). Single-card MoE TBO therefore requires coarse microbatches (`2,048–4,096` tokens) so that expert batches stay compute-dense, whereas multi-GPU Expert Parallelism (EP) additionally exposes `Dispatch` and `Combine` All-to-All communication windows.

### 1.2 Target regime, lossless semantic baseline, and workload coverage

Andante prioritizes **long-context Prefill (`128K–512K`) and Chunked Prefill / PD-mixed batches**, while accelerating **long-context Decode (`Batch = 1` and small-batch)** on the exact same silicon:

- **Primary regime (Prefill & PD-mixed)**: Dense attention and FFN/MoE phases provide a large compute-bound foreground window that hides background Indexer scoring, streaming Top-K, and KV prefetching.
- **Secondary regime (Decode)**: Small-batch Decode is GDDR7-bandwidth-bound; forcing aggressive overlap against foreground KV/weight reads causes memory contention. Decode therefore disables cross-microbatch MoE overlap when saturated and captures speedup from **Key-unrolled 100%-utilization array folding**, **Tier-2 zero-materialization Top-K**, and **backpressure-throttled Gather**.
- **Strict mathematical equivalence (`Exact Top-K`)**: Hardware enforces a zero-drop invariant so selected logical IDs and tie breaks are bit-identical to a pinned FP32 reference. Orthogonal software approximations (such as cross-layer index reuse) may be layered by software without baking lossy heuristics into silicon.

| Workload | Precision & key layout | Group shape & visibility | Tie rule & winner semantics | Repo contract / stress role |
| --- | --- | --- | --- | --- |
| **DeepSeek-V3.2 DSA** | FP8 E4M3 (`128 B/vec + 4 B` FP32 key scale; folded Q/norm weights); `QH=64, KH=1, D=128` | `B=1, R<=16` (`B_q=16` fast path, `B_q=8` fallback), `K=2,048`; `V = min(N, q+1)` | Larger logical ID wins ties; ascending `int32` IDs (`-1` pad); 1 ID = 1 MLA entry (`576 B` FP8 / `1,152 B` BF16) | Primary token-level stress test for GDDR7 scan traffic, Top-K `K=2,048`, Gather dedup, and MoE TBO |
| **DeepSeek-V4-Flash CSA** | MXFP4 (`64 B` E2M1 `+ 4 B` UE8M0 scale, `4 B` FP32 head weight); `QH=64, KH=1, D=128` | `B=1, R<=16, K=512`; `V = min(N, floor((q+1)/4))` | Larger logical ID wins ties; exact 8-tile × 4-lane `ordered_head_scores` FP32 tree; `37,376 B` physical pages (`64×576 B + 64×8 B`) + `128`-tok local pool | Primary Level 1/2 repo fixture ([`reference.py`](../../experiments/level1-rtx5090/shared-baseline/reference.py) · [`batch.py`](../../experiments/level1-rtx5090/shared-baseline/batch.py)) |
| **MiniMax M3 MSA** | CAE hardware: MXFP4 (`64 B` E2M1 `+ 4 B` UE8M0`), `H=1, D=128`; Level 1 SW control: NVFP4 (`hkv=4`) | `B=128, R<=32, K=15` historical (+1 forced local); `V = floor(q/128)` | `BLOCK_MAX` (`SMALLER_ID` tie rule, `maxNum` over 128 keys); SW control checks tie-agnostic top-15 multiset | Supplementary 128-token block control ([`measure.py`](../../experiments/level1-rtx5090/control-minimax-msa/measure.py) · [`doc/andante`](../andante/proposal.md)) |
| **Qwen QSA / SALE / CSA2** | External FP32 scores (`SELECT_ONLY`, `K<=4,096` at `B_q=4`) or threshold masks (`MASK_ONLY`) | `R<=16` (`SELECT_ONLY` at `K<=2,048`); `R<=4` (`K=4,096` or `MASK_ONLY`); `V` per-row | Configurable `tie_rule`; bitmask word `(score >= thresh)` (NaN clears bit) | Generalized coverage across [repo workloads](../workloads.md) |

### 1.3 Analytical Amdahl speedup ceiling model

Decompose a single sparse-attention transformer layer's unsplit serial execution time into dense prologue projections ($T_{\text{proj}}$), Indexer scoring ($T_{\text{idx}}$), Top-K selection and logits materialization ($T_{\text{topk}}$), and foreground compute ($T_{\text{fg}} = T_{\text{attn}} + T_{\text{moe}}$, covering Core Attention, O-Proj, and FFN/MoE):

$$T_{\text{serial}} = T_{\text{proj}} + T_{\text{idx}} + T_{\text{topk}} + T_{\text{fg}}$$

With hardware streaming Top-K eliminating logits materialization ($T_{\text{topk}} \to \epsilon_{\text{tail}} \ll T_{\text{idx}}$) and CAE scanning overlapped against foreground execution under concurrent memory-contention factor $\beta \ge 0$:

$$T_{\text{ovl}} \approx T_{\text{proj}} + \max\big((1 + \beta)\,T_{\text{fg}},\; T_{\text{cae}}\big) + \epsilon_{\text{fill/drain}}$$

Three architectural conclusions follow directly from these analytical bounds:

1. **Top-K-only hardware hits a hard Amdahl wall**: Even infinitely fast selection caps speedup at $1 / (1 - f_{\text{topk}})$ (typically $\le 1.18\times$ when $f_{\text{topk}} \approx 15\%$) because the $O(N)$ Indexer scan remains exposed on the critical path.
2. **Attention-only overlap exposes a CAE tail on 128K DSA**: On RTX 5090 at `2,895 MHz` (`sparse-5090`), 11 CAEs scan a 2,048-token TBO half at 128K DSA in `8.43 ms` ideal time, whereas ideal absorbed BF16 Core Attention takes only `4.64 ms` (`1.82×` longer than Attention alone). Overlapping only with Attention leaves `~3.8 ms` of Indexer latency exposed.
3. **Extending overlap through O-Proj and MoE closes the window**: Adding O-Proj and a 256-expert SwiGLU MoE layer expands the ideal foreground window at 128K DSA to `11.04 ms` (`4.64 ms` Attn + `6.41 ms` FP8 weight-stream / `4.18 ms` FP8 compute), comfortably covering the `8.43 ms` CAE scan (`0.76×` of foreground). Keeping $\beta$ small via L2 wave-front multicast and GDDR7 QoS unlocks the $1 / (1 - f_{\text{idx+topk}})$ regime (projected analytical ceiling of `~1.7×–2.1×` at 128K–512K when foreground and prologue fractions allow, subject to Level 2 E5/E6 verification).

## 2. Lossless Async Decoupling and Outer-Coarse / Inner-Fine TBO

### 2.1 Breaking causal deadlock: dense prologue and decoupled execution

Executing Indexer, Attention, and MoE tile-by-tile within one chunk stalls on causal dependencies: later query tiles depend on $K_{\text{idx}}$ and $KV$ vectors produced by earlier tiles of the same chunk. Andante removes intra-chunk causal dependencies in two phases:

1. **Stage A (Dense Prologue)**: Compute `QKV` and `Q_idx / K_idx` linear projections for the whole chunk (or coarse half) on SM Tensor Cores, appending $K_{\text{idx}}$ and $KV$ to their caches. In E5/E6, the producer may emit separate **index ready** and **attention ready** fences matching [`prep.py`](../../experiments/level1-rtx5090/shared-baseline/prep.py), while the unsplit preparation path serves as the conservative baseline.
2. **Stage B (Decoupled Execution)**: Once chunk/half $K_{\text{idx}}$ and $KV$ are visible, query tiles have zero mutual data dependencies across Sparse Attention, O-Proj, and token-wise FFN/MoE. To mitigate causal-length skew on fresh prefills ($N_{\text{prefix}} \approx 0$), the dispatcher either pairs short-prefix and long-prefix tiles symmetrically or uses work-equalized group widths ($B_t \times L_t \approx \text{const}$).

### 2.2 Three-tier lossless overlap hierarchy

| Tier | Overlapped work | Mechanism | Applicability | Exactness guarantee |
| --- | --- | --- | --- | --- |
| **Tier 1 · Macro TBO / Ping-Pong** | Group/half $B_1$ `Indexer + Top-K (+ Gather)` behind $B_0$ `Attn + O-Proj + MoE` | Coarse two-half cross-layer interleaving (Prefill / PD-mixed) or multi-group ring pipelining | Prefill, Chunked Prefill, large-batch PD-mixed | **Lossless** (causal & request-disjoint) |
| **Tier 2 · Micro Zero-Materialization** | Hardware streaming Top-K behind CAE prefix scoring | Direct Score FIFO feed (`score_fp32, token_id`); zero GDDR7 logits writes (saves **1 GiB** per 2K DSA half @ 128K) | **All regimes** (including `Batch = 1` Decode) | **Lossless** (zero-drop invariant) |
| **Tier 3 · Confidence L2 Prefetch** | High-confidence KV reads behind final 30% of prefix scan | At `prefetch_watermark` (70%), emit strictly-above-cutoff IDs at `P2` scavenger QoS to **L2 only** | Long-context Prefill tail, uncontended Decode | **Lossless** (never computes speculative Attention) |

Tier 3 deliberately **never speculates on Tensor Core Attention**. Dropping a mis-predicted token from Online Softmax after partial accumulation would require non-trivial log-sum-exp rollback, whereas L2-only prefetch is idempotent: confirmed hits read from 96 MiB L2 at multi-TB/s on-chip bandwidth, and displaced misses are silently discarded under Class-1 evict-on-read quotas.

### 2.3 Outer-coarse / inner-fine Two-Batch Overlap (TBO) into MoE

Splitting a 4,096-token chunk into 32 fine 128-token tiles and running `Attn → MoE` per tile would shatter expert batch sizes below the RTX 5090 `~143` tokens/expert GDDR7 ridge point, turning compute-bound MoE GEMMs into weight-bandwidth-bound stalls. Andante instead adopts an **outer-coarse / inner-fine** decomposition:

- **Outer macro schedule (SM & MoE level)**: Partition the chunk into **two coarse halves** $B_0$ (tokens `0..2047`) and $B_1$ (tokens `2048..4095`). MoE routing and Grouped GEMMs run at full 2,048-token batch granularity.
- **Cross-layer causal lookahead (deadlock-free and exact)**: Because every token in $B_0$ strictly precedes every token in $B_1$ in sequence order, $B_0$ entering Layer $l+1$ depends **only** on $B_0$'s Layer-$l$ MoE output and history $\le B_0$ — it has zero dependence on $B_1$'s Layer-$l$ MoE output. Thus, $B_0$ advances into Layer $l+1$ projections and CAE indexing while SMs execute $B_1$'s Layer-$l$ Attention and MoE; by the time $B_1$ reaches Layer $l+1$, $K_{\text{idx}}^{(l+1)}[B_0]$ and $KV^{(l+1)}[B_0]$ are already visible.
- **Inner fine schedule & Device Result Ring**: Internally, CAEs still stream $B_q = 16$ queries per tile (locking per-CAE SRAM below 1 MiB) and publish winners into a device-memory result ring. Two ring geometries prevent deadlock:
  - *Attention-only ring (`4 × G` rows)*: At `G = 128` rows, `4 × 128 × (4 + 4×512) = 1.00 MiB` (`1,026 KiB` CSA) or `4 × 128 × (4 + 4×2,048) = 4.00 MiB` (`4,098 KiB` DSA) before alignment. Attention **must start on the first ready group** (`group 0`) rather than waiting for all groups of a half; waiting on all 16 groups with a 4-slot ring deadlocks at slot 4.
  - *Full-half MoE TBO double buffer (`2 × 2,048` rows)*: Allocating complete index buffers for both halves (`2 × 2,048 × (4 + 4×2,048) = 32.02 MiB` DSA; `8.02 MiB` CSA — `< 0.1%` of 32 GB GDDR7) lets all 128-row tiles of $B_1$ finish CAE indexing across `MoE_A` without blocking on consumer ring reclamation.

```mermaid
sequenceDiagram
    participant SM as SMs (Prologue / Attn / MoE)
    participant Ring as Device Result Ring
    participant CAE as 11 GPC-Shared CAEs
    Note over SM,CAE: Layer l — Stage A Dense Prologue (B0 & B1 QKV + K_idx)
    SM->>CAE: index_ready(l, B0) + async.launch
    CAE-->>Ring: Publish B0(l) exact IDs
    par Layer l Same-Layer Overlap
        SM->>SM: Attn(B0,l) -> O-Proj -> MoE(B0,l)
    and
        SM->>CAE: index_ready(l, B1) + async.launch
        CAE-->>Ring: Publish B1(l) exact IDs
    end
    Note over SM,CAE: Causal property — B0(l+1) depends only on B0(l), not B1(l)
    par Cross-Layer Overlap (l+1 B0 behind l B1)
        SM->>SM: Attn(B1,l) -> O-Proj -> MoE(B1,l)
    and
        SM->>SM: Prologue(B0, l+1) across SMs
        SM->>CAE: index_ready(l+1, B0) + async.launch
        CAE-->>Ring: Publish B0(l+1) exact IDs
    end
```

**TBO guardrails**: Disable cross-half MoE overlap if batch-level expert capacity dropping, Top-K routing tie-breakers across the 4K chunk, or multi-GPU collective ordering would cause split halves to diverge from unsplit execution. For single-RTX-5090 evaluation, charge zero EP All-to-All credit and compare strictly against unsplit `B1` through the final layer residual.

## 3. On-Chip Microarchitectural Placement on GB202

### 3.1 Three-way placement comparison

| Dimension | Route A: SM Tensor Core + Top-K Coprocessor | **Selected: GPC-Shared CAE (1 / GPC)** | Route B: Near-L2 / Memory Partition |
| --- | --- | --- | --- |
| Physical placement | Inside SM next to SFU/TMA | **GPC shared domain (peer to GPC MMU/TLB)** | Next to 48 L2 subpartitions / GDDR7 controllers |
| SM Tensor Core freedom | Low (Indexer contends with Attn/MoE) | **High (100% SM RF/TC dedicated to foreground)** | High (100% SM dedicated to foreground) |
| Global Top-K merge | Easy (local loop) | **Easy (single owner scans full prefix; zero cross-slice merge)** | Very hard (IPoly-hashed L2 forces 48-way global Top-K merge) |
| Paged KV / virtual addressing | Native (SM MMU/TLB) | **Native (reuses GPC MMU/TLB)** | Hard (L2 sees physical addresses; requires HW page-table walker) |
| Crossbar `K_idx` traffic | High (unicast per SM) | **Low-Moderate (~1.05×–1.15× via L2 wave-front multicast)** | Lowest (`N -> K` reduction at L2) |
| Yield harvesting & MIG | Clean | **Clean (1 CAE per active GPC: 11 active / 12 die)** | Complex shared cross-tenant L2 state |

Putting one CAE in each physical GPC solves both problems that cripple Near-L2 on GB202: (1) GB202's 16-channel × 3-slice IPoly hash scatters sequential tokens across **48 L2 subpartitions**, which would force a 48-way global Top-K merge network under Near-L2, whereas a GPC-shared CAE owns the entire prefix scan of a tile locally; and (2) Paged KV / `K_idx` block tables live in virtual address space, which the GPC MMU/TLB translates natively without duplicating page-table walkers at every memory controller.

### 3.2 Chip-wide GB202 / RTX 5090 topology

```mermaid
flowchart LR
    Disp["Device Work-Stealing Tile Dispatcher"] -->|"1 tile/cycle"| CAE["11 Active GPC-Shared CAEs (12 Physical on GB202)"]
    SM["170 SMs (11 Active GPCs, 4 TCs/SM)"] -->|"Dense QKV + K_idx, Ring Release"| L2["Shared 96 MiB L2 (16 ch x 3 slices, 3-Class Quota)"]
    SM -->|"andante.idx / gather / wave"| Disp
    CAE <-->|"Q_idx, K_idx Multicast, Gather Reads"| MMU["GPC MMU / TLB + Crossbar"]
    MMU <-->|"Elastic Wave-Front Multicast"| L2
    CAE -->|"Exact Ordered IDs"| Ring["Device-Memory Result Ring (32 B sectors)"]
    Ring -->|"Acquire Ticket / Barrier"| SM
    L2 <-->|"3-Tier DRR QoS + 2-bit Backpressure"| DRAM["16-Channel GDDR7 (1,766.5 GB/s useful)"]
    DRAM -.->|"2-bit Saturation Signal"| CAE
```

To keep software completely independent of physical GPC harvesting, a **device tile dispatcher** routes any ready query tile to any idle CAE at up to 1 tile/cycle (no multi-CTA CUDA cluster launch required). Level 2 E7 sweeps compare **11 GPC-shared CAEs** (primary physical GB202 topology) against **17 logical 10-SM CAEs** and **22 half-GPC CAEs** (2 per GPC; 24 on full GB202 = exact 8 SMs/CAE) at matched chip-wide arithmetic throughput.

### 3.3 K64 resource reallocation and analytical timing balance

On GB202, one full 16-SM GPC owns `16 × 16 = 256` D=128 MXFP4 dots/cycle (`32,768` FP4 MACs/cycle). Reallocating per-SM `m16n8k64` hardware into 12 GPC-shared CAEs yields **`256` D=128 MXFP4 dots/cycle per CAE** (`3,072` chip-wide across 12 physical GPCs = 100.0% of 192 SMs). On the harvested 170-SM RTX 5090 (11 active GPCs, 6 harvested SMs), 11 full CAEs supply `2,816` D=128 MXFP4 dots/cycle (+3.5%), or power-gating six 16-lane slices in the partially harvested GPC matches **`2,720`** (100.0% exact match to 170 SMs' K64 budget). Dual-mode reconfiguration enables **64 D=128 FP8 E4M3 dots/cycle per CAE** (`8,192` FP8 MACs/CAE → **`704` D=128 FP8 dots/cycle** across 11 CAEs = `90,112` FP8 MACs, **51.8%** of RTX 5090 dense FP8-FP16acc or **103.5%** of FP8-FP32acc).

**E6 Resource Accounting Rule**: Following [`experiments/README.md`](../../experiments/README.md#e6-attribute-gains-to-scoring-selection-and-overlap), P1–P3 configs that remove SM K64 MXFP4 must recompile or charge replacement paths for every other K64 user (including FP4 MoE GEMMs). Moreover, FP8 datapath muxing, 64-head epilogue reduction trees, Q/Top-K SRAM, Gather-DMA, and L2 multicast directory state represent **net positive silicon area** that must be explicitly priced in E6/E13 rather than assumed area-neutral from arithmetic equivalence.

| Workload (RTX 5090 `sparse-5090` @ 2,895 MHz) | 11-CAE ideal scan | Ideal SM BF16 Attn | Ideal Attn + O-Proj + MoE | Unshared `K_idx` BW (11 CAEs, `B_q=16`) | L2-multicast `K_idx` BW (~1.1×) |
| --- | --- | --- | --- | --- | --- |
| **CSA 128K** (`1,024` q, `32,768` keys, MXFP4) | **263.4 µs** (`762,601` cyc) | 340.9 µs (`0.77×`) | — (Attn alone suffices) | 541.4 GB/s (`49.2` GB/s/CAE) | **~54.1 GB/s** |
| **CSA 512K** (`1,024` q, `131,072` keys, MXFP4) | **1,053.7 µs** (`3,050,403` cyc) | 340.9 µs (`3.09×`) | Requires MoE / cross-layer TBO | 541.4 GB/s (`49.2` GB/s/CAE) | **~54.1 GB/s** |
| **DSA 128K** (`2,048` q TBO half, `131,072` keys, FP8) | **8.43 ms** (`24,403,224` cyc) | 4.64 ms (abs, `1.82×`) | **11.04 ms** (`0.76×` — fits!) | 262.7 GB/s (`23.9` GB/s/CAE) | **~26.3 GB/s** |
| **DSA 512K** (`2,048` q TBO half, `524,288` keys, FP8) | **33.72 ms** (`97,612,894` cyc) | 4.64 ms (abs, `7.27×`) | 11.04 ms (`3.05×` — scan-bound) | 262.7 GB/s (`23.9` GB/s/CAE) | **~26.3 GB/s** |

## 4. Internal Microarchitecture of One CAE

Each CAE instantiates three pipelined engines sized for $B_q = 16$ concurrent queries (folding to $B_q = 8$ for stall-free adversarial `K = 2,048` DSA, $B_q = 4$ for stall-free `K = 4,096`, and across Keys at $B_q = 1$ Decode):

```mermaid
flowchart LR
    L2In["L2 Multicast / Crossbar (2 x 32 B/cyc endpoints)"] --> KWin["Rolling Key Window (48 KiB, 8 slots x 32 Keys, 256 tags)"]
    L2In --> QSRAM["Double-Buffered 32-Bank Q-SRAM (288 KiB, 2,304 B/cyc)"]
    QSRAM & KWin --> Dot["Engine 1: Dual-Mode Foldable Dot Array (256 FP4 / 64 FP8 D=128) + ReLU/Weight Tree"]
    Dot -->|"score_fp32, token_id"| FIFO["Credit Score FIFO (4 KiB, 32 batches)"]
    FIFO --> Gate["Engine 2a: Zoomed 256-Bin Gate (8 KiB) + tau_safe"]
    Gate -->|"score >= tau_safe"| Pool["Engine 2b: 64-Bank Unified Top-K SRAM (512 KiB) + 4-Pass 8-Bit Radix (32 KiB)"]
    Pool -->|"Publish 32 B sectors"| Ring["Device Result Ring"]
    Pool -->|"70% Watermark (Tier 3) & Confirmed IDs"| DMA["Engine 3: Dedup Hash (48 KiB) + 128-Entry Page Coalescer (16 KiB)"]
    DMA <-->|"P0 Confirmed / P2 Speculative"| MMU["GPC MMU / TLB -> L2 / Optional SMEM"]
```

### 4.1 Engine 1: Dual-mode foldable dot array, Q-SRAM banking, and numerical contract

- **Zero-conflict 32-bank double-buffered Q-SRAM (`288 KiB`)**: Organized as two `144 KiB` ping-pong buffers, each built from 32 single-port banks × 64 words × 72 B/word (`2,304 B/cycle` aggregate read bandwidth). Each 72 B word stores one CSA vector (`64 B` E2M1 `+ 4 B` UE8M0 `+ 4 B` FP32 weight); each FP8 DSA vector (`128 B` E4M3 `+ 4 B` FP32 weight = `132 B`) occupies an aligned even/odd bank pair `(2p, 2p+1)` (`144 B` allocated).
  - **CSA mapping**: `bank(q, h) = (2q + h) mod 32`. In **Prefill (`B_q = 16, H = 64`)**, hold **8 consecutive Keys** (`8 × 68 B = 544 B`) in Key broadcast registers; cycle `c ∈ [0, 32)` reads heads `2c` and `2c+1` for all 16 queries (`32` distinct banks, zero conflicts) → `8 × 32 = 256` D=128 MXFP4 dots/cycle (`32` cycles/group = `4` cycles/Key). In **Decode (`B_q = 1, H = 64`)**, read 32 heads of query 0 per cycle (`c = 0..1`, `32` distinct banks) broadcast across 8 Key slices → **`256` D=128 dots/cycle (100% MAC utilization at `Batch = 1`)**, finishing 8 Keys in 2 cycles (`4` Keys/cycle, L2/GDDR7-paced).
  - **DSA mapping**: `pair(q, h) = (q + h) mod 16`. In **Prefill (`B_q = 16, H = 64`)**, hold **4 consecutive Keys** (`4 × 132 B = 528 B`); cycle `c ∈ [0, 64)` reads head `c` for all 16 queries (`16` distinct bank pairs = 32 banks, `2,112` useful B/cycle) → `4 × 16 = 64` D=128 FP8 dots/cycle (`64` cycles/group = `16` cycles/Key). In **Decode (`B_q = 1, H = 64`)**, read 16 heads of query 0 per cycle (`c = 0..3`, `16` distinct bank pairs) across 4 Key slices → **`64` D=128 dots/cycle (100% MAC utilization at `Batch = 1`)**, finishing 4 Keys in 4 cycles (`1` Key/cycle).
  - **MSA mapping (`BLOCK_MAX, H = 1, R <= 32, B = 128`)**: Latch up to 32 queries (`2.1 KiB`) once and broadcast 8 consecutive Keys per cycle (`256` dots/cycle, `16` ideal cycles/block, loader-paced), folding `maxNum` in token order.
- **Rolling Key window (`48 KiB`)**: Eight rolling slots × 32 Keys × 132 B (`33 KiB`) plus `15 KiB` elastic multicast ingress FIFO and alternating 8-Key staging registers, backed by 256 outstanding line tags and two 32 B/cycle reply endpoints (`64 B/cycle` peak per CAE, covering both DSA `8.25 B/cyc` and CSA `17.0 B/cyc` Prefill demand). Slot RAM stripes 4 × 32 B banks by `sector mod 4` with next-edge (`e+1`) tag and slot release.
- **Fused epilogue and numerical contract**: Dot results clamp negatives via sign bit (`ReLU`, preserving canonical NaN `0x7FC00000`) and feed mode-selectable FP32 weight-multiply and reduction trees without rounding shortcuts:
  - *CSA (`RELU_WSUM_CSA_ORD`)*: Matches [`reference.py:ordered_head_scores`](../../experiments/level1-rtx5090/shared-baseline/reference.py) bit-for-bit: 8 tiles × 4 lanes × `[even, odd]` pairs using `fma.rn.f32(dot_even, w_even, rn(dot_odd * w_odd))` per pair (`odd` rounded to FP32 before FMA), sequential FP32 tile accumulation per lane (in Decode `c = 0..1`, accumulating tiles `0..3` then `4..7` sequentially every 4 cycles matching `c mod 4`), and the final FP32 tree `(lane0 + lane1) + (lane2 + lane3)`.
  - *DSA (`RELU_WSUM_DSA`)*: Implements the pinned FP32 reduction order matching the software DSA scorer (`SELECT_ONLY` external FP32 mode supports bring-up prior to scorer pinning).
  - *Credit-controlled Score FIFO (`4 KiB`)*: Holds 32 batches × 16 FP32 scalars + tags; reserve credit on final group beat, return credit on `e+1` after dequeue.

### 4.2 Engine 2: Mathematically lossless two-stage FP32 streaming Top-K

To avoid the precision hazards of FP16 truncation and the `[2.0, 32.0)` bucket-collapse failure of coarse 7-bit exponent histograms, Engine 2 operates on exact **8-byte tuples** `(score_fp32: uint32, token_id: uint32)`:

1. **Order-preserving FP32 bijection & NaN handling**: Normalize `-0.0 -> +0.0`. For non-negative FP32 patterns, flip the sign bit (`bits ^ 0x80000000`); for negative patterns, invert all 32 bits (`~bits`). The resulting `uint32` preserves exact IEEE total order. Non-finite scores trigger an immediate configurable trap-and-abort (draining the group for clean software retry) or map below `-Inf`.
2. **Zoomed 256-bin per-row front-end gate (`8 KiB`)**: Each of the 16 active rows has a private 256-entry × 16-bit **saturating counter** histogram (`16 × 256 × 2 B = 8 KiB`, clamped at `0xFFFF` so 512K scans never wrap) and a 32-bit conservative cutoff $\tau_{\text{safe}}$. Pass 0 indexes byte 3 (`[31:24]`); whenever the boundary bin count exceeds $K$ (or saturates), the prefix walker automatically zooms onto byte 2 (`[23:16]`), byte 1 (`[15:8]`), or byte 0 (`[7:0]`) within the boundary prefix, resetting the zoomed-byte counters for newly arriving candidates matching the boundary prefix while already-admitted candidates remain safely in Top-K SRAM. Because at least $K$ seen tokens satisfy $\text{key} \ge \tau_{\text{safe}}$, discarding $< \tau_{\text{safe}}$ while admitting $\ge \tau_{\text{safe}}$ is **100% lossless** and filters >95% of normal long-tail streams before SRAM writeback.
3. **Unified 64-bank candidate SRAM (`512 KiB`) & deterministic 4-pass 8-bit radix compaction (`32 KiB`)**: Organized as 64 single-port banks × 1,024 entries × 8 B = **`512 KiB`** (`4` banks/row at $B_q=16$, `4` tuples/cycle/row), paired with `16 × 4 × 256 × 2 B = 32 KiB` private 4-lane radix counters (supporting up to `65,535` tuples per bin without wrapping):
   - **CSA (`B_q = 16, K = 512`) — Stall-free 3K W/A/B ping-pong**: Uses `16 × 3 × 512 × 8 B = 192 KiB` (`320 KiB` power-gated). Incoming scores stream into `B` while all 16 rows compact `W + A` (`1,024 -> 512`) in parallel via **4 byte-aligned 8-bit radix passes + 1 in-order tie compaction pass**: `5 × (1,024 / 4) = 1,280` scan cycles + `4 × 64` bin-walk cycles (4 bins/cycle) + `40` setup cycles = **`1,576` cycles**, well under the **`2,048`-cycle** 512-Key arrival interval (`0.77×`, **23% slack — stall-free even at 100% adversarial all-equal or monotone-increasing admission**).
   - **DSA (`B_q = 16, K = 2,048`) — Fast-path 2K pool + stall-free `B_q = 8` 3K mode**: Fast path allocates `16 × 4,096 × 8 B = 512 KiB` (`2K`/row), experiencing zero mid-scan compactions under normal >95% filtering; any skewed-score compaction runs across all 16 rows in `5,416` cycles (or 4 shared rows at a time in `21,664` cycles) inside the `32,768`-cycle 2,048-Key window (`0.17× / 0.66×`). Adversarial `K = 2,048` streams automatically fold to `B_q = 8` (`8 × 3 × 2,048 × 8 B = 384 KiB <= 512 KiB`) for guaranteed stall-free 3K ping-pong; dynamic `K = 4,096` similarly folds to `B_q = 4` (`4 × 3 × 4,096 × 8 B = 384 KiB <= 512 KiB`) for stall-free 3K mode.
   - **In-order tie compaction (no final ID sort needed!)**: Traverse `W` then the closed block in ascending `token_id` order. Keep all keys `> cutoff_key`; for keys `== cutoff_key`, skip the first `(total_ties - rem)` ties under `LARGER_ID` preference (DSA/CSA) or keep the first `rem` ties under `SMALLER_ID` preference (MSA). Because destination writes never overtake the read cursor, `W` remains strictly sorted in ascending logical ID order without an extra final sorting pass.

### 4.3 Engine 3: Deduplicating, page-coalescing Sparse Gather-DMA (`64 KiB`)

- **Intra-tile deduplication (`48 KiB` hardware hash table)**: Merges confirmed Top-K indices across the 16 queries of a tile into a `unique_token_id` set (exploiting typical 40%–70% shared anchors/sinks/local tokens) and emits a compact local remap table.
- **Page-aware coalescing (`16 KiB`, 128-entry reorder queue + Block-Table cache)**: Sorts `unique_token_id`s in a 128-entry window by `page_id = token_id / page_size`, amortizing GPC MMU/TLB translations and grouping DRAM row-buffer bursts. For CSA's `37,376` B pages (`PAGE = 64`), slot `u` reads `576` B payload at `base + 576u` and `8` B scales at `base + 36,864 + 8u`.
- **SM120-safe dual delivery modes**: **Mode 1 (L2-Targeted, Default)** writes Tier-3 prefetches (Class 1, `P2`) and confirmed gathers (Class 0, `P0`) into L2 with zero CTA SMEM impact (100% compatible with the `97,936` B FlashInfer CTA). **Mode 2 (Optional CTA SMEM Panels)** is enabled only when a kernel replaces its staging buffers with two credited panels (`>= 9,344` B each for CSA) inside the `101,376` B SMEM cap.

### 4.4 Per-CAE and chip-wide on-chip SRAM summary

| CAE SRAM buffer | Organization | Per-CAE SRAM | 11 Active CAEs (RTX 5090) | 12 Physical CAEs (GB202) |
| --- | --- | ---: | ---: | ---: |
| Double-buffered Q-SRAM + weights | `2 × 32 banks × 64 × 72 B` | `288 KiB` | `3,168 KiB` | `3,456 KiB` |
| Rolling Key window + multicast FIFO | `8 slots × 32 × 132 B` (`33 KiB`) + `15 KiB` FIFO/staging | `48 KiB` | `528 KiB` | `576 KiB` |
| Credit-controlled Score FIFO | `32 batches × 16 × 4 B` + metadata | `4 KiB` | `44 KiB` | `48 KiB` |
| Two-stage lossless Top-K | `512 KiB` 64-bank SRAM + `8 KiB` gate + `32 KiB` 4-lane radix | `552 KiB` | `6,072 KiB` | `6,624 KiB` |
| Deduplicating Gather-DMA | `48 KiB` dedup hash + `16 KiB` page queue / BT cache | `64 KiB` | `704 KiB` | `768 KiB` |
| **Total dedicated SRAM** | **Full CAE subsystem** | **`956 KiB`** | **`10.27 MiB`** | **`11.20 MiB`** |

## 5. Memory Hierarchy, L2 Wave-Front Multicast, and GDDR7 QoS

### 5.1 Elastic wave-front multicast across 48 L2 slices

Without coordination, 11 CAEs scanning drifting segments of a 512K DSA `K_idx` stream (`66.00 MiB`) turn single scans into up to `11×` GDDR7 and crossbar traffic. Andante attaches an **elastic wave-front multicast controller** to the 48 L2 subpartitions:

1. **4,096-Key segments & 2-segment elastic slack**: Tiles sharing `(addr_space, seq_group_id, layer_id, cache_epoch, plane, format)` advance through 4,096-Key segments (`528 KiB` DSA / `272 KiB` CSA). A fast CAE may lead the slowest group member by at most **2 segments** (`~1.03 MiB` DSA), hiding small stalls without hard lockstep.
2. **Per-slice multicast directory (`32` records/slice)**: Each record holds an **11-bit active-CAE mask** (12-bit on full GB202) and per-recipient return tags, closing membership on data fill and clearing each recipient bit upon credited reply enqueue. Overflow falls back to unicast. Causal tiles whose prefix ends early autonomously retire their CAE's active multicast bit after draining issued line tags, while the CTA emits `andante.wave.ctrl LEAVE` at group completion so remaining active CAEs advance without stalling. Under steady prefill, `K_idx` amplification drops toward `~1.05×–1.15×` (`~26–30 GB/s` DSA; `~54–62 GB/s` CSA).

### 5.2 Three-class L2 quota and anti-pollution policy (96 MiB L2)

| L2 traffic class (`2-bit` hint) | Workload data | Soft / hard L2 quota | Eviction & residency rule | Purpose |
| --- | --- | --- | --- | --- |
| **Class 0 · Foreground hot** | FFN/MoE weights, confirmed KV, attention sinks | **70%–80% floor** (~67–77 MiB) | Protected LRU; cannot be displaced by Class 1/2 | Preserve SM Core Attention and MoE hit rates |
| **Class 1 · Tier-3 speculative KV** | 70%-watermark speculative Gather lines | **15%–20% cap** (~14–19 MiB) | Bounded quota + **evict-on-read** (except shared hot IDs) | Serve confirmed hits from L2 while capping mis-prefetch residency |
| **Class 2 · Indexer `K_idx` stream** | Streaming `68 B` CSA / `132 B` DSA keys | **4–8 MiB hard ring cap** | **Stream-through + multicast bitmask ref-count zero -> `evict_first`** | Prevent 512K `K_idx` (`66.00 MiB`) from thrashing 96 MiB L2 |

### 5.3 16-channel GDDR7 three-tier QoS, dynamic escalation, and closed-loop backpressure

Each of the 16 GDDR7 memory controllers operates a work-conserving **Deficit Round Robin (DRR)** arbiter in equal 32 B sector units (`1,766.528 GB/s` useful ceiling at `13,801 MHz`):

- **Three static priority tiers (`2-bit` QoS tag)**: **P0 (weight 8, foreground Attention/confirmed Gather/MoE weights — `>= 50%` guaranteed floor, ~70%–80% typical active share)**; **P1 (weight 3, required CAE `K_idx` scans — `~441.6 GB/s` floor under continuous contention, comfortably exceeding multicast `~26–62 GB/s` demand)**; **P2 (weight 1 / idle-only scavenger for Tier-3 speculative KV prefetch)**.
- **Slack-based escalation**: When a foreground TBO half enters its final `20%–25%` of estimated compute and the paired background CAE lags its target watermark, the cluster promotes that CAE's P1 stream to elevated P1+ while preserving P0 latency bounds.
- **2-bit closed-loop backpressure**: Memory controllers sample channel utilization and P0 queue delay and broadcast a 2-bit saturation state (`00` normal; `01` raise Tier-3 watermark `70% -> 90%`; `10` suspend Tier-3 speculative prefetch, exact Gather only; `11` pace non-urgent P1). This prevents bandwidth-starved Decode or small-batch MoE from wasting GDDR7 cycles on speculative prefetches.
- **Quantum row-buffer batch-drain (`2–4 KiB` quanta)**: Coalesced sequential `K_idx` bursts and page-sorted KV gathers drain in `2–4 KiB` quanta per bank group (`nbk=16, nbkgrp=4, tCCD_S=4, tCCD_L=6, tRCD=24, tRP=24, tRAS=55, tRC=78` in [`gpgpusim.config`](../../model/rtx5090/gpgpusim.config)) to prevent row-buffer thrashing.

## 6. Programming Model Summary and Boundary Traces

Software programs CAEs through two 64-byte aligned descriptors (`andante_idx_desc_t` and `andante_gather_desc_t`), four SM120-compatible PTX primitives (`andante.idx.async.launch`, `andante.gather.async.chain`, `andante.wave.ctrl`, `andante.sync.wait`), and explicit device-ring slot release (`andante.ring.release`), detailed in [`supported_instructions.md`](supported_instructions.md). All local credits, line tags, Key slots, and result-ring slots follow **next-edge (`e -> e+1`) reuse**: a resource last consumed or acknowledged on rising edge `e` first becomes eligible on edge `e+1`.

<a id="boundary-traces"></a>

### Representative boundary cases

1. **Result-ring slot release and cross-layer TBO recycling**: If tile `t`'s final 32 B sector write becomes device-visible on edge `e` and its ticket ack stalls until `e+3`, its CAE becomes idle on `e+4` while result-ring slot `g mod 4` stays pinned until consumer `andante.ring.release` completes on `e+9`. Group `g+4` can first reserve that slot on `e+10` and never wraps onto a live generation.
2. **Adversarial all-equal and `[2.0, 32.0)` narrow-band FP32 scores**: Because positive scores in `[2.0, 32.0)` share the high seven bits, a naive coarse exponent gate admits 100% of candidates. Engine 2's zoomed 256-bin byte gate shifts to byte 2 (`[23:16]`), while worst-case all-equal streams trigger deterministic 4-pass 8-bit radix compaction (`1,576` cycles vs. `2,048`-cycle window in CSA; automatic `B_q = 8` 3K fallback in DSA), preserving exact `tie_rule` winners in ascending ID order.
3. **Causal wave-front early retirement with in-flight multicast**: If CAE `3` finishes its short causal prefix on segment `s` while a 4-sector L2 multicast fill for segment `s` is already in flight, CAE `3` drains all issued line tags back to their original generation before retiring its CAE bit in the L2 directory (and software emits `andante.wave.ctrl LEAVE` at kernel/group exit); L2 clears bit `3` without stalling CAEs `0..2`.
4. **GDDR7 saturation during Decode / small-batch MoE**: When P0 utilization crosses the high-water threshold, the 2-bit backpressure signal transitions `00 -> 10`. CAEs flush pending Tier-3 speculative requests, suppress further `P2` prefetches, and still guarantee forward progress for confirmed `P0` Gather reads after `[sync_idx]` completion.

## 7. Full-Die GB202 / RTX 5090 PPA Budget

> [!NOTE]
> All area and power numbers below are **first-order TSMC 4NP engineering estimates** scaled to a ~750 mm², 575 W GB202 die (`12` physical CAEs on reticle, `11` active on RTX 5090). Exact gate-level area, SRAM compiler macro footprints, critical-path clock closure (`2.895 GHz` target or scaled frequency), and toggle power must be measured in Level 3 RTL synthesis on the RTX 5080 host ([E13](../../experiments/level3-rtl/e13-ppa/README.md)).

| Subsystem (full GB202 die = 12 physical CAEs) | Hardware scale | Est. area (mm²) | % of 750 mm² die | Est. active power (11 CAEs, W) | Engineering basis |
| --- | --- | ---: | ---: | ---: | --- |
| `12 × Dual-mode FP4/FP8 dot & reduction arrays` | 393K FP4 / 98K FP8 MACs (11 active: 360K / 90K) + ReLU/FP32 trees | ~14.0–20.0 | ~1.9%–2.7% | ~22–34 | Fixed-dataflow MACs without RF, warp schedulers, or decode logic |
| `12 × Q/K SRAM + Two-stage streaming Top-K` | `10.45 MiB` physical SRAM (`9.58 MiB` active) + zoomed gate + 4-pass radix | ~6.0–9.0 | ~0.8%–1.2% | ~6–10 | High-density single/pseudo-dual-port 4NP SRAM macros |
| `12 × Deduplicating page-coalescing Gather-DMA` | `768 KiB` physical SRAM (`704 KiB` active) + hash/page queues | ~2.0–3.5 | ~0.3%–0.5% | ~3–5 | Reuses GPC MMU/TLB and existing crossbar ports |
| `L2 wave-front multicast + 3-class dir + GDDR7 QoS` | 48-slice 32-record bitmask dir + 16-ch DRR + 2-bit backpressure | ~1.5–3.0 | ~0.2%–0.4% | ~2–4 | Pure control/directory expansion; zero L2/PHY capacity increase |
| **Gross additive silicon total** | **Complete GB202 CAE extension** | **~23.5–35.5** | **~3.1%–4.7%** | **~33–53** | ~5.7%–9.2% of 575 W TGP gross; net board power offset by eliminating CUDA-core Radix Sort & GDDR7 logits traffic |

**Dual E6/E13 area reporting**: In Level 2/3 evaluations, report **both** (a) **gross additive area (~3.1%–4.7%)** on top of the intact SM120 baseline and (b) **net area delta after SM K64 MXFP4 removal** once synthesized in E13, using the measured net delta to size the `B2` (extra Tensor Core) and `B3` (extra on-chip bandwidth) area-matched controls in [E6](../../experiments/level2-sm120/e06-ablations/README.md). Analytically, dedicating ~3%–5% of die area to CAE yields a projected `~1.7×–2.1×` single-layer 128K–512K Prefill speedup vs. `~3%–5%` from adding 6–8 generic SMs, alongside substantial token-energy savings from removing GDDR7 logits round-trips.

## 8. Four-Stage Verification and `Andante` E4–E15 Alignment

1. **Stage 1 — Long-context trace characterization ([`level1-rtx5090`](../../experiments/level1-rtx5090/README.md))**: Profile real 128K–512K score distributions on DeepSeek-V3.2 DSA, DeepSeek-V4-Flash CSA, and MiniMax M3 MSA (plus RULER / LongBench / Needle-in-a-Haystack) to empirically pin the 256-bin zoomed gate rejection rate, 16-query intra-tile deduplication ratio, and 70%-watermark Tier-3 hit/waste fractions.
2. **Stage 2 — Execution-driven SM120 + GDDR7 co-simulation ([E4–E8](../../experiments/README.md#level-2-evaluate-andante-on-an-rtx-5080-calibrated-sm120-model))**:
   - *E4 prerequisite*: Satisfy all functional and timing acceptance gates in the [RTX 5090 validation suite](../../experiments/level2-sm120/e04-validation/rtx5090/README.md) (`rtx5090-joint/release-forward.md` and `rtx5090-holdout/protocol.md`).
   - *E5*: Time both **complete operator** (prep start -> final output write) and **sparse path** (first Indexer QK -> final output write) for `B1` vs. `P3` on identical validated IDs and BF16/FP32 outputs ([E5 guide](../../experiments/level2-sm120/e05-operator/README.md)). Report single-layer MoE TBO through the final residual separately to avoid double-counting in E15.
   - *E6*: Isolate matched-schedule gains (`B1 -> P1 -> P2 -> P3`), toggle Tier-3 prefetch, L2 wave-front multicast, Class-2 cap, GDDR7 QoS/backpressure, and optional Mode-2 SMEM Gather-DMA independently, and evaluate `B2`/`B3` against E13 net area ([E6 guide](../../experiments/level2-sm120/e06-ablations/README.md)).
   - *E7 & E8*: Sweep CAE topology (11 GPC vs. 17 10-SM vs. 22 half-GPC), lane count, $K \in \{128, 512, 2048, 4096\}$, context `4K–512K`, L2 multicast slack, and GDDR7 latency sensitivity ([E7 guide](../../experiments/level2-sm120/e07-design-space/README.md) · [E8 guide](../../experiments/level2-sm120/e08-sensitivity/README.md)).
3. **Stage 3 — Core engine RTL synthesis & PPA back-annotation ([E9–E13](../../experiments/level3-rtl/e13-ppa/README.md))**: Run all RTL lint, Verilator simulation, kernel replay, and ASIC/SRAM synthesis exclusively on the **RTX 5080 RTL host** per repository policy, feeding realized pipeline depths, SRAM macro area/energy, and achieved clock frequencies back into Stage 2.
4. **Stage 4 — Bit-exact numerical, adversarial, and serving checks ([E10–E11](../../experiments/level3-rtl/e10-verification/README.md) · [E15](../../experiments/level4-serving/e15-prefill-sensitivity/README.md))**: Verify bit-exactness against [`ordered_head_scores`](../../experiments/level1-rtx5090/shared-baseline/reference.py) and pinned DSA references under all-equal scores, `[2.0, 32.0)` narrow-band inputs, monotone-increasing streams, `±0.0`/NaN traps, skewed causal `JOIN`/`LEAVE`, result-ring exhaustion, and `E15` mixed-batch serving sensitivity.
