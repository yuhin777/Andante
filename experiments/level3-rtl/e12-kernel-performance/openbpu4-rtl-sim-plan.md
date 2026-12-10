# OpenBPU4 Trimmed RTL Simulation Plan: Baseline vs. Andante

This document specifies a ratio-preserving, fast-turnaround Verilator RTL simulation campaign comparing the production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) with `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (Andante Indexer) across both hardware profiles and a single-core scheduling control:

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 (`L2_BYTES`) | Shared SIMT FPU PEs per core | Role in campaign |
| --- | ---: | ---: | ---: | --- | --- |
| U250 / FPGA (`OpenBPU4FPGAConfig`) | `2` | `2` (`2 K16 + 2 K64`) | `128 KiB` (`131,072 B`, `16` MSHRs) | `4` FMA, `1` DIV/SQRT, `4` CVT, `4` NCP | Default multi-core sweep profile |
| Sim (`OpenBPU4SimConfig`) | `4` | `4` (`4 K16 + 4 K64`) | `256 KiB` (`262,144 B`, `16` MSHRs) | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | Full-width anchor and 4-core L2 contention |
| Single-core control | `1` | `4` (`4 K16 + 4 K64`) | `256 KiB` (`262,144 B`, `16` MSHRs) | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | Parity-wrap holdout (`Q=3`) and scheduling checks |

**Why trimming is required and why naive shrinking fails.** A complete `128`-query replay at `H = 128 Ki` (`131,072` tokens) is impractically slow for iterative Verilator sweeps: the analytical reference in [analysis.md](../../../doc/andante-openbpu4/analysis.md#6-fill-steady-state-and-drain) predicts `~124M–290M` cycles in overlapped `X` (`~582M–1,265M` in the older analytical `B` reference) for CSA and `~128M–291M` cycles in `X` (`~152M–357M` in `B`) for MSA, and even two-wave full-attention calibration sweeps still simulate tens of millions of cluster cycles across multi-arm pairs. Conversely, naive downscaling destroys architectural comparability:

- **Shrinking `H` alone while keeping full `64`-head CSA attention** cuts the Indexer scan while holding BF16 attention constant, collapsing `IDX beats / Attention beats` (from `1.600` at `128 Ki` to `0.400` at `32 Ki`) and hiding scan latency and `B -> S` offload gains that are exposed at `128 Ki`.
- **Crossing selector hardware thresholds** (`J <= 512` in CSA or `b <= 15` in MSA) degenerates [openbpu4_idx_select](../../../rtl/openbpu4/andante/openbpu4_idx_select.sv) into trivial `DIRECT`-append or fill-only execution, bypassing the multi-round radix merge and worst-rank replacement engines.
- **Shrinking head width `D` or halving `16` heads to `8` in CSA** distorts `O(H_attn * L)` Softmax+LSE cost relative to `QK`/`PV` or doubles KV gather bytes per query head.

> [!NOTE]
> All cycle counts, speedup ratios, and structural floors reported in this plan are **analytical predictions, structural floors, or planning targets** derived from checked-in RTL (`rtl/openbpu4/andante/openbpu4_idx_*.sv`, `experiments/level3-rtl/e12-kernel-performance/csa/attention.S`) and [analysis.md](../../../doc/andante-openbpu4/analysis.md). No measured values from local `results/` directories appear in this document.

---

## 1. Architectural Speedup Mechanisms to Preserve

Every trimmed experiment must keep all three Andante architectural mechanisms active and cleanly separable via matched `B` (native `ENABLE_IDX=0`), `S` (serialized IDX, `ENABLE_IDX=1`), and `X` (lookahead-overlapped IDX, `ENABLE_IDX=1`) comparisons:

1. **Dedicated FP4 scoring and FP32 reduction offload (`B -> S`).** On `ENABLE_IDX=1`, [openbpu4_idx_issue](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_issue.md) and [openbpu4_idx_reduce](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_reduce.md) stream index Keys through `106 × 512`-bit Operand SRAM (`6,784 B`) and execute weighted CSA fusion or MSA block maxima on dedicated `DOT_P/2` II-1 FP32 multiply/FMA + `1` FP32 adder (`7`-stage RNE) pipelines, bypassing the native SIMT `0.5`-IPC front-end fetch/execute ceiling, shared `8`-tag SIMT FPU contention, and TMEM score/window/scale traffic.
2. **Hardware exact streaming/radix Top-K (`B -> S`).** [openbpu4_idx_select](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_select.md) eliminates DDR score spills and software radix passes using private `512 × 64b` Winner SRAM `W` (`4,096 B`) and `512 × 32b` ping-pong Rank SRAM `R` (`2,048 B`), exporting ascending IDs into reserved SMEM slots (`0x0800_e000` for `dest=0`, `0x0800_e800` for `dest=1`) and pulsing `idx_arrive_valid` on the final SMEM write ACK (`e_ack`).
3. **Concurrent `K64` (IDX) + `K16` (BF16 attention) lookahead overlap (`S -> X`).** Alternating SMEM result slots `dest = 0 / 1` and barrier parities allows each core to submit job `i + 1` to the Indexer immediately after waking on job `i`'s IDs. In [openbpu4_tc_dot_array](../../../rtl/openbpu4/baseline/openbpu4_tc_dot_array.sv), native `K16` (`wide_beat`) and `IDX K64` (`idx_fp4_beat`) fire on the exact same rising edge (`simul_k16_idx_k64_cnt`) with independent five-cycle return paths, while [openbpu4_l2_cache](../../../rtl/openbpu4/baseline/openbpu4_l2_cache.sv) serves `DXA` (`src = 1`) and `IDX` (`src = 2`) concurrently through separate reply tags and payload capture registers (`reply_dxa_tag`/`dxa_data_q` and `reply_idx_tag`/`idx_data_q`).

```mermaid
flowchart LR
    subgraph Arms["Comparison Arms"]
        B["Arm B: Native (ENABLE_IDX=0)"]
        S["Arm S: Serial IDX (ENABLE_IDX=1, --serial)"]
        X["Arm X: Overlap IDX (ENABLE_IDX=1)"]
    end

    subgraph Mech["Preserved Speedup Mechanisms"]
        M1["1. Dedicated FP4 + FP32 Reduction Offload (B to S)"]
        M2["2. Hardware Exact Streaming/Radix Top-K (B to S)"]
        M3["3. Concurrent K16 + IDX K64 Lookahead Overlap (S to X)"]
    end

    subgraph Suites["Trimmed Suites and Telemetry"]
        SA["Suite A (E11): Group II, Arbitration, AXI Backpressure"]
        SB["Suite B (E12 CSA-Fast): 32 Ki + 1 Batch, Index Sweep, Anchors"]
        SC["Suite C (E12 MSA-Fast): R=8, b=128, Shared vs Distinct KV"]
        SD["Suite D: Attribution, Idle-IDX, Edge/Tie, Acceptance Gate"]
        CNT["Counters: core_perf_t, idx_perf_t, idx_totals_t, l2_idx_perf_o"]
    end

    B -->|"Baseline reference"| M1
    S -->|"Isolates offload + Top-K"| M1
    S -->|"Isolates hardware selection"| M2
    S -->|"No-overlap control"| M3
    X -->|"Full Andante path"| M3

    M1 --> SB & SC & SD
    M2 --> SA & SB & SC & SD
    M3 --> SA & SB & SC & SD
    SA & SB & SC & SD --> CNT
```

---

## 2. Ratio-Preserving Scale-Reduction Rules (Hardware-Legal Trimming)

### Rule 1 — Wave Trimming (`Q = 2 * NUM_CORES` + `Q = 1` Decode + `1-Core Q = 3` Holdout)

- **Two waves per core (`Q = 2 * NUM_CORES`, i.e., `Q = 4` on `2c` and `Q = 8` on `4c`).** Each active hart executes two consecutive jobs (`j = 0, 1`), reducing query count by `16×` (`4c`) to `32×` (`2c`) relative to `128` queries while exercising every phase of the steady-state pipeline: **Cold Fill** (`Fill`, isolated first scan `I_0`), **Steady-State Overlapped Cadence** (`Gap`, concurrent `A_0 + I_1` with simultaneous `K16 + IDX K64` issue and `L2` `DXA + IDX` traffic), and **Final Drain** (`Drain`, isolated final attention `A_1`).
- **Single-query decode (`Q = 1`).** Only core `0` scores and attends (`q0 = H - 1`); idle harts execute an empty CTA to satisfy cluster CTA release checks without touching tensors. Because decode has no successor job, `S == X` and `B` vs. `X` isolates pure scoring/selection offload (`B -> S`).
- **One-core three-row holdout (`1c, Q = 3`, `P = 4`).** Validates a third submission wrapping back to `dest = 0` with flipped barrier parity (`(dest=0, parity=0) -> (dest=1, parity=0) -> (dest=0, parity=1)`) and checks the two-wave recurrence in [model.md](../../../doc/andante-openbpu4/model.md#forecast-from-two-measured-waves) (`T(t) = max_h [ d_h + F_h + (t - 1) G_h + D_h + adjustment_h ]`) against a measured third interval.
- **Reporting boundary.** Measured `2`-wave cycles (`Q = 2 * NUM_CORES`), calibrated `128`-query forecasts, and unscaled full-attention anchors must always be reported as separate columns.

### Rule 2 — Hardware-Threshold Preservation

Every trimmed workload must strictly exceed the threshold above which [openbpu4_idx_ctrl](../../../rtl/openbpu4/andante/openbpu4_idx_ctrl.sv) and [openbpu4_idx_select](../../../rtl/openbpu4/andante/openbpu4_idx_select.sv) leave their degenerate small-`J` paths:

- **CSA (`mode = 1`, `rows = 1`, `64` index heads `U = 64`, `D_idx = 128`, `Top-512` export).** In `openbpu4_idx_select.sv`, a merge selects `DIRECT` append whenever `n = w_len_q + wr_cnt_q <= 11'd512` and selects `HISTOGRAM -> BIN_WALK -> COMPACT` (`8` nibble histogram passes + Pass 9 compaction) whenever `n > 11'd512` (`513..768`). Require **`J >= 1,024`** (`H >= 4 Ki` for CSA, since `J = min(C, floor((q0 + 1) / 4))`) so every trimmed CSA case executes at least two full `8`-pass radix merge rounds and exercises ping-pong `2 × 256` Rank SRAM handoffs (`REG_FREE -> REG_FILLING -> REG_QUEUED -> REG_MERGING`).
- **MSA (`mode = 0`, `1 <= rows <= 32`, `128`-key blocks, `D_idx = 128`, `Top-15 + forced_block` export).** `openbpu4_idx_ctrl.sv` enforces `1 <= rows <= 32` and single-block query alignment `{2'd0, q0[6:0]} + {1'b0, rows} <= 9'd128`, with `J = 128 * floor(q0 / 128) = 128 * b`. In `openbpu4_idx_select.sv`, `cap = 4'd15`: the first `15` blocks merely grow `W` (`1` write cycle/row), whereas any historical block at 0-based index `>= 15` (i.e., `b >= 16` historical blocks) enters the `MSA_SCAN -> MSA_CONTROL -> MSA_SHIFT -> MSA_APPEND` replacement path (`<= 36` edges/row/block). Require **`b >= 32..128` historical blocks** (`b` strictly above `15`) and **`R >= 8` rows** so `openbpu4_idx_select` exercises sustained worst-rank replacement and `openbpu4_idx_issue` amortizes each Key stream across multiple rows without native `M=8` MMA padding (`ceil(R/8)` exact).

### Rule 3 — Co-Scaling Scan and Attention to Preserve Scan-to-Attention Ratio

To shrink RTL simulation time beyond `2`-wave trimming without distorting `I / A` balance, scale both the Indexer scan and the BF16 consumer together along an exact invariant axis:

#### A. CSA `4×` Co-Scale (`CSA-Fast`: `H = 32 Ki`, `ATTN_BATCHES = 1`)

From [analysis.md](../../../doc/andante-openbpu4/analysis.md#deepseek-v4-flash-csa), for `J` visible compressed entries (`G = ceil(J/16)` groups) and `B_attn` BF16 attention batches of `16` heads (`H_attn = 16 * B_attn`, `D = 512`, `L = 128 + 512 = 640`, `T = 40` panels):

```text
IDX K64 beats / query       = 32 * ceil(J / 16) * (64 / P)
Attention K16 beats / query = 2 * (16 * B_attn) * 640 * (512 / 16) / P = B_attn * (655,360 / P)
```

| Configuration | `H` (tokens) | `J` (last row) | Index groups (`G`) & radix merges | Attention batches (`H_attn`) | `D` / `L` | IDX K64 beats (`P=4` / `P=2`) | Attention K16 beats (`P=4` / `P=2`) | Structural ratio (`IDX / Attn`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Full `128 Ki` CSA | `131,072` | `32,768` | `2,048` groups (`2` `DIRECT` + `126` radix) | `4` (`64` heads) | `512` / `640` | `1,048,576` / `2,097,152` | `655,360` / `1,310,720` | **`1.600`** |
| **`CSA-Fast` (`4×` co-scale)** | **`32,768`** | **`8,192`** | **`512` groups (`2` `DIRECT` + `30` radix)** | **`1` (`16` heads)** | **`512` / `640`** | **`262,144` / `524,288`** | **`163,840` / `327,680`** | **`1.600`** |

Why `1` batch of `16` heads (`-DATTN_BATCHES=1`) in [csa/attention.S](csa/attention.S) is the exact atomic scaling unit:
- **Exact compute-ratio invariance:** Scaling `H` (`128 Ki -> 32 Ki`) and `B_attn` (`4 -> 1`) by `1/4` preserves the exact **`1.600` (`8/5`)** `IDX K64 / Attention K16` beat ratio (matching the `6.4 / 4 = 1.600` on `P=4` and `3.2 / 2 = 1.600` on `P=2` required-lane-to-physical-lane ratio from [analysis.md](../../../doc/andante-openbpu4/analysis.md#deepseek-v4-flash-csa)).
- **Exact substage scaling:** The main loop in `csa/attention.S` (`csa_qk -> csa_softmax -> csa_pv -> csa_output`, `tp` stepping by `16,384` across `B_attn` iterations) executes `1` complete batch instead of `4`, scaling `QK`, `Softmax+LSE`, `PV`, and `Output` by `1/4` while consuming all `L = 640` entries (`128` local + all `512` hardware-exported winners) at full `D = 512`. (Only the once-per-row `.Ltranslate` pass of `640` page lookups ahead of `csa_qk` remains unscaled.)
- **Preserved KV density and DXA gather length:** Both `M=8` head row-groups (`h = 0, 1`) in a `16`-head batch share every `16`-token raw panel (`1,024 B`/token DXA gather length, `L = 8` descriptor), keeping KV bytes per Q head invariant (`1,310,720 B / 16 = 81,920 B/head` vs. `5,242,880 B / 64 = 81,920 B/head`). By contrast, shrinking `D` (`512 -> 128`) would inflate `O(H_attn * L)` Softmax+LSE share relative to `QK`/`PV`, and shrinking `16` heads to `8` would leave one `M=8` group idle per panel and double KV gather bytes per Q head.
- **Combined speedup in simulation cycles:** Combining `4×` per-row co-scaling with `16×–32×` wave trimming shrinks per-arm runtime by **`64×–128×`** relative to a full `128`-query `128 Ki` run (analytical `CSA-Fast` `2`-wave predictions: `~2.28M–3.47M` cycles vs. `~124M–582M` full `128`-query predictions).

#### B. MSA Co-Scale (`MSA-Fast`: `R = 8`, `b = 128`, `H_attn = 8`, `K_sel = 4`)

From [analysis.md](../../../doc/andante-openbpu4/analysis.md#minimax-m3-msa), for `R` rows/job, `b` historical `128`-token blocks (`J = 128 b`, `G = 8 b` groups), `H_attn` BF16 attention heads (`D = 128`), and `K_sel` attended blocks (`L = 128 * K_sel` tokens/row):

```text
Index dots / job     = 2 * R * J = 2 * R * 128 * b
Attention dots / row = 2 * H_attn * (128 * K_sel) * (128 / 16) = 16 * H_attn * K_sel * 128
Index / Attention    = (2 * R * 128 * b) / (R * 16 * H_attn * K_sel * 128) = b / (8 * H_attn * K_sel)
```

Notice that `R` cancels algebraically in the `Index / Attention` dot ratio (for `R` divisible by `8` and `DOT_P`, zero native `M=8` padding or IDX lane padding), while `R` directly sets Key-stream reuse amortization (`17G` Key lines amortized across `R` rows).

| Configuration | `R` (rows/job) | `H` (tokens) | Historical blocks `b` (`J`, `G`) | `H_attn` / `D` | `K_sel` (`L`) | Index dots/job (`IDX K64 beats`) | Attention dots/job (`K16 beats`) | Structural ratio (`Index / Attn`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Full `128 Ki` MSA | `32` | `131,072` | `1,023` (`130,944`, `8,184`) | `16` / `128` | `16` (`2,048`) | `8,380,416` (`8,380,416 / P`) | `16,777,216` (`16,777,216 / P`) | **`0.4995`** |
| **`MSA-Fast` (`32×` co-scale)** | **`8`** | **`16,512`** | **`128` (`16,384`, `1,024`)** | **`8` / `128`** | **`4` (`512`)** | **`262,144` (`262,144 / P`)** | **`524,288` (`524,288 / P`)** | **`0.500`** |

Key properties of **`MSA-Fast`**:
- **Exact compute-ratio match (`< 0.1%` delta):** `128 / (8 * 8 * 4) = 128 / 256 = 0.500` matches full `128 Ki` MSA (`1,023 / 2,048 = 0.4995`) while shrinking attention beats per job by `32×` (`(32/8) * (16/8) * (16/4)`) and index scan beats per job by `~32×` (`(32/8) * (1,023/128)`).
- **Full `Top-15 + forced` hardware selection exercised:** With `b = 128` (`q0 = 16,384`, `forced_block = 128`, `q0[6:0] + 8 <= 128`), `openbpu4_idx_select` performs `15` initial inserts plus `113` full `cap = 15` worst-rank replacement scans (`<= 36` edges/row/block) and exports all `16` IDs per row (`4` SMEM rows of `128 B`). The oracle checks **all `16` hardware-selected block IDs**, while the BF16 consumer attends `K_sel = 4` blocks (top-`3` historical winners + forced local block `128` = `512` tokens/row across `1` `M=8` attention head group of `8` heads at full `D = 128`).
- **Zero native `M=8` padding:** `R = 8` matches one exact native `M=8` MMA tile and divides both `DOT_P = 2` and `DOT_P = 4` (`T_M = 80` on `P=4`, `144` on `P=2`). Because `R = 8` exposes higher Key B/edge per core than `R = 32`, Suite `C2` separately sweeps `R = 1, 8, 16` to isolate Key-stream amortization and `M=8` padding.

### Rule 4 — Profile Stratification

- **`2-core, DOT_P=2, 128 KiB L2` (U250):** Default multi-core sweep profile (`Q = 4` prefill, `Q = 1` decode) due to faster single-simulation wall time and direct correspondence to the FPGA target.
- **`4-core, DOT_P=4, 256 KiB L2` (Sim):** Targeted anchor points (`B1`, `B2`, `B3`, `C1`, `D1–D3`, `Q = 8` prefill, `Q = 1` decode) validating full `64`-head/`32`-chunk CSA cadence (`648` cycles) and `4`-core L2 MSHR/bandwidth contention.
- **`1-core, DOT_P=4, 256 KiB L2`:** Holdout and scheduling controls (`Q = 3` slot-0 parity-wrap reuse and two-wave recurrence validation).

---

## 3. Trimmed Experiment Matrix (Suites A, B, C, D)

All cycle numbers and ratios in the expectation column below are **analytical predictions or structural issue floors** from [analysis.md](../../../doc/andante-openbpu4/analysis.md), [openbpu4_cycles.py](openbpu4_cycles.py), and the RTL module contracts.

### Suite A — E11 Subsystem Timing & Backpressure

Detailed stimulus tables, arbitration probes, and pass criteria live in [E11 subsystem timing](../e11-subsystem-timing/README.md).

| Case ID | Profile (`Cores / P / L2`) | Workload & Legal Parameters | Arms | Architectural Question | Analytical Expectation / Structural Floor (Predicted) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `A1` | `DOT_P = 2, 4` (`idx_issue`, `idx_reduce`, `idx_select`, `idx_ctrl`) | MSA (`R = 1, 8, 32`, `b >= 16`) & CSA (`J = 1,024..8,192`, `csa_rsv` + `2×256` Rank SRAM) | IDX unit / 1c | Do group II and radix/worst-rank selector throughput meet RTL timing budgets? | MSA `T_M = 16 + 32*ceil(R/P)` (`48/48`, `80/144`, `272/528`); CSA `T_C = 648` (`P=4`) / `1,160` (`P=2`); CSA radix merge `<= 7,058` scan/walk edges (`<= 7,168` budget); MSA update `<= 36*R` edges (`<= 8*T_M`). | Unit benches (`tb_idx_compute`, `tb_idx_storage`, `jobs.S`) on `main`; E11 sweep script planned |
| `A2` | `2c / P=2 / 128K` & `4c / P=4 / 256K` | Concurrent native `K16` (`wide_beat`), bursty native `K64` (`fp4_beat`), `TC > DXA > IDX > LSU` SMEM conflicts | `X` / stress | Does `K16 + IDX K64` dual-fire cleanly while preserving native `K64` priority and SMEM `e_ack` alignment? | `simul_k16_idx_k64_cnt > 0` with zero D-assembler cross-talk; `stall_native_prio_cnt` captures every blocked offer with zero speculative `op_sram_rd_en_o`; `idx_arrive_valid` only on `ST_PUBLISH && idx_smem_wr_ack_valid`. | Unit assertions (`tb_tensor`, `tb_smem_parallel`) on `main`; cluster stress planned |
| `A3` | `2c / P=2 / 128K` & `4c / P=4 / 256K` | AXI read-spacing sweep `d in {4, 8, 16}` clocks/64 B beat + controlled `arready`/`rvalid` stalls with concurrent `DXA + IDX` | `X` vs `S` | Where does `D(17, d) = 17d + 16` cross `T_group` and trigger L2 MSHR/tag saturation? | `4c` MSA `R=32` (`T_M=272`) hides `d=8` (`152`) and stalls at `d=16` (`288`); `4c` MSA `R=8` (`T_M=80`) exposes refill even at `d=4` (`84`); `CSA` (`648`/`1,160`) tolerates `d=16` (`288`) until MSHR exhaustion. | Planned E11 backpressure driver |

### Suite B — E12 Trimmed CSA (`mode = 1`)

| Case ID | Profile (`Cores / P / L2`) | Workload & Legal Parameters | Arms | Architectural Question | Analytical Expectation / Structural Floor (Predicted) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `B1a` | `2c / P=2 / 128K` | `CSA-Fast`: `H = 32 Ki` (`J = 8,191..8,192`), `ATTN_BATCHES = 1` (`16` heads, `D=512`, `L=640`), `Q = 4` (`2` waves/core) | `B`, `S`, `X` | What are `B/S`, `S/X`, `B/X` at trimmed `4×` co-scale on the U250 profile? | Analytical `CSA-Fast`: `I ≈ 603k`, `A ≈ 1.13M`, `S ≈ 3.47M`, `X ≈ 2.87M`, **`S/X ≈ 1.21×`** (`2` waves; projects `~1.52×` at `128` queries); `B` scoring floor alone `128 * 4,096 = 524k`/row + software `Top512(8,192)`. | Planned (`-DATTN_BATCHES` extension in `csa/`) |
| `B1b` | `4c / P=4 / 256K` | `CSA-Fast`: `H = 32 Ki` (`J = 8,190..8,192`), `ATTN_BATCHES = 1`, `Q = 8` (`2` waves/core) | `B`, `S`, `X` | Does `P=4` Sim preserve `S/X` and `B/X` under `4`-core L2 traffic? | Analytical `CSA-Fast`: `I ≈ 341k`, `A ≈ 0.97M`, `S ≈ 2.61M`, `X ≈ 2.28M`, **`S/X ≈ 1.15×`** (`2` waves; projects `~1.33×` at `128` queries); `B` scoring floor `128 * 3,890 = 498k`/row + `Top512(8,192)`. | Planned (`-DATTN_BATCHES` extension in `csa/`) |
| `B1c` | `1c / P=4 / 256K` | `CSA-Fast`: `H = 32 Ki`, `ATTN_BATCHES = 1`, `Q = 3` holdout | `B`, `S`, `X` | Does slot-0 parity-wrap reuse and the two-wave recurrence hold on `Q=3`? | Analytical: `S ≈ 3.91M`, `X ≈ 3.22M`, `S/X ≈ 1.21×`; third job reuses `dest = 0, parity = 1` cleanly; `project(Q=2, target=3)` matches `Q=3` sparse interval. | Planned (`-DATTN_BATCHES` extension in `csa/`) |
| `B1d` | `2c / P=2 / 128K` & `4c / P=4 / 256K` | `CSA-Fast` Decode: `H = 32 Ki`, `ATTN_BATCHES = 1`, `Q = 1` (single active hart) | `B`, `X` | What does pure scoring + Top-K offload achieve with zero lookahead? | Analytical `X ≈ 1.74M` (`2c`) / `1.30M` (`4c`, single active hart `d = 4`), `S == X`; `B/X` isolates `B -> S` offload + DDR score-spill removal. | Planned (`-DATTN_BATCHES` extension in `csa/`) |
| `B2` | `2c / P=2 / 128K` & `4c / P=4 / 256K` | Index-Only Scaling Sweep: `H = 4 Ki, 16 Ki, 32 Ki` (`J = 1,024, 4,096, 8,192`), `--index-only` (`Q = 1` and `Q = 2*N`) | `B`, `X` (`S`) | How do scoring offload, radix merge rounds (`2, 14, 30`), and DDR spill elimination scale across `J`? | Analytical IDX `scan()` scales linearly with `G = ceil(J/16)` (`64, 256, 512` groups: `~50k..341k` at `P=4`, `~83k..603k` at `P=2`, incl. setup/merge/export; raw `G * T_C` floors `~41.5k..332k` / `~74.2k..594k`); `B` pays `max(8192/P, 3890)`/block + `Top512(J)` DDR spills & software radix passes. | **Available on `main`** (`csa/replay.py --index-only`) |
| `B3` | `2c / P=2 / 128K`, `4c / P=4 / 256K`, `1c / P=4 / 256K` | Full-Attention Calibration Anchor: `H = 32 Ki, 128 Ki`, `4` batches (`64` heads, `D=512`, `L=640`), `Q = 1, 2*N` + `1c Q=2, 3` at `128 Ki` | `B`, `S`, `X` | Does `CSA-Fast` (`B1`) preserve unscaled `B/S`, `S/X`, `B/X`, and `128`-query forecasts? | Periodic full-scale anchor verifying that `B1` (`1` batch, `32 Ki`) matches unscaled `128 Ki` (`4` batches) `B/S`, `S/X`, `B/X` and checks `B1` one-time `.Ltranslate` offset. | **Available on `main`** (`csa/matrix.py --suite calibration`) |

### Suite C — E12 Trimmed MSA (`mode = 0`)

| Case ID | Profile (`Cores / P / L2`) | Workload & Legal Parameters | Arms | Architectural Question | Analytical Expectation / Structural Floor (Predicted) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `C1a` | `2c / P=2 / 128K` | `MSA-Fast`: `R = 8`, `b = 128` (`H = 16,512`, `J = 16,384`, `G = 1,024`), `H_attn = 8`, `D = 128`, `K_sel = 4` (`16` IDs oracle-checked), `Q = 4` jobs (`32` rows), **shared-KV** & **distinct-KV** pools | `B`, `S`, `X` | What are `B/S`, `S/X`, `B/X` and L2 coalescing/eviction sensitivity on `2c` `MSA-Fast`? | Analytical distinct-KV (`H_attn = 8`): `B ≈ 2.96M`, `S ≈ 2.61M`, `X ≈ 2.46M` (`B/X ≈ 1.20×`, `S/X ≈ 1.06×`, `I ≈ 148k`, `A ≈ 1.16M`); shared-KV tests L2 Key hit/coalescing vs. `4`-way eviction. | Planned trimmed `mode=0` MSA harness |
| `C1b` | `4c / P=4 / 256K` | `MSA-Fast`: `R = 8`, `b = 128`, `H_attn = 8`, `K_sel = 4`, `Q = 8` jobs (`64` rows), **shared-KV** & **distinct-KV** pools | `B`, `S`, `X` | Does `4c` L2 MSHR/AXI bandwidth sustain concurrent `MSA-Fast` without severe `A_x` slowdown? | Analytical distinct-KV (`H_attn = 8`): `B ≈ 2.77M`, `S ≈ 2.57M`, `X ≈ 2.47M` (`B/X ≈ 1.12×`, `S/X ≈ 1.04×`, `I ≈ 156k`, `I_x ≈ 296k`, `A ≈ 1.13M`); tests `13.6 B/edge/core` Key traffic under `4c` contention. | Planned trimmed `mode=0` MSA harness |
| `C1c` | `1c / P=4 / 256K` | `MSA-Fast`: `R = 8`, `b = 128`, `H_attn = 8`, `K_sel = 4`, `Q = 3` jobs (`24` rows) holdout | `B`, `S`, `X` | Does `MSA-Fast` validate slot-0 parity-wrap reuse and two-wave recurrence? | Analytical (`H_attn = 8`): `B ≈ 3.76M`, `S ≈ 3.25M`, `X ≈ 3.07M` (`B/X ≈ 1.22×`, `S/X ≈ 1.06×`, `A ≈ 1.00M`); third job wraps to `dest = 0, parity = 1`. | Planned trimmed `mode=0` MSA harness |
| `C2` | `2c / P=2 / 128K` | MSA Row-Amortization & Decode Control (`index-only`): `R = 1, 8, 16`, `b = 64` (`H = 8,320`, `J = 8,192`, `G = 512`) | `B`, `X` | How does multi-row Key sharing amortize `17G` Key fetches and expose native `M=8` padding at `R=1`? | IDX K64 beats `2 * J * ceil(R/P)` (`16,384`, `65,536`, `131,072`) vs native `2 * J * 8 * ceil(R/8) / P` (`65,536`, `65,536`, `131,072`); isolates `4×` decode padding penalty at `R=1`. | Planned trimmed `mode=0` MSA harness |

### Suite D — Attribution, Controls & Mandatory Acceptance Gates

| Case ID | Profile (`Cores / P / L2`) | Workload & Legal Parameters | Arms | Architectural Question | Analytical Expectation / Pass Criterion | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `D1` | All `B1`, `B3`, `C1` profiles | Paired decomposition across identical `input.bin` and consumer image | `B/S`, `S/X`, `B/X` (+ `F` ref) | How much gain comes from scoring/Top-K offload vs. concurrent lookahead overlap? | Report `B/S` (offload + Top-K), `S/X` (lookahead overlap net of L2/AXI contention), and `B/X` (combined sparse path) at matched boundaries; compare against `F` floor in `openbpu4_cycles.py`. | Built into `csa/timing.py`; apply identically to `B1` and `C1` |
| `D2` | `2c / P=2 / 128K` & `4c / P=4 / 256K` | Idle-IDX Zero-Regression Control: native kernel executed on `ENABLE_IDX=1` vs `ENABLE_IDX=0` | `B (IDX=0)` vs `B (IDX=1)` | Does instantiating `openbpu4_idx_top` perturb native timing, SIMT FPU, L2, or SMEM when idle? | **Exact 0-cycle delta** in `launch` and `sparse`, identical `core_perf_t` words, zero `idx_*` activity (`idx_submit_accept_cnt == 0`). | **Available on `main`** (`csa/replay.py --enable-idx`) |
| `D3` | `1c / P=4 / 256K` | Edge & Tie Controls: `H = 2,331, Q = 3` (non-power-of-two live tail), `H = 2,052, --ties` (all-zero weights), plus MSA all-equal tie test | `B` vs `X` | Do short tails, workspace reuse, and opposite tie-break conventions match RTL? | CSA retains largest tied IDs (`W` + Rank compaction); MSA retains smallest tied block IDs (`Pass 1/2` `<=` eviction); exact host-oracle match. | **Available on `main`** for CSA (`csa/matrix.py --suite edge`); planned for MSA |
| `D4` | Every run in Suites `A`–`D` | Mandatory Acceptance Gate before timing attribution | All | Are arithmetic, selection, gather addresses, outputs, and drain bug-free? | Bitwise score/rank match, exact ascending IDs, every DXA KV gather `(addr, row, len)` match, bitwise BF16 output & FP32 LSE match, `first_err_o == 0`, exact `check_scan` counts, drained AXI/L2. | Enforced by `csa/fixture.cpp` & `csa/timing.py` |

---

## 4. Timing Boundaries, Required Counters, and Reporting Contract

### Timing Boundaries and Software Stage Markers

Follow [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries) and [csa/timing.py](csa/timing.py):

- **`launch` interval:** From `core_run_en_i` assertion through `cluster_done_o` (`elapsed_cycles_o`). Includes software setup, descriptor writes, native DDR score spills, diagnostic ID copies (`csa_export`), CTA transitions, idle-hart participation, and final memory drain. Host fixture generation, IRAM preload, upstream projections, and host readback lie outside `launch`.
- **`sparse` interval:** From the **earliest accepted native or IDX `K64` beat** across active harts through the **final accepted BF16 output or FP32 LSE global store** across active harts, inclusive. Excludes initial software setup and final CTA close/drain; used for `B/S`, `S/X`, and `B/X` comparisons and `T(t)` forecasts.
- **Software stage markers (PC issue edges from [csa/main.S](csa/main.S) and [csa/attention.S](csa/attention.S)):**
  - Native producer/selection: `csa_native -> csa_scores_ready` (`Score`), `csa_topk -> csa_selected` (`Top-K`), `csa_export -> csa_export_done`.
  - IDX producer: `csa_submit` through `idx_arrive_valid` (`score_select` from `ts_first_dot_issue` to `arrival`), `csa_published -> csa_export`.
  - Common BF16 attention: `csa_attention -> csa_qk` (`Translate`), `csa_qk -> csa_softmax` (`QK`), `csa_softmax -> csa_pv` (`Softmax+LSE`), `csa_pv -> csa_output` (`PV`), `csa_output -> csa_attention_done` (`Output`).
  - Two-wave decomposition per hart: `Fill` (`attention_start[0] - first_dot`), `Gap` (`attention_start[1] - attention_start[0]`), `Exposed gap` (`exposed_after_attention = attention_start[1] - attention_done[0]`), and `Drain` (`last_store + 1 - attention_start[-1]`).

### Mandatory Hardware Counters

Every simulation run must capture and check all four RTL counter banks (`core_perf_t`, `idx_totals_t`, `idx_snapshot_t`, and `l2_idx_perf_o`) defined in [openbpu4_pkg.sv](../../../rtl/openbpu4/baseline/openbpu4_pkg.sv) and [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters), plus host-side AXI totals:

1. **`core_perf_t` (`perf_counters_o`, `per_cta_snapshot_o`, `18` × 32-bit/core):** `cta_releases`, `dxa_commands`, `dxa_bursts`, `dxa_lines`, `mma_commands`, `wide_beats`, `fp4_beats`, `d_words`, `barrier_flips`, `commits`, `expected_bytes`, `phase_waits`, `phase_tests`, `smem_fences`, `gmem_fences`, `dxa_mma_cycles`, `mma_window_cycles`, and `mma_to_store_cycles`.
2. **`idx_totals_t` (`24` × 64-bit run totals) and `idx_snapshot_t` (`34` × 64-bit CTA snapshot from `idx_perf_t[2182:7]`):**
   - **Throughput & overlap counters:** `idx_submit_accept_cnt`, `idx_submit_reject_cnt`, `idx_rd_req_cnt`, `idx_rd_rsp_cnt`, `idx_rd_req_bytes`, `idx_rd_bytes`, `idx_k64_beat_cnt`, `idx_k64_useful_lane_cnt`, `native_k16_beat_cnt`, `native_k64_beat_cnt`, **`simul_k16_idx_k64_cnt`**, `idx_groups_cnt`, `idx_csa_regions_cnt`, `idx_winners_cnt`, `idx_smem_wr_cnt`, `idx_smem_wr_ack_cnt`, `idx_arrive_cnt`.
   - **Priority-encoded stall counters:** **`stall_no_tag_cnt`**, **`stall_l2_wait_cnt`**, `stall_missing_op_cnt`, **`stall_native_prio_cnt`**, **`stall_reduce_select_cnt`**, `stall_smem_grant_cnt`, `stall_no_slot_cnt`.
   - **Per-job timestamps (`idx_time_t`):** `ts_idx_admit`, `ts_first_key_rsp`, `ts_last_key_rsp`, `ts_first_dot_issue`, `ts_last_dot_issue`, `ts_last_sel_close`, `ts_last_sel_merge`, `ts_last_smem_grant`, `ts_last_smem_ack`, `ts_barrier_wake`.
3. **Cluster L2 & AXI telemetry (`l2_idx_perf_o`, `13` × 64-bit):** per-source (`L1D`, `DXA`, `IDX`) `hits_q[0..2]`, `misses_q[0..2]`, `joins_q[0..2]`, `installs_q`, `extra_grants_q`, and **`l2_axi_rd_bytes` / `l2_axi_wr_bytes`** (`rd_bytes_q` / `wr_bytes_q`, cross-checked against `sim.cpp`'s `TOTAL` AXI read/write bytes).

### Reporting Contract and Local Archival

Keep these **four result categories strictly separated** in every table, report, and paper artifact:
1. **Trimmed measured `2`-wave RTL cycles** (`B1`, `C1` directly observed on `openbpu4_cluster_top`).
2. **Two-wave calibrated `128`-query forecasts** (from `timing.py` / [model.md](../../../doc/andante-openbpu4/model.md#forecast-from-two-measured-waves)).
3. **Unscaled full-attention RTL anchors** (`B3` from `csa/matrix.py --suite calibration`).
4. **Analytical predictions and structural issue floors** (from [analysis.md](../../../doc/andante-openbpu4/analysis.md) and [openbpu4_cycles.py](openbpu4_cycles.py)).

Record every local run using the [run-record template](../../run-record.md) and archive raw traces, `run.json`, `build.json`, `events.log`, `check.log`, and summaries outside Git under `experiments/level3-rtl/<experiment-id>/results/<run-id>/` (excluded via Git's repository-local exclude file).

---

## 5. Staged Follow-Up Implementation Plan

| Stage | Scope & Cases | Files / Entry Points | Dependency Status |
| --- | --- | --- | --- |
| **Stage 0 (Run immediately)** | `B2` (CSA index-only scaling `H = 4 Ki, 16 Ki, 32 Ki`), `B3` (full-attention `calibration` suite), `D2` (`--enable-idx` zero-regression), `D3` (CSA `--suite edge` & `--ties`), plus existing `test/openbpu4_baseline/run.sh` & `test/openbpu4_andante/` unit benches | [csa/replay.py](csa/replay.py), [csa/matrix.py](csa/matrix.py), [csa/timing.py](csa/timing.py), `test/openbpu4_baseline/run.sh` | **Available on `main`** |
| **Stage 1 (`CSA-Fast` extension)** | Enable `B1` (`CSA-Fast` `ATTN_BATCHES=1` at `H = 32 Ki`, `2c Q=4`, `4c Q=8`, `1c Q=3`, `Q=1` decode) while preserving `ATTN_BATCHES=4` default | Parameterize `ATTN_BATCHES` in [csa/image.sh](csa/image.sh), [csa/attention.S](csa/attention.S), `csa/attention_ref.h`, [csa/fixture.cpp](csa/fixture.cpp), [csa/replay.py](csa/replay.py), [csa/timing.py](csa/timing.py) | **Planned extension #1** |
| **Stage 2 (`MSA-Fast` harness)** | Enable `C1` (`MSA-Fast` `R=8, b=128, H_attn=8, K_sel=4`, shared-KV & distinct-KV) and `C2` (`R=1, 8, 16` row-amortization sweep) | New `msa/` driver under `experiments/level3-rtl/e12-kernel-performance/msa/` driving `openbpu4_cluster_top` | **Planned extension #2** |
| **Stage 3 (E11 sweep driver)** | Enable full `A1`–`A3` AXI spacing (`d in {4, 8, 16}`), native `K64` burst, and SMEM conflict sweep with automated counter checks | New stimulus and counter-check scripts under [E11 subsystem timing](../e11-subsystem-timing/README.md) | **Planned extension #3** |
