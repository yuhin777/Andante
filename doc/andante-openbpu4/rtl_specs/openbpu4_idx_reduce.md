# openbpu4_idx_reduce

## Description

One per-core asynchronous reduction unit inside the Andante Indexer subsystem reduces `K64` `MXFP4` dot responses from [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) (via `openbpu4_idx_issue`) for both `MSA`/`E14` signed block-maxima selection and `CSA` fused per-head weighted scoring, sharing one unified SystemVerilog hierarchy parameterized by `DOT_P` (`DOT_P = 4` on `OpenBPU4SimConfig`, `DOT_P = 2` on `OpenBPU4FPGAConfig`) with **zero `#ifdef` forks**.

It owns:
- One mutually exclusive shared `64 × 32`-bit flip-flop accumulator array (`acc_arr_q[0:63]`, `256 B = 2,048` FFs, saving `2,048` FFs/core vs separate MSA max banks and CSA accumulators per [U250 resource planning](../verification.md#2-u250-implementation-prediction)), addressed as `{bank:1, row:5}` in `MSA`/`E14` and `{lane:2, key:4}` in `CSA`.
- `DOT_P` signed IEEE binary32 max comparators (`MSA` mode `0` and `E14` diagnostic mode `2`).
- `2 × 16 × DOT_P` FP32 ping-pong high-result registers (`hi_bank_q[1:0][15:0][DOT_P-1:0]`, `128*DOT_P` B), `2 × DOT_P` FP32 weight snapshot registers (`weight_snap_q[1:0][DOT_P-1:0]`, `8*DOT_P` B), `16 × (DOT_P/2)` odd-product registers (`odd_reg_q`, `32*DOT_P` B), and `16 × (DOT_P/2)` fused-term registers with independent per-Key write enables `key_we[15:0]` (`fused_reg_q`, `32*DOT_P` B).
- `DOT_P/2` `6`-stage `II = 1` IEEE binary32 round-to-nearest-even (`RN`) Mul/FMA units (`2` on `OpenBPU4SimConfig`, `1` on `OpenBPU4FPGAConfig`) and `1` `6`-stage `II = 1` IEEE binary32 `RN` FP32 adder (`acc_add`).
- Live nonfinite error detection on capture for `dot` (`field = 3'd3`) and `reduction` (`field = 3'd4`) resolved by lowest `(group, lane, field)` and `-0.0 -> +0.0` canonicalized ascending 32-bit rank generation for `openbpu4_idx_select`.

See [Andante-OpenBPU4 architecture](../proposal.md), [instruction and kernel ABI](../supported_instructions.md), and [common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="reduce-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
|---|---|---|---|---|
| `clk` | Input | `1` bit | Core top | Rising edge samples all sequential control, pipeline, and accumulator state. |
| `rst_n` | Input | `1` bit | Core top | Synchronous active-low core reset, including same-edge cluster abort. Clears control FSMs, bank ownership (`msa_bank_free_o <= 2'b11`, `hi_bank_free_o <= 2'b11`), and pipeline valid bits. Bulk payloads stay unreset. |
| `cta_clear` | Input | `1` bit | [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Synchronous CTA teardown pulse after drain (`reduce_drained_o == 1'b1`); resets active job/group control and bank ownership. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | Single-cycle pulse on job admission; latches `job_cfg` and resets `msa_bank_q <= 1'b0`, `msa_bank_free_o <= 2'b11`, `hi_bank_free_o <= 2'b11` (`J == 0` triggers no `grp_exec_start`). |
| `job_cfg` | Input | [idx_job_cfg_t](openbpu4_idx_ctrl.md#ctrl-types) (`351` bits) | `openbpu4_idx_ctrl` | Sampled on `job_init_valid`. Supplies validated job mode (`0 = MSA`, `1 = CSA`, `2 = E14`), query row count (`1..32` MSA, `1` E14 or CSA), and total group count. |
| `grp_exec_start` | Input | `1` bit | `openbpu4_idx_ctrl` | Single-cycle pulse starting one `16`-Key group when `idx_reduce` is ready (`msa_bank_free_o[msa_bank_q]` for MSA/E14 block start; idle CSA tree/rank output). |
| `grp_exec_cfg` | Input | [idx_grp_req_t](#reduce-types) (`22` bits) | `openbpu4_idx_ctrl` | Sampled on `grp_exec_start`; packed `{group:16, slot:1, live:5}` (`1..16` live Keys in `group`). |
| `grp_exec_done_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Pulses on the final MSA/E14 high response (`rel 14 + 32*G` without stalls) or at `t_last + 119` in CSA. |
| `reduce_num_fault_o` | Output | [idx_num_fault_t](#reduce-types) (`26` bits) | `openbpu4_idx_ctrl` | Combinational on capture edge: `{valid:1, group:16, lane:6, field:3}` reporting lowest `(group, lane, field)` live `dot` (`3'd3`) or `reduction` (`3'd4`) nonfinite fault, independent of `abort_i`. |
| `reduce_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Level. Asserted when idle with no active group, empty Mul/FMA and `acc_add` pipelines, no pending rank stream, `hi_bank_free_o == 2'b11`, and `msa_bank_free_o == 2'b11`. |
| `slot_release_o` | Output | `2` bits | `openbpu4_idx_fetch` | One-hot release of `active_slot_q` on the same edge as `grp_exec_done_o`. The slot is reusable on the following edge. |
| `hi_bank_free_o` | Output | `2` bits | `openbpu4_idx_issue` | Registered level (`hi_bank_free_q[1:0]`). Bit `b` clears on `hi_bank_alloc_valid_i && (hi_bank_alloc_par_i == b)` and sets on `t_c + 31` (first usable at `t_c + 32`, no combinational bypass). |
| `hi_bank_alloc_valid_i` | Input | `1` bit | `openbpu4_idx_issue` | Pulse only on committed CSA beat `16` fire. Reserve bank `hi_bank_alloc_par_i` and latch `hi_bank_weights_i` on that edge. |
| `hi_bank_alloc_par_i` | Input | `1` bit | `openbpu4_idx_issue` | Valid with `hi_bank_alloc_valid_i`; chunk parity `c[0] ∈ {0, 1}`. |
| `hi_bank_weights_i` | Input | `DOT_P × 32` bits | `openbpu4_idx_issue` | Valid with `hi_bank_alloc_valid_i`; `DOT_P` binary32 weights (`128` bits Sim, `64` bits FPGA) latched into `weight_snap_q[hi_bank_alloc_par_i]`. |
| `dot_rsp_valid_i` | Input | `1` bit | `openbpu4_idx_issue` | Raw response due at `l + 5` for every committed IDX `K64` beat, including a response due on the abort edge (`tag.high == 0` intermediate `u` and `tag.high == 1` final `d`). No backpressure. |
| `dot_rsp_i` | Input | [idx_dot_chk_rsp_t](#reduce-types) (`17 + 33*DOT_P` bits) | `openbpu4_idx_issue` | Sampled on `dot_rsp_valid_i`; packed `{tag:17, mask:DOT_P, data:32*DOT_P}` (`149` bits Sim, `83` bits FPGA). |
| `msa_bank_free_o` | Output | `2` bits | `openbpu4_idx_ctrl` | Registered level (`msa_bank_free_q[1:0]`). Bit `b` clears when bank `b` starts a block (`group[2:0] == 3'd0`) and sets on `msa_bank_rel_i[b]` (usable on the following edge). |
| `msa_blk_ready_valid_o` | Output | `1` bit | `openbpu4_idx_select` | Pulses one edge after the final high response of a block-ending group (`group[2:0] == 3'd7`, handoff at `rel 15 + 32*G` without stalls). |
| `msa_blk_ready_o` | Output | [idx_msa_blk_t](#reduce-types) (`19` bits) | `openbpu4_idx_select` | Valid with `msa_blk_ready_valid_o`; packed `{block:12, bank:1, rows:6}`. |
| `msa_max_rd_addr_i` | Input | `6` bits | `openbpu4_idx_select` | Combinational read address `{bank:1, row:5}` indexing `acc_arr_q[{bank, row}]` while `!msa_bank_free_o[bank]`. |
| `msa_max_rd_data_o` | Output | `32` bits | `openbpu4_idx_select` | Combinational read data directly from `acc_arr_q[msa_max_rd_addr_i]`. |
| `msa_bank_rel_i` | Input | `2` bits | `openbpu4_idx_select` | One-hot single-cycle pulse releasing `msa_bank_free_q[b] <= 1'b1` (usable on the following edge). |
| `csa_rank_wr_valid_o` | Output | `1` bit | `openbpu4_idx_select` | Single-cycle pulse per live Key (`k = 0 .. active_live - 1`) during `t_last + 103..118`, writing one rank/cycle into the reserved rank SRAM region. |
| `csa_rank_wr_last_grp_o` | Output | `1` bit | `openbpu4_idx_select` | Driven with `csa_rank_wr_valid_o`; asserted (`1'b1`) on the final live rank (`k == active_live - 1`) of the final CSA group (`group == last_group`) to close the region. |
| `csa_rank_wr_data_o` | Output | `32` bits | `openbpu4_idx_select` | Valid with `csa_rank_wr_valid_o`; ascending 32-bit rank converted from `-0.0 -> +0.0` canonicalized `s[k][1]`. |

```mermaid
flowchart LR
    DRSP["dot_rsp_i (17 + 33*DOT_P bits)"] -->|"l+5 capture"| DCHK["Live dot finite check (field = 3)"]
    DRSP -->|"tag.high == 1, mode 0/2"| MMAX["DOT_P signed FP32 max (-0 -> +0)"]
    DRSP -->|"tag.high == 1, mode 1"| HBNK["hi_bank_q[0:1] + weight_snap_q[0:1]"]
    HBNK -->|"t_c + 0..31"| MFMA["DOT_P/2 x 6-stage II=1 RN Mul/FMA"]
    MFMA -->|"t_c + 6..21"| ODD["odd_reg_q (16 x DOT_P/2)"]
    ODD -->|"t_c + 16..31"| MFMA
    MFMA -->|"t_c + 22..37 (key_we[15:0])"| FUSED["fused_reg_q (16 x DOT_P/2)"]
    FUSED -->|"t_c + 24..55"| ADD["1 x 6-stage II=1 RN FP32 acc_add"]
    MMAX -->|"MSA/E14 write"| ACC["Shared 64 x 32b acc_arr_q[0:63]"]
    ADD <-->|"CSA lane sums and tree"| ACC
    DCHK & MMAX & MFMA & ADD -->|"capture nonfinite"| FAULT["reduce_num_fault_o (lowest group, lane, field)"]
    ACC -->|"CSA t_last + 103..118"| RANK["-0 -> +0 canonicalizer + fp32_to_rank"]
    ACC -->|"MSA combinational read"| SEL["openbpu4_idx_select"]
    RANK -->|"csa_rank_wr_valid_o / data_o"| SEL
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`), `PAIR_LANES = DOT_P / 2` (`2` for Sim, `1` for FPGA), `CSA_CHUNKS = 64 / DOT_P` (`16` for Sim, `32` for FPGA), and `FP_LAT = 6` (`II = 1`, input accepted at `s`, captured at `s + 6`, reusable at `s + 7`). All packed structs order fields high-to-low with index `0` in low bits.

<a id="reduce-types"></a>

### Packed reducer interface structs

| Type | Packed fields (high to low) | Bit counts | Total bits |
|---|---|---|---:|
| `idx_grp_req_t` | `group`, `slot`, `live` | `16, 1, 5` | `22` |
| `idx_num_fault_t` | `valid`, `group`, `lane`, `field` | `1, 16, 6, 3` | `26` |
| `idx_dot_chk_rsp_t` | `tag` (`{zero:6, key_slot:1, chunk:5, high:1, t:4}`), `mask`, `data` | `17, DOT_P, 32*DOT_P` | `17 + 33*DOT_P` |
| `idx_msa_blk_t` | `block`, `bank`, `rows` | `12, 1, 6` | `19` |

On `job_init_valid`, latch `mode_q[1:0]` and `live_rows_q[5:0] = job_cfg.rows` from [`idx_job_cfg_t`](openbpu4_idx_ctrl.md#ctrl-types). MSA has `1..32` query rows. E14 and CSA each have one. CSA derives `U = 64` heads from the mode and uses `G = 64 / DOT_P` independently of the row count. For nonempty jobs latch `last_grp_idx_q[15:0] = total_groups - 1`.

<a id="msa-reduction"></a>

### MSA and diagnostic E14 reduction

In `MSA` (`mode_q == 2'd0`) and diagnostic `E14` (`mode_q == 2'd2`), each 128-token block spans `8` consecutive groups (`group[2:0] = 0..7`), with `G = ceil(live_rows_q / DOT_P)` chunks per group (`last_chunk = 5'((live_rows_q - 6'd1) / DOT_P)`). `openbpu4_idx_reduce` executes all `G` chunks of `16` Keys (`t = 0..15`) in order, maintaining `DOT_P` parallel signed IEEE binary32 max comparators:

1. **`-0.0 -> +0.0` canonicalization and signed max comparison:**
   - Ignore intermediate `u` responses (`tag.high == 1'b0`) in the max datapath (they still undergo the [live `dot` finite check](#live-fault-checks)).
   - On every final high response (`dot_rsp_valid_i && dot_rsp_i.tag.high`), for each lane `p ∈ {0 .. DOT_P - 1}` with `dot_rsp_i.mask[p] == 1'b1` (which guarantees row `v = tag.chunk * DOT_P + p < live_rows_q` and `tag.t < active_live_q`):
     - Canonicalize zero signs before signed comparison: `d_canon = (dot_rsp_i.data[p] == 32'h8000_0000) ? 32'h0000_0000 : dot_rsp_i.data[p]`.
     - Map any non-NaN canonicalized FP32 word `x` to an unsigned monotonic key `ord(x) = x[31] ? ~x : (x ^ 32'h8000_0000)` (`+0.0` maps to `0x8000_0000`, negative finite values to `< 0x8000_0000`, positive finite values to `> 0x8000_0000`).
     - On `active_group_q[2:0] == 3'd0 && tag.t == 4'd0`, initialize `acc_arr_q[{msa_bank_q, v[4:0]}] <= d_canon` directly from the first live token so `acc_arr_q` never retains `-0.0` or stale prior-block data.
     - Otherwise (`active_group_q[2:0] != 3'd0 || tag.t != 4'd0`), update `acc_arr_q[{msa_bank_q, v[4:0]}] <= d_canon` iff `!is_nan(d_canon)` (`!(d_canon[30:23] == 8'hFF && d_canon[22:0] != 23'd0)`) and `ord(d_canon) > ord(acc_arr_q[{msa_bank_q, v[4:0]}])`.
2. **Ping-pong bank freezing, handoff, and `T_M = 16 + 32*G` cadence:**
   - Before starting `group[2:0] == 3'd0`, `msa_bank_free_o[grp_exec_cfg.group[3]]` (`msa_bank_free_o[msa_bank_q]`) must be `1'b1`; on `grp_exec_start` for `group[2:0] == 3'd0`, `msa_bank_free_q[grp_exec_cfg.group[3]] <= 1'b0` (matching `msa_bank_q == grp_exec_cfg.group[3]`).
   - Let `rel 0` be the edge after `grp_exec_start`. Let `e` be the actual final high response (`dot_rsp_valid_i && tag.high && tag.chunk == last_chunk && tag.t == 4'd15`). On `e`, commit the final maximum and pulse `grp_exec_done_o` and `slot_release_o[active_slot_q]`.
   - Only if `active_group_q[2:0] == 3'd7`, set `msa_blk_handoff_pend_q`, latch `{msa_handoff_blk_q, msa_handoff_bank_q} <= {active_group_q[14:3], msa_bank_q}`, and toggle `msa_bank_q` on `e`. On `e + 1`, pulse `msa_blk_ready_valid_o` with `{msa_handoff_blk_q, msa_handoff_bank_q, live_rows_q}` and clear the pending bit. This handoff proceeds even if the next group stalls or no group remains. Groups `0..6` within each block keep the same bank and produce no handoff.
   - With `32*G` consecutive fires from `rel 10` and returns at `l + 5`, `e = rel 14 + 32*G`. If a successor exists and [all start conditions](openbpu4_idx_ctrl.md#job-fsm) hold on `e + 1` (issue drained, Keys and any required fetch slot ready, and a free bank at block start), the next `grp_exec_start` coincides with that edge. This gives `T_M = 16 + 32*G` start-to-start. Issue stalls shift `e`, and missing successor resources delay only the next start.
   - `msa_bank_free_q[b]` remains `0` while `openbpu4_idx_select` reads `acc_arr_q[{b, row[4:0]}]` combinationally via `msa_max_rd_addr_i` / `msa_max_rd_data_o`. Only when `msa_bank_rel_i[b]` pulses does `msa_bank_free_q[b] <= 1'b1` register, making bank `b` usable on the **following** edge.
   - In `E14` diagnostic mode (`mode_q == 2'd2`, `live_rows_q == 6'd1`, `24` groups), blocks `0`, `1`, and `2` each execute identically (`G = 1`), delivering canonicalized `+0.0` (never `-0.0`) on exact-zero maxima in `acc_arr_q[{b, 5'd0}]`.

<a id="csa-reduction"></a>

### CSA fused reduction, pipeline timing, and hazard proofs

In `CSA` (`mode_q == 2'd1`), each group evaluates `64` index heads (`G = 64 / DOT_P` chunks: `16` Sim, `32` FPGA) against up to `16` compressed Keys (`active_live_q = grp_exec_cfg.live ∈ {1..16}`). Every operation follows IEEE 754 binary32 round-to-nearest-even (`RN`) with gradual underflow (`blackwell_fp4_dot` retains signed underflow `-0.0`; only `fma` contracts), matching the software `FMUL.S` -> `FMADD.S` -> `FADD.S` order in [Andante-OpenBPU4 §3](../proposal.md#3-score-and-selection-semantics).

#### Dedicated CSA storage and arithmetic resources

| Structure / unit | Dimensions / count | Payload (`DOT_P = 4` / `2`) | Access & write-enable contract |
|---|---|---|---|
| `hi_bank_q[1:0][15:0][DOT_P-1:0]` | `2 × 16 × DOT_P × 32b` | `512 B` / `256 B` | Indexed by `{chunk[0], t[3:0], p}`. Check registered availability before offering beat `16` of chunk `c`. Allocate only when that beat fires. Release on `t_c + 31` (`hi_bank_free_o[c[0]] <= 1'b1`, usable `t_c + 32`). |
| `weight_snap_q[1:0][DOT_P-1:0]` | `2 × DOT_P × 32b` | `32 B` / `16 B` | Latched once on `hi_bank_alloc_valid_i` at beat `16` fire and held with `hi_bank_q[c[0]]` through `t_c + 31`. |
| `odd_reg_q[15:0][PAIR_LANES-1:0]` | `16 × (DOT_P/2) × 32b` | `128 B` / `64 B` | Stores `odd = RN(max(+0.0, d[2l+1]) * w[2l+1])` per Key `t = 0..15`. |
| `fused_reg_q[15:0][PAIR_LANES-1:0]` | `16 × (DOT_P/2) × 32b` | `128 B` / `64 B` | Stores `fused = fma(max(+0.0, d[2l]), w[2l], odd_reg_q[t])` with **independent per-Key `key_we[15:0]`**. |
| `Mul/FMA` units (`mul_fma[PAIR_LANES-1:0]`) | `DOT_P / 2` (`6`-stage, `II = 1`) | `2` / `1` units | Input at `s`, captured at `s + 6`, reusable at `s + 7`. Preserves exact `max(+0.0, d)` (`max(+0.0, -0.0) = +0.0`, `max(+0.0, -x) = +0.0`) and IEEE sign-of-zero (`+0.0 * (-w) = -0.0`, `fma(-0.0, ...)`). |
| `acc_add` | `1` (`6`-stage, `II = 1`) | `1` unit | IEEE binary32 `RN` adder (`s[l]` accumulation and final-chunk 3-stage tree); input at `s`, captured at `s + 6`, reusable at `s + 7`. |

#### Exact CSA cycle-offset schedule (`t_c = l_hi15(c) + 6`)

Before offering the first high beat (`beat_q == 5'd16`, `t == 0`), issue checks `hi_bank_free_o[c[0]]`. A stalled offer leaves ownership and weights unchanged. Only the committed fire pulses `hi_bank_alloc_valid_i`, clears the free bit, and snapshots the weights. Later high beats use that allocation.

Let `l_hi15(c)` be the rising edge on which chunk `c`'s 16th high beat (`t = 15`) fires into [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md). Its response returns on `dot_rsp_valid_i` at `l_hi15(c) + 5` (capturing `hi_bank_q[c[0]][15]` on that edge), so **all 16 Keys of `hi_bank_q[c[0]][0..15]` are registered and ready on `t_c = l_hi15(c) + 6`**. Because chunk `c + 1` issues at least `16` low beats plus `16` high beats after `l_hi15(c)`, consecutive chunks satisfy **`t_{c+1} >= t_c + 32`** (stalls only increase spacing).

For each Key `t = 0..15` (`k = 0..15` in the final-chunk tree):

| Offset from `t_c` (or `t_last`) | Resource driven | Operation and operands | Capture edge | Destination / side effect |
|---|---|---|---|---|
| `t_c + 0..15` | `mul_fma[0..PAIR_LANES-1]` | `odd[l] = RN(max(+0.0, hi_bank_q[c[0]][t][2l+1]) * weight_snap_q[c[0]][2l+1])` | `t_c + 6..21` | Writes `odd_reg_q[t][l]` (first readable `t_c + 7..22`). |
| `t_c + 16..31` | `mul_fma[0..PAIR_LANES-1]` | `fused[l] = fma(max(+0.0, hi_bank_q[c[0]][t][2l]), weight_snap_q[c[0]][2l], odd_reg_q[t][l])` | `t_c + 22..37` | Writes `fused_reg_q[t][l]` via **`key_we[t]`** (readable `t_c + 23..38`). On **`t_c + 31`**, registers **`hi_bank_free_q[c[0]] <= 1'b1`** (first usable `t_c + 32`). |
| `t_c + 24..39` | `acc_add` | Pair `0`: `RN((first_visit ? +0.0 : acc_arr_q[lane0][t]) + fused_reg_q[t][0])` (`lane0 = (DOT_P == 4) ? {c[0], 1'b0} : c[1:0]`) | `t_c + 30..45` | Writes `acc_arr_q[lane0][t]` (first readable `t_c + 31..46`). |
| `t_c + 40..55` (`DOT_P == 4` only) | `acc_add` | Pair `1`: `RN((first_visit ? +0.0 : acc_arr_q[lane1][t]) + fused_reg_q[t][1])` (`lane1 = {c[0], 1'b1}`) | `t_c + 46..61` | Writes `acc_arr_q[lane1][t]` (first readable `t_c + 47..62`). |
| `t_last + 64..79` | `acc_add` | Final-chunk tree stage 1: `p01[k] = RN(s[k][0] + s[k][1])` (`acc_arr_q[0][k] + acc_arr_q[1][k]`) | `t_last + 70..85` | Writes dead **`acc_arr_q[{2'd0, k}]` (`s[k][0]`)** (readable `t_last + 71..86`). |
| `t_last + 80..95` | `acc_add` | Final-chunk tree stage 2: `p23[k] = RN(s[k][2] + s[k][3])` (`acc_arr_q[2][k] + acc_arr_q[3][k]`) | `t_last + 86..101` | Writes dead **`acc_arr_q[{2'd2, k}]` (`s[k][2]`)** (readable `t_last + 87..102`). |
| `t_last + 96..111` | `acc_add` | Final-chunk tree stage 3: `score[k] = RN(p01[k] + p23[k])` (`acc_arr_q[0][k] + acc_arr_q[2][k]`) | `t_last + 102..117` | Writes dead **`acc_arr_q[{2'd1, k}]` (`s[k][1]`)** (readable `t_last + 103..118`). |
| `t_last + 103..118` | Rank converter | Stream registered `s[k][1]` for `k = 0 .. active_live_q - 1`, canonicalize `-0.0 -> +0.0`, map `x[31] ? ~x : (x ^ 32'h8000_0000)` | Edge `t_last + 103..118` | Pulses `csa_rank_wr_valid_o` (`csa_rank_wr_last_grp_o = (grp_is_last_q && k == active_live_q - 1)`), followed by `grp_exec_done_o` at `t_last + 119`. |

Notes on CSA initialization and `-0.0` boundaries:
- `first_visit` is `c < 2` for `DOT_P = 4` (`c == 0` initializes `lanes 0, 1`; `c == 1` initializes `lanes 2, 3`) and `c < 4` for `DOT_P = 2` (`c == 0..3` initializes `lanes 0..3`). Injecting `+0.0` (`32'h0000_0000`) directly into `acc_add` avoids any pre-group clear cycle on `acc_arr_q`.
- All CSA intermediates (`odd`, `fused`, `s[l]`, `p01`, `p23`, `score`) preserve exact IEEE binary32 `RN` sign-of-zero without canonicalization (`+0.0 * (-w) = -0.0`, `fma(-0.0, ...)`). **`-0.0 -> +0.0` canonicalization is applied exclusively at the rank-conversion output** (`t_last + 103..118`) immediately prior to `x[31] ? ~x : (x ^ 32'h8000_0000)`.

#### Zero-hazard proofs across chunk transitions and tree drain

1. **`hi_bank[0:1]` credit release (`t_c + 31` -> usable `t_c + 32`):**
   - Chunk `c` performs its final read of `hi_bank_q[c[0]]` and `weight_snap_q[c[0]]` on **`t_c + 31`** (Key `15`, even term) and sets `hi_bank_free_q[c[0]] <= 1'b1` with **no combinational bypass**, so `hi_bank_free_o[c[0]]` first reads `1'b1` on **`t_c + 32`**.
   - The next chunk targeting bank `c[0]` is `c + 2`. Under zero stalls, `c + 1` issues `32` beats (`l_hi15(c+1) = l_hi15(c) + 32`) and `c + 2` issues `16` low beats (`l_hi15(c) + 33 .. + 48`), making `c + 2`'s earliest first high beat `l_hi0(c+2) >= l_hi15(c) + 49 = t_c + 43` (and earliest capture `t_c + 48`). Because `hi_bank[c[0]]` is already free on `t_c + 32` (`11` cycles ahead of `l_hi0(c+2)`), `openbpu4_idx_issue` never stalls on `hi_bank_free_o` and can never overwrite `hi_bank_q[c[0]]` or `weight_snap_q[c[0]]` before `t_c + 32`.
2. **`odd_reg_q` R/W isolation:**
   - Chunk `c` writes `odd_reg_q[t]` at `t_c + 6 + t` (usable `t_c + 7 + t`), and `fused` reads `odd_reg_q[t]` at `t_c + 16 + t` (`9` cycles of margin after becoming readable).
   - Chunk `c`'s last `odd_reg_q` read (`t = 15`) completes on `t_c + 31`, whereas Chunk `c + 1` cannot write `odd_reg_q[0]` until `>= t_{c+1} + 6 >= t_c + 38` (`7` idle cycles between chunks).
3. **`fused_reg_q` per-Key `key_we[15:0]` overlap safety at `t_c + 54..55` (`DOT_P = 4`):**
   - Within chunk `c`, `fused_reg_q[t]` is captured at `t_c + 22 + t` (usable `t_c + 23 + t`). Pair `0` reads `fused_reg_q[t][0]` at `t_c + 24 + t` (`1` cycle after becoming readable), and Pair `1` reads `fused_reg_q[t][1]` at `t_c + 40 + t`.
   - With minimum spacing `t_{c+1} >= t_c + 32`, Chunk `c + 1` captures `fused_reg_q[k]` (`k = 0..15`) at `>= t_c + 54 + k`, overlapping Chunk `c`'s Pair `1` reads (`t_c + 40..55`) on **`t_c + 54..55`**:
     - On **`t_c + 54`**: Chunk `c + 1` writes **`Key 0`** (`key_we = 16'h0001`), while Chunk `c` reads **`Key 14`** (`fused_reg_q[14][1]`).
     - On **`t_c + 55`**: Chunk `c + 1` writes **`Key 1`** (`key_we = 16'h0002`), while Chunk `c` reads **`Key 15`** (`fused_reg_q[15][1]`).
     - For every Key `k ∈ {0..15}`, Chunk `c + 1`'s write (`>= t_c + 54 + k`) occurs at least `14` edges after Chunk `c`'s last read (`t_c + 40 + k`). Independent per-Key write enables `key_we[15:0]` therefore prevent any R/W hazard. (On `DOT_P = 2`, there is no Pair `1`; reads finish at `t_c + 39`, `15` cycles before `>= t_c + 54`.)
4. **`acc_add` collision freedom and lane revisit spacing:**
   - Chunk `c` uses `acc_add` inputs over `t_c + 24..55` (`DOT_P = 4`) or `t_c + 24..39` (`DOT_P = 2`). Chunk `c + 1` uses `acc_add` inputs at `>= t_{c+1} + 24 >= t_c + 56`. Zero input collision across chunks.
   - Same-lane revisit spacing on `acc_arr_q[lane][t]` is **`>= 64` edges** for `DOT_P = 4` (`c` and `c + 2` share parity `c[0]`; `t_{c+2} >= t_c + 64`) and **`>= 128` edges** for `DOT_P = 2` (`c` and `c + 4` share `c[1:0]`; `t_{c+4} >= t_c + 128`).
   - Within `acc_arr_q`, pre-tree `acc_add` reads and captures on the same edge always target distinct `(lane, key)` addresses: at `t_c + 30..39` write `Key 0..9` vs read `Key 6..15` (`lane 0/2`); at `t_c + 40..45` write `Key 10..15` (`lane 0/2`) vs read `Key 0..5` (`lane 1/3`); at `t_c + 46..55` write `Key 0..9` vs read `Key 6..15` (`lane 1/3`); at `t_c + 56..61` write `Key 10..15` (`lane 1/3` of `c`) vs read `Key 0..5` (`lane 2/0` of `c + 1`).
   - The last pre-tree capture completes at **`t_last + 61`** (`DOT_P = 4`) or `t_last + 45` (`DOT_P = 2`), settling by `t_last + 62` ahead of tree start at `t_last + 64` (`grp_exec_done_o` gates any next group until after `t_last + 118`).
5. **Group cycle budget `T_C = 10 + 32*G + 128`:**
   - With `32*G` consecutive fires from `rel 10`, `l_hi15(last_chunk) = rel 9 + 32*G` and `t_last = rel 15 + 32*G`. The last live rank writes by `t_last + 118`. Completion and slot release occur at `e = t_last + 119 = rel 134 + 32*G`, including for a short group.
   - When the next group exists, its Keys and any required fetch slot are ready, issue has drained and the CSA reservation fires on `e + 1`, the next start is at `rel 135 + 32*G`. The current start was at `rel -1`, so the unstalled interval is `136 + 32*G` (`648` Sim / `1,160` FPGA), two cycles inside the planning budget `T_C` (`650` / `1,162`). Stalls move the last fire or delay the next start. The offsets from the actual `t_last` stay fixed.

<a id="shared-acc-array"></a>

### Shared `64 × 32`-bit FF accumulator array (`acc_arr_q[0:63]`)

`acc_arr_q[0:63]` (`256 B = 2,048` FFs) is mutually exclusive by job mode (`job_init_valid` initializes only when `reduce_drained_o == 1'b1`):

| Mode | Logical indexing | Physical `acc_arr_q[5:0]` index | Concurrent R/W ports and separation |
|---|---|---|---|
| `MSA` (`0`), `E14` (`2`) | `bank ∈ {0, 1}`, `row ∈ {0..31}` | `{bank, row[4:0]}` | Each max comparator may read and update the same FF at `{msa_bank_q, row}` using its pre-edge value. Concurrent selector reads target only the frozen bank, disjoint from active updates. |
| `CSA` (`1`) | `lane ∈ {0..3}`, `key ∈ {0..15}` | `{lane[1:0], key[3:0]}` | Pre-tree accumulation (`t_c + 24..61`) and final-chunk tree (`t_last + 64..118`) access distinct `(lane, key)` indices on every edge. |

**Dead-entry reuse invariants in the CSA final-chunk tree:**
1. **`t_last + 64..79` (`p01`):** Reads `s[k][0]` and `s[k][1]`. Both inputs are dead after `t_last + 64 + k`; `p01[k]` captures into dead `s[k][0]` (`{2'd0, k}`) at `t_last + 70..85` (`key_wr = key_rd - 6` during `t_last + 70..79`).
2. **`t_last + 80..95` (`p23`):** Reads `s[k][2]` and `s[k][3]` while Stage 1 finishes writing `p01[10..15]` (`lane 0` vs `lanes 2, 3`). Both inputs are dead after `t_last + 80 + k`; `p23[k]` captures into dead `s[k][2]` (`{2'd2, k}`) at `t_last + 86..101` (`key_wr = key_rd - 6` during `t_last + 86..95`).
3. **`t_last + 96..111` (`score`):** Reads registered `p01[k]` (ready since `t_last + 71 + k`) and `p23[k]` (ready since `t_last + 87 + k`) while Stage 2 finishes writing `p23[10..15]` (`key_rd = 0..5` vs `key_wr = 10..15`). Captures `score[k]` into dead `s[k][1]` (`{2'd1, k}`, unused since `t_last + 64 + k`) at `t_last + 102..117` (`lane 1` vs read `lanes 0, 2`).
4. **`t_last + 103..118` (rank stream):** Reads registered `acc_arr_q[{2'd1, k}]` (`1` edge after capture at `t_last + 102 + k`) while Stage 3 writes `score[k + 1]` into `{2'd1, k + 1}` — always distinct adjacent Keys.

<a id="live-fault-checks"></a>

### Live numeric error checks (`ERR_IDX_DATA`)

Live scale (`0`, `1`) and weight (`2`) faults are checked on active-chunk consumption inside `openbpu4_idx_issue`. `openbpu4_idx_reduce` checks **live `dot` (`3'd3`) and `reduction` (`3'd4`) outputs on capture**, completely **independent of `abort_i`**, and outputs `reduce_num_fault_o` combinationally on the capture edge so `openbpu4_idx_ctrl` latches `{cookie:32, group:16, lane:6, field:3}` (`57` bits) outside local reset on the first detection edge and suppresses all publication/retirement on that edge (see [Andante-OpenBPU4 §7](../proposal.md#drain)):

| `field` | Checked event (on capture edge) | Live guard | Trigger condition | Exported `lane[5:0]` |
|---|---|---|---|---|
| `3'd3` (`dot`) | Every `dot_rsp_valid_i` (`l + 5` capture), for **both** intermediate `u` (`tag.high == 0`) and final `d` (`tag.high == 1`) | `dot_rsp_i.mask[p] == 1'b1` | `dot_rsp_i.data[p][30:23] == 8'hFF` | `6'(dot_rsp_i.tag.chunk * DOT_P + p)` (`v ∈ 0..63`) |
| `3'd4` (`reduction`) | CSA captures: `odd` (`t_c + 6..21`), `fused` (`t_c + 22..37`), `s[l]` (`t_c + 30..45`, `46..61`), `p01` (`t_last + 70..85`), `p23` (`t_last + 86..101`), `score` (`t_last + 102..117`) | Capture Key index `k < active_live_q` | `result[30:23] == 8'hFF` | `{2'b00, k[3:0]}` (`t ∈ 0..15`) |
| `3'd4` (`reduction`) | `MSA`/`E14` max capture on `dot_rsp_valid_i && dot_rsp_i.tag.high` | `(\|dot_rsp_i.mask) && (dot_rsp_i.tag.t < active_live_q)` | Any live lane `p` (`mask[p] == 1`) updated/selected max `next_max[p][30:23] == 8'hFF` | `{2'b00, dot_rsp_i.tag.t[3:0]}` (`t ∈ 0..15`) |

- **Simultaneous fault resolution:** Across all active `dot` lanes and live `reduction` capture ports firing on the same edge (for example, `fused` capture on Key `8 + j` coinciding with `s[l]` capture on Key `j` and a `dot_rsp_valid_i` capture for chunk `c + 1`), `openbpu4_idx_reduce` selects the candidate with the lowest `(group, lane, field)` (`group = active_group_q`, lowest `lane[5:0]`, then `field = 3'd3` ahead of `3'd4`). `openbpu4_idx_ctrl` applies the identical `(group, lane, field)` total order against `openbpu4_idx_issue` (`fields 0..2`).
- **Fault containment.** MSA/E14 checks each block's final maximum before the next-edge handoff. CSA checks `score[k]` at `t_last + 102 + k` before its own rank write at `t_last + 103 + k`. A fault on Key `k + 1` can coincide with the scheduled write of Key `k`. Abort suppresses that write and cancels the job before export.

### Reset, drain, and SVA rules

- **Reset (`rst_n`) and `cta_clear`:** Synchronous `!rst_n` or `cta_clear` resets active job/group registers, `msa_bank_q <= 1'b0`, `msa_bank_free_q <= 2'b11`, `hi_bank_free_q <= 2'b11`, `mf_*`, `add_*`, `rank_wr_*`, `msa_blk_handoff_pend_q`, `msa_handoff_blk_q`, `msa_handoff_bank_q`, and the valid stages of `mul_fma` and `acc_add`. Payload arrays (`hi_bank_q`, `weight_snap_q`, `odd_reg_q`, `fused_reg_q`, `acc_arr_q`) stay unreset behind valid/ownership masks. `cta_clear` does not reset `openbpu4_idx_ctrl`'s `57`-bit first-fault latch.
- **Detection and cancellation.** Compute `reduce_num_fault_o` from the raw `dot_rsp_valid_i`, pre-edge arithmetic pipeline valid bits, live masks and candidate results. No check depends on a write enable, `rst_n` or `abort_i`. Same-edge cluster abort drives core `rst_n` low. Only `rst_n && !cta_clear` permits normal writes, allocations, pipeline launches, group completion, slot release, block handoff or rank publication. Reset discards pending work.
- **Drain (`reduce_drained_o`):** Asserted iff no group is active (`!active_q`), no `mul_fma` or `acc_add` stage holds valid work, no rank stream, done/ready pulse, or MSA block handoff is pending (`!msa_blk_handoff_pend_q`, so `ST_FINISH` waits for the pending handoff), `hi_bank_free_o == 2'b11`, and `msa_bank_free_o == 2'b11` (all frozen MSA banks released by `openbpu4_idx_select`).
- **SVA assertions for `DOT_P ∈ {2, 4}`.** Cancel outstanding normal timing and ownership obligations on `!rst_n || cta_clear`. Check fault detection and action suppression on the cancellation edge itself.
  1. **No `hi_bank` overwrite before `t_c + 32`:** `hi_bank_alloc_valid_i |-> hi_bank_free_o[hi_bank_alloc_par_i]`; `dot_rsp_valid_i && (mode_q == 2'd1) && dot_rsp_i.tag.high |-> !hi_bank_free_o[dot_rsp_i.tag.chunk[0]]`; and `hi_bank_free_o[b]` remains `0` through `t_c + 31`, transitioning `0 -> 1` only from `t_c + 32` (never bypassed combinationally on `t_c + 31`).
  2. **No `fused_reg_q` same-Key R/W hazard:** On any edge where `fused_cap_valid` drives `key_we[k_wr]` (`1'b1`) and `acc_add` reads `fused_reg_q[k_rd]`, assert `k_wr != k_rd` (covering `t_c + 54..55` for `DOT_P = 4`), and assert `odd_reg_q` capture Key != read Key.
  3. **Independent accesses.** At most one requester drives `acc_add` per edge. For each enabled `acc_arr_q` write, require a distinct address for every concurrent independent read, including active selector reads against MSA writes and CSA accumulation, tree and rank reads against adder writeback. A max comparator's own read of the pre-edge FF and conditional writeback to that row form one legal read-modify-write.
  4. **MSA/E14.** On the actual final high response `e`, assert completion and slot release. At `e + 1` require `msa_blk_ready_valid_o` iff the completed group had `group[2:0] == 3'd7`. For `0..6` assert no handoff and no bank toggle. Every handoff must follow a block-ending completion. At block start require `msa_bank_q == grp_exec_cfg.group[3]` and `msa_bank_free_o[msa_bank_q]`. Require `msa_bank_rel_i[b] |-> !msa_bank_free_o[b]`.
  5. **CSA and cadence.** Require exactly `active_live_q` ordered rank writes from `t_last + 103` and completion and slot release at `t_last + 119`. Check start intervals of `16 + 32*G` for MSA/E14 and `136 + 32*G` for CSA only with uninterrupted issue from `rel 10`, `l + 5` returns and all successor start conditions met at `e + 1`.
  6. **Drain and faults.** Require `cta_clear |-> reduce_drained_o`. On every live nonfinite due event, assert the winning fault on that edge even on abort. On `!rst_n || cta_clear`, assert no payload writes, completion, release, handoff or rank pulses.

## Submodules

None. `openbpu4_idx_reduce` is a self-contained leaf module instantiating parameterized IEEE binary32 `RN` arithmetic pipelines (`DOT_P/2` `Mul/FMA` units and `1` `acc_add` adder) and the shared `64 × 32`-bit `acc_arr_q` FF array.
