# openbpu4_cmd_router

## Description

Per-core non-blocking `CUSTOM-2` (`opcode = 0x5b`, `funct7 = 0, 1`) command router (`req[8]`/`rsp[8]` across warps `wid = 0..7`) and core drain controller (`WAIT_MMA`, `WAIT_DXA`, `FENCE.ASYNC.SMEM`, `FENCE.GMEM`, and `END_WARP -> cta_clear`). Arbitrates round-robin **only among dynamically eligible warps** so a warp stalled on queue saturation, active-window overlap, `MMA` dependency overlap, or fence drain never head-of-line-blocks sibling warps. Enforces the strict 3-step check order—(1) immediate static legality (`UINT32_MAX`, zero mutation), (2) dynamic hazard interlocks (`win_active_i` before `valid_q` for `MMA`; `win_busy` and `mma_blocks_win` before `valid_q` for `READ`/`LD16`/`ST16`) and target capacity checks, and (3) dynamic `valid_q`/descriptor/barrier state checks and queue admission—so unchecked-`rd` `ST16` cleanly stalls younger overlapping `MMA`s until `e_st_ack + 1` instead of falsely rejecting `valid_q == 0` or racing RAW/WAW hazards. See [supported instructions](../../supported_instructions.md).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples `req_q`, `rsp_hold_q`, round-robin cursors, park state, and `cta_clear_o`. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset; clears ingress/egress buffers, cursors, park bits, and drain FSM. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](openbpu4_cluster_top.md#memory-map) | Level (`>= 16 MiB`, up to `4 GiB`). Checked on `DXA_DESC` 65-bit DDR aperture validation. |
| `req[8]` | Input | [custom2_req_t](#router-types) (`147` bits) | `openbpu4_simt_core` EXU | Transfer on `req[w].fire` (`ready = !req_q[w].valid && !cta_closing_q`). Per-warp `funct7 = 0, 1` command. |
| `rsp[8]` | Output | [custom2_sync_rsp_t](#router-types) (`42` bits) | `openbpu4_simt_core` WBU | Transfer on `rsp[w].fire`. Immediate synchronous status (`{wid, rd, is_async_win, park_warp, status}`). |
| `warp_waiting_o` | Output | `8` bits (`[7:0]`) | `openbpu4_simt_core` scheduler | Level (`bar_warp_waiting_i` OR `drain_wait_q`). Parks warp `w` across fetch/issue while `1`. |
| `warp_woke_o` | Output | `8` bits (`[7:0]`) | `openbpu4_simt_core` scheduler | Combinational `1`-cycle pulse (`bar_warp_woke_i` OR `drain_woke`) waking parked warp `w` for `e + 1`. |
| `lsu_smem_store_inflight_i` | Input | `1` bit | `openbpu4_simt_core` LSU | Level asserted while any warp `LSU` SMEM store has not yet reached `openbpu4_smem_fabric`. |
| `lsu_gmem_store_inflight_i` | Input | `1` bit | `openbpu4_simt_core` LSU | Level asserted while any warp `LSU` DDR store has not yet reached `openbpu4_l1d_cache`. |
| `cta_close_req_i` | Input | `1` bit | `openbpu4_simt_core` CTA ctrl | Level asserted when the final active warp executes `END_WARP` to drain and release the CTA. |
| `cta_close_ack_o` | Output | `1` bit | `openbpu4_simt_core` CTA ctrl | `1`-cycle pulse acknowledging full core drain and `cta_clear_o` teardown. |
| `cta_clear_o` | Output | `1` bit | All core async modules | `1`-cycle synchronous teardown pulse resetting TMEM `valid_q`, DXA `desc_valid`, commit masks, and barriers. |
| `mma_cmd` | Output | [mma_cmd_t](../tensor_core/openbpu4_tc_mma_engine.md#mma-command) (`76` bits) | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Transfer on `mma_cmd.fire`. Dispatched only after Step 1–3 legality, hazard, and `valid_map_i` checks pass. |
| `win_qry_rg`, `win_qry_col`, `win_qry_is_ld16` | Output | `2`, `9`, `1` bits | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational overlap query driven by the selected window-probe candidate warp. |
| `mma_live_rd_overlap`, `mma_live_wr_overlap` | Input | `1`, `1` bits | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational overlap indications for `READ`/`LD16` (`rd_overlap`) and `ST16` (`wr_overlap`). |
| `mma_any_live_i` | Input | `1` bit | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | Level (`rec_count_q != 0`), gating `WAIT_MMA` and `cta_clear_o`. |
| `commit_req` | Output | [commit_req_t](../tensor_core/openbpu4_tc_commit_tracker.md#commit-contract) (`7` bits) | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md) | Transfer on `commit_req.fire` (`{wid:3, bar_slot:4}`). |
| `commit_any_live_i` | Input | `1` bit | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md) | Level (`occupied_q != '0` or `uncommitted_mask_q != '0`), gating `WAIT_MMA` and `cta_clear_o`. |
| `valid_map_i` | Input | `4 × 512` bits (`2,048` bits) | [TMEM fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) | Registered `valid_q` bitmap checked in Step 3 for `MMA` inputs and `READ`. |
| `mma_valid_set_en`, `mma_valid_d_rg`, `mma_valid_d_col`, `mma_valid_n_code` | Output | `1`, `2`, `9`, `2` bits | [TMEM fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) | Driven on `mma_cmd.fire` to set `valid_q[d_rg][d_col +: N] <= '1`. |
| `tmem_drained_i` | Input | `1` bit | [TMEM fabric](../tmem/openbpu4_tmem_fabric.md) | Level gating `cta_clear_o`. |
| `win_cmd` | Output | [win_cmd_t](../tmem/openbpu4_tmem_window.md#window-types) (`21` bits) | [TMEM window](../tmem/openbpu4_tmem_window.md) | Transfer on `win_cmd.fire` (`{wid, rd, op, rg, col}`). |
| `win_active_i` | Input | [win_active_t](../tmem/openbpu4_tmem_window.md#window-types) (`22` bits) | [TMEM window](../tmem/openbpu4_tmem_window.md#window-interlock) | Registered level (`{busy, is_st16, rg, col_lo, col_hi}`) checked in Step 2 before `valid_map_i` for `MMA`. |
| `win_drained_i` | Input | `1` bit | [TMEM window](../tmem/openbpu4_tmem_window.md) | Level gating `cta_clear_o`. |
| `dxa_desc_wr_valid`, `dxa_desc_wr` | Output | `1` bit, [dxa_desc_wr_t](../dxa/openbpu4_dxa_engine.md#dxa-types) (`111` bits) | [DXA engine](../dxa/openbpu4_dxa_engine.md) | Pulses on legal `DXA_DESC` admission (`{slot:3, desc:108}`). |
| `dxa_desc_valid_i`, `dxa_desc_i` | Input | `8` bits, `8 × 108` bits | [DXA engine](../dxa/openbpu4_dxa_engine.md) | Registered DXA descriptor valid bits and fields read during `DXA_ISSUE_1D` Step 3 check. |
| `dxa_issue_req` | Output | [dxa_issue_req_t](../dxa/openbpu4_dxa_engine.md#dxa-types) (`88` bits) | [DXA engine](../dxa/openbpu4_dxa_engine.md) | Transfer on `dxa_issue_req.fire` carrying resolved `{global_addr, smem_row, tile_lines, bar_en, bar_slot}`. |
| `dxa_drained_i` | Input | `1` bit | [DXA engine](../dxa/openbpu4_dxa_engine.md#complete-tx) | Level gating `WAIT_DXA` and `cta_clear_o`. |
| `bar_router_req_valid`, `bar_router_req` | Output | `1` bit, [bar_router_req_t](../barrier/openbpu4_barrier_unit.md#barrier-types) (`34` bits) | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Single-cycle combinational request for `BAR_INIT`, `EXPECT_TX`, `ARRIVE_EXPECT_TX`, `PHASE_TEST`, `PHASE_WAIT`. |
| `bar_router_rsp` | Input | [bar_router_rsp_t](../barrier/openbpu4_barrier_unit.md#barrier-types) (`34` bits) | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Combinational reply (`{legal, park_warp, status}`) forwarded to `rsp[w]`. |
| `bar_valid_i` | Input | `16` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Registered `valid_q[15:0]` checked on `MMA_COMMIT` and `DXA_ISSUE_1D` admission. |
| `bar_warp_waiting_i`, `bar_warp_woke_i`, `bar_drained_i` | Input | `8`, `8`, `1` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md#phase-wait) | `PHASE_WAIT` parking level, `1`-cycle wakeup pulse, and barrier drain status. |
| `smem_lsu_wr_drained_i`, `smem_drained_i` | Input | `1`, `1` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#arbitration) | `LSU` SMEM write drain (`FENCE.ASYNC.SMEM`) and full SMEM drain (`cta_clear_o`). |
| `l1d_fence_req` | Output | Event without payload | [L1D cache](../cache/openbpu4_l1d_cache.md#fence-gmem) | Transfer on `l1d_fence_req.fire` when initiating `FENCE.GMEM` drain + flash-clear. |
| `l1d_fence_done_i` | Input | `1` bit | [L1D cache](../cache/openbpu4_l1d_cache.md#fence-gmem) | `1`-cycle pulse completing `FENCE.GMEM` and unparking waiting warp(s). |

```mermaid
flowchart LR
    REQ["req[0..7] (147b)"] --> REQQ["8x req_q[w]"]
    REQQ --> S1["Step 1: Static legality & bounds"]
    REQQ --> S2["Step 2: win_active / mma_blocks_win / cap"]
    S1 & S2 --> ARB["Non-blocking RR Arbiter (eligible warps only)"]
    ARB -->|"Step 1 fail"| REJ["Immediate UINT32_MAX (zero mutation)"]
    ARB -->|"Legal"| S3["Step 3: valid_q / desc / bar_valid"]
    S3 -->|"Pass"| DIS["mma_cmd / commit_req / win_cmd / dxa / bar / drain"]
    S3 -->|"Fail"| REJ
    DIS & REJ --> RSPH["rsp_hold_q[0..7] -> rsp[0..7] (42b)"]
    DRAIN["Drain FSM (WAIT / FENCE / END_WARP)"] -->|"warp_waiting_o / warp_woke_o / cta_clear_o"| CTL["Warp Scheduler & Core CTA Teardown"]
```

## Functionality

Clocking, active-low synchronous reset `rst_n`, and `fire = valid && ready` handshakes follow [common protocol](openbpu4_cluster_top.md#common-protocol).

<a id="router-types"></a>

### Router channel encodings and instruction decode

All packed interface fields order high-to-low:

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `custom2_req_t` | `funct7_bit` (`instr[25]`), `funct3`, `rd`, `simt_mask`, `rs1_uniform`, `rs2_uniform`, `rs1`, `rs2` | `1`, `3`, `5`, `8`, `1`, `1`, `64`, `64` | `147` |
| `custom2_sync_rsp_t` | `wid`, `rd`, `is_async_win`, `park_warp`, `status` | `3`, `5`, `1`, `1`, `32` | `42` |

Each `(funct7_bit, funct3)` decodes to its execution domain and synchronous response mode:

| `funct7_bit` | `funct3` | Instruction | Target domain | Legal `rsp` (`is_async_win`, `park_warp`, `status`) |
| ---: | ---: | --- | --- | --- |
| `0` | `0` | `MMA` | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | `(0, 0, 32'd0)` on admission; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `1` | `MMA_COMMIT` | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md) | `(0, 0, 32'd0)` on snapshot; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `2` | `WAIT_MMA` | Drain controller | `(0, !mma_idle, 32'd0)` (`park_warp=1` until `!mma_any_live_i && !commit_any_live_i`) |
| `0` | `3` | `READ` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`rd` written via `async_ireg_wr`); `(0, 0, UINT32_MAX)` on rejection |
| `0` | `4` | `DXA_DESC` | [DXA engine](../dxa/openbpu4_dxa_engine.md) | `(0, 0, 32'd0)` on slot update; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `5` | `DXA_ISSUE_1D` | [DXA engine](../dxa/openbpu4_dxa_engine.md) | `(0, 0, 32'd0)` on FIFO push; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `6` | `LD16` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`f0..f15` via `win_freg_wr`, `rd` via `async_ireg_wr`); `(0, 0, UINT32_MAX)` on rejection |
| `0` | `7` | `ST16` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`rd` via `async_ireg_wr` at `e_st_ack`); `(0, 0, UINT32_MAX)` on rejection |
| `1` | `0` | `BAR_INIT` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, 32'd0)` or `(0, 0, UINT32_MAX)` |
| `1` | `1` | `EXPECT_TX` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, 32'd0)` or `(0, 0, UINT32_MAX)` |
| `1` | `2` | `ARRIVE_EXPECT_TX` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, {31'd0, pre_parity})` or `(0, 0, UINT32_MAX)` |
| `1` | `3` | `PHASE_TEST` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, {31'd0, flipped})` or `(0, 0, UINT32_MAX)` |
| `1` | `4` | `PHASE_WAIT` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, park_warp, 32'd1)` or `(0, 0, UINT32_MAX)` |
| `1` | `5` | `WAIT_DXA` | Drain controller | `(0, !dxa_drained_i, 32'd0)` (`park_warp=1` until `dxa_drained_i`) |
| `1` | `6` | `FENCE.ASYNC.SMEM` | Drain controller | `(0, !smem_wr_idle, 32'd0)` (`park_warp=1` until `smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i`) |
| `1` | `7` | `FENCE.GMEM` | Drain controller | `(0, 1'b1, 32'd0)` (`park_warp=1` until [L1D](../cache/openbpu4_l1d_cache.md#fence-gmem) `l1d_fence_done_i`) |

<a id="admission-order"></a>

### Non-blocking round-robin arbitration and strict 3-step check order

Each warp `w` (`0..7`) owns a `1`-entry input register `req_q[w]` (`req[w].ready = !req_q[w].valid && !cta_closing_q`) and a `1`-entry response hold register `rsp_hold_q[w]` (`rsp[w].valid` forwards directly on the same cycle when `rsp[w].ready == 1'b1`, or latches into `rsp_hold_q[w]` if `!rsp[w].ready`, gating re-selection of warp `w` until `rsp[w].fire`).

#### Non-blocking warp eligibility (zero head-of-line blocking)

On every rising edge, each warp `w` with `req_q[w].valid && !rsp_hold_q[w].valid` evaluates `eligible[w]`:
- If **Step 1 (static legality) fails**, `eligible[w] = 1'b1` immediately regardless of backend queue fullness, `win_active_i`, or `mma_blocks_win`. An illegal command never stalls behind busy queues and immediately rejects with `UINT32_MAX`.
- If **Step 1 passes**, `eligible[w] = step2_hazard_clear[w] && (step3_reject_immediate[w] || target_cap_ready[w])`:
  - `target_cap_ready[w]` reads the **purely registered** capacity-ready output of the target unit (`mma_cmd_ready`, `commit_req_ready`, `win_cmd_ready`, `dxa_issue_req_ready`, or `l1d_fence_req_ready`, each independent of `*_valid` per [common protocol](openbpu4_cluster_top.md#common-protocol); `DXA_DESC`, `BAR_*`, and `WAIT_*` are always capacity-ready). When `step2_hazard_clear[w]` holds and registered Step 3 validation fails (`step3_reject_immediate[w] == 1'b1`, such as `valid_map_i == 0` for `MMA` or `READ`, `!bar_valid_i` for `MMA_COMMIT`, or invalid descriptor/bounds for `DXA_ISSUE_1D`), warp `w` rejects immediately with `UINT32_MAX` without stalling behind a full target queue.
  - For `READ`/`LD16`/`ST16` candidates passing Step 1 with `win_cmd_ready == 1'b1`, a separate rotating probe cursor `win_probe_rr_q[2:0]` selects **at most one** window candidate per cycle to drive `{win_qry_rg, win_qry_col, win_qry_is_ld16}` (`win_qry_is_ld16 = 1'b1` for `LD16`/`ST16`, `1'b0` for `READ`) and inspect `mma_blocks_win` (`mma_live_rd_overlap` for `READ`/`LD16`; `mma_live_wr_overlap` for `ST16`). If `mma_blocks_win == 1'b1`, that candidate has `step2_hazard_clear[w] = 1'b0` and `win_probe_rr_q` advances past `w` on the rising edge, guaranteeing both non-window sibling warps (`MMA`, `DXA`, `BAR_*`) and disjoint window warps progress with zero head-of-line blocking.
- The main arbiter scans `w = (rr_ptr_q + k) mod 8` (`k = 0..7`) and selects the first warp with `eligible[w] == 1'b1`, advancing `rr_ptr_q <= (winner + 1) mod 8` on admission/rejection.

#### Strict 3-step check order

For the evaluated instruction on warp `w`, checks execute strictly in order **Step 1 -> Step 2 -> Step 3**:

1. **Step 1 — Immediate static legality & bounds (zero state mutation; returns `UINT32_MAX` if false):**
   - **Common checks (`funct7 = 0, 1`):** `simt_mask == 8'hFF`, `rs1_uniform == 1'b1`, `rs2_uniform == 1'b1`.
   - **`MMA` `(0, 0)`:** Reserved bits zero (`rs1[23:18]`, `rs1[39:35]`, `rs1[63:51]`, `rs2[39:22]`, `rs2[63:51]`); `n_code != 2'd3` (`N = 8 << n_code`); `fmt != 2'd3`; zeroing (`!a_tmem -> a_rg == 0`; `fmt != 2 -> sa_rg == 0 && sa_col == 0 && sb_rg == 0 && sb_col == 0`); alignment & bounds (`!a_tmem`: `a_addr[6:0] == 0 && a_addr + 256 <= 65536`; `a_tmem`: `a_addr[15:9] == 0 && a_addr[1:0] == 0 && a_col + 8 <= 512`; `b_offset[6:0] == 0 && b_offset + 32*N <= 65536`; `d_col[1:0] == 0 && d_col + N <= 512`; `fmt == 2`: `sb_col + (N >> 3) <= 512`); and intra-command disjointness between `(d_rg, [d_col, d_col + N))` and `TMEM A` (`a_tmem`), `sa` (`fmt == 2`), and `sb` (`fmt == 2`).
   - **`MMA_COMMIT` `(0, 1)`:** `rs1[63:4] == 0 && rs2 == 0`.
   - **`READ` `(0, 3)`:** `rs1[63:18] == 0 && rs1[15:9] == 0 && rs2 == 0`.
   - **`LD16` `(0, 6)` / `ST16` `(0, 7)`:** `rs1[63:18] == 0 && rs1[15:9] == 0 && rs2 == 0 && (rs1[8:0] <= 9'd496)`.
   - **`DXA_DESC` `(0, 4)`:** `rs2[5] == 0 && rs2[63:48] == 0 && rs1[5:0] == 0 && (tile_lines inside {[1:512]}) && (total_bursts >= 2*tile_lines)` plus full 65-bit non-wrapping DDR aperture check `[global_base, global_base + (total_bursts << 6))` strictly inside `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes_i)`.
   - **`DXA_ISSUE_1D` `(0, 5)`:** `rs1[63:24] == 0 && rs1[6:0] == 0 && (bar_en || bar_slot == 0)`.
   - **`BAR_*` `(1, 0..4)`:** `rs1[63:4] == 0`, plus `BAR_INIT`: `rs2[63:8] == 0 && rs2[7:0] >= 8'd1`; `EXPECT_TX` / `ARRIVE_EXPECT_TX`: `rs2[63:24] == 0`; `PHASE_TEST` / `PHASE_WAIT`: `rs2[63:1] == 0`.
   - **`WAIT_*` / `FENCE.*`:** `rs1 == 0 && rs2 == 0`.

2. **Step 2 — Dynamic hazard interlocks & capacity gates (stalls ONLY warp `w` when false):**
   - **Active-window interlock BEFORE `valid_q` for `MMA`:** Inspect registered `win_active_i` (`{busy, is_st16, rg, col_lo, col_hi}` from [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md#window-interlock)):
     - If `win_active_i.busy && win_active_i.is_st16`: stall `MMA` whenever `(win_active_i.rg == d_rg)` and `[d_col, d_col + N - 1]` overlaps `[col_lo, col_hi]` (`D`/`old C`), OR `(a_tmem && win_active_i.rg == a_rg)` and `[a_col, a_col + 7]` overlaps `[col_lo, col_hi]`, OR `(fmt == 2 && win_active_i.rg == sa_rg && sa_col >= col_lo && sa_col <= col_hi)`, OR `(fmt == 2 && win_active_i.rg == sb_rg)` and `[sb_col, sb_col + (N >> 3) - 1]` overlaps `[col_lo, col_hi]`.
     - If `win_active_i.busy && !win_active_i.is_st16` (`LD16`/`READ` active): stall `MMA` whenever `(win_active_i.rg == d_rg)` and `[d_col, d_col + N - 1]` overlaps `[col_lo, col_hi]`.
     - **Why Step 2 precedes Step 3 (`valid_q`):** If software issues an unchecked-`rd` `ST16(rg, col)` (`rd = x0` or without reading `rd`) followed immediately by an overlapping younger `MMA` consuming those columns (or `ST16` on warp `0` followed by `MMA` on warp `1`), `valid_q[rg][col +: 16]` remains `0` until `ST16`'s final bank ACK edge `e_st_ack`. Checking `win_active_i` in Step 2 stalls the overlapping `MMA` until **`e_st_ack + 1`**, when `win_active_i.busy` clears and `valid_map_i` simultaneously reflects `16'hffff`—preventing false `valid_q == 0` rejections and RAW/WAW races.
     - Once `!win_overlap` holds, evaluate `valid_map_i` in Step 3: if source validity fails, reject immediately with `UINT32_MAX` without waiting on a full 4-record queue (`mma_cmd_ready`); otherwise require `mma_cmd_ready == 1'b1` before firing `mma_cmd`.
   - **`win_busy` & `mma_blocks_win` BEFORE `valid_q` for `READ` / `LD16` / `ST16`:**
     - Stall if `!win_cmd_ready` (`win_active_i.busy || ireg_hold_busy`, denoted `win_busy`).
     - Stall if `mma_blocks_win` (`mma_live_rd_overlap` for `READ`/`LD16`; `mma_live_wr_overlap` for `ST16`)—protecting `READ`/`LD16`/`ST16` against older in-flight `MMA` records while allowing disjoint `(rg, col)` windows to run concurrently.
   - **Queue/fence gates:** `MMA_COMMIT` checks `bar_valid_i[bar_slot] == 1'b1` first (rejecting uninitialized slots immediately) and waits on `commit_req_ready`; `DXA_ISSUE_1D` validates descriptor/aperture/barrier bounds first and waits on `dxa_issue_req_ready`; `FENCE.GMEM` checks `!lsu_gmem_store_inflight_i && l1d_fence_req_ready` (if a sibling warp already triggered `FENCE.GMEM`, wait for `!l1d_fence_busy_q`).

3. **Step 3 — Dynamic `valid_q` / descriptor / barrier state check & atomic dispatch:**
   - **`MMA`:** Verify `valid_map_i` (`TMEM A`, `old C` if `accum`, `sa`/`sb` if `fmt == 2`). If `0`, reject with `UINT32_MAX` and zero mutation; if `1`, fire `mma_cmd` (asserting `mma_valid_set_en` to [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) on `mma_cmd.fire`) and return `0`.
   - **`READ`:** Verify `valid_map_i[rg][col] == 1'b1`. If `0`, reject with `UINT32_MAX`; if `1`, fire `win_cmd` and return `is_async_win = 1, status = 0`.
   - **`LD16` / `ST16`:** Fire `win_cmd` and return `is_async_win = 1, status = 0` (`LD16` masks unwritten columns to `32'hffff_ffff` inside `openbpu4_tmem_window`).
   - **`DXA_ISSUE_1D`:** Verify `dxa_desc_valid_i[desc_slot] == 1'b1`, `!bar_en || bar_valid_i[bar_slot] == 1'b1`, overflow-free `off = elem_coord << elem_log2`, `off[5:0] == 0`, overflow-free `(off >> 6) + 2*L <= T`, and `smem_offset + 128*L <= 65536`. If any fails, reject with `UINT32_MAX`; else fire `dxa_issue_req` and return `0`.
   - **`BAR_INIT` / `EXPECT_TX` / `ARRIVE_EXPECT_TX` / `PHASE_TEST` / `PHASE_WAIT`:** Assert `bar_router_req_valid = 1'b1` and forward `bar_router_rsp` (`{legal, park_warp, status}`) to `rsp[w]` within the same cycle.

<a id="drain-control"></a>

### Drain controller (`WAIT_*`, `FENCE.*`, and `END_WARP -> cta_clear`)

1. **Per-warp wait/fence parking (`drain_wait_q[7:0]`):**
   When warp `w` executes a legal `WAIT_MMA`, `WAIT_DXA`, `FENCE.ASYNC.SMEM`, or `FENCE.GMEM`:
   - Track per-warp wait kind (`WAIT_NONE`, `WAIT_MMA`, `WAIT_DXA`, `WAIT_FENCE_SMEM`, `WAIT_FENCE_GMEM`).
   - **Fast-path completion (`park_warp = 0`):** If `WAIT_MMA` sees `!mma_any_live_i && !commit_any_live_i`, `WAIT_DXA` sees `dxa_drained_i`, or `FENCE.ASYNC.SMEM` sees `smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i` on the admission edge, respond immediately with `park_warp = 0, status = 0` without parking.
   - **Parked path (`park_warp = 1`):** Otherwise (and always for `FENCE.GMEM`, which waits for `l1d_fence_req.fire` -> `wb_q` drain -> `l2_core_wr_drained` -> `1`-cycle L1D flash clear), return `rsp[w] = {wid: w, rd, is_async_win: 0, park_warp: 1, status: 0}` and set the warp's `drain_wait_q[w]` bit.
   - **Wakeup (`warp_waiting_o`, `warp_woke_o`):** Export `warp_waiting_o = bar_warp_waiting_i | drain_wait_active` (`drain_wait_active` combines the four `drain_wait_q` bits per warp). On the rising edge a parked condition satisfies (`!mma_any_live_i && !commit_any_live_i` for `WAIT_MMA`; `dxa_drained_i` for `WAIT_DXA`; `smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i` for `FENCE.ASYNC.SMEM`; `l1d_fence_done_i` for `FENCE.GMEM`), pulse `drain_woke[w] = 1'b1` (`warp_woke_o = bar_warp_woke_i | drain_woke`) and clear `drain_wait_q[w] <= WAIT_NONE` so warp `w` resumes fetch/issue on the next rising edge.

2. **`END_WARP -> cta_clear_o` CTA teardown:**
   When `openbpu4_simt_core` asserts `cta_close_req_i` on the final warp's `END_WARP`:
   - `cta_closing_q <= 1'b1` blocks new `req[w]` admissions (`req[w].ready = 0`).
   - Wait until **all** core queues, buffers, and fabrics report drained:
     `all_drained = (req_valid_vec == 8'h00) && (rsp_hold_valid_vec == 8'h00) && !mma_any_live_i && !commit_any_live_i && dxa_drained_i && win_drained_i && bar_drained_i && smem_drained_i && tmem_drained_i && (drain_wait_active == 8'h00)`.
   - On the rising edge `all_drained == 1'b1`, latch per-CTA E14 counters (before reset), pulse **`cta_clear_o = 1'b1`** and **`cta_close_ack_o = 1'b1`** for `1` cycle, and clear `cta_closing_q <= 1'b0` so the next CTA can launch via `START_WARP`.

### Reset, drain, and SVA rules

- `!rst_n` clears `req_q`, `rsp_hold_q`, `rr_ptr_q`, `win_probe_rr_q`, `drain_wait_q`, `cta_closing_q`, `cta_clear_o`, and `cta_close_ack_o` to `0`.
- Simulation assertions verify on every rising edge:
  1. `cta_clear_o |-> (!mma_any_live_i && !commit_any_live_i && dxa_drained_i && win_drained_i && bar_drained_i && smem_drained_i && tmem_drained_i)`.
  2. Never assert `mma_cmd.valid`, `commit_req.valid`, `win_cmd.valid`, `dxa_desc_wr_valid`, `dxa_issue_req.valid`, or `bar_router_req_valid` when Step 1 static checks fail.
  3. While `win_active_i.busy && win_active_i.is_st16`, no overlapping `mma_cmd.fire` occurs (`mma_cmd.fire` resumes at `e_st_ack + 1` at the earliest).
  4. `mma_cmd.fire |-> mma_valid_set_en` (and `mma_cmd.valid` is asserted only when Step 1, Step 2, and Step 3 `valid_map_i` checks pass).
  5. `warp_woke_o[w] |-> $past(warp_waiting_o[w])` and `##1 !warp_waiting_o[w]`.

## Submodules

None. `openbpu4_cmd_router` coordinates sibling core modules (`openbpu4_tc_mma_engine`, `openbpu4_tc_commit_tracker`, `openbpu4_tmem_window`, `openbpu4_tmem_fabric`, `openbpu4_dxa_engine`, `openbpu4_barrier_unit`, `openbpu4_smem_fabric`, and `openbpu4_l1d_cache`) directly.
