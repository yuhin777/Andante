# openbpu4_cmd_router

## Description

Per-core non-blocking `CUSTOM-2` (`opcode = 0x5b`, `funct7 = 0, 1`) command router (`req[8]`/`rsp[8]` across warps `wid = 0..7`) and core drain controller (`WAIT_MMA`, `WAIT_TMA`, `FENCE.ASYNC.SMEM`, `FENCE.GMEM`, and `END_WARP -> cta_clear`). Arbitrates round-robin **only among dynamically eligible warps** so a warp stalled on queue saturation, active-window overlap, `MMA` dependency overlap, or fence drain never head-of-line-blocks sibling warps. Enforces the strict 3-step check order—(1) immediate static legality (`UINT32_MAX`, zero mutation), (2) dynamic hazard interlocks (`win_active_i` before `valid_q` for `MMA`; `win_busy` and `mma_blocks_win` before `valid_q` for `READ`/`LD16`/`ST16`) and target capacity checks, and (3) dynamic `valid_q`/descriptor/barrier state checks and queue admission—so unchecked-`rd` `ST16` cleanly stalls younger overlapping `MMA`s until `e_st_ack + 1` instead of falsely rejecting `valid_q == 0` or racing RAW/WAW hazards. See [supported instructions](../../supported_instructions.md).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples `req_q`, `rsp_hold_q`, round-robin cursors, park state, and `cta_clear_o`. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset; clears ingress/egress buffers, cursors, park bits, and drain FSM. |
| `fold_next_i` | Input | 10 bits | Folded admission | Exact next ordinal, or sentinel 512. |
| `memory_pending_o` | Output | 1 bit | AMO quiescence | Includes offers and ungranted native TMA issue or GMEM fence requests. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](openbpu4_cluster_top.md#memory-map) | Level (`>= 16 MiB`, up to `4 GiB`). Checked on `TMA_DESC` 65-bit DDR aperture validation. |
| `req[8]` | Input | [custom2_req_t](#router-types) (`148` bits) | `openbpu4_simt_core` EXU | Transfer on `req[w].fire`. One native command or an enabled submit. See [eligibility](#admission-order). |
| `rsp[8]` | Output | [custom2_sync_rsp_t](#router-types) (`42` bits) | `openbpu4_simt_core` WBU | Transfer on `rsp[w].fire`. Stable decision (`{wid, rd, is_async_win, park_warp, status}`). `park_warp` records admission history. |
| `warp_waiting_o` | Output | `8` bits (`[7:0]`) | `openbpu4_simt_core` scheduler | Registered condition wait (`bar_warp_waiting_i` OR `drain_wait_active`). SIMT also gates issue on pending retirement. |
| `warp_woke_o` | Output | `8` bits (`[7:0]`) | `openbpu4_simt_core` scheduler | One-cycle pulse (`bar_warp_woke_i` OR `drain_woke`) captured by SIMT even under response backpressure. |
| `lsu_smem_store_inflight_i` | Input | `1` bit | `openbpu4_simt_core` LSU | Level asserted while any warp `LSU` SMEM store has not yet reached `openbpu4_smem_fabric`. |
| `lsu_gmem_store_inflight_i` | Input | `1` bit | `openbpu4_simt_core` LSU | Level asserted while any warp `LSU` DDR store has not yet reached `openbpu4_l1d_cache`. |
| `cta_close_req_i` | Input | `1` bit | `openbpu4_simt_core` CTA ctrl | Level asserted when the final active warp executes `END_WARP` to drain and release the CTA. |
| `cta_close_ack_o` | Output | `1` bit | `openbpu4_simt_core` CTA ctrl | `1`-cycle pulse acknowledging full core drain and `cta_clear_o` teardown. |
| `cta_clear_o` | Output | `1` bit | All core async modules | `1`-cycle synchronous teardown pulse resetting TMEM `valid_q`, TMA `desc_valid`, commit masks, and barriers. |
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
| `tma_desc_wr_valid`, `tma_desc_wr` | Output | `1` bit, [tma_desc_wr_t](../tma/openbpu4_tma_engine.md#tma-types) (`111` bits) | [TMA engine](../tma/openbpu4_tma_engine.md) | Pulses on legal `TMA_DESC` admission (`{slot:3, desc:108}`). |
| `tma_desc_valid_i`, `tma_desc_i` | Input | `8` bits, `8 × 108` bits | [TMA engine](../tma/openbpu4_tma_engine.md) | Registered TMA descriptor valid bits and fields read during `TMA_ISSUE_1D` Step 3 check. |
| `tma_issue_req` | Output | [tma_issue_req_t](../tma/openbpu4_tma_engine.md#tma-types) (`88` bits) | [TMA engine](../tma/openbpu4_tma_engine.md) | Transfer on `tma_issue_req.fire` carrying resolved `{global_addr, smem_row, tile_lines, bar_en, bar_slot}`. |
| `tma_pending_lines_i` | Input | `16 × 13` bits (unsigned per slot) | [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) | Pre-edge bound line reservations for `TMA_ISSUE_1D`. |
| `tma_drained_i` | Input | `1` bit | [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) | Level gating `WAIT_TMA` and `cta_clear_o`. |
| `bar_router_req_valid`, `bar_router_req` | Output | `1` bit, [bar_router_req_t](../barrier/openbpu4_barrier_unit.md#barrier-types) (`34` bits) | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Single-cycle combinational request for `BAR_INIT`, `EXPECT_TX`, `ARRIVE_EXPECT_TX`, `PHASE_TEST`, `PHASE_WAIT`. |
| `bar_router_rsp` | Input | [bar_router_rsp_t](../barrier/openbpu4_barrier_unit.md#barrier-types) (`34` bits) | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Combinational decision (`{legal, park_warp, status}`). The response carries the park bit and status. |
| `bar_tx_bytes_i` | Input | `16 × 25` bits (signed per slot) | [Barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Pre-edge transaction balances for bound TMA admission. |
| `bar_valid_i` | Input | `16` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | Registered `valid_q[15:0]` checked for bound `TMA_ISSUE_1D` admission. |
| `bar_can_arrive_i` | Input | `16` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Pre-edge slot validity and unreserved arrival capacity for `MMA_COMMIT`. |
| `bar_warp_waiting_i`, `bar_warp_woke_i`, `bar_drained_i` | Input | `8`, `8`, `1` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md#phase-wait) | `PHASE_WAIT` parking level, `1`-cycle wakeup pulse, and barrier drain status. |
| `smem_lsu_wr_drained_i`, `smem_drained_i` | Input | `1`, `1` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#arbitration) | `LSU` SMEM write drain (`FENCE.ASYNC.SMEM`) and full SMEM drain (`cta_clear_o`). |
| `l1d_fence_req` | Output | Event without payload | [L1D cache](../cache/openbpu4_l1d_cache.md#fence-gmem) | Transfer on `l1d_fence_req.fire` when initiating `FENCE.GMEM` drain + flash-clear. |
| `l1d_fence_done_i` | Input | `1` bit | [L1D cache](../cache/openbpu4_l1d_cache.md#fence-gmem) | `1`-cycle pulse satisfying the issuing warp’s `FENCE.GMEM` condition. |

```mermaid
flowchart LR
    REQ["req[0..7] (148b)"] --> REQQ["8x req_q[w]"]
    REQQ --> S1["Step 1: Static legality & bounds"]
    REQQ --> S2["Step 2: win_active / mma_blocks_win / cap"]
    REQQ --> S3["Step 3: valid_q / descriptor / arrival and byte budgets"]
    S1 & S2 & S3 --> ARB["Non-blocking RR arbiter (eligible warps only)"]
    ARB -->|"Step 1 or Step 3 failure"| REJ["Immediate UINT32_MAX (zero mutation)"]
    ARB -->|"Admit"| DIS["mma_cmd / commit_req / win_cmd / tma / bar / drain"]
    DIS & REJ --> RSPH["rsp_hold_q[0..7] -> rsp[0..7] (42b)"]
    RSPH -->|"rsp.fire"| CTL["SIMT pending wait and CTA control"]
    DRAIN["Drain FSM (WAIT / FENCE / END_WARP)"] -->|"warp_waiting_o / warp_woke_o / cta_clear_o"| CTL
```

## Functionality

Clocking, active-low synchronous reset `rst_n`, and `fire = valid && ready` handshakes follow [common protocol](openbpu4_cluster_top.md#common-protocol).

<a id="router-types"></a>

### Router channel encodings and instruction decode

The packed interface fields appear from high to low.

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `custom2_req_t` | `funct7_lo` (`instr[26:25]`), `funct3`, `rd`, `simt_mask`, `rs1_uniform`, `rs2_uniform`, `rs1`, `rs2` | `2`, `3`, `5`, `8`, `1`, `1`, `64`, `64` | `148` |
| `custom2_sync_rsp_t` | `wid`, `rd`, `is_async_win`, `park_warp`, `status` | `3`, `5`, `1`, `1`, `32` | `42` |

Each response describes the decision on the selected command edge. The wait and fence values below assume legal operands. Rejection always returns `(0, 0, UINT32_MAX)` without parking.

| `funct7_lo` | `funct3` | Instruction | Target domain | Legal `rsp` (`is_async_win`, `park_warp`, `status`) |
| ---: | ---: | --- | --- | --- |
| `0` | `0` | `MMA` | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md) | `(0, 0, 32'd0)` on admission; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `1` | `MMA_COMMIT` | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md) | `(0, 0, 32'd0)` on snapshot; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `2` | `WAIT_MMA` | Drain controller | `(0, !mma_idle, 32'd0)` with `mma_idle = !mma_any_live_i && !commit_any_live_i` |
| `0` | `3` | `READ` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`rd` written via `async_ireg_wr`); `(0, 0, UINT32_MAX)` on rejection |
| `0` | `4` | `TMA_DESC` | [TMA engine](../tma/openbpu4_tma_engine.md) | `(0, 0, 32'd0)` on slot update; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `5` | `TMA_ISSUE_1D` | [TMA engine](../tma/openbpu4_tma_engine.md) | `(0, 0, 32'd0)` on FIFO push; `(0, 0, UINT32_MAX)` on rejection |
| `0` | `6` | `LD16` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`f0..f15` via `win_freg_wr`, `rd` via `async_ireg_wr`); `(0, 0, UINT32_MAX)` on rejection |
| `0` | `7` | `ST16` | [TMEM window](../tmem/openbpu4_tmem_window.md) | `(1, 0, 32'd0)` on admission (`rd != x0` writes on `async_ireg_wr.fire` at `e_st_ack` or later under backpressure), `(0, 0, UINT32_MAX)` on rejection |
| `1` | `0` | `BAR_INIT` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, 32'd0)` or `(0, 0, UINT32_MAX)` |
| `1` | `1` | `EXPECT_TX` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, 32'd0)` or `(0, 0, UINT32_MAX)` |
| `1` | `2` | `ARRIVE_EXPECT_TX` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, {31'd0, pre_parity})` or `(0, 0, UINT32_MAX)` |
| `1` | `3` | `PHASE_TEST` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, 0, {31'd0, flipped})` or `(0, 0, UINT32_MAX)` |
| `1` | `4` | `PHASE_WAIT` | [Barrier unit](../barrier/openbpu4_barrier_unit.md) | `(0, park_warp, 32'd1)` or `(0, 0, UINT32_MAX)` |
| `1` | `5` | `WAIT_TMA` | Drain controller | `(0, !tma_drained_i, 32'd0)` |
| `1` | `6` | `FENCE.ASYNC.SMEM` | Drain controller | `(0, !smem_wr_idle, 32'd0)` with `smem_wr_idle = smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i` |
| `1` | `7` | `FENCE.GMEM` | Drain controller | `(0, 1'b1, 32'd0)` on `l1d_fence_req.fire` |

<a id="admission-order"></a>

### Non-blocking round-robin arbitration and strict 3-step check order

The [shared package](../../../../rtl/openbpu4/baseline/openbpu4_pkg.sv) carries two function bits in all configurations. Decode the native table only when `funct7_lo[1]=0`. SIMT validates the full function code. Keep revision 1 `{3,0}` and folded `{3,1}` disjoint from native barrier commands.

The [folded command](../../../andante-openbpu4/supported_instructions.md) checks mask, uniformity, fixed address and the entire ordinal before testing busy. A legal request that finds an occupied probe or engine returns 1. A first win on an idle engine reserves the sole descriptor read. A second win accepts or rejects the captured descriptor. A held reply cannot repeat any side effect. No barrier is claimed. The pending bit includes any held folded reply. CTA close drains it and the active writer. A selected static failure returns rejection immediately. A well-formed submit reserves a probe, releases arbitration during validation and competes a second time for the decision. Recheck the slot and parity then. See [revision 1 submission](../../../andante-openbpu4/revision-1.md#submit). The following single-visit dispatch rules describe native commands.

Each warp has one input register `req_q[w]` and one response register `rsp_hold_q[w]`. The router drives `req[w].ready = !req_q[w].valid && !cta_closing_q && !((ENABLE_IDX || ENABLE_FOLD) && (owns_probe[w] || rsp_hold_valid[w]))` and captures the request on `req[w].fire`. On selection, consume the request once and present `rsp[w].valid` and the decision independently of WBU readiness. If the response stalls, capture the entire payload and hold it unchanged until `rsp[w].fire`. Block reselection of that warp while its response is held. A delayed handshake cannot repeat any command effect.

The [SIMT interlocks](../simt/openbpu4_simt_fpu.md#dependencies-and-progress) include FP-to-X producers of either command operand and of any nonzero status destination. A response can transfer while FP owns the integer write port. SIMT retains the status until the command wins a writeback grant.

Before presenting `READ`, `LD16` or `ST16`, SIMT waits for any earlier synchronous response of this warp and resolves earlier same-warp writes to the nonzero `rd` and older conflicting FP accesses (`LD16` writes and `ST16` reads `f0..f15`). Hold younger issue in that warp from presentation through `rsp[w].fire`, including time spent waiting for this window's admission. On `win_cmd.fire` the [window scoreboards](../tmem/openbpu4_tmem_window.md#freg-scoreboard) take over pending FP and GPR hazards. An `is_async_win` response acknowledges dispatch without writing `rd` or rearming a busy bit, even if the asynchronous write already transferred. A rejection writes status through the synchronous path.

#### Non-blocking warp eligibility (zero head-of-line blocking)

On every rising edge, each warp `w` with `req_q[w].valid && !rsp_hold_q[w].valid` evaluates `eligible[w]`:
- If **Step 1 (static legality) fails**, `eligible[w] = 1'b1` immediately regardless of backend queue fullness, `win_active_i`, or `mma_blocks_win`. An illegal command never stalls behind busy queues and immediately rejects with `UINT32_MAX`.
- If **Step 1 passes**, `eligible[w] = step2_hazard_clear[w] && (step3_reject_immediate[w] || target_cap_ready[w])`:
  - Use the target's pre-edge capacity (`mma_cmd_ready`, `commit_req_ready`, `win_cmd_ready`, `tma_issue_req_ready` or `l1d_fence_req_ready`), each independent of the incoming command's `valid` per the [common protocol](openbpu4_cluster_top.md#common-protocol). `TMA_DESC`, barrier commands, waits and `FENCE.ASYNC.SMEM` always have capacity. If hazards are clear, a failed Step 3 check makes the warp eligible for rejection even with a full target queue. This covers invalid MMA or READ data, insufficient arrival capacity for `MMA_COMMIT`, and invalid descriptors, bounds or byte reservations for `TMA_ISSUE_1D`.
  - When `win_cmd_ready` is high, probe at most one statically legal `READ`, `LD16` or `ST16` candidate. Scan from `win_probe_rr_q` modulo eight and drive its `{win_qry_rg, win_qry_col, win_qry_is_ld16}`, with `win_qry_is_ld16` high for either 16-column operation. Only that candidate may pass Step 2 among legal windows. Use `mma_live_rd_overlap` for reads and `mma_live_wr_overlap` for stores. Static rejections and non-window candidates need no probe.
  - Advance `win_probe_rr_q` past the probe on overlap or whenever the main arbiter selects it for dispatch or rejection. If an unblocked probe loses main arbitration, keep the cursor on that warp and recheck hazards next cycle. Hold the cursor when no probe is possible. Two warps continuously requesting valid `READ x0` operations therefore alternate under uncontended service.
- The main arbiter scans `w = (rr_ptr_q + k) mod 8` (`k = 0..7`) and selects the first warp with `eligible[w] == 1'b1`, advancing `rr_ptr_q <= (winner + 1) mod 8` on admission/rejection.

#### Parallel checks and payload selection

The three steps define decision priority. Combinational checks may run in parallel on the same pre-edge state. For each round-robin scan, take the lowest eligible index at or above the cursor, wrapping to the lowest eligible index if needed. Only the main one-hot grant consumes a request or authorizes a side effect. The following selections use no additional state or cycles.

- Every pending `TMA_DESC` without a held response is eligible, including malformed descriptors. The first such request in main cursor order is the only possible descriptor winner. One 65-bit aperture check therefore serves all eight warps. A different main winner ignores that result.
- A legal `READ` can win only when it owns the window probe. Read the validity bit at the probe address in parallel with the overlap query. A blocked probe cannot trigger a rejection.
- Select the first statically legal, hazard-free MMA payload in main cursor order. When the queue has space, every such MMA is eligible, including one with invalid sources. When the queue is full, only rejections can win among them. In both cases the main grant and source validity determine dispatch. On every `mma_cmd.fire`, the selected payload and TMEM validity update belong to the main winner.
- Check each warp's MMA sources independently so a full queue cannot hide an invalid source in a later warp. Reduce every aligned four-column block once for A and old C. Interleave these blocks across two banks for A and eight for old C. Interleave individual columns across four banks for SB. Each span reads at most one element per bank. Banks below the starting bank read the next row, and only elements within the requested span participate in the result. SA reads one column directly. These banks are combinational views of the registered TMEM bitmap.

#### Strict 3-step check order

For the evaluated instruction on warp `w`, checks execute strictly in order **Step 1 -> Step 2 -> Step 3**:

1. **Step 1 — Immediate static legality & bounds (zero state mutation; returns `UINT32_MAX` if false):**
   - **Common checks (`funct7 = 0, 1`):** `simt_mask == 8'hFF`, `rs1_uniform == 1'b1`, `rs2_uniform == 1'b1`.
   - **`MMA` `(0, 0)`:** Reserved bits zero (`rs1[23:18]`, `rs1[39:35]`, `rs1[63:51]`, `rs2[39:22]`, `rs2[63:51]`); `n_code != 2'd3` (`N = 8 << n_code`); `fmt != 2'd3`; zeroing (`!a_tmem -> a_rg == 0`; `fmt != 2 -> sa_rg == 0 && sa_col == 0 && sb_rg == 0 && sb_col == 0`); alignment & bounds (`!a_tmem`: `a_addr[6:0] == 0 && a_addr + 256 <= 65536`; `a_tmem`: `a_addr[15:9] == 0 && a_addr[1:0] == 0 && a_col + 8 <= 512`; `b_offset[6:0] == 0 && b_offset + 32*N <= 65536`; `d_col[1:0] == 0 && d_col + N <= 512`; `fmt == 2`: `sb_col + (N >> 3) <= 512`); and intra-command disjointness between `(d_rg, [d_col, d_col + N))` and `TMEM A` (`a_tmem`), `sa` (`fmt == 2`), and `sb` (`fmt == 2`).
   - **`MMA_COMMIT` `(0, 1)`:** `rs1[63:4] == 0 && rs2 == 0`.
   - **`READ` `(0, 3)`:** `rs1[63:18] == 0 && rs1[15:9] == 0 && rs2 == 0`.
   - **`LD16` `(0, 6)` / `ST16` `(0, 7)`:** `rs1[63:18] == 0 && rs1[15:9] == 0 && rs2 == 0 && (rs1[8:0] <= 9'd496)`.
   - **`TMA_DESC` `(0, 4)`:** `rs2[5] == 0 && rs2[63:48] == 0 && rs1[5:0] == 0 && (tile_lines inside {[1:512]}) && (total_bursts >= 2*tile_lines)` and full aperture containment. With `DDR_BASE = 64'h0000_0001_0000_0000`, require `global_base >= DDR_BASE` and `{1'b0, global_base} + ({33'd0, total_bursts} << 6) <= {1'b0, DDR_BASE} + {1'b0, ddr_bytes_i}`. Both equality cases are legal.
   - **`TMA_ISSUE_1D` `(0, 5)`:** `rs1[63:24] == 0 && rs1[6:0] == 0 && (bar_en || bar_slot == 0)`.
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
   - **Queue and fence gates.** Require `commit_req_ready` for a valid `MMA_COMMIT` and `tma_issue_req_ready` for a valid `TMA_ISSUE_1D`. A full TMA FIFO can accept a replacement on a scheduled pop. Both commands can reject on Step 3 failure even when their queue is full. Require `!lsu_gmem_store_inflight_i && l1d_fence_req_ready` for `FENCE.GMEM`. Only one L1D fence can be active.

3. **Step 3 — Dynamic `valid_q` / descriptor / barrier state check & atomic dispatch:**
   - **`MMA`:** Verify `valid_map_i` (`TMEM A`, `old C` if `accum`, `sa`/`sb` if `fmt == 2`). If `0`, reject with `UINT32_MAX` and zero mutation; if `1`, fire `mma_cmd` (asserting `mma_valid_set_en` to [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap) on `mma_cmd.fire`) and return `0`.
   - **`READ`:** Verify `valid_map_i[rg][col] == 1'b1`. If `0`, reject with `UINT32_MAX`; if `1`, fire `win_cmd` and return `is_async_win = 1, status = 0`.
   - **`LD16` / `ST16`:** Fire `win_cmd` and return `is_async_win = 1, status = 0` (`LD16` masks unwritten columns to `32'hffff_ffff` inside `openbpu4_tmem_window`).
   - **`MMA_COMMIT`.** Require `bar_can_arrive_i[bar_slot]`. Reject with `UINT32_MAX` and no snapshot when the slot is invalid or every remaining arrival is reserved by live commits, including commits delivering on this edge. Otherwise `commit_req.fire` snapshots the MMA mask, reserves one arrival in the tracker and returns `0`.
   - **`TMA_ISSUE_1D`:** Let `L = tile_lines` and `T = total_bursts`. Verify `tma_desc_valid_i[desc_slot] == 1'b1`, `!bar_en || bar_valid_i[bar_slot] == 1'b1`, overflow-free `off = elem_coord << elem_log2`, `off[5:0] == 0`, overflow-free `(off >> 6) + 2*L <= T`, and `smem_offset + 128*L <= 65536`. For `bar_en == 1`, also apply the following guard on `s = bar_slot`.
     - The 32-bit burst limit implies `off < 2^38` bytes. Reject any coordinate with bits `[63:38]` set, shift the low 38 bits in 41 bits, then reject shifted bits `[40:38]` or `[5:0]` if nonzero. Compare the 33-bit sum of `off[37:6]` and `2*L` with zero-extended `T` to retain the carry.
     - Compute `lines_u14 = {1'b0, tma_pending_lines_i[s]} + {4'b0, L}`. Form `balance_s26 = $signed({bar_tx_bytes_i[s][24], bar_tx_bytes_i[s]}) - $signed({5'b0, lines_u14, 7'b0})`. This subtracts `128*(pending_lines + L)` in signed 26-bit arithmetic.
     - Require `balance_s26 >= -26'sd16777216`. Both inputs are pre-edge values. A concurrent completion debits the barrier and releases its reservation together, so no other adjustment is needed.
     - If any check fails, return `UINT32_MAX` even when the FIFO is full. The rejected issue performs no push, reservation or barrier update. Independent completions still retire. Otherwise `tma_issue_req.fire` enqueues the snapshot, reserves `L` lines if bound and returns `0`.
   - **`BAR_INIT` / `EXPECT_TX` / `ARRIVE_EXPECT_TX` / `PHASE_TEST` / `PHASE_WAIT`:** Assert `bar_router_req_valid = 1'b1` and form `rsp[w]` from the original `wid` and `rd`, `is_async_win = 0` and the returned `park_warp` and `status`. The barrier applies the command only when `legal` is set.

<a id="drain-control"></a>

### Drain controller (`WAIT_*`, `FENCE.*`, and `END_WARP -> cta_clear`)

Reject a bound TMA to a locked slot before capacity arbitration. A lock also disables `bar_can_arrive_i` and blocks barrier mutations. Tests and waits still use the [ordinary parity rules](../barrier/openbpu4_barrier_unit.md#phase-wait).

1. **Condition tracking at admission.** On selection of a legal drain command, sample the condition below. An already satisfied condition returns `park_warp = 0`. Otherwise return `park_warp = 1` and record the kind in `drain_wait_q[w]` on this edge, even if WBU stalls. Each legal drain command returns status zero. For `PHASE_WAIT`, the [barrier](../barrier/openbpu4_barrier_unit.md#phase-wait) owns the waiter and tests post-update parity on admission.

   | Command | Condition for completion |
   | --- | --- |
   | `WAIT_MMA` | `!mma_any_live_i && !commit_any_live_i` |
   | `WAIT_TMA` | `tma_drained_i` including the FIFO, active transfers and final ACKs |
   | `FENCE.ASYNC.SMEM` | `smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i` |
   | `FENCE.GMEM` | Always park on `l1d_fence_req.fire` and wait for `l1d_fence_done_i` |

   Each warp stores a 3-bit drain kind, either `WAIT_NONE` or one of the four commands above. `drain_wait_active[w] = (drain_wait_q[w] != WAIT_NONE)`. On the first edge `e` that satisfies an active wait, pulse `drain_woke[w]` and clear the kind to `WAIT_NONE`. Export `warp_waiting_o = bar_warp_waiting_i | drain_wait_active` and `warp_woke_o = bar_warp_woke_i | drain_woke`. Waiting is high on `e` and low on `e + 1`.

2. **SIMT retirement under backpressure.** SIMT waits for any older synchronous response for warp `w` before presenting a wait or fence. On `req[w].fire` for `PHASE_WAIT`, `WAIT_MMA`, `WAIT_TMA` or either fence, SIMT allocates one pending entry for warp `w` with the instruction's `rd`, `rsp_seen = 0` and `wake_seen = 0`. It blocks all younger instructions of that warp, including `END_WARP`, through retirement. WBU accepts the response independently of parking and does not wait for a wake to assert readiness. On `rsp[w].fire`, save `status` and `park_warp` and set `rsp_seen`. On `warp_woke_o[w]`, set sticky `wake_seen` even if the response is still held. Both updates apply on a coincident edge. A held `park_warp = 1` records the original decision and can never reinstall a waiter.

   Once `rsp_seen && (!park_warp || wake_seen)`, retire exactly once and release the entry. Write the saved status to `rd` unless `rd == x0`. If the response fires on `r` and a parked wait wakes on `e`, the first eligible issue edge is `max(r, e) + 1`, subject to register retirement. With WBU ready at admission, this is `e + 1`. An unparked or rejected wait needs only the response and can resume at `r + 1`. For example, parking on `t`, waking on `t + 1` and accepting the unchanged response on `t + 3` permits issue from `t + 4` without another wake.

3. **`END_WARP -> cta_clear_o` CTA teardown:**
   When `openbpu4_simt_core` asserts `cta_close_req_i` on the final warp's `END_WARP`:
   - `cta_closing_q <= 1'b1` blocks new `req[w]` admissions (`req[w].ready = 0`).
   - Wait until **all** core queues, buffers, and fabrics report drained:
     `all_drained = (req_valid_vec == 8'h00) && (rsp_hold_valid_vec == 8'h00) && !mma_any_live_i && !commit_any_live_i && tma_drained_i && win_drained_i && bar_drained_i && smem_drained_i && tmem_drained_i && (drain_wait_active == 8'h00) && (!ENABLE_IDX || (!probe_valid_q && !idx_busy_i && idx_drained_i && dot_empty_i))`.
   - On edge `e` with `cta_closing_q && all_drained`, the router clears `cta_closing_q` and registers `cta_clear_o` and `cta_close_ack_o` high for one cycle. The CTA remains active and the previous snapshot stays visible.
   - On edge `e + 1`, the core samples both pulses. The counters include the release event, publish the [per-CTA E14 snapshot](openbpu4_cluster_top.md#u250-wrapper) and clear the accumulator. SIMT releases the CTA and the async modules clear their CTA state. If a fault cancels the release on this edge, the release count and last snapshot stay unchanged.

### Reset, drain, and SVA rules

- `!rst_n` clears `req_q`, `rsp_hold_q`, `rr_ptr_q`, `win_probe_rr_q`, `drain_wait_q`, `cta_closing_q`, `cta_clear_o`, and `cta_close_ack_o` to `0`.
- Check the following assertions in normal operation. Local reset cancels pending waits and responses.
  1. `cta_clear_o |-> (!mma_any_live_i && !commit_any_live_i && tma_drained_i && win_drained_i && bar_drained_i && smem_drained_i && tmem_drained_i)`.
  2. Never assert `mma_cmd.valid`, `commit_req.valid`, `win_cmd.valid`, `tma_desc_wr_valid`, `tma_issue_req.valid`, or `bar_router_req_valid` when Step 1 static checks fail.
  3. While `win_active_i.busy && win_active_i.is_st16`, no overlapping `mma_cmd.fire` occurs (`mma_cmd.fire` resumes at `e_st_ack + 1` at the earliest).
  4. `mma_cmd.fire |-> mma_valid_set_en` (and `mma_cmd.valid` is asserted only when Step 1, Step 2, and Step 3 `valid_map_i` checks pass).
  5. `warp_woke_o[w] |-> warp_waiting_o[w]` and `warp_woke_o[w] |=> !warp_waiting_o[w]`. Include a wait admitted at `t` and woken at `t + 1`.
  6. `rsp[w].valid && !rsp[w].ready |=> rsp[w].valid && $stable(rsp[w].payload)`. Check response transfer before, on and after wake, with exactly one SIMT retirement and no younger issue before eligibility.
  7. `commit_req.fire |-> bar_can_arrive_i[commit_req.bar_slot]`.
  8. Every bound `tma_issue_req.fire` satisfies the widened lower bound. Check `bar_tx_bytes_i[s] - 128*tma_pending_lines_i[s] >= -26'sd16777216` per slot with both operands extended to signed 26 bits before subtraction.
     - Initialize `BAR_INIT(s, 1)` and issue 256 sequential bound transfers with `L = 512`, `T = 1024`, offset and coordinate zero, and an immutable source. Use `WAIT_TMA` before reusing SMEM. With no expectation yet, the balance reaches exactly `-2^24`. Reject transfer 257 without a push. After `EXPECT_TX(s, 65536)`, the same transfer fits again.

## Submodules

None. `openbpu4_cmd_router` coordinates sibling core modules (`openbpu4_tc_mma_engine`, `openbpu4_tc_commit_tracker`, `openbpu4_tmem_window`, `openbpu4_tmem_fabric`, `openbpu4_tma_engine`, `openbpu4_barrier_unit`, `openbpu4_smem_fabric`, and `openbpu4_l1d_cache`) directly.
