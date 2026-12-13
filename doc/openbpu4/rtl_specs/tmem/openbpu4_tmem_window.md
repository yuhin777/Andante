# openbpu4_tmem_window

## Description

Executes row-grouped 8-lane TMEM register-window transfers (`LD16`, `ST16`, and `READ`) over a single active execution context backed by an `8 × 4 × 32b` (`128 B`) single-group staging buffer. Supports arbitrary unaligned `base_col <= 496` across `4` or `5` `8 × 4` blocks via `cell_en[3:0]`, tracks per-warp FP (`win_freg_busy[7:0][15:0]`) and integer (`win_ireg_busy[7:0][31:1]`) register scoreboards, substitutes `32'hffff_ffff` on unwritten `LD16` columns, and exports registered `win_active_o` to enforce unchecked-`rd` hazard ordering against younger `MMA` commands until the exact `e_st_ack + 1` release edge.

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | 1 bit | Core clock / reset | Rising edge samples FSM, staging buffer, scoreboards, and `win_active_o`. |
| `rst_n` | Input | 1 bit | Core clock / reset | Active-low synchronous reset; clears FSM, scoreboards, and `win_active_o`. |
| `cta_clear` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse; clears scoreboards and control state after drain. |
| `win_cmd` | Input | [win_cmd_t](#window-types) (`21` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Transfer on `win_cmd.fire`. Statically validated command from router. |
| `win_active_o` | Output | [win_active_t](#window-types) (`22` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Registered level (`{busy_q, is_st16_q, rg_q, col_lo_q, col_hi_q}`) gating younger overlapping `MMA`s. |
| `win_freg_wr` | Output | [win_freg_wr_t](#window-types) (`272` bits) | `SIMD_WBU` | Transfer on `win_freg_wr.fire`. Writes one `f0..f15` column across `8` lanes (NaN-boxed in `SIMD_WBU`). |
| `win_freg_rd_req` | Output | [win_freg_rd_req_t](#window-types) (`7` bits) | Warp FP register file | Sampled on rising edge during `ST16` collect; `1`-cycle synchronous RF read latency. |
| `win_freg_rd_rsp_data` | Input | `256` bits (`8 × 32b`) | Warp FP register file | Valid on the rising edge after `win_freg_rd_req` (`8 × 32b` low payload bits). |
| `async_ireg_wr` | Output | [async_ireg_wr_t](#window-types) (`528` bits) | `SIMD_WBU` | Transfer on `async_ireg_wr.fire` when `rd != x0`. Delivers status `0` or `READ` cell words. |
| `win_freg_busy_o` | Output | `8 × 16` bits (`128` bits) | Warp issue scoreboard | Registered level (`win_freg_busy[7:0][15:0]`) stalling dependent same-warp `f0..f15` instructions. |
| `win_ireg_busy_o` | Output | `8 × 31` bits (`248` bits) | Warp issue scoreboard | Registered level (`win_ireg_busy[7:0][31:1]`) stalling younger same-warp readers and writers of a pending `rd != x0`. |
| `valid_map_i` | Input | `4 × 512` bits (`2,048` bits) | [TMEM fabric](openbpu4_tmem_fabric.md#valid-bitmap) | Level (`valid_q`). Checked by `LD16` to mask unwritten columns to `32'hffff_ffff`. |
| `win_dep_rg_o` | Output | 2 bits | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational row group (`rg_q`) of the active block/window query. |
| `win_dep_col_lo_o` | Output | 9 bits | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational inclusive start column (`col_lo_q` for `ST16`; `{cur_wcol, 2'b00}` for `LD16`/`READ`). |
| `win_dep_col_hi_o` | Output | 9 bits | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational inclusive end column (`col_hi_q` for `ST16`; `{cur_wcol, 2'b11}` for `LD16`/`READ`). |
| `win_dep_is_st16_o` | Output | 1 bit | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | Combinational mode flag (`is_st16_q`) selecting D-only vs read+D hazard check. |
| `win_dep_ok_i` | Input | 1 bit | [MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) | High once registered source captures and D ACKs satisfy the [window interlock](#window-interlock). |
| `win_rd_req[16]` | Output | [tmem_rd_req_t](openbpu4_tmem_fabric.md#tmem-transactions) (`8 + WIN_RD_TAG_W` bits) | [TMEM fabric](openbpu4_tmem_fabric.md) | Transfer on `win_rd_req[b].fire` for the 8 banks of the active `8 × 4` block's bank group. |
| `win_rd_rsp[16]` | Input | [tmem_rd_rsp_t](openbpu4_tmem_fabric.md#tmem-transactions) (`128 + WIN_RD_TAG_W` bits) | [TMEM fabric](openbpu4_tmem_fabric.md) | Transfer on `win_rd_rsp[b].fire` (`win_rd_rsp_ready = 16'hffff`). For a grant at `g`, capture into staging on `g + 2` and use from `g + 3` under unstalled service. |
| `win_wr_req[16]` | Output | [tmem_wr_req_t](openbpu4_tmem_fabric.md#tmem-transactions) (`140 + WIN_WR_TAG_W` bits) | [TMEM fabric](openbpu4_tmem_fabric.md) | Transfer on `win_wr_req[b].fire` for the 8 banks of the active `8 × 4` block's bank group. |
| `win_wr_ack[16]` | Input | [tmem_wr_ack_t](openbpu4_tmem_fabric.md#tmem-transactions) (`WIN_WR_TAG_W` bits) | [TMEM fabric](openbpu4_tmem_fabric.md) | Transfer on `win_wr_ack[b].fire` (`win_wr_ack_ready = 16'hffff`). Tracks `pending_acks_q` to `0`. |
| `win_st16_valid_set_en` | Output | 1 bit | [TMEM fabric](openbpu4_tmem_fabric.md#valid-bitmap) | Single-cycle pulse on `e_st_ack` setting `valid_q[rg_q][base_q +: 16] <= 16'hffff`. |
| `win_st16_rg` | Output | 2 bits | [TMEM fabric](openbpu4_tmem_fabric.md#valid-bitmap) | Active `ST16` row group (`rg_q`) driven with `win_st16_valid_set_en`. |
| `win_st16_base` | Output | 9 bits | [TMEM fabric](openbpu4_tmem_fabric.md#valid-bitmap) | Active `ST16` base column (`col_lo_q`) driven with `win_st16_valid_set_en`. |
| `drained_o` | Output | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Level asserted when FSM is idle, no `async_ireg_wr` is held, and all busy masks are zero. |

```mermaid
flowchart LR
    CMD["win_cmd (21b)"] --> FSM["Single-context window FSM"]
    FSM --> ACT["Registered win_active_o (22b)"]
    FSM --> SB["win_freg_busy and win_ireg_busy"]
    FSM <-->|"8x4x32b (128 B) staging buffer"| BUF["stage_buf_q[7:0][3:0]"]
    FRF["FP RF 1-cyc sync read"] --> BUF
    BUF -->|"LD16 mask valid_map_i"| FWR["win_freg_wr (272b) to SIMD_WBU"]
    BUF <-->|"8-bank group rd/wr"| FAB["TMEM fabric (16 banks)"]
    FSM -->|"e_st_ack pulse"| VSET["Set valid_q[rg][base+:16]"]
    FSM --> IWR["async_ireg_wr (528b) to SIMD_WBU"]
```

## Functionality

<a id="window-types"></a>

### Window interface types and block decomposition

All packed fields are ordered high-to-low. Lane `i` (`0..7`) maps to TMEM row `8*rg + i` within row group `rg` (`0..3`), and occupies bits `[32*i +: 32]` in `256`-bit FP payloads and `[64*i +: 64]` in `512`-bit integer payloads.

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `win_cmd_t` | `wid`, `rd`, `op` (`0=LD16`, `1=ST16`, `2=READ`, `3=rsv`), `rg`, `col` | `3`, `5`, `2`, `2`, `9` | `21` |
| `win_active_t` | `busy`, `is_st16`, `rg`, `col_lo`, `col_hi` | `1`, `1`, `2`, `9`, `9` | `22` |
| `win_freg_wr_t` | `wid`, `freg_idx`, `lane_mask`, `set_dirty_fs`, `data32` | `3`, `4`, `8`, `1`, `256` | `272` |
| `win_freg_rd_req_t` | `wid`, `freg_idx` | `3`, `4` | `7` |
| `async_ireg_wr_t` | `wid`, `rd`, `lane_mask`, `data` | `3`, `5`, `8`, `512` | `528` |

`WIN_RD_TAG_W = 6` (`{blk:3, lane:3}`) and `WIN_WR_TAG_W = 6` (`{blk:3, lane:3}`) identify the active block and bank lane on TMEM read and write channels for verification assertions.

#### Single-group `128 B` staging buffer and unaligned block mapping

Because each `8`-lane warp maps to all `8` rows of a single row group `rg`, every `4`-column-aligned `8 × 4` block at `(rg, cur_wcol)` (`cur_wcol = base_wcol + blk`) resides entirely inside one `8`-bank group `grp = cur_wcol[0] ^ rg[0]` at word address `{rg, cur_wcol[6:1]}` per the [TMEM layout](openbpu4_tmem_fabric.md#tmem-layout). Consequently, `openbpu4_tmem_window` requires only an `8 × 4 × 32b` (`128 B`) single-group staging buffer `stage_buf_q[7:0][3:0][31:0]` and transfers each `8 × 4` block across `8` banks in a single request round:

- **`LD16` / `ST16` (`base_col <= 496`):** Let `base_wcol = col[8:2]` (`0..124`) and `base_off = col[1:0]` (`0..3`).
  - If `base_off == 2'd0` (4-column aligned): `4` blocks (`blk = 0..3`, `last_blk = 3`), all with `cell_en = 4'b1111`.
  - If `base_off != 2'd0` (unaligned): `5` blocks (`blk = 0..4`, `last_blk = 4`):
    - `blk == 0`: `cell_q` sweeps `base_off .. 3`, producing `cell_en = 4'b1111 << base_off`.
    - `blk == 1..3`: `cell_q` sweeps `0 .. 3`, producing `cell_en = 4'b1111`.
    - `blk == 4`: `cell_q` sweeps `0 .. base_off - 1`, producing `cell_en = (4'b0001 << base_off) - 4'b0001`.
- **`READ` (`col <= 511`):** Fetches `1` `8 × 4` block at `cur_wcol = col[8:2]` across the `8` banks of `grp = col[2] ^ rg[0]`, extracts `stage_buf_q[i][col[1:0]]` for lanes `i = 0..7`, and zero-extends each word to `64` bits (`{32'd0, word32}`) on `async_ireg_wr`.

<a id="freg-scoreboard"></a>

### Per-warp scoreboards (`win_freg_busy`, `win_ireg_busy`) and `LD16` masking

`openbpu4_cmd_router` performs all static legality checks (`SIMTMASK == 0xff`, operand uniformity, reserved-zero bits, `col <= 496` for `LD16`/`ST16` or `col <= 511` for `READ`) and `READ` validity (`valid_map_i[rg][col] == 1`, checked after any active-window stall clears) before asserting `win_cmd_valid`. Rejected instructions return `UINT32_MAX` directly from the router with zero state mutation and never enter `openbpu4_tmem_window`.

Before presentation, SIMT combines these masks with its [live FP destinations](../simt/openbpu4_simt_fpu.md#signal-and-ownership-contract). LD16 and ST16 wait for older writers of f0..f15 through accepted writeback. An older FP reader has already captured its sources. After admission, a released column can be used while other columns are still busy. A stalled window or FP return keeps its own payload and reservation. Both arbitrate for the same single F port.

Upon `win_cmd.fire`, the window updates per-warp scoreboards and executes as follows:

1. **`win_freg_busy[7:0][15:0]`:**
   - **Set:** On `win_cmd.fire` for `LD16` or `ST16`, sets `win_freg_busy_q[wid][15:0] <= 16'hffff`. `READ` leaves `win_freg_busy_q` untouched.
   - **Clear (`LD16`):** In `ST_LD_EMIT`, each column `j = 0..15` emits `win_freg_wr` with `wid = wid_q`, `freg_idx = j`, `lane_mask = 8'hff`, `set_dirty_fs = 1'b1`, and `data32[32*i +: 32] = valid_map_i[rg_q][col_lo_q + j] ? stage_buf_q[i][cell_q] : 32'hffff_ffff`. Any unwritten column (`valid_q[rg][base + j] == 0`) substitutes `32'hffff_ffff`, which `SIMD_WBU` NaN-boxes to `64'hffff_ffff_ffff_ffff` while `LD16` still completes with status `0`. On `win_freg_wr.fire` for `j`, `win_freg_busy_q[wid_q][j]` clears to `1'b0`.
   - **Clear (`ST16`).** Prime each block with one RF request in `ST_REQ`. In `ST_CAP`, capture the previous request's eight words, set its cell enable and clear only that register's busy bit. Issue the next RF request on the capture edge if the current cell is below 3 and the register is below 15. Stop at either boundary, hold all staged data until every bank accepts it, then prime the next occupied block. The dedicated synchronous read port has one response per clock. The final TMEM ACK still gates validity and status.

2. **`win_ireg_busy[7:0][31:1]`:**
   - On `win_cmd.fire` for any window operation with `rd != x0`, set `win_ireg_busy_q[wid][rd]`. While the bit is set, warp issue blocks every younger instruction of that warp that reads (RAW) or writes (WAW) the register, including an instruction that only writes it. Independent registers and other warps remain eligible.
   - Present `async_ireg_wr = {wid_q, rd_q, 8'hff, payload512}` at completion. For `ST16` use `512'd0` on the final bank ACK edge `e_st_ack`. For `LD16` use `512'd0` on `e_ld_done`, the edge after the 16th `win_freg_wr.fire`. For `READ` use `payload512[64*i +: 64] = {32'd0, stage_buf_q[i][col_lo_q[1:0]]}` for each lane `i = 0..7` on `e_rd_done`, the edge after the last bank response capture.
   - If writeback stalls, latch the entire original 528-bit transaction in `ireg_hold_q` and set `ireg_hold_valid_q`. Keep `async_ireg_wr.valid` asserted and every bit stable through transfer. Clear `busy_q` at completion so `win_active_o.busy` is low on the next edge even during a stall. Keep `win_cmd_ready` low while the spill entry is valid.
   - Only `async_ireg_wr.fire` at edge `t` commits the write and clears the corresponding busy bit and any held valid flag. The first eligible issue edge for a dependent reader or writer is `t + 1`. For `rd == x0`, skip reservation, writeback and spill entirely.

<a id="window-interlock"></a>

### `ST16` unchecked-`rd` interlock and exact `e_st_ack + 1` release edge

Software may issue `ST16` with `rd = x0` or without reading `rd` before issuing a younger `MMA` (on the same warp or a peer warp) that consumes or overwrites the same TMEM columns. To preserve exact program-order TMEM semantics and prevent false `valid_q == 0` rejections, `openbpu4_tmem_window` and [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) enforce the following two-sided interlock:

1. **Registered `win_active_o` export (`{busy_q, is_st16_q, rg_q, col_lo_q, col_hi_q}`):**
   - On `win_cmd.fire`: `busy_q <= 1'b1`, `is_st16_q <= (op == 2'd1)`, `rg_q <= rg`, `col_lo_q <= col`, and `col_hi_q <= (op == 2'd2) ? col : (col + 9'd15)`.
   - Exported purely from flip-flops; never bypassed combinationally from `win_wr_ack` or `win_rd_rsp`.

2. **Router gating order (`static legality -> win_active_o -> valid_q`):**
   When `openbpu4_cmd_router` evaluates a younger `MMA` from any warp (`0..7`), regardless of `ST16`'s `rd`:
   - **First**, perform all static `MMA` legality checks (`SIMTMASK == 0xff`, uniformity, reserved-zero bits, `n_code`/`fmt` legality, `a_rg`/scale zeroing, bounds/alignment, and intra-command disjointness). Any statically illegal `MMA` rejects immediately with `UINT32_MAX` without stalling on `win_active_o`.
   - **Second (BEFORE `valid_q` checks!)**, compare the `MMA` against `win_active_o`:
     - If `win_active_o.busy && win_active_o.is_st16`: stall the `MMA` whenever `(rg_q == d_rg)` and `[d_col, d_col + N - 1]` overlaps `[col_lo_q, col_hi_q]` (`D`/`old C`), OR `(a_tmem && rg_q == a_rg)` and `[a_col, a_col + 7]` overlaps `[col_lo_q, col_hi_q]`, OR `(fmt == 2 && rg_q == sa_rg && sa_col >= col_lo_q && sa_col <= col_hi_q)`, OR `(fmt == 2 && rg_q == sb_rg)` and `[sb_col, sb_col + N/8 - 1]` overlaps `[col_lo_q, col_hi_q]`.
     - If `win_active_o.busy && !win_active_o.is_st16` (active `LD16` or `READ`): stall the `MMA` whenever `(rg_q == d_rg)` and `D` range `[d_col, d_col + N - 1]` overlaps `[col_lo_q, col_hi_q]` (protecting in-flight window reads from WAW/WAR overwrites; younger read-only `MMA` overlaps proceed freely).
     - Stall any younger window op (`LD16`/`ST16`/`READ`) while `!win_cmd.ready` (`busy_q == 1'b1 || ireg_hold_valid_q == 1'b1`).
   - **Third**, only after `win_active_o` clears (or does not overlap), evaluate `valid_map_i` for `MMA` inputs (`TMEM A`, `old C`, `sa`, `sb`) or `READ` target. Checking `win_active_o` *before* `valid_map_i` prevents a younger overlapping `MMA` or `READ` from observing pre-`ST16` zeros in `valid_q` and falsely rejecting while `ST16` is still in flight.

3. **Older-`MMA` dependency check (`win_dep_ok_i`):**
   - For `LD16` and `READ` (`win_dep_is_st16_o == 0`), `win_rd_req_valid` for block `(rg_q, cur_wcol)` is gated by `win_dep_ok_i`, waiting only if an older live `MMA` has an unacknowledged `D` slice overlapping `(rg_q, [4*cur_wcol, 4*cur_wcol + 3])` and releasing on `e_ack + 1`.
   - For `ST16`, the router checks `mma_live_wr_overlap` before admission and `ST_ST_ISSUE` checks `win_dep_ok_i` before writing. Both use the [same dependency rule](../tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) over the requested row group and all 16 target columns. A source releases on the edge after its last required response is captured in protected operand storage, even if dot beats still use that copy. Future reads and outstanding D writes retain their own interlocks.

4. **Exact release edge `e_st_ack + 1`:**
   - Let `e_st_ack` be the rising edge on which the final `ST16` bank `win_wr_ack.fire` occurs (all `4` or `5` blocks granted and `pending_acks_d == 8'd0`).
   - On `e_st_ack`, synchronously update all three state elements with **zero combinational `wr_ack_valid -> MMA` bypass**:
     - [openbpu4_tmem_fabric](openbpu4_tmem_fabric.md#valid-bitmap): `valid_q[rg_q][col_lo_q +: 16] <= 16'hffff` (via `win_st16_valid_set_en`)
     - `openbpu4_tmem_window`: `busy_q <= 1'b0`, `is_st16_q <= 1'b0`, `state_q <= ST_IDLE`
     - `openbpu4_tmem_window`: offer `async_ireg_wr` status `0` (clearing `win_ireg_busy_q[wid_q][rd_q]` on `async_ireg_wr.fire` or latching `ireg_hold_q` if backpressured, suppressed if `rd_q == 0`).
   - Consequently, on rising edge **`e_st_ack + 1`**, `openbpu4_cmd_router` and `openbpu4_tmem_window` simultaneously observe registered `win_active_o.busy == 0`, `win_active_o.is_st16 == 0`, `win_cmd.ready == 1` (unless `ireg_hold_valid_q` is set), and `valid_map_i[rg_q][col_lo_q +: 16] == 16'hffff`.

### Reset, drain, and SVA rules

- `!rst_n` clears `state_q` (`ST_IDLE`), `busy_q`, `is_st16_q`, `pending_acks_q`, `ireg_hold_valid_q`, `win_freg_busy_q`, and `win_ireg_busy_q`, leaving `stage_buf_q` payload unreset.
- `cta_clear` requires `drained_o == 1'b1` (`state_q == ST_IDLE && !ireg_hold_valid_q && win_freg_busy_q == '0 && win_ireg_busy_q == '0`) and resets scoreboards and control state cleanly.
- Simulation assertions verify:
  1. Accepted `win_cmd` satisfies `op in {0, 1, 2}`, `col <= 496` for `LD16`/`ST16`, and `valid_map_i[rg][col] == 1'b1` for `READ`.
  2. When `state_q == ST_IDLE`, `pending_acks_q == 0`, `win_rd_rsp_valid == 0`, `win_wr_ack_valid == 0`, `busy_q == 0`, and `is_st16_q == 0`.
  3. Every `win_rd_rsp` matches the active block/lane and arrives only during `ST_LD_BLK` / `ST_RD_BLK`; every `win_wr_ack` satisfies `pending_acks_q >= wr_ack_cnt`.
  4. On `e_st_ack`, `win_st16_valid_set_en` pulses once and `busy_q`/`is_st16_q` drop strictly after the edge (`e_st_ack + 1`).
  5. `rd_q == 5'd0` never asserts `async_ireg_wr.valid` and never sets `win_ireg_busy_q`.
  6. Hold a `READ` with eight distinct lane words across a writeback stall. Check all 528 bits through transfer and block a younger same-warp reader or writer of the destination through that edge.
