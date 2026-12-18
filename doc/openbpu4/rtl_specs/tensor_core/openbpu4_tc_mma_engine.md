# openbpu4_tc_mma_engine

## Description

One Tensor Core MMA engine per OpenBPU4 core executes architectural `M8N{8,16,32}` matrix multiply-accumulate commands across `DOT_P` paired `(wide K16, scaled K64)` dot pipelines (`DOT_P = 4` on `OpenBPU4SimConfig`, `DOT_P = 2` on `OpenBPU4FPGAConfig`). It owns the `4`-record ordered MMA queue (`rec_valid_q[3:0]`, `rec_terminal_q[3:0]`), the slice-level `(rg, cb)` dependency tracker, `1,328 B` of local operand and writeback FIFOs/buffers (`544 B` A ping-pong, `272 B` B ping-pong, `256 B` in two bank-writable C slots, and `256 B` 2-entry/2-credit D `blackwell_fifo`, pairing with the `128 B` slice assembler in [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md#slice-assembler) for `1,456 B` total), and the SMEM/TMEM request and writeback handshakes with [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md) and [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md). See [OpenBPU4 microarchitecture](../../proposal.md) and [supported instructions](../../supported_instructions.md).

<a id="engine-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
|---|---|---|---|---|
| `clk` | Input | 1 bit | Core top | Rising edge samples synchronous state. |
| `rst_n` | Input | 1 bit | Core top | Synchronous active-low reset; clears queue control, ACK state, and D credits. |
| `cta_clear` | Input | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) | Synchronous CTA teardown pulse after drain; resets queue and control state. |
| `mma_cmd` | Input | [mma_cmd_t](#mma-command) (`76` bits) | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#router-types) | Transfer on `mma_cmd.fire` (`mma_cmd_ready = (rec_count_q < 3'd4) && !cta_clear`). Enqueues pre-validated `MMA` (`valid_q` set in [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap)) and pulses `mma_admit_fire`. |
| `mma_admit_fire` | Output | 1 bit | [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md) | 1-cycle pulse on `mma_cmd.fire`; sets `uncommitted_mask_q[mma_admit_wid][mma_admit_rec]`. |
| `mma_admit_wid` | Output | 3 bits | [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md) | Valid with `mma_admit_fire`; warp ID `0..7` of admitted `MMA`. |
| `mma_admit_rec` | Output | 2 bits | [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md) | Valid with `mma_admit_fire`; allocated queue record index `0..3`. |
| `engine_done_mask` | Output | 4 bits | [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md) | One-cycle pulse per record on its last D ACK transfer (`e + 9` under unstalled service). |
| `win_qry_rg` | Input | 2 bits | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) | Level. Row group `0..3` for proposed `LD16`/`ST16`/`READ` gating query. |
| `win_qry_col` | Input | 9 bits | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) | Level. Base TMEM column `0..511` for proposed `LD16`/`ST16`/`READ`. |
| `win_qry_is_ld16` | Input | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) | Level. `1` selects `16`-column window (`LD16`/`ST16`); `0` selects `1`-column `READ`. |
| `mma_live_rd_overlap` | Output | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) | Level. Asserted when any live record has unacknowledged D writes overlapping `(win_qry_rg, [win_qry_col, win_qry_col + (win_qry_is_ld16 ? 15 : 0)])`. |
| `mma_live_wr_overlap` | Output | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) | Level. Asserted when any live record has unread TMEM sources or unacknowledged D writes overlapping `(win_qry_rg, [win_qry_col, win_qry_col+15])`. |
| `win_dep_rg_i` | Input | 2 bits | [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) | Combinational row group `0..3` of active window block/range. |
| `win_dep_col_lo_i` | Input | 9 bits | [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) | Combinational inclusive start column of active window block/range. |
| `win_dep_col_hi_i` | Input | 9 bits | [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) | Combinational inclusive end column of active window block/range. |
| `win_dep_is_st16_i` | Input | 1 bit | [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) | Combinational mode (`0 = LD16/READ`, `1 = ST16`). |
| `win_dep_ok_o` | Output | 1 bit | [openbpu4_tmem_window](../tmem/openbpu4_tmem_window.md) | High when registered source captures and D ACKs satisfy the [window interlock](#dep-tracker). |
| `tc_smem_rd_req` | Output | `{line:9, tag:5}` (`14` bits) | [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md#smem-types) | Transfer on `tc_smem_rd_req.fire`. Requests one `128 B` aligned SMEM line (`off[15:7]`); strict `TC > TMA > LSU` bank priority. |
| `tc_smem_rd_rsp` | Input | `{data:1024, tag:5}` (`1,029` bits) | [openbpu4_smem_fabric](../smem/openbpu4_smem_fabric.md#smem-types) | Transfer on `tc_smem_rd_rsp.fire` (`ready = 1'b1`). Returns `128 B` line with original `tc_smem_tag_t`. |
| `tc_c_rd_req[16]` | Output | [tmem_rd_req_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`8 + 6` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank old-C slice read requests (`TC_C_RD_TAG_W = 6`). |
| `tc_c_rd_rsp[16]` | Input | [tmem_rd_rsp_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`128 + 6` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank old-C returns (`ready = 16'hffff`, capture at `g + 2`, usable at `g + 3` for grant `g`). |
| `tc_scale_rd_req[16]` | Output | [tmem_rd_req_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`8 + 9` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank `MXFP4` `sa`/`sb` scale read requests (`TC_SCALE_RD_TAG_W = 9`). |
| `tc_scale_rd_rsp[16]` | Input | [tmem_rd_rsp_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`128 + 9` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank scale returns (`ready = 16'hffff`, capture at `g + 2`, usable at `g + 3` for grant `g`). |
| `tc_a_rd_req[16]` | Output | [tmem_rd_req_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`8 + 7` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank `TMEM A` half read requests (`TC_A_RD_TAG_W = 7`). |
| `tc_a_rd_rsp[16]` | Input | [tmem_rd_rsp_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`128 + 7` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank `TMEM A` returns (`ready = 16'hffff`, capture at `g + 2`, usable at `g + 3` for grant `g`). |
| `tc_d_wr_req[16]` | Output | [tmem_wr_req_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`140 + 8` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank writes driven by D FIFO head across 8 banks of group `cb[0] ^ rg[0]` (`TC_D_WR_TAG_W = 8`). |
| `tc_d_wr_ack[16]` | Input | [tmem_wr_ack_t](../tmem/openbpu4_tmem_fabric.md#tmem-transactions) (`8` bits/bank) | [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md) | Per-bank write acknowledgements (`ready = 16'hffff`, `L_ACK = 3` cycles after grant). |
| `wide_beat` | Output | [dot_wide_beat_t](openbpu4_tc_dot_array.md#dot-types) (`274 + 288*DOT_P` bits) | [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) | Transfer on `wide_beat.fire` when issuing a `BF16`/`FP16` sub-slice beat `(s, j, u)`. |
| `fp4_owned_i` | Input | 1 bit | [Folded group](../../folded/proposal.md#what-changes-at-the-core-boundary) | Inhibit new K64 issue only. Preserve the current cursor and drain accepted beats. |
| `fp4_beat` | Output | [dot_fp4_beat_t](openbpu4_tc_dot_array.md#dot-types) (`289 + 304*DOT_P` bits) | [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) | Transfer on `fp4_beat.fire` when issuing an `MXFP4` sub-slice beat `(s, j, u)`. |
| `d_slice` | Input | [d_slice_req_t](#slice-schedule) (`1,036` bits) | [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) | Transfer on `d_slice.fire` (`e + 5`) into the `2-entry` D `blackwell_fifo`. |
| `dot_empty_i` | Input | 1 bit | [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) | Level from `native_empty_o`. All five native dot stages and assembler are empty. The router uses combined emptiness for CTA close. |
| `mma_any_live` | Output | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) | Level. Asserted when any record in `rec_valid_q[3:0]` is active (`rec_count_q != 0`). |

```mermaid
flowchart LR
    CMD["mma_cmd (76b) from router"] --> QUE["4-record ordered MMA queue (rec_valid_q, rec_terminal_q)"]
    CMD -->|"mma_admit_fire"| CT["openbpu4_tc_commit_tracker"]
    QUE --> DEP["Slice (rg, cb) dependency tracker"]
    DEP -->|"mma_live_rd/wr_overlap + win_dep_ok_o"| RTR["openbpu4_cmd_router + tmem_window"]
    QUE & DEP --> BUF["544 B A + 272 B B + 256 B C slots"]
    SMEM["128 B/cyc SMEM fabric"] --> BUF
    TMEMR["16-bank TMEM C/scale/A reads"] --> BUF
    BUF -->|"wide_beat / fp4_beat"| DOT["openbpu4_tc_dot_array #(DOT_P) + 128 B assembler"]
    DOT -->|"d_slice (1,036b) on e+5"| DFIFO["2-entry / 2-credit D blackwell_fifo"]
    DFIFO -->|"8-bank grant on e+6"| TMEMW["16-bank TMEM D writes"]
    TMEMW -.->|"L_ACK=3 ACKs on e+9"| DEP
    DEP -.->|"engine_done_mask on e+9"| CT
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`), `FOLD_U = 8 / DOT_P` (`2` for `DOT_P = 4`, `4` for `DOT_P = 2`), and `NUM_RECORDS = 4`. Clocking, synchronous active-low reset, and ready/valid handshakes follow [OpenBPU4 common protocol](../top/openbpu4_cluster_top.md#common-protocol).

<a id="mma-command"></a>

### Normalized MMA command (`mma_cmd_t`) and admission invariants

`openbpu4_pkg::mma_cmd_t` is **76 bits**, packed from high to low as follows:

| Field | Bits | Position | Encoding and legality rules |
|---|---:|---:|---|
| `wid` | 3 | `[75:73]` | Issuing warp ID `0..7`. |
| `fmt` | 2 | `[72:71]` | `0 -> BF16 (K=16)`, `1 -> FP16 (K=16)`, `2 -> MXFP4 (K=64)`, `3 -> illegal`. |
| `n_code` | 2 | `[70:69]` | `0 -> N=8 (S=2)`, `1 -> N=16 (S=4)`, `2 -> N=32 (S=8)`, `3 -> illegal`. |
| `a_tmem` | 1 | `[68]` | `0 -> SMEM A`, `1 -> TMEM A`. |
| `accum` | 1 | `[67]` | `0 -> overwrite (C = +0.0)`, `1 -> accumulate (read old C)`. |
| `a_rg` | 2 | `[66:65]` | TMEM row group `0..3` when `a_tmem == 1`; `0` when `a_tmem == 0`. |
| `a_addr` | 16 | `[64:49]` | If `a_tmem == 0`: `a_addr[6:0] == 0` and `a_addr + 256 <= 65536`. If `a_tmem == 1`: `a_addr[15:9] == 0`, `a_addr[1:0] == 0`, and `a_col + 8 <= 512` (`a_col = a_addr[8:0]`). |
| `b_offset` | 16 | `[48:33]` | `b_offset[6:0] == 0` and `b_offset + 32*N <= 65536` (`N = 8 << n_code`). |
| `d_rg` | 2 | `[32:31]` | TMEM row group `0..3` for `D` and old `C`. |
| `d_col` | 9 | `[30:22]` | `d_col[1:0] == 0` and `d_col + N <= 512`. |
| `sa_rg` | 2 | `[21:20]` | `MXFP4` `A` scale row group `0..3` when `fmt == 2`; `0` when `fmt != 2`. |
| `sa_col` | 9 | `[19:11]` | `MXFP4` `A` scale column `0..511` when `fmt == 2`; `0` when `fmt != 2`. |
| `sb_rg` | 2 | `[10:9]` | `MXFP4` `B` scale row group `0..3` when `fmt == 2`; `0` when `fmt != 2`. |
| `sb_col` | 9 | `[8:0]` | `MXFP4` `B` scale base column `0..(512 - N/8)` when `fmt == 2`; `0` when `fmt != 2`. |

Before asserting `mma_cmd_valid`, [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) verifies `SIMTMASK == 8'hff`, 8-lane uniformity, reserved-zero bits, field bounds/alignment, intra-command disjointness against `(d_rg, [d_col, d_col + N))`, active window interlock (`win_active_o`), and `valid_q` source validity in [openbpu4_tmem_fabric](../tmem/openbpu4_tmem_fabric.md#valid-bitmap). On joint `mma_cmd.fire` (`mma_cmd_ready = (rec_count_q < 3'd4) && !cta_clear`):

- `openbpu4_tmem_fabric` marks `valid_q[d_rg][d_col +: N] <= '1` on the admission edge (`mma_valid_set_en`).
- `openbpu4_tc_mma_engine` allocates queue slot `tail_q`, registers `rec_valid_q[tail_q] <= 1'b1`, `rec_terminal_q[tail_q] <= 1'b0`, `rec_exec_done_q[tail_q] <= 1'b0`, `rec_cmd_q[tail_q] <= mma_cmd_payload`, and pulses `mma_admit_fire` (`mma_admit_wid = cmd.wid`, `mma_admit_rec = tail_q`) to [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md).
- Rejected `MMA` commands return `UINT32_MAX` in the router without asserting `mma_cmd_valid`, `mma_valid_set_en`, or `mma_admit_fire`.

<a id="slice-schedule"></a>

### Triple-nested folding, right-sized `1,456 B` buffers, and SMEM/TMEM channels

<a id="operand-writeback-buffers"></a>

An `M8N{N}` command (`S = N / 4 ∈ {2, 4, 8}` slices) executes in triple-nested order: slice `s = 0..S-1` outer, column `j = 0..3` middle, and row chunk `u = 0..FOLD_U-1` inner (`8` beats/slice when `DOT_P = 4`; `16` beats/slice when `DOT_P = 2`). Each sub-slice beat `(s, j, u)` broadcasts column `4s + j` of B (`32 B` + `2 B` scale) to all `DOT_P` lanes while feeding lane `p` (`0..DOT_P-1`) row `DOT_P*u + p` of A (`32 B` + `2 B` scale) and old-C scalar `(DOT_P*u + p, j)` (or `32'h0000_0000` when `accum == 0`).

| Buffer | Capacity (`1,456 B` total) | Organization and release timing |
|---|---:|---|
| `A` ping-pong buffer | `544 B` | `2` slots × (`8 × 32 B` A rows + `8 × 2 B` A scales). Active slot serves all `S` slices; alternate slot prefetches the next `MMA`'s A (`2` SMEM lines or `2` TMEM halves + `8` `sa` scales). Released on `(S-1, 3, FOLD_U - 1)` at `e`. |
| `B` streaming ping-pong | `272 B` | `2` slots (`s[0]`) × (`4 × 32 B` B columns + `4 × 2 B` B scales). Each slot fetches `1` SMEM line (`128 B`) + `4` TMEM `sb` words (`L_rd = 3`). Released on `(s, 3, FOLD_U - 1)` so `slot 0` prefetches `Y`'s slice `0` while `X` executes its final odd slice `S-1` in `slot 1`. |
| Old-C reservations | `2 × 128 B` (`256 B`) | Two ordered slots, each with eight independently writable 128-bit rows and 8-bit `sent` and `rcvd` masks. Reserve in slice issue order for `accum == 1`. Overwrite mode uses no slot and injects FP32 positive zero. |
| Slice assembler ([openbpu4_tc_dot_array](openbpu4_tc_dot_array.md#slice-assembler)) | `128 B` | Assembles `DOT_P` FP32 outputs/cycle across `4 * FOLD_U` beats; combinationally bypasses final `DOT_P` words onto `d_slice` on `e + 5`. |
| `D` writeback FIFO ([blackwell_fifo](../../allegro/rtl_specs/base/blackwell_fifo.md)) | `256 B` (`1,036b` × `2`) | `DEPTH = 2`, `WIDTH = 1,036` bits (`d_slice_req_t`), `2` pre-issue credits (`d_credits_q`, reset to `2`). Reserve on `(s, 0, 0)` issue. Pop and restore credit on the last bank grant `g`. Issue can use that credit from `g + 1`. |

#### `d_slice_req_t` (`1,036` bits, high to low)

| Field | Bits | Position | Semantics |
|---|---:|---:|---|
| `rec_id` | 2 | `[1035:1034]` | Originating MMA queue record ID `0..3`. |
| `rg` | 2 | `[1033:1032]` | Destination TMEM row group `0..3`. |
| `cb` | 7 | `[1031:1025]` | 4-column block index `col[8:2]` (`0..127`, equals `d_col[8:2] + s`). |
| `last_slice` | 1 | `[1024]` | `1` when `s == S - 1` (final slice of `rec_id`). |
| `data` | 1,024 | `[1023:0]` | `8 × 4` FP32 cells (`data[row=0..7][col=0..3][31:0]`). |

- **SMEM read channel (`128 B/cyc`):** `tc_smem_rd_req` arbitrates oldest command first (`A` lines `a_addr[15:7] + 0/1` and `B` line `b_offset[15:7] + s`) with `tc_smem_tag_t = {rec_id:2, is_b:1, slot_idx:1, half:1}` (`5` bits). Returns arriving on `tc_smem_rd_rsp` write the tagged `A`/`B` slot and can forward on the same cycle when `ENABLE_DIRECT=0`. The [direct-enabled engine](../../execution.md) consumes complete registered slots from the following cycle.
- **TMEM read channels (`16` banks):**
  - `tc_c_rd_req` (`TC_C_RD_TAG_W = 6`: `{rec_id:2, slot_idx:1, lane_idx:3}`): Reads all 8 rows of `(d_rg, cb)` across `{cb[0] ^ d_rg[0], 0..7}` at word `{d_rg, cb[6:1]}` (`1` cycle grant, `L_rd = 3`).
    - Before sending bank requests, associate a free slot with the record and slice, clear both masks and reserve all eight rows. Mark `sent[lane_idx]` on each grant. On each tagged response transfer write that slot's row and set `rcvd[lane_idx]`. Never resend a granted row. The last response captured on `r` makes the slice usable on `r + 1`.
    - Only the oldest reserved slice can supply C and only with all eight rows present. If one bank of the first slice stalls, retain its other seven rows and any completed second slice. Release the head on issue of its last beat `(s, 3, FOLD_U - 1)` and reuse the slot from the next edge. The row storage is the entire 256 B C payload budget.
  - `tc_a_rd_req` (`TC_A_RD_TAG_W = 7`: `{rec_id:2, slot_idx:1, half_idx:1, lane_idx:3}`): Reads halves `h = 0` (`a_col`) and `h = 1` (`a_col + 4`) in opposite bank groups `{col_h[2] ^ a_rg[0], 0..7}` at word `{a_rg, col_h[8:3]}` concurrently across all `16` banks.
  - `tc_scale_rd_req` (`TC_SCALE_RD_TAG_W = 9`: `{is_sb:1, rec_id:2, slot_idx:1, cell_idx:2, lane_idx:3}`): Arbitrates `sa` over `sb` within the engine's scale client (`openbpu4_tmem_fabric` enforces `tc_c_rd > tc_scale_rd > tc_a_rd > win_rd`). `sa` reads 8 banks `{sa_col[2] ^ sa_rg[0], 0..7}` at word `{sa_rg, sa_col[8:3]}`; `sb` slice `s` reads 4 columns `c = 4*s + j` (`j = 0..3`) at `(8*sb_rg + {s[0], j[1:0]}, sb_col + s[2:1])` across 4 distinct banks `{col_sb[2] ^ sb_rg[0], s[0], 0..3}` at word `{sb_rg, col_sb[8:3]}`, extracting `word128[32*cell_idx +: 16]`.
- **TMEM write channel (`16` banks):** D FIFO head drives `tc_d_wr_req_valid` on the 8 banks `{cb[0] ^ rg[0], 0..7}` masked by `pending_row_mask_q[7:0]`, writing word `{rg, cb[6:1]}` with `cell_en = 4'b1111` and `tc_d_wr_tag_t = {rec_id:2, slice_s:3, row_in_grp:3}` (`8` bits, `slice_s = 3'(cb - rec_cmd_q[rec_id].d_col[8:2])`).

<a id="dep-tracker"></a>

### Slice-level `(rg, cb)` dependency tracker and window gating

`slice_ack_mask_q[3:0][7:0][7:0]` (`256` bits) tracks all `8` bank write acknowledgements per slice `s ∈ {0..S-1}` of each record `rec ∈ {0..3}`. The 7-bit block index `cb = col >> 2` covers columns `4*cb .. 4*cb + 3`. A D slice holds its dependency from admission through the last ACK transfer for its eight banks on `e_ack`. Registered ACK state first permits a dependent read on **`e_ack + 1`**.

1. **`TMEM A` (`a_tmem == 1`):** Half `h ∈ {0, 1}` of younger record `rec_y` reads `(a_rg_y, cb_y = a_col_y[8:2] + h)`. Blocked iff any older live record `rec_o` has `d_rg_o == a_rg_y` and an unacknowledged slice `s_o` with `d_col_o[8:2] + s_o == cb_y` (`!&slice_ack_mask_q[rec_o][s_o]`).
2. **`old C` (`accum == 1`):** Slice `s_y ∈ {0..S_y - 1}` of younger record `rec_y` reads `(d_rg_y, cb_y = d_col_y[8:2] + s_y)`. Blocked iff any older live record `rec_o` has `d_rg_o == d_rg_y` and an unacknowledged slice `s_o` with `d_col_o[8:2] + s_o == cb_y`.
3. **`MXFP4` `sa` and `sb` (`fmt == 2`):** Any younger `sa` `(sa_rg_y, sa_col_y)` or `sb` slice `(sb_rg_y, [sb_col_y, sb_col_y + N_y/8))` intersecting an older live record `rec_o`'s `(d_rg_o, [d_col_o, d_col_o + N_o))` waits until all overlapping slices in `rec_o`'s `(d_rg_o, [d_col_o, d_col_o + N_o))` settle (`e_ack_last + 1`).
4. **D writeback ordering:** All D slices enter the single assembler and `2-entry` D `blackwell_fifo` strictly in issue order and commit per-bank `1R1W` FIFO writes without a separate comparator.
5. **Router and window interlock (`mma_live_rd_overlap`, `mma_live_wr_overlap`, `win_dep_ok_o`):**
   - `mma_live_rd_overlap` (router query `(win_qry_rg, [win_qry_col, win_qry_col + (win_qry_is_ld16 ? 15 : 0)])`) and `!win_dep_ok_o` (active window `(win_dep_rg_i, [win_dep_col_lo_i, win_dep_col_hi_i])` when `win_dep_is_st16_i == 0`): asserted when any live record `r` has `d_rg_r == query_rg` and an unacknowledged slice `s` overlapping the queried column range.
   - For `ST16`, both `mma_live_wr_overlap` at admission and `!win_dep_ok_o` during execution test the full 16-column range in the selected row group. Either an unacknowledged D slice or an unread source in that range blocks the store.

Track every required TMEM A half, old-C slice, `sa` column and `sb` slice from admission, including reads still to be issued. For each overlapping source, let `r` be the last required bank response transfer into protected A, B or C storage. The source blocks through `r` and releases on `r + 1` (capture at `g + 2` and release at `g + 3` for a final unstalled grant at `g`). Keep the buffered copy until its last dot use. Any further required read of the same columns retains protection, including the other `sb` slice sharing a scale column. Overlapping D writes remain protected independently through their own ACKs.

<a id="edge-timeline"></a>

### Four-record queue retirement and `e .. e + 11` cycle timeline

Four ordered records (`rec_valid_q[3:0]`, `rec_terminal_q[3:0]`, `rec_exec_done_q[3:0]`, `rec_cmd_q[3:0]`) allocate at `tail_q` and retire at `head_q`:

- On the transfer that completes all eight ACKs for every required slice, pulse `engine_done_mask[rec]` once and set `rec_terminal_q[rec]`. Include the current edge's ACKs when testing completion.
- Commands issue in order. Each legal `N` produces `2`, `4` or `8` consecutive slices alternating bank groups, so every command writes all 16 banks. The D FIFO grants older slices first and each bank [returns ACKs in grant order](../tmem/openbpu4_tmem_fabric.md#tmem-transactions). A stalled older ACK on any bank also holds a required younger ACK on that bank. Different bank stalls therefore cannot produce younger-first engine completion.
- On the next rising edge where `rec_valid_q[head_q] && rec_terminal_q[head_q]`, `head_q` retires (`rec_valid_q[head_q] <= 1'b0`, `rec_terminal_q[head_q] <= 1'b0`, `rec_exec_done_q[head_q] <= 1'b0`, `slice_ack_mask_q[head_q] <= '0`, `head_q <= head_q + 2'd1`, decrementing `rec_count_q`). Because `mma_cmd_ready` samples registered `rec_count_q < 3'd4`, a full 4-record queue accepts a waiting 5th command on the edge **after** `head_q` retires.

Let rising edge `e` be the final sub-slice issue `(S-1, 3, FOLD_U - 1)` of the oldest `MMA`, with empty D FIFO ahead of the final slice, uncontended 8-bank TMEM grant, all earlier ACKs settled by `e + 9`, and unstalled `L_ACK = 3`:

| Rising edge | Architectural / microarchitectural event |
|---|---|
| `e` | Oldest `MMA` issues `(S-1, 3, FOLD_U - 1)` to [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) and reads active `A` and `B` ping-pong slots for the last time; `rec_exec_done_q[head_q]` sets. |
| `e + 1` | Released `A` and `B` slots become eligible for refill grants; a queued younger `MMA` with ready alternate operands and a free D credit (`e - 1` SIM / `e - 9` U250 from slice `S-2`) issues `(0, 0, 0)` back-to-back. |
| `e + 5` | Five dot stages finish; the `128 B` slice assembler combinationally pushes `d_slice` (`d_slice_req_t`, `1,036` bits) into the `2-entry` D `blackwell_fifo`. |
| `e + 6` | All eight `16 B` writes in bank group `cb[0] ^ rg[0]` grant. On the final grant `g = e + 6`, `head_done` pops the head and restores its credit. Partial grants retry only ungranted banks and defer the pop until the last grant. |
| `e + 7` | The restored credit first becomes usable for a new slice start at `g + 1` (`e_0 + 14 < e_0 + 16` SIM, `e_0 + 22 < e_0 + 32` U250). |
| `e + 9` | All 8 `L_ACK = 3` bank ACKs arrive (`e + 6 + 3`), settling `(rg, cb)` in `slice_ack_mask_q`, setting `rec_terminal_q[head_q] <= 1'b1`, and pulsing **`engine_done_mask[head_q]`** to [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md), which clears the corresponding mask bits on this edge. |
| `e + 10` | The queue head retires. Each commit whose last pending bit cleared on `e + 9` delivers `ARRIVE(1)`, and waiting TMEM reads on `(rg, cb)` become grant-eligible (`e_ack + 1`). Full 4-record queue still blocks a 5th admission on `e + 10`. |
| `e + 11` | Freed queue slot is empty (`rec_count_q < 4`) and `mma_cmd_ready` admits a waiting `5th` `MMA`. |

### Reset, drain, and SVA rules

- **Reset and `cta_clear`:** Synchronous `!rst_n` or `cta_clear` clears `rec_valid_q`, `rec_terminal_q`, `rec_exec_done_q`, `slice_ack_mask_q`, queue pointers/count, C slot ownership, order and masks, D FIFO pointers/counts, `pending_row_mask_q <= 8'hFF`, and `d_credits_q <= 2'd2`; payload arrays remain unreset.
- **Drain (`mma_any_live`):** `rec_count_q != 3'd0` remains asserted through `e + 10` retirement, covering all dot stages, assembler state, D FIFO entries, and unacknowledged D writes.
- **SVA properties:** Assert `rec_count_q <= 4`, `d_credits_q <= 2`, credit conservation `d_credits_q + inflight_slices + d_fifo_occ == 2`, `d_slice.valid |-> d_slice.ready`, legal pre-validated `mma_cmd_t` fields on `mma_cmd.fire`, single-shot `engine_done_mask` per admitted `rec_id`, and valid `rec_id` on every returning TMEM read/ACK.

## Submodules

| Submodule / peer | Instances | Connections and parent control |
|---|---:|---|
| [openbpu4_tc_dot_array](openbpu4_tc_dot_array.md) | 1 (peer) | Consumes `wide_beat`/`fp4_beat` (`DOT_P` lanes, `II=1`) and feeds `1,036`-bit `d_slice` into D FIFO on `e + 5`. |
| [blackwell_fifo](../../allegro/rtl_specs/base/blackwell_fifo.md) | 1 | Depth-2 D writeback FIFO (`WIDTH = 1,036`). |
| [openbpu4_tc_commit_tracker](openbpu4_tc_commit_tracker.md) | 1 (peer) | Receives `mma_admit_*` at admission and `engine_done_mask[3:0]` on `e + 9` ACK settlement. |
