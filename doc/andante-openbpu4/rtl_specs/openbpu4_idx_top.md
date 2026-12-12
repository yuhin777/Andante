# openbpu4_idx_top

## Revision 2

This section and the revision 2 sections of its children specify the [five-profile target](../proposal.md). Preserve the current [native integration](#enable-idx-delta), including the enabled submit decode, the barrier lock, SMEM/L2 arbitration, five-edge dot return, reset, first fault, cancellation and cluster drain. No RTL build currently exposes the [revision 2 capability](../supported_instructions.md#capability-and-instruction).

| Owner | New or retained contract |
| --- | --- |
| [Control](openbpu4_idx_ctrl.md#revision-2) | Snapshot one descriptor, validate two spans, lock one phase, sequence groups and identify the sole terminal ACK. |
| [Fetch](openbpu4_idx_fetch.md#revision-2) | Two input cursors. Preserve four read tags and 106 words of private operand storage. |
| [Issue](openbpu4_idx_issue.md#revision-2) | Derive last chunk from H and P. Use the same low feedback and high bank reservations. |
| [Reduce](openbpu4_idx_reduce.md#revision-2) | End at the same chunk as issue. Keep the registered FP32 cadence and output up to 16 ordered ranks per group. |
| [Select](openbpu4_idx_select.md#revision-2) | Eliminate both private selector SRAMs. Use five SMEM regions via the existing read and write channels, only one transaction outstanding across both. |

Distribute the accepted immutable fields `{H64,k2048,V[19:0],G[15:0],Q_line[57:0],K_line[57:0]}` (154 bits). Register the two shape flags locally. A group retains `{group[15:0],slot,live[4:0]}`. Preserve the opaque 17-bit dot tag and the full 57-bit fault record. Carry `last_group` with the reservation, derived from the widened group count. No downstream consumer may infer the job shape from current SMEM or an advancing fetch cursor.

The controller uses the row client during probe. The selector owns that client from successful start through publication. Keep the existing 9-bit read address and 9+1,024-bit write path. Route responses only to the outstanding owner, irrespective of current state transitions. Suppress publication on abort. A selector that has consumed all its source ranks can still own an outstanding write. Include its line buffers, pending grant, response, tail and both run states in drain. A release on e is first usable at e+1.

**Instrumentation.** Keep the [host counter locations](#csr-map) and launch/CTA lifetimes. In a revision 2 image count all accepted IDX SMEM writes and ACKs including scratch, each sealed run retired in the former CSA region count, and `min(V,k)` winners once on publication. Widen the winner increment to 12 bits before adding to the 64-bit totals. Use closure and merge timestamps for the final run, and last ID grant and ACK for publication. Count one arrival at that ACK. Keep `ts_barrier_wake` zero unless a parked waiter actually wakes. Keep SMEM read counts local or trace-only. Compare `(36 or 72) + 17G` input lines only on nonempty jobs. Capture transaction kinds and stall reasons in verification traces. Keep trace-only signals out of the synthesis budget.

## Revision 1 implementation

The rest of this file describes the [existing CSA build](../revision-1.md). Its fixed fields, capacities, timing and assertions apply to revision 1. For revision 2 use the changes above and only the explicitly retained mechanisms below.

### Description

The enabled async subsystem instantiates one `openbpu4_idx_top #(parameter int unsigned DOT_P = 4)` per core. It reads a local descriptor, streams Keys through four L2 tags, borrows unused native K64 issue slots, reduces scores and publishes a list on the final SMEM ACK. The [five children](../../../rtl/openbpu4/andante/) and [integration changes](#enable-idx-delta) use the same native core in both builds. The parent hierarchy defaults to `ENABLE_IDX=0` to preserve baseline builds.

See the [architecture](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/proposal.md), [instruction contract](../revision-1.md), [cycle model](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md), [verification plan](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/verification.md) and [host register map](#csr-map). For channels with ready/valid flow control, append `_valid` and `_ready` to the payload name. The receiver drives ready. Fixed-latency responses, completion and notification pulses have no ready input.

<a id="top-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock (`50 MHz` on U250) | Rising edge samples all `openbpu4_idx_*` control, pipeline, SRAM, and counter state. |
| `rst_n` | Input | 1 bit | Cluster via core | Active-low synchronous `core_rst_n` as defined in [fault resolution](#fault-priority). Clears transient state. |
| `cta_active_i` | Input | 1 bit | SIMT via core and async | Pre-edge CTA ownership. Forward to control, fetch, issue and select for counting only. |
| `platform_rst_n` | Input | `1` bit | Platform reset | Active-low platform synchronous reset; clears the 57-bit fault latch. The cluster clears saved snapshots and totals on the same reset. |
| `launch_clear_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Single-cycle pulse on an accepted, drained launch; clears `idx_fault_info_o` and the cluster’s saved snapshots and run totals. |
| `abort_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Cluster fault abort level; suppresses new SMEM, L2, fetch, execute, reservation, and barrier actions on the fault edge while `idx_err_valid_o` remains independent of `abort_i`. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | `1`-cycle CTA teardown pulse asserted only when `idx_drained_o == 1'b1` (`cta_clear \|-> idx_drained_o`); resets CTA counters and timestamp state after capture. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#memory-map) | Static DDR aperture size (`16 MiB .. 4 GiB`, `64 B`-aligned); checked in `65`-bit non-wrapping span arithmetic during descriptor validation. |
| `idx_probe_req` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse from Visit 1 RR when `!probe_valid_q && !idx_busy_i`; initiates row-`511` SMEM descriptor snapshot read. |
| `idx_probe_done` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Held level asserted once the `1,024`-bit descriptor snapshot is captured and widened validation completes, until `idx_start_valid` or `idx_probe_abort`. |
| `idx_probe_ok` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Held level valid with `idx_probe_done`; `1` iff version (`1`), mode (`1`), rows (`1`), `q0` (`+1 <= 524,288`), `C` (`<= 131,072`), reserved zero bytes (`0`), `J=0` zero-base rule, and `65`-bit DDR spans pass. |
| `idx_start_valid` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 final decision edge when `idx_probe_ok && idx_claimable_i[slot] && (bar_parity_i[slot] == parity)`; promotes probe snapshot to active job. |
| `idx_start` | Input | [idx_start_t](#idx-types) (`9` bits) | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Sampled on `idx_start_valid == 1'b1` (`{wid:3, slot:4, dest:1, parity:1}`). |
| `idx_probe_abort` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 rejection; discards the `1,024`-bit probe snapshot with zero scan, L2, SMEM write, or barrier mutation. |
| `idx_busy_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Set on `idx_start_valid`. Stay busy through the final SMEM write ACK edge `e_ack` and read idle at `e_ack + 1`. |
| `idx_drained_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Level asserted when zero probe, active job, L2 tag/reply, Operand SRAM read, dot beat, reduction, CSA merge, or unacknowledged SMEM op is active. |
| `idx_arrive_valid` | Output | `1` bit | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | `1`-cycle non-stalling arrival pulse (`1` arrival, `0` bytes) on the exact final export SMEM ACK edge `e_ack = g + 1`. |
| `idx_arrive_slot` | Output | `4` bits | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Locked target barrier slot (`0..15`), valid alongside `idx_arrive_valid`. |
| `idx_smem_rd_req` | Output | `9` bits (`valid`/`ready`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` SMEM row request (`row = 9'd511` for `[0xff80, 0x10000)` descriptor); transfers on `idx_smem_rd_req.fire` (`TC > DXA > IDX > LSU`). |
| `idx_smem_rd_rsp_valid`, `idx_smem_rd_rsp` | Input | `1` bit, `1,024` bits | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#smem-types) | Non-stalling registered `1,024`-bit SMEM line return at `g + 1` after `idx_smem_rd_req.fire` on `g` (bank `0` in `[31:0]`..bank `31` in `[1023:992]`). |
| `idx_smem_wr` | Output | [idx_smem_wr_req_t](#idx-types) (`1,033` bits, `valid`/`ready`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` result row write (`{row:9, data:1024}`) targeting `0xe000 + 0x800*dest`; mutually exclusive with `idx_smem_rd_req`. |
| `idx_smem_wr_ack_valid` | Input | `1` bit | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Registered `1`-cycle commit ACK at `g + 1` after `idx_smem_wr.fire` on `g`. Final row ACK is `e_ack`. |
| `idx_fp4_beat` | Output | [dot_fp4_beat_t](#idx-types) (`289 + 304*DOT_P` bits, `valid`/`ready`) | [TC dot array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-array-ports) | `K64` beat. `idx_fp4_beat_ready` reflects [raw arbitration](#raw-arbitration) before abort suppression. |
| `idx_fp4_rsp_valid`, `idx_fp4_rsp` | Input | `1` bit, [idx_fp4_rsp_t](#idx-types) (`17 + 32*DOT_P` bits) | [TC dot array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-array-ports) | Non-stalling `DOT_P` FP32 `K64` returns at `l + 5` (`{tag:17, data[DOT_P]:32*DOT_P}`) isolated via `is_idx_q[4]`. |
| `idx_rd_req` | Output | [idx_l2_rd_req_t](#idx-types) (`61` bits, `valid`/`ready`) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | `64 B` DDR read request (`{line_addr:58, burst_tag:3}` with tags `0..3`); transfers on `idx_rd_req.fire`. |
| `idx_rd_rsp` | Input | [idx_l2_rd_rsp_t](#idx-types) (`516` bits, `valid`/`ready`) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | `64 B` DDR reply (`{burst_tag:3, data:512, err:1}`); `idx_rd_rsp.ready = 1'b1` during normal execution (pre-reserved SRAM words). |
| `idx_err_valid_o` | Output | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | `1`-cycle pulse on the detection edge of a live numeric error (`ERR_IDX_DATA = 4'd8`, recorded `err_addr = 64'h0000_0000_0800_ff80`), independent of `abort_i`. |
| `idx_fault_info_o` | Output | [idx_fault_info_t](#idx-types) (`57` bits) | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Bypass on first `idx_err_valid_o`, then hold outside core-local `rst_n` (`{cookie:32, group:16, lane:6, field:3}`). Clear only on `!platform_rst_n \|\| launch_clear_i`. |
| `idx_step1_reject_i` | Input | `1` bit | `openbpu4_cmd_router` | Selected IDX static rejection pulse, independent of WBU acceptance. |
| `native_k16_fire_i`, `native_k64_fire_i` | Input | `1` bit each | `openbpu4_tc_dot_array` | Committed native `wide_beat.fire` and `fp4_beat.fire` on this edge. |
| `idx_waiter_wake_i` | Input | `1` bit | `openbpu4_barrier_unit` | An earlier waiter wakes on the locked slot's final arrival. |
| `idx_perf_o` | Output | [`idx_perf_t`](#storage-and-counters) (`2,183` bits) | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Current CTA counters, last job timestamps and live stall mask. The cluster saves the upper 2,176 bits at release. |
| `idx_totals_o` | Output | 1,536 bits | Cluster via async and core | 24 independent 64-bit launch totals in the same field order as `idx_perf_o[2182:647]`. |

```mermaid
flowchart TB
    RTR["openbpu4_cmd_router (Visit 1/2, 14b probe)"] <-->|"idx_probe_req, idx_probe_done/ok, idx_start (9b), idx_probe_abort, idx_busy_o, idx_drained_o"| CTRL
    SMEM["openbpu4_smem_fabric (TC > DXA > IDX > LSU)"] <-->|"idx_smem_rd_req (9b) / rsp (1024b), idx_smem_wr (1033b) / ack"| CTRL
    CTRL -->|"idx_arrive_valid, idx_arrive_slot (4b) on e_ack"| BAR["openbpu4_barrier_unit (idx_claimable, bar_parity, idx_locked)"]
    CTRL -->|"idx_err_valid_o (code 8), idx_fault_info_o (57b)"| CLU["openbpu4_core_top / openbpu4_cluster_top"]

    subgraph IDX["openbpu4_idx_top (DOT_P, enabled branch)"]
        CTRL["openbpu4_idx_ctrl (1,024b probe, 326b job_cfg, 57b fault)"]
        FETCH["openbpu4_idx_fetch (4 tags, 106 x 512b Operand SRAM)"]
        ISSUE["openbpu4_idx_issue (Q/B latches, 16*DOT_P partials, masks)"]
        REDUCE["openbpu4_idx_reduce (2x16 hi banks, P/2 FMA + 1 add)"]
        SELECT["openbpu4_idx_select (512 x 64b W, 512 x 32b Rank, 16-bin radix)"]

        CTRL -->|"job_cfg (326b), grp_fetch_req (22b)"| FETCH
        CTRL -->|"grp_exec_cfg (22b)"| ISSUE
        CTRL -->|"job_cfg (326b), grp_exec_cfg (22b)"| REDUCE
        CTRL -->|"job_cfg (326b), csa_rsv (37b), exp_row_start"| SELECT
        FETCH -->|"setup/slot ready, slot busy"| CTRL
        FETCH <-->|"op_sram_rd (7b -> 512b at a+1)"| ISSUE
        ISSUE -->|"dot_rsp (17+33*DOT_P), hi_bank_alloc"| REDUCE
        REDUCE -->|"hi_bank_free (2b)"| ISSUE
        REDUCE -->|"slot_release (2b)"| FETCH
        ISSUE -->|"issue_num_fault (26b)"| CTRL
        REDUCE -->|"reduce_num_fault (26b)"| CTRL
        REDUCE -->|"csa_rank_wr (32b)"| SELECT
        SELECT -->|"exp_word (32b), select_drained_o"| CTRL
    CTRL & FETCH & ISSUE & SELECT -->|"CTA counters, stall and timestamp events"| PERF["Indexer performance counters"]
    end

    RTR -->|"Step 1 reject"| PERF
    BAR -->|"IDX waiter wake"| PERF
    DOT -->|"Native K16 and K64 fires"| PERF
    PERF -->|"idx_perf_o (2183b), idx_totals_o (1536b)"| CLU
    FETCH <-->|"idx_rd_req (61b) / idx_rd_rsp (516b)"| L2["openbpu4_l2_cache (src=IDX, 16 MSHRs)"]
    ISSUE <-->|"idx_fp4_beat (289+304*DOT_P) / idx_fp4_rsp (17+32*DOT_P)"| DOT["openbpu4_tc_dot_array (DOT_P, native K64 > IDX K64)"]
```

### Functionality

Clocking, active-low synchronous reset, `fire = valid && ready` sampling before the rising edge, non-combinational dispatch eligibility, high-to-low struct packing, and `e -> e + 1` resource release follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="idx-types"></a>

### Packed interface and internal `openbpu4_idx_*` struct definitions

All shared and internal packed structs order fields strictly **high to low (`MSB..LSB`)**, with array index `0` in low bits (`bits[w*i +: w]`) and ascending byte addresses in ascending bit slices:

| Type | Packed fields (high to low) | Bit counts | Total bits | Owner / peer |
| --- | --- | --- | ---: | --- |
| `custom2_req_t` | `funct7_lo` (`instr[26:25]`), `funct3`, `rd`, `simt_mask`, `rs1_uniform`, `rs2_uniform`, `rs1`, `rs2` | `2, 3, 5, 8, 1, 1, 64, 64` | `148` | `openbpu4_simt_core` -> `openbpu4_cmd_router` |
| `custom2_sync_rsp_t` | `wid`, `rd`, `is_async_win`, `park_warp`, `status` | `3, 5, 1, 1, 32` | `42` | `openbpu4_cmd_router` -> `openbpu4_simt_core` |
| `idx_probe_ctx_t` | `wid`, `rd`, `slot`, `dest`, `parity` | `3, 5, 4, 1, 1` | `14` | `openbpu4_cmd_router` internal probe reg (`probe_ctx_q`) |
| `idx_start_t` | `wid`, `slot`, `dest`, `parity` | `3, 4, 1, 1` | `9` | `openbpu4_cmd_router` -> `openbpu4_idx_ctrl`, `openbpu4_barrier_unit` |
| `idx_smem_wr_req_t` | `row` (`0..511`), `data` (`128 B` line) | `9, 1,024` | `1,033` | `openbpu4_idx_ctrl` -> `openbpu4_smem_fabric` |
| `idx_l2_rd_req_t` | `line_addr` (`paddr[63:6]`), `burst_tag` (`0..3` active) | `58, 3` | `61` | `openbpu4_idx_fetch` -> `openbpu4_l2_cache` |
| `idx_l2_rd_rsp_t` | `burst_tag` (`0..3`), `data`, `err` | `3, 512, 1` | `516` | `openbpu4_l2_cache` -> `openbpu4_idx_fetch` |
| `idx_dot_tag_t` | `zero` (`6'd0`), `key_slot`, `chunk` (`0..31`), `high`, `t` (`0..15`) | `6, 1, 5, 1, 4` | `17` | `openbpu4_idx_issue` <-> `openbpu4_tc_dot_array` (overlay on `dot_tag_t`) |
| `dot_fp4_beat_t` | `tag` (`17`), `a` (`DOT_P × 256`), `b` (`256`), `sa` (`DOT_P × 16`), `sb` (`16`), `c` (`DOT_P × 32`) | `17, 256*DOT_P, 256, 16*DOT_P, 16, 32*DOT_P` | `289 + 304*DOT_P` (`897` @ `P=2`, `1,505` @ `P=4`) | `openbpu4_idx_issue` -> `openbpu4_tensor` -> `openbpu4_tc_dot_array` |
| `idx_fp4_rsp_t` | `tag` (`idx_dot_tag_t`), `data` (`DOT_P × 32`) | `17, 32*DOT_P` | `17 + 32*DOT_P` (`81` @ `P=2`, `145` @ `P=4`) | `openbpu4_tc_dot_array` -> `openbpu4_tensor` -> `openbpu4_idx_issue` |
| `idx_fault_info_t` | `cookie`, `group`, `lane`, `field` (`0=Qs, 1=Ks, 2=wt, 3=dot, 4=red`) | `32, 16, 6, 3` | `57` | `openbpu4_idx_ctrl` -> `core_top` -> `cluster_top` -> `u250_wrapper` |
| `idx_job_cfg_t` | `total_groups` (`ceil(J/16)`), `live_keys_j` (`J`), `qval_line`, `qscale_line`, `weight_line`, `kval_line`, `kscale_line` | `16, 20, 58, 58, 58, 58, 58` | `326` | `openbpu4_idx_ctrl` -> `fetch`, `reduce`, `select` |
| `idx_grp_req_t` | `group` (`0..8,191`), `slot` (`0..1`), `live` (`1..16`) | `16, 1, 5` | `22` | `openbpu4_idx_ctrl` -> `fetch`, `issue`, `reduce` |
| `idx_dot_chk_rsp_t` | `tag` (`idx_dot_tag_t`), `mask` (`DOT_P` live lanes), `data` (`DOT_P × 32`) | `17, DOT_P, 32*DOT_P` | `17 + 33*DOT_P` (`83` @ `P=2`, `149` @ `P=4`) | `openbpu4_idx_issue` -> `openbpu4_idx_reduce` |
| `idx_num_fault_t` | `valid`, `group`, `lane` (`0..63`), `field` (`0..4`) | `1, 16, 6, 3` | `26` | `openbpu4_idx_issue` / `openbpu4_idx_reduce` -> `openbpu4_idx_ctrl` |
| `idx_csa_rsv_t` | `base_id` (`0..131,071`), `count` (`1..16`) | `32, 5` | `37` | `openbpu4_idx_ctrl` -> `openbpu4_idx_select` |

- **Internal `idx_job_cfg_t` derivations:** `openbpu4_idx_ctrl` retains `dest:1` and `cookie:32` locally, while downstream control derives CSA emptiness (`j_empty = (total_groups == 16'd0)`) directly from `idx_job_cfg_t` with fixed CSA Setup line counts (`64` `qval`, `4` `qscale`, `4` `weight` = `72` lines when `live_keys_j > 0`).
- **Internal `openbpu4_idx_*` interconnect contract:**
  - `ctrl` sequences Setup (bypassed when `total_groups == 16'd0`), issues `grp_fetch_req` (`idx_grp_req_t`, `22` bits) per `16`-Key group to `fetch` (and reserves `{base_id, count}` via `csa_rsv` `idx_csa_rsv_t`, `37` bits, into `select`), starts group execution on `issue` and `reduce` via `grp_exec_start`/`grp_exec_cfg` (`22` bits), and streams result words (`exp_word_valid/idx/data` `32` bits/cycle from `select` on `exp_row_start`/`exp_row_idx`) to SMEM in `128 B` rows, firing `idx_arrive_valid` on the final row's ACK edge `e_ack`.
  - `fetch` drives `setup_ready_o`, `slot_ready_o[1:0]`, and `slot_busy_o[1:0]`, and services `issue`'s `1`-read/cycle Operand SRAM port (`op_sram_rd_en/addr[6:0]` at `a`, `512`-bit `op_sram_rd_data_o` at `a + 1`, usable at `a + 2`).
  - `issue` checks bank availability before offering CSA beat 16, then transfers the bank and weights to `reduce` on the committed fire. It tests live scale and weight candidates on [`would_fire`](openbpu4_idx_issue.md#live-fault-checks) and forwards due `l + 5` responses with tag-derived masks to `reduce`. Both detection paths remain independent of abort.
  - `reduce` checks live `dot` (`field = 3`) and `reduction` (`field = 4`) outputs on capture (`reduce_num_fault_o`, resolved alongside `issue_num_fault_o` in `ctrl` by lowest `(group, lane, field)`), pulses `grp_exec_done_o` to `ctrl` and `slot_release_o[1:0]` to `fetch` on group completion (freeing the Key slot at `e + 1`), and streams ordered `32`-bit unsigned CSA ranks (`csa_rank_wr_valid/last_grp/data`) into `select`'s reserved Rank SRAM region.

<a id="enable-idx-delta"></a>

### Unified integration with the native core

The [file list](../../../rtl/openbpu4/baseline/files.f) builds the native core and the optional Indexer. The following delta describes the IDX feature switch. The SIMT FPU, register scoreboard and writeback arbiters are common to both configurations. Signals below are sampled on the same rising edge at both ends. No boundary adds a queue or a clock unless explicitly listed.

| Elaboration boundary | Required change |
| --- | --- |
| [openbpu4_xrt](../../../rtl/openbpu4/baseline/openbpu4_xrt.v) → [openbpu4_u250_wrapper](../../../rtl/openbpu4/baseline/openbpu4_u250_wrapper.sv) → [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) | Append `ENABLE_IDX`, default zero, and pass it by name. Use a 1-bit Verilog parameter at the XRT boundary and `parameter bit` in SystemVerilog. Set it explicitly in both image builds. Keep the AXI ports, `ap_clk` to `clk`, synchronous active-low `ap_rst_n` to `rst_n` and the wrapper instance of `(NUM_CORES, DOT_P, L2_BYTES) = (2, 2, 131072)`. |
| Cluster → [core_top](../../../rtl/openbpu4/baseline/openbpu4_core_top.sv) and [l2_cache](../../../rtl/openbpu4/baseline/openbpu4_l2_cache.sv) | Pass the bit through `gen_core[c].core` alongside `HART_ID=c, DOT_P` and into `u_l2_cache` alongside `NUM_CORES, L2_BYTES`. Keep the Sim defaults `(4, 4, 262144)` and `CoreW=max(1, clog2(NUM_CORES))` for one-core bring-up. |
| Core → [simt_core](../../../rtl/openbpu4/baseline/openbpu4_simt_core.sv) and [async_subsystem_top](../../../rtl/openbpu4/baseline/openbpu4_async_subsystem_top.sv) | Pass the bit alongside `HART_ID` and `DOT_P` respectively. Route SIMT `cta_active_o` through the core as `cta_active_i` into async and IDX. Keep `counter_reset_i` and both baseline performance outputs. |
| Async → router, barrier, SMEM and [tensor](../../../rtl/openbpu4/baseline/openbpu4_tensor.sv) | Pass the bit to these owners. Generate one `openbpu4_idx_top #(.DOT_P(DOT_P))` per enabled core, beside `u_tensor`. Wire every channel in the [port table](#top-ports), including all ready paths. Pass `DOT_P` to the five private children. Their other geometry and latency constants are local. They need no feature switch. Keep `DOT_P` on tensor, engine and dots. |
| [Packages](../../../rtl/openbpu4/baseline/openbpu4_pkg.sv) and build | Packages have no per-instance parameter. Compile shared fixed-width types once in `openbpu4_pkg`, preserve [openbpu4_tensor_pkg](../../../rtl/openbpu4/baseline/openbpu4_tensor_pkg.sv). Use local packed views of `DOT_P`-dependent vectors at each endpoint. Add the reducer arithmetic and IDX sources to the common file list after their packages, before async. Keep the [patched Vortex unit](../../../integration/openbpu4/baseline/prepare-fpu.sh) first. No feature macros or duplicated baseline hierarchy. |

In the disabled generate branch omit the Indexer, tie its request valids, reply ready, arrival, busy, probe results, fault and instrumentation to zero and `idx_drained_o` high. Drive unused input payloads to zero. Disable all IDX grants, locks and return valids. Keep the dot array's existing unused-ready convention. Preserve the previous request lookahead, arbitration order, cache geometry, snapshot enables, completion and AXI-Lite response codes cycle for cycle. In the integrated core, an enabled build with no IDX traffic also preserves native service order. Standalone router backpressure can block lookahead in the enabled build as specified below. No assertion in either build may sample a floating input. Update explicit named connections and the `.*` test instances in [control](../../../test/openbpu4_baseline/tb_control.sv), [cache](../../../test/openbpu4_baseline/tb_cache.sv) and [tensor](../../../test/openbpu4_baseline/tb_tensor.sv), including direct engine and dot instances. Compare native service in disabled and enabled-idle builds under the same stimuli and FP configuration.

#### Decode, ingress and retirement

Use the 148-bit `custom2_req_t` with `funct7_lo[1:0]` in both builds. For native commands the upper function bit is zero. Check `$bits` at both endpoints. The 42-bit reply is unchanged. The existing error ports are four bits. Define `ERR_IDX_DATA = 4'd8` in the shared package.

In [SIMT](../../../rtl/openbpu4/baseline/openbpu4_simt_core.sv), extend `is_cmd` for opcode `7'h5b` from `funct7 <= 1` to also include `ENABLE_IDX && funct7 == 7'd3 && fn == 3'd0`. Preserve the full seven-bit check in `legal`. Function 2 with `fn=0..3` stays on the [integer shuffle path](../../../rtl/openbpu4/baseline/openbpu4_int_lane.sv). All other encodings under that opcode, including disabled submit, produce `error_o=4, bad_addr_o=pc` with no router request or integer write. Recognizing submit only in `legal` would let `writes_x_1cyc` retire a shuffle result. Preserve both operand hazards, destination hazard, eight-lane uniformity checks, mask (including zero), and `cmd_hold_q` across pause until request fire. The extra low-FPR hazard applies only to native function 0 windows.

Request fire advances the PC and sets SIMT `pending_q[w]`. The integrated core drives `rsp_ready='1`. It saves a response in `saved_q/answered_q` while another writer holds the integer port. The [writeback arbiters](../../../rtl/openbpu4/baseline/openbpu4_wb_arbiter.sv) select the command retirement class and then one ready warp, rotating the preferred requester on each grant at each level. Retire a submit only on `retire[w]`, using the existing all-lane `8'hff` zero-extended status write on a grant. An `x0` destination needs no grant but still waits for the decision. Until retirement, block younger instructions from that warp. Preserve `woke_q` for a parked native wait whose wake precedes writeback. Retain the SIMT pending, stable-offer and single-write assertions.

#### Two visits in the command router

In [cmd_router](../../../rtl/openbpu4/baseline/openbpu4_cmd_router.sv), classify native requests by `funct7_lo[1]==0` and decode their four-bit `opcode` from `{funct7_lo[0],funct3}` only in that class. Otherwise a submit aliases `Init`. Exclude non-native entries from `legal_static`, `is_window`, `probe_candidates`, native dynamic checks, `accepted`, park selection, and every native side effect. Keep the existing `probe_rr_q/probe` for TMEM window dependency queries. Give IDX a separate `probe_valid_q` and 14-bit `probe_ctx_q`, cleared by core reset or either final decision.

Use the following ingress and eligibility rules. `pending_q` here belongs to the router, independent of SIMT `pending_q`. Closing stops capture, while arbitration continues.

```text
owns[w]       = probe_valid_q && probe_ctx_q.wid == w
req_ready[w]  = !pending_q[w] && !closing_q &&
                !(ENABLE_IDX && (owns[w] || held_valid_q[w]))
candidate[w]  = pending_q[w] && !held_valid_q[w]
visit2[w]     = owns[w] && idx_probe_done && !held_valid_q[w]
eligible[w]   = visit2[w] || native_eligible[w] ||
                (candidate[w] && non_native[w] &&
                 (!idx_static_ok[w] || (!probe_valid_q && !idx_busy_i)))
```

`native_eligible` uses the existing hazard, dynamic-rejection and capacity expression restricted to native candidates. `idx_static_ok` requires the enabled encoding, `simt_mask=8'hff`, both uniform flags, `rs1=SmemBase+64'hff80` and `rs2[63:6]=0`. A malformed non-native injection at the router fails locally with no native dispatch. Only a selected IDX static failure pulses `idx_step1_reject_o`. Busy never delays that rejection.

| Main `first_from(eligible, rr_q)` winner | Effects on this edge |
| --- | --- |
| Static failure or native decision | Consume the pending request. A static IDX failure responds with `32'hffff_ffff` and no probe. Preserve native bypass, drain and held-response behavior. |
| Legal first visit | Consume the pending request, save `{winner,rd,rs2[3:0],rs2[4],rs2[5]}`, pulse `idx_probe_req`. Suppress the usual `warp_hit` response, hold capture and park update. No lock yet. Other warps may win while [validation](openbpu4_idx_ctrl.md#probe-validation) runs. |
| Second visit | Use the saved context even though the request slot is empty. Test `idx_probe_ok && idx_claimable_i[slot] && bar_parity_i[slot]==parity` against pre-edge state. Success pulses `idx_start_valid` with `{wid,slot,dest,parity}` to both controller and barrier. Failure pulses `idx_probe_abort`. Release the context immediately in either case. |

Advance `rr_q` to `winner+1` modulo eight on every selection, including both visits. No other dispatch shares that selection. Distinguish request consumption from response generation in `gen_warp_q`. On a clean edge each IDX decision drives `{wid,rd,1'b0,1'b0,status}` on the decision edge (success 0, failure all ones). On a stalled standalone response, save all 42 bits once in `held_q` and clear `held_valid_q` only on transfer. Neither a stall nor a later transfer can replay a decision. On core reset, including a resolved abort, suppress the IDX probe, start, rejection and status events and discard the context and pending state. Keep raw admission eligibility independent of abort. With immediate SMEM service the first visit at `p` grants at `p+1`, captures at `p+2`, checks header and five planes at `p+3..p+8` and can decide first at `p+9`.

#### Locked phase and publication

Add three 16-bit outputs to [barrier_unit](../../../rtl/openbpu4/baseline/openbpu4_barrier_unit.sv) and corresponding router inputs. Derive `bar_parity_o[s]` from `slot_q[s].parity` and `idx_locked_o` from a one-hot-or-zero register. Define `waiter[s]` by reducing all eight `waiting_q[w] && wait_slot_q[w]==s` terms. The existing single-target `has_waiter` cannot answer an unrelated slot query.

```text
idx_claimable_o[s] = ENABLE_IDX && slot_q[s].valid &&
    slot_q[s].initial_count == 8'd1 && slot_q[s].remaining == 8'd1 &&
    slot_q[s].balance == 25'sd0 && commit_slot_count_i[s] == 0 &&
    !dxa_bar_slot_busy_i[s] && !waiter[s] && !idx_locked_o[s]
```

A delivering commit, final bound DXA ACK or waking waiter still occupies its slot for this check. On admission set the lock. While locked, including the release edge, reject `Init`, `ExpectTx` and `Arrive` via the barrier's `legal` check. Mask `bar_can_arrive_o` for `Commit`. In router `Issue`, retain descriptor, span and signed 26-bit balance checks and add `!idx_locked_i[slot]` **inside** the bound branch (`rs1[23]`, slot `rs1[22:19]`). These are dynamic rejections, even when the corresponding FIFO is full. An unbound transfer is independent.

At `e_ack` add one decrement to the existing `slot_d.remaining` equation only for `idx_arrive_valid && idx_arrive_slot==s`. Leave credit, debit and other slots' deliveries intact. Assert no native debit or commit delivery to this slot and no applied `Init`, `ExpectTx` or `Arrive` (`bar_router_req_valid && legal && target == s && op <= 3'd2`). A presented mutation is allowed and must fail with no native state update. Reload one, flip parity, count the flip and clear the lock on this edge. The lock and busy become available at `e_ack+1`. Preserve the baseline observation split.

| At `e_ack` with old parity `b` | Observable result |
| --- | --- |
| `PHASE_TEST(b)` / `PHASE_TEST(!b)` | Read `slot_q` and return 0 / 1. |
| `PHASE_WAIT(b)` / `PHASE_WAIT(!b)` | Compare `slot_d`. Return 1 and pass / return 1 and park for the next flip, subject to the existing waiter legality check. |
| Previously parked waiter on this slot | Wake on this edge, clear its waiting bit for the next edge. Pulse `idx_waiter_wake_o` once for one or more such waiters. A passing new wait alone produces no pulse. |

Include `!(|idx_locked_o)` in `bar_drained_o`. The probe excludes a concurrent start from teardown and the lock covers arrival. Assert both exclusions explicitly on `cta_clear`, together with the existing waiter, commit, DXA and balance invariants. Clear locks on local reset or CTA clear.

#### SMEM, LSU replay and atomics

Keep [smem_fabric](../../../rtl/openbpu4/baseline/openbpu4_smem_fabric.sv) at 32 banks of 512 words with one read and one write per bank. Keep `tc_fire` (9-bit line and 5-bit tag, always ready) and `dxa_fire` (9-bit row, 2-bit tag, 1,024-bit data) unchanged. DXA yields only to a TC read of its own row. Add one mutually exclusive IDX read or write.

```text
idx_smem_rd_req_ready = ENABLE_IDX && !tc_fire &&
                        !(dxa_fire && dxa_smem_wr_row == idx_smem_rd_req)
idx_smem_wr_ready     = ENABLE_IDX && !dxa_fire &&
                        !(tc_fire && tc_smem_rd_req.line == idx_smem_wr.row)
```

Use grants throughout. For TC and DXA both offering row 7 and IDX writing row 448, TC and IDX transfer together. A DXA offer alone cannot block IDX. Resolve full-row ownership independently of LSU lane selection. Select full-row addresses, data and byte enables at the bank inputs. A full-row grant owns every bank in its direction. Defer an opposite-direction LSU lane on the same row. Replace both TC/DXA-specific lane guards with those combined grants and rows. Preserve `lsu_smem_req_ready = !replay && rsp_space`, lane-ordered overlapping stores, doubleword all-or-none grants, same-row load sharing, replay masks and first-stall capture of `fresh_rsp`. An accepted LSU request may grant no lanes yet.

At `g+1` use `read_q` directly with the registered IDX read valid, or return the registered write ACK. Never generate a TC tag, DXA ACK or LSU response for IDX. Clear both valids on local reset. Include them in `smem_drained_o`, leaving `smem_lsu_wr_drained_o` LSU-only. Route `idx_store_o = idx_smem_wr.fire` alongside `dxa_store_o` to the core. Include the new grant in the registered `invalidate_local_q` term for [LR/SC](../../../rtl/openbpu4/baseline/openbpu4_amo.sv), even for a different SMEM row. Keep the global invalidation path unchanged.

<a id="raw-arbitration"></a>

#### Tensor wrapper, dot ownership and independent completion

[openbpu4_tensor](../../../rtl/openbpu4/baseline/openbpu4_tensor.sv) exposes the five IDX connections at `dots`. Route `idx_fp4_beat_valid`, `idx_fp4_beat_ready`, `idx_fp4_beat[289+304*DOT_P-1:0]`, `idx_fp4_rsp_valid` and `idx_fp4_rsp[17+32*DOT_P-1:0]` through `u_tensor` without staging. Reuse the [dot array](../../../rtl/openbpu4/baseline/openbpu4_tc_dot_array.sv) mux, raw native `fp4_beat_valid`, `&f_ready` and `is_idx_q[4:0]`. The engine can bypass a due SMEM response into its current native offer. Keep that response and leaf readiness independent of abort. The leaves have always-ready sinks.

| Pre-cancellation offers at `l` | Accepted on a clean edge | Returns at `l+5` |
| --- | --- | --- |
| Native FP4 and IDX | Native FP4. IDX holds its offer and any first-high weights stable. | `f_rsp[0] && !is_idx_q[4]` goes to the native assembler. |
| Native wide and IDX | Both. IDX consumes no D credit. | `w_rsp[0]` feeds the assembler and `f_rsp[0] && is_idx_q[4]` feeds IDX independently. Both may be valid on a last native beat. |
| IDX alone, including a hole within a native slice | IDX, even with zero D credits or no live MMA. | Return `{f_tag_q[4], f_data}` only to IDX. Preserve any partially assembled native slice. |

Use `idx_fp4_beat_ready = !fp4_beat_valid && (&f_ready)` for the [raw issue decision](openbpu4_idx_issue.md#live-fault-checks). Shift the owner bit on every edge, inserting the IDX fire even if its opaque tag matches a native tag. Native wide and FP4 offers remain mutually exclusive. Keep `cta_rsp = w_rsp[0] || (f_rsp[0] && !is_idx_q[4])` and the last-cell bypass. Only a native return can change `assembling_q`, write `asm_buf_q` or enqueue the 1,036-bit `d_slice`. Preserve the assertions on lane lockstep, native return exclusion, both native ready signals and D sink readiness. Check exact delayed ownership with consecutive alternating sources and bubbles.

Separate the two meanings of empty with a combinational reduction.

```text
native_empty_o = !(|w_valid_q) && !(|(f_valid_q & ~is_idx_q)) && !assembling_q
empty_o        = !(|w_valid_q) && !(|f_valid_q) && !assembling_q
```

Add `native_empty_o` to the dots. Connect it to [tc_mma_engine](../../../rtl/openbpu4/baseline/openbpu4_tc_mma_engine.sv) `dot_empty_i`, retaining the assertion `mma_any_live || (dot_empty_i && !d_valid)`. In tensor use native empty for `!mma_any_live |-> native_empty`. Export the original combined `empty_o` as `dot_empty_o` through tensor to router `dot_empty_i` and retain it in the tensor `cta_clear` assertion. With no MMA, one IDX fire makes combined empty false for the next five samples. Feeding it to either native assertion produces a false failure. Keep dot pipeline reset on core reset only. CTA clear can reset native assembly only after combined drain.

The engine still charges a D credit at the first native beat of a slice and returns it on the final bank request pop. A pre-edge zero credit cannot be bypassed. Preserve `credits_q + d_occupancy + inflight_q == 2`. The last D ACK at `a` contributes via `slice_ack_d` to `engine_done_mask` **on `a`**, independently by record. The [commit tracker](../../../rtl/openbpu4/baseline/openbpu4_tc_commit_tracker.sv) removes those IDs from existing and newly accepted snapshots on `a`. An emptied snapshot delivers first at `a+1`, and its occupied entry is free at `a+2`. A terminal MMA can retire first at `a+1` if already oldest, releasing capacity for `a+2`. A younger terminal waits behind the head. Never delay notification for IDX or reuse a retiring full-queue record on the retirement edge. No IDX ID, valid-map bit, window dependency, commit slot or D credit is needed. Reuse tensor `wide_beat_o` and `fp4_beat_o` (native fires) for both native events and IDX overlap inputs.

<a id="l2-integration"></a>

#### L2 requests, return tags and drain

Route independent `idx_rd_req_valid/ready`, `idx_rd_req`, `idx_rd_rsp_valid/ready` and `idx_rd_rsp` through async and core. In cluster and [l2_cache](../../../rtl/openbpu4/baseline/openbpu4_l2_cache.sv) use packed `[NUM_CORES-1:0]` vectors and payload arrays, one per core. Alias the 61/516-bit DXA shapes in the package. Keep separate tag spaces, four outstanding IDX reads and eight possible DXA burst tags per core. The 16 shared read IDs and 16 write IDs remain four bits each.

- Use `Stride = ENABLE_IDX ? 4 : 3`, `Ports = Stride * NUM_CORES` and `PortW = $clog2(Ports)`. Map `Stride*c + {0,1,2}` to DXA read, L1D read and L1D write. Generate offset 3 for IDX reads only when enabled. Change request construction, all ready decodes, `port_idx`, tag read replicas, eligibility vectors and wrap logic together. Advance the cursor only on accept, wrapping explicitly at `Ports-1`. A ready returned MSHR takes the one shared grant before any new lookup.
- Use `src[1:0]` (0 L1D, 1 DXA, 2 IDX, 3 illegal). A `dest_t` is five bits including its three-bit tag. In the disabled generate path the IDX source is unreachable. Keep the legacy L1D and DXA tag and valid timing. Update every `req_t` constructor, `miss_q[m].primary` and `secondary[c]`. Keep `primary_q[m]` and `secondary_q[m][c]` as separate pending bits. Preserve `miss_q[m].core` only for the primary. One secondary **per core** shares capacity across all sources, even for the primary core.
- Compare the full 58-bit line against every `wr_live_q/wr_line_q` first. A B response releases a conflicting slot for the next edge. A resident hit needs source-specific reply space. Otherwise join a matching live miss only with `!returned_q[m] && !secondary_q[m][c]`. A join can coincide with its successful R handshake. A returned miss evicted while still live blocks a new miss for that line. Allocate only from pre-edge free IDs. A write waits for all same-line misses and writes. Preserve allocation-time victim selection, installation-time tree update and existing no-duplicate checks.
- For each source use `space[c] = !valid_q[c] || rsp_ready[c]` in hit eligibility, `can_fill` and destination selection. An uninstalled return can always take an installation grant. Later grants require a deliverable destination. Take every ready destination, with primary priority only for the same `(core,src)`. Replace the single `reply_dest[c]` tag mux with independent DXA and IDX tag selects. A primary DXA tag 6 and secondary IDX tag 1 on core 0 must both return their own tags on the same fill. Two IDX tags on that core need two grants.
- Use `idx_q`, `idx_sram_q`, `idx_tag_q` and `idx_data_q` like DXA. A hit granted at `g` uses `way_rdata[hit_way_q]` at `g+1`. Capture it on the first stalled edge before a later hit replaces it. For a fill granted at `g` latch `returned_data[fill_id]` directly for `g+1`. Return `err=0`. Preserve data/tag while stalled. A response transfer can free its register for a new enqueue on the **same** edge, with the new payload visible next edge. A fetch tag has no such bypass. Keep the MSHR and returned data through installation and all pending enqueues, even across eviction. Release the ID for the next edge after the final enqueue, independently of response consumption.
- Extend `l2_drained_o` with `!(|idx_q)` and leave `l2_core_wr_drained_o` write-only. On abort `enabled` goes low immediately, suppressing accept, fill and internal reply valids. Clear response and primary/secondary pending bits. Release returned misses and those returning now. Keep **all** other accepted misses, including unsent ARs, through their R handshakes. Continue the held-AR cursor, independent AW/W halves at the write FIFO head, and per-ID B accounting. Keep AR/AW/W stability assertions active through abort. Extend abort and no-request-fire assertions to IDX. Platform reset and a drained launch invalidate the cache. CTA release does neither.

#### Native paths that keep their interfaces

Preserve these boundaries in both builds. In particular, the new command, result store and FP operations must bypass the corresponding native execution queues.

| Implemented path | Sampling and ownership to preserve |
| --- | --- |
| [IRAM](../../../rtl/openbpu4/baseline/openbpu4_iram.sv), [integer lane](../../../rtl/openbpu4/baseline/openbpu4_int_lane.sv), [divider](../../../rtl/openbpu4/baseline/openbpu4_divider.sv) and [SIMT FPU](../../../rtl/openbpu4/baseline/openbpu4_simt_fpu.sv) | Preload writes one of 4,096 64-bit words. A fetch selects a 32-bit half one edge later. Keep one-cycle shuffle and ALU results with retry on a write-port conflict. The registered integer partial products use the following fetch beat for X writeback, after any AMO pulse. Keep the integer divider independent. Preserve the warp FPU's eight live tags, registered request, tagged response and per-warp GPR/FPR hazards. Issue an active FP instruction only on `ready_o`. Accept a completed result on `done_o && accept_i`, retaining its record through that edge. Reset cancels outstanding tags. IDX arithmetic uses none of these ports or tags. |
| [LSU decode](../../../rtl/openbpu4/baseline/openbpu4_lsu_decode.sv) and [two LSU ports](../../../rtl/openbpu4/baseline/openbpu4_lsu_port.sv) | Preserve all active-lane span and alignment checks, the 1,049-bit global request, 16-bit address narrowing per lane for the 665-bit SMEM request and 520-bit lane-group replies. Each aperture retains one request, one load owner and a held writeback. Allow replacement on the last accepted lane group if the request slot is free or transferring and no writeback is held. |
| [L1D](../../../rtl/openbpu4/baseline/openbpu4_l1d_cache.sv) and AMO | Keep the 58-bit read, 513-bit reply, 634-bit write, one refill and four write-buffer slots. A pop can supply store capacity. Preserve the locked head, same-line checks and fence through L2 write drain and invalidation. IDX reads go directly to L2. Only the core's local reservation invalidation and memory-idle inputs change. |
| [DXA](../../../rtl/openbpu4/baseline/openbpu4_dxa_engine.sv) | The eight-entry 88-bit issue FIFO can reuse a pop immediately. Allocate the four transfer records and four line slots from pre-edge free masks. Release a line on its SMEM write grant and the transfer record on its last tagged ACK. Only that ACK can debit a bound barrier. Keep both response sinks independent of IDX. |
| [TMEM fabric and return queues](../../../rtl/openbpu4/baseline/openbpu4_tmem_fabric.sv) | Per bank D writes precede window writes. Read priority is C, scale, A, window, skipping same-word conflicts. Grant at `g` returns 128-bit data at `g+2` or a write ACK at `g+3` with the original client tag. The integrated fixed path asserts ready sinks. Only `ENABLE_TEST_STALLS` adds reserved queues (3 reads, 16 ACKs, same-edge capacity reuse only for ACKs). Clear valid maps and pipeline ownership at reset or drained CTA clear. |
| [TMEM window](../../../rtl/openbpu4/baseline/openbpu4_tmem_window.sv) | Keep the 21-bit command and FPR/GPR busy maps. ST16 sets validity at `ST_ACK && pending_d==0` including current ACKs. Completion may leave a held integer writeback. Accept the next command only in idle with no held writeback or clear. IDX never writes the map. |

#### Quiescence, pause and progress

Export router `idx_pending_o` from buffered IDX requests and `probe_valid_q`. Use registered occupancy in all drains. The probe covers a start, the lock covers an arrival. No candidate for `normal` can depend on post-cancellation signals or abort-driven reset, which would create `deadline → abort → idle → normal → deadline` feedback.

| Owner | Additional enabled condition |
| --- | --- |
| Router `drained` | Require `!probe_valid_q && !idx_busy_i && idx_drained_i && dot_empty_i`. Retain all pending, held, parked, engine and fabric checks. `WAIT_MMA` uses only `!mma_any_live_i && !commit_any_live_i`, `WAIT_DXA` only `dxa_drained_i`. Neither custom fence waits for IDX. |
| Async `async_idle_o` | Add `!idx_pending_o && idx_drained_o && dot_empty_o`. Preserve the four engine bit positions and core scheduler bit. The barrier bit reflects its extended drain. |
| Async `memory_idle_o` | Require no presented IDX command (including `cmd_hold_q`), pending request, probe or job and all IDX memory work drained. Include presentation to prevent racing an AMO flush. Keep this predicate in local RV64 FENCE start, `lock_ready_o` and `release_o`. Preserve router GMEM fence precedence and cache-flush ownership. |

The issuing warp waits for its own outstanding SIMT FP operations before `END_WARP`. By final close all FP records have retired. A status write targeting a nonzero GPR competes with FP integer results and other writers. A submit using an outstanding FP-to-integer destination as a source or destination waits through the accepting writeback edge. An unrelated FP operation may coexist with the submitted job. The native `LD16` and `ST16` hazard check covers live FP destinations in `f0..f15` as well as older windows.

Pause must allow held command ingress, arbitration, fetch, dot issue, reduction, publication, FP writeback and retirement to progress. Waiting for resume to finish an older job can deadlock a local fence or AMO. Parked warps own no datapath credits. Reads and dots have reserved sinks. Selection and publication can finish without further input. Assume finite higher-priority TC, DXA, native FP4 and WBU work, fair service of eligible requests, eventual AXI responses and software supplying promised arrivals. Strict priority gives no bound under perpetual native K64 traffic.

After final `END_WARP` the router registers `closing_q` on the close request and drains queued work. Sampling `closing_q && drained` at `d` produces registered `cta_close_ack_o` and `cta_clear_o` sampled at `d+1`. If already closing with only final IDX publication left at `e_ack`, drain first succeeds at `e_ack+1` and release occurs at `e_ack+2`. Capture on release and reopen scheduling afterward. A fault cancels release and snapshot. No consumer acknowledgment is required.

<a id="fault-priority"></a>

#### Launch, fault resolution and cancellation

Forward cluster `rst_n` as `platform_rst_n`, `launch_clear_i` and `abort_run` as `abort_i` through core and async. Use `core_rst_n = rst_n && core_run_en_i && !launch_clear_i && first_err_o == 0`. Compute `abort_run = !launch_clear_i && (kill_now || first_err_o != 0)` with `kill_now` equivalent to nonzero fault. Apply `core_rst_n && !abort_run` locally at the IDX leaves, the enabled router and barrier, and the SMEM fabric. A cancelled Visit 2 cannot publish a status or set a barrier lock. Route raw `idx_err_valid_o` and 57-bit `idx_fault_info_o` per core alongside SIMT `error_o/bad_addr_o`. Resolve simultaneous faults in this order.

| Priority | Candidate | Code, core and address |
| --- | --- | --- |
| 1 | `preload_err_valid_i` even outside execution | 5, core 0, failing device preload address |
| 2 | When `running`, lowest core ID with either error | Keep that core's nonzero SIMT code and address first (fetch 1, LSU 2, MMIO 3, illegal 4). Otherwise take IDX 8 and `64'h0000_0000_0800_ff80`. |
| 3 | L2 R, then B | 5 or 6, core 0, failing physical line shifted left six, before device buffer translation |
| 4 | Nonzero limit reached by `elapsed_cycles_o+1` and `!normal` | 7, core 0, address zero |

Keep `running = core_run_en_i && !cluster_done_o && first_err_o==0`. Tiers 2..4 apply only when running. Normal completion on the deadline beats timeout and loses to any real fault. It requires `started_q`, every extended core idle, exact per-core release targets when enabled and `drained = preload_drained_i && (&l1d_drained_o) && l2_drained_o`. On a fault at `e` reset native execution at `e+1`. Sample the saved error and `drained` for failed completion no earlier than `e+2`. Preserve elapsed time through drain, saved idle outputs at done and first-error stability. No timeout can synthesize a missing R or B.

Sample the [controller's detection-edge bypass](openbpu4_idx_ctrl.md#live-fault-latch) with the winning code, including the current cookie. Hold zero in the cluster metadata register if any other fault wins. Core 0 IDX beats core 1 SIMT, while core 0 SIMT beats core 0 IDX. Hold through drain and idle. Clear on platform reset or accepted launch only.

Keep `would_fire`, due dot/FP valid and data, and numeric fault priority independent of `abort_i` and local reset. A native K64 offer still excludes IDX on a cancelled edge. Cancel IDX valid strobes, lock, counters, writes, arrival and completion on that edge. Native raw offers and returning leaf signals may remain visible. Qualify committed events with core enable and let synchronous reset discard native pipeline state. Never gate the native offer feeding IDX ready with resolved abort. No cancelled transfer creates a future response obligation. Preserve [external memory obligations](#l2-integration).

<a id="csr-map"></a>

#### U250 and XRT register map

Keep the [user-managed AXI4-Lite wrapper](../../../rtl/openbpu4/baseline/openbpu4_u250_wrapper.sv) and [4 KiB IP address block](../../../integration/openbpu4/baseline/u250/package.tcl). Keep separate build outputs and set the XRT top parameter in the packaged IP for each image. Extend the packaging register list and host constants with the enabled ranges below. Publish the existing native counter banks in both maps. Keep the 512-beat code preload, eight IRAM writes per beat, `DDR[0]` master and [SLR0 L2 placement](../../../integration/openbpu4/baseline/u250/place.tcl). The 50 MHz target is a constraint. Verify feature propagation through `openbpu4_xrt.kernel.cluster` by reading the capability bit.

All offsets are bytes, aligned to four. Read 64-bit fields low word first, high at `+4`, after done and before relaunch for a coherent pair. Latch data and response at AR handshake, hold through R and reopen AR the next edge after R acceptance. Capture AW and W separately, honor `WSTRB` and require idle on each half and at decode. Preserve the write whitelist. Busy writes, writes to read-only words, invalid starts, misalignment and holes return `SLVERR` (zero data on invalid reads). Disabled builds leave all new addresses unmapped and the capability bit zero.

| Offset | Contents |
| --- | --- |
| `0x000` | Write one to bit 0 to start. Read done, idle, ready in bits 1, 2, 3. Accepted launch clears old results. |
| `0x010, 0x018, 0x020` | RW 64-bit code pointer, data pointer, DDR bytes. Retain 64-byte alignment, 16 MiB through 4 GiB aperture and widened end checks. |
| `0x028, 0x030` | RW 32-bit expected CTA count per core and 64-bit timeout, zero disables each. |
| `0x038, 0x03c` | First error [3:0] and core [8]. Core idle [1:0], L1D drained [9:8], L2 drained [16], preload drained [17]. |
| `0x040, 0x048` | 64-bit fault address and elapsed cycles. |
| `0x050, 0x054, 0x058, 0x05c` | 32-bit all-source read hits, primary misses, DXA hits and L1D hits. IDX hits enter only the first aggregate. |
| `0x060, 0x064` | Sum of CTA releases modulo `2^32`. At `0x064` bits [4:0] and [12:8] retain scheduler, MMA/commit, DXA, barrier and window idle in ascending order. Bit 31 is `ENABLE_IDX`. |
| `0x068, 0x06c` | Enabled only. Winning cookie and `{7'd0,group[15:0],lane[5:0],field[2:0]}`, zero unless first error is 8. |
| `0x100 + 0x100*c + 4*i` | Native run bank, `c=0,1` and `i=0..17`. Add `0x80` for the last released CTA. Keep `PerfWords=18`. |
| `B = 0x400 + 0x200*c` | Enabled only. Run counts at `B+8*i` for `i=0..23`. Last released CTA at `B+0xc0+8*i` for `i=0..33`, counts followed by timestamps. Ends at `0x5cc` / `0x7cc` inclusive of the final high word. No live mask CSR. |
| `0x800 + 8*i` | Enabled only. Shared 64-bit L2 run counts, `i=0..12`. Indices 0..2 are hits, 3..5 primary misses, 6..8 joins, each in L1D, DXA, IDX order. Indices 9..12 are installs, extra fanout grants, R bytes and W bytes. Last high word `0x864`. |

The native order is the low-to-high word order of `core_perf_t`. Indices 0..5 are CTA releases, DXA commands, bursts, lines, MMA commands and wide beats. Indices 6..11 are native FP4 beats, D words, barrier flips, commits, expected bytes and phase waits. Indices 12..17 are phase tests, SMEM fences, GMEM fences, DXA/MMA cycles, MMA/window cycles and MMA-to-store cycles. Keep the original 18-word decoder separate. For IDX enumerate fields in [table order](#storage-and-counters), **most significant field first**. Thus snapshot field `i` uses `idx_perf_o[2182-64*i -: 64]` before splitting into little-endian words. The two cores' first timestamp low words are `0x580` and `0x780`.

<a id="storage-and-counters"></a>

### Storage budgets, register payloads, and E12/E14 counters

#### Per-core `12,928 B` SRAM budget (`OpenBPU4SimConfig` & `OpenBPU4FPGAConfig`)

All IDX deltas use the same native FP configuration as the disabled build at that `P`. The shared U250 configuration uses four FMA, one DIV/SQRT, four CVT and four NCP PEs. The eight shared SIMT destination records (`8 × 18` bits plus eight live bits), request and response buffering, serializer tags and writeback arbitration are common costs. Count the separate seven-stage arithmetic and its tags only in the enabled build.

| Memory array | Owner | Logical geometry | Bytes/core | U250 SDP mapping (packed / conservative) |
| --- | --- | --- | ---: | --- |
| Operand SRAM (`1R1W`) | `openbpu4_idx_fetch` | `106 × 512b` (`64` Q val, `4` Q scale, `4` CSA wt, `2 × 17` Key slots) | `6,784` | `7 RAMB36E2 + 1 RAMB18E2` / `8 RAMB36` |
| Winner SRAM `W` (`1R1W`) | `openbpu4_idx_select` | `512 × 64b` (`{rank:32, id:32}` in logical ID order) | `4,096` | `1 RAMB36E2` / `1 RAMB36` |
| Rank SRAM (`1R1W`) | `openbpu4_idx_select` | `512 × 32b` (two `256`-word ping-pong incoming regions) | `2,048` | `1 RAMB18E2` (paired) / `1 RAMB18` |
| **Total new Indexer SRAM** | `openbpu4_idx_top` | `3` logical `1R1W` arrays | **`12,928`** | **`9.0` equivalents split, `9.5` with eight full operand blocks. Allow 10 sites/core if halves do not share.** |
| Reused SMEM reservation | `openbpu4_smem_fabric` | `128 B` descriptor (`[0xff80, 0x10000)`) + `2 × 2,048 B` slots (`[0xe000, 0xf000)`) | `4,224` (reused) | `0` extra BRAM (consumes existing `64 KiB` SMEM) |

#### Per-core named FF payload breakdown (analytical prediction)

| Named payload structure | Owner | Bytes/core | `DOT_P = 2` (bits) | `DOT_P = 4` (bits) |
| --- | --- | ---: | ---: | ---: |
| Q operand/scale/weight double latches (`2 × DOT_P × 72 B`) | `openbpu4_idx_issue` | `144 * DOT_P` | `2,304` | `4,608` |
| Low partial dot registers (`16 × DOT_P × 4 B`) | `openbpu4_idx_issue` | `64 * DOT_P` | `1,024` | `2,048` |
| High ping-pong banks + weight snapshots (`2×16×DOT_P×4 B + 2×DOT_P×4 B`) | `openbpu4_idx_reduce` | `136 * DOT_P` | `2,176` | `4,352` |
| Odd & fused term registers (`2 × 16 × (DOT_P/2) × 4 B`) | `openbpu4_idx_reduce` | `64 * DOT_P` | `1,024` | `2,048` |
| B operand & scale latches (`2 × 64 B` B pair + `64 B` Key scale) | `openbpu4_idx_issue` | `192` | `1,536` | `1,536` |
| CSA lane-sum accumulator array (`16 × 4 × 4 B`) | `openbpu4_idx_reduce` | `256` | `2,048` | `2,048` |
| Probe/job descriptor snapshot (`1,024b`) | `openbpu4_idx_ctrl` | `128` | `1,024` | `1,024` |
| Output SMEM export row buffer (`1,024b`) | `openbpu4_idx_ctrl` | `128` | `1,024` | `1,024` |
| L2 reply payload capture (`512b`) | `openbpu4_l2_cache` (per-core `idx_data_q[c]`) | `64` | `512` | `512` |
| Radix histogram counters (`16 × 10b`) | `openbpu4_idx_select` | `20` | `160` | `160` |
| **Total named FF payload (`408*DOT_P + 788 B`)** | `openbpu4_idx_*` + `idx_data_q[c]` | **`408*DOT_P + 788`** | **`12,832`** (`1,604 B`) | **`19,360`** (`2,420 B`) |

- Control FSMs, tags, FP pipelines (`P/2` II-1 multiply/FMA + `1` adder, planning estimate `P` DSP multipliers/core), and counters add logic outside named payload FFs (`64 × 32`-bit CSA accumulator array = `256 B`).

#### Synthesizable E12/E14 counters and timestamps (`idx_perf_o` & Cluster L2)

`openbpu4_idx_top` assembles `idx_perf_t` from the four [external event inputs](#top-ports), local transfer events and the [controller](openbpu4_idx_ctrl.md#ctrl-types), [fetch](openbpu4_idx_fetch.md#fetch-types), [issue](openbpu4_idx_issue.md#latches-and-beat) and [selector](openbpu4_idx_select.md#winner-rank-sram) outputs. Pack the following rows and their fields high to low. The 24 counters and ten timestamps are unsigned 64-bit values. The live mask occupies the low seven bits, giving `34 × 64 + 7 = 2,183` bits.

| Bits | Fields in `idx_perf_o` | Source and sampling rule |
| --- | --- | --- |
| `[2182:1799]` | `idx_submit_accept_cnt`, `idx_submit_reject_cnt`, `idx_rd_req_cnt`, `idx_rd_rsp_cnt`, `idx_rd_req_bytes`, `idx_rd_bytes` | Use the controller's accept count. Add the count of `idx_step1_reject_i` pulses to its Visit 2 reject count. Count request and reply fires separately and take byte totals from fetch in the same order. |
| `[1798:1479]` | `idx_k64_beat_cnt`, `idx_k64_useful_lane_cnt`, `native_k16_beat_cnt`, `native_k64_beat_cnt`, `simul_k16_idx_k64_cnt` | Use the issuer's fire and useful-lane counts. Count `native_k16_fire_i`, `native_k64_fire_i` and `native_k16_fire_i && idx_fp4_beat.fire` independently. |
| `[1478:1095]` | `idx_groups_cnt`, `idx_csa_regions_cnt`, `idx_winners_cnt`, `idx_smem_wr_cnt`, `idx_smem_wr_ack_cnt`, `idx_arrive_cnt` | Use the controller's group, write, ACK and arrival counts and the selector's `csa_regions_done` and `winner_count`. Count retained winners once at first row start, excluding padding. |
| `[1094:647]` | `stall_no_tag_cnt`, `stall_l2_wait_cnt`, `stall_missing_op_cnt`, `stall_native_prio_cnt`, `stall_reduce_select_cnt`, `stall_smem_grant_cnt`, `stall_no_slot_cnt` | Increment only the first matching stall reason in this order. |
| `[646:7]` | `ts_idx_admit`, `ts_first_key_rsp`, `ts_last_key_rsp`, `ts_first_dot_issue`, `ts_last_dot_issue`, `ts_last_sel_close`, `ts_last_sel_merge`, `ts_last_smem_grant`, `ts_last_smem_ack`, `ts_barrier_wake` | Sample `idx_start_valid`, `key_rsp_o`, `idx_fp4_beat.fire`, `sel_close_o`, `sel_merge_o`, `idx_smem_wr.fire`, `idx_smem_wr_ack_valid` and `idx_waiter_wake_i`. Keep first and last values separately where specified. |
| `[6:0]` | `stall_reason_mask` | Same-edge reasons in counter order with the highest priority at bit 6. All applicable bits may be set. |

Use `{wait_fetch, wait_sink, smem, no_slot} = ctrl_stall_mask_o`, `{no_tag, l2_wait} = fetch_stall_mask_o` and `{missing, native, credit} = issue_stall_mask_o`. Form the live mask before priority encoding.

```text
stall_reason_mask = {wait_fetch && no_tag,
                     wait_fetch && l2_wait,
                     missing || (wait_fetch && !no_tag && !l2_wait),
                     native, wait_sink || credit, smem, no_slot}
```

An overlapped prefetch alone does not count as a stall. `no_slot` refers to a hardware Key slot. Software separately measures delays waiting for readers to release result destinations. Preserve the independent source counters even if several mask bits coincide.

The [native counters](../../../rtl/openbpu4/baseline/openbpu4_counters.sv) remain in `core_top`. Keep `clear_i = !platform_rst_n || launch_clear_i`, `enable_i = core_rst_n`, `cta_active_i = cta_active` and `store_i = global_store_o`. Sum each 32-bit field independently. `events_o.cta_releases` is the router's registered clear. Snapshot `current_next` on that edge, including the release event. The interval starts at the first native MMA admission in a CTA and ends at its latest accepted global store, inclusive (one if simultaneous). A later store replaces the previous interval contribution in the run total. A CTA without a qualifying store contributes zero. Preserve `expected_bytes` for legal router op 2, native-only MMA, D and DXA events, and `$countones(phase_flip)` including an IDX flip and any simultaneous flips.

Use the same ownership rules for IDX.

1. **Run.** In `idx_top` accumulate each of the 24 deltas independently modulo `2^64` on every `rst_n` edge, including before and between CTAs. Use each committed event once. Use `idx_step1_reject_i || idx_probe_abort` for rejection, `64` bytes per request or response fire, `useful_lanes_inc_o[2:0]` for useful lanes, `sel_merge_o` for CSA regions and `sel_winners_o[9:0]` for winners. Zero-extend increments. Raw stall masks and event pulses remain available outside CTAs. Clear `idx_totals_o` only on platform reset or launch. Never add a snapshot to it.
2. **CTA.** Count only while pre-edge `cta_active_i` is high, from the edge after successful `START_WARP` through release, including drain. Take local submodule counts directly for matching fields and maintain the remaining live fields at top. On release all IDX events must already be zero. In cluster, when `core_rst_n && perf_release[c]`, capture `idx_perf_o[c][2182:7]` once into `idx_snapshot_o[c]` as the local sources clear. Route `perf_release` from `cta_close_ack` in core (same pulse as `cta_clear`), independent of the already accumulated native release count. A fault discards unfinished live state, leaving earlier run increments and the prior snapshot intact.
3. **Timestamps.** Use a 64-bit launch clock, first execution edge 1, advancing across CTA boundaries. Clear the ten live fields on CTA clear. Only an in-CTA admission sets `ts_idx_admit`, clearing the other nine. Record events for that job through its arrival, with zero for absent events such as a wake without a parked waiter. Keep the latest job until the next admission or release. Before an in-CTA admission all fields stay zero, even if an operation started between CTAs. Trace every job in simulation for overlap analysis.
4. **Plumbing.** Pass `idx_perf_o` and `idx_totals_o` through async and core. Expose packed per-core totals (1,536 bits/core) and snapshots (2,176 bits/core) from cluster to wrapper, plus `l2_idx_perf_o` (13 × 64 = 832 shared bits from L2, first CSR field most significant) and the winning fault tuple. The launch reset clears saved snapshots and totals outside core reset. Disabled outputs are zero. These banks add 3,712 saved or cumulative bits per core plus the live sources, shared counters and control. Exclude them from the payload estimates above.

With IDX enabled, update the following unsigned 64-bit L2 counters alongside the baseline registers. Reset them on platform reset or `launch_clear_i` and preserve them across `cta_clear`. Keep them separate from per-core counts.

- Increment `l2_hit_cnt[src]`, `l2_miss_cnt[src]` or `l2_coal_cnt[src]` on `read_hit`, `alloc` or `join_miss` respectively. Count `install` once and `fill && !install` once per extra grant, independent of fanout. Replace the old `else` after `grant.dest.dxa` with explicit source tests for the two legacy hit subtotals.
- Count bus traffic on the L2 side of the preload mux. Add 64 to `l2_axi_rd_bytes` on each R handshake and independently to `l2_axi_wr_bytes` on each W handshake, including error and drain edges. A partial `WSTRB` still consumes a full beat. AR, AW and B add no bytes.

### Reset, drain, and SVA rules

Use the [cluster reset and cancellation rules](#fault-priority). Core reset clears all local valid bits and ownership, leaving bulk storage behind invalid state. Platform reset or launch also clears saved telemetry. On successful CTA release clear live counters, waiter and lock state, lengths, valid masks and job context. Preserve cache contents, launch counts and the timestamp clock.

Check the following at rising edges in addition to the existing native assertions. Cancel pending transfer, stability and latency obligations if local reset or abort intervenes. For detection, suppression, retained telemetry and AXI drain, use platform reset and the launch boundary so the check still runs on the fault edge.

1. Require `$onehot0({idx_probe_req,idx_start_valid,idx_probe_abort})`. A first visit implies no busy or prior probe and no response to its owner. A final decision implies probe ownership and validation complete. Assert at most one current decision, independently of old held replies.
2. Require `$onehot0(idx_locked_o)`. Arrival implies a matching lock, busy, final ACK and same-edge flip. Check lock and busy low on the next edge. Check that no native mutation takes effect on a locked slot, even on the last ACK.
3. Require mutually exclusive IDX SMEM requests, exactly one return on the edge after each grant and no spurious return. Assert no same-bank same-word read/write and the mixed TC/DXA/IDX grant example above.
4. For each committed IDX fire check raw native FP4 absent, a matching IDX response exactly five edges later and no IDX effect on D. Check the converse with a reset-qualified five-edge history. Assert live tags below four, unique owners and stable stalled offers. Verify same-source fanout serialization and distinct tag delivery.
5. Assert `cta_clear` implies no probe, lock, job, live tag, pending return, pipeline work, outstanding SMEM operation or arrival, and both dot empties. Check the registered close delay, CTA-only snapshot and preservation across local abort.
6. In the disabled build require `req_ready == (~pending_q & {8{!closing_q}})`, all IDX actions zero, `idx_drained_o` high, native and combined empty equal, and no extra L2 port. In both builds exclude a warp with a held response from reselection.
7. A live invalid input selected by `would_fire` must raise its raw fault even on a simultaneous L2 error. A native K64 winner excludes that candidate even if cancelled. On abort assert no committed IDX beat, reservation, memory transfer, publication or release. Check earliest fault metadata and post-launch clearing independently.

### Submodules

| Submodule | Instances | Connections and parent control |
| --- | ---: | --- |
| [openbpu4_idx_ctrl](openbpu4_idx_ctrl.md) | `1` | Owns `1,024`-bit probe snapshot, ABI/65-bit span validation, `326`-bit `idx_job_cfg_t`, group sequencer, empty bypass, SMEM row `511` read & `0xe000` export FSM, `idx_arrive_valid` on `e_ack`, and `57`-bit `idx_fault_info_o` latch. |
| [openbpu4_idx_fetch](openbpu4_idx_fetch.md) | `1` | Owns `4`-tag `idx_rd_req`/`idx_rd_rsp` L2 client, Q/Key plane cursor, `106 × 512`-bit `1R1W` Operand SRAM (`6,784 B`), and per-slot presence/release tracking. |
| [openbpu4_idx_issue](openbpu4_idx_issue.md) | `1` | Owns Operand SRAM reader, Q/B/scale latches, `16 × DOT_P` low-half partials, live `Q scale`/`K scale`/`weight` finite checks (`field = 0,1,2`), `idx_fp4_beat` offer, and `l + 5` `idx_fp4_rsp` dispatch (`idx_dot_chk_rsp_t`). |
| [openbpu4_idx_reduce](openbpu4_idx_reduce.md) | `1` | Owns `2 × 16 × DOT_P` CSA high banks & weight snapshots, `64 × 32`-bit accumulator array, `DOT_P/2` II-1 multiply/FMA + `1` FP32 adder (`7`-cycle RNE pipe), live `dot`/`reduction` finite checks (`field = 3,4`), and CSA rank stream. |
| [openbpu4_idx_select](openbpu4_idx_select.md) | `1` | Owns `512 × 64`-bit `1R1W` Winner SRAM `W` (`4,096 B`), `512 × 32`-bit `1R1W` Rank SRAM (`2,048 B`), direct append, 16-bin radix CSA merge, and export stream. |

<a id="module-index"></a>

### Module index

Use the six IDX specifications together with the following native contracts. The [integration delta](#enable-idx-delta) specifies the changed behavior when enabling IDX.

#### Andante-OpenBPU4 Indexer RTL specifications

| Module | RTL specification | Scope |
| --- | --- | --- |
| `openbpu4_idx_top` | [openbpu4_idx_top](openbpu4_idx_top.md) | Per-core top wrapper, `ENABLE_IDX = 1/0` integration, packed types, SRAM/FF budgets, and E12/E14 counters. |
| `openbpu4_idx_ctrl` | [openbpu4_idx_ctrl](openbpu4_idx_ctrl.md) | Probe snapshot, descriptor validator, group/empty control, SMEM export sequencer, barrier arrival, and numeric fault latch. |
| `openbpu4_idx_fetch` | [openbpu4_idx_fetch](openbpu4_idx_fetch.md) | Ordered DDR plane fetcher, `4`-tag L2 client, and `106 × 512`-bit `1R1W` Operand SRAM (`6,784 B`). |
| `openbpu4_idx_issue` | [openbpu4_idx_issue](openbpu4_idx_issue.md) | Operand SRAM reader, Q/B/scale latches, low partial buffer, scale/weight fault checks, and `K64` beat issuer. |
| `openbpu4_idx_reduce` | [openbpu4_idx_reduce](openbpu4_idx_reduce.md) | CSA high ping-pong banks, `64 × 32b` accumulator array, `DOT_P/2` II-1 multiply/FMA + `1` FP32 adder, and dot/reduction fault checks. |
| `openbpu4_idx_select` | [openbpu4_idx_select](openbpu4_idx_select.md) | `512 × 64`-bit Winner SRAM `W`, `512 × 32`-bit Rank SRAM, direct append, 16-bin radix CSA merge, and result export stream. |

#### Native module references

| Subsystem | OpenBPU4 baseline specification | `ENABLE_IDX = 1` integration status |
| --- | --- | --- |
| `top` | [openbpu4_cluster_top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md), [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md) | Modified (`openbpu4_pkg`, `simt_core`, `cmd_router`, `async_subsystem_top`, `core_top`, `cluster_top`, `u250_wrapper`, `openbpu4_xrt`). See [integration delta](#enable-idx-delta). |
| `simt` | [openbpu4_simt_fpu](../../openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md) | Shared native FP execution, tag lifetime and writeback arbitration in both builds. Only the dedicated reducer has a seven-stage FP32 interface. |
| `barrier` | [openbpu4_barrier_unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md) | Modified (`idx_claimable_o`, `bar_parity_o`, `idx_locked_o`, locked-slot exclusion, `idx_arrive` on `e_ack`). |
| `smem` | [openbpu4_smem_fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md) | Modified (full-row `idx_smem_rd`/`wr` ports, work-conserving `TC > DXA > IDX > LSU`, `smem_drained_o`). |
| `tensor_core` | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Connect via `openbpu4_tensor`. Route native empty to the engine and combined empty to teardown. |
| `cache` | [openbpu4_l2_cache](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md) | Modified (`idx_rd_req/rsp[NUM_CORES]`, `2`-bit `src`, `idx_q`, eviction-safe fanout, abort & counters). |
| `tensor_core` (native) | [openbpu4_tc_mma_engine](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_commit_tracker](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_commit_tracker.md) | Preserve the native scoreboards, engine port widths and `WAIT_MMA`. Change the source of `dot_empty_i`. |
| `dxa`, `cache`, `tmem` (unchanged) | [openbpu4_dxa_engine](../../openbpu4/rtl_specs/dxa/openbpu4_dxa_engine.md), [openbpu4_l1d_cache](../../openbpu4/rtl_specs/cache/openbpu4_l1d_cache.md), [openbpu4_tmem_fabric](../../openbpu4/rtl_specs/tmem/openbpu4_tmem_fabric.md), [openbpu4_tmem_window](../../openbpu4/rtl_specs/tmem/openbpu4_tmem_window.md) | Keep all existing ports, native-only `WAIT_DXA` and window interlocks. |

#### Reused Allegro primitives

| Subsystem | Allegro RTL specification | OpenBPU4 / Andante use |
| --- | --- | --- |
| `base` | [blackwell_banked_sram](../../allegro/rtl_specs/base/blackwell_banked_sram.md) | `32`-bank `SMEM` (`32 × 512 × 32b`) and `16`-bank `TMEM` (`16 × 256 × 128b`). |
| `base` | [blackwell_fifo](../../allegro/rtl_specs/base/blackwell_fifo.md) | `8`-entry DXA snapshot FIFO (`88b`) and depth-2 D writeback FIFO (`1,036b`). |
| `base` | [blackwell_pipeline_reg](../../allegro/rtl_specs/base/blackwell_pipeline_reg.md) | Elastic pipeline stages across `F16`/`FP4` dot datapaths. |
| `dot` | [blackwell_f16tf32_dot](../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` per-core `5`-stage wide `K16` (`BF16`/`FP16`) pipelines (concurrent consumer). |
| `dot` | [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `DOT_P` per-core `5`-stage `MXFP4 K64` pipelines shared via `K64` mux (`native > IDX`). |
| `dot` | [blackwell_dot_align_fixed_rz](../../allegro/rtl_specs/dot/blackwell_dot_align_fixed_rz.md) | Fixed-point RZ magnitude alignment leaf inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_emax_tree](../../allegro/rtl_specs/dot/blackwell_dot_emax_tree.md) | Signed exponent maximum reduction tree inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_fp32_pack](../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract) | Combinational FP32 special-value resolution and RZ truncation pack leaf. |
| `dot` | [blackwell_dot_signed_reduce_tree](../../allegro/rtl_specs/dot/blackwell_dot_signed_reduce_tree.md) | Carry-save signed integer reduction tree inside `f16tf32_dot` and `fp4_dot`. |
