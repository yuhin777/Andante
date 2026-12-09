# openbpu4_idx_top

## Description

Per-core asynchronous Indexer wrapper `openbpu4_idx_top #(parameter int DOT_P = 4)` instantiating the five `openbpu4_idx_*` submodules (`openbpu4_idx_ctrl`, `openbpu4_idx_fetch`, `openbpu4_idx_issue`, `openbpu4_idx_reduce`, and `openbpu4_idx_select`) and serving as the authoritative **`ENABLE_IDX = 1` vs `ENABLE_IDX = 0`** integration specification across all modified OpenBPU4 baseline modules. Both OpenBPU4 cluster profiles—**`OpenBPU4SimConfig` (`NUM_CORES = 4, DOT_P = 4, L2_BYTES = 262144`)** and **`OpenBPU4FPGAConfig` (`NUM_CORES = 2, DOT_P = 2, L2_BYTES = 131072`)**—instantiate from one unified SystemVerilog hierarchy with **zero `#ifdef` forks** via `parameter bit ENABLE_IDX = 1`. When `ENABLE_IDX = 1`, each core streams MXFP4 Keys from Cluster L2 into a `106 × 512`-bit Operand SRAM, borrows idle cycles on the existing `DOT_P` `K64` dot pipelines (`native K64 > IDX K64`, concurrent with native `K16`), reduces MSA block maxima or fused CSA head scores, selects exact Top-K winners into `4,096 B` Winner SRAM `W`, writes 128 B result rows to Banked SMEM (`0xe000 + 0x800*dest`), and notifies `openbpu4_barrier_unit` on the final SMEM ACK edge `e_ack`. When `ENABLE_IDX = 0`, `openbpu4_async_subsystem_top` omits `openbpu4_idx_top`, applies deterministic idle tie-offs, and leaves baseline execution unchanged. See [architecture proposal](../proposal.md), [instruction contract](../supported_instructions.md), [sizing analysis](../analysis.md), [verification plan](../verification.md), and [OpenBPU4 module index](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index).

<a id="top-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock (`50 MHz` on U250) | Rising edge samples all `openbpu4_idx_*` control, pipeline, SRAM, and counter state. |
| `rst_n` | Input | `1` bit | Core synchronous reset | Active-low core synchronous reset (`!rst_n` when `!platform_rst_n \|\| !core_run_en_i \|\| cluster_abort`); clears all `openbpu4_idx_*` active state without clearing `idx_fault_info_o` or bulk SRAM payloads. |
| `platform_rst_n` | Input | `1` bit | Platform reset | Active-low platform synchronous reset; clears the 57-bit fault latch. The cluster clears saved snapshots and totals on the same reset. |
| `launch_clear_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Single-cycle pulse on an accepted, drained launch; clears `idx_fault_info_o` and the cluster’s saved snapshots and run totals. |
| `abort_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Cluster fault abort level; suppresses new SMEM, L2, fetch, execute, reservation, and barrier actions on the fault edge while `idx_err_valid_o` remains independent of `abort_i`. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | `1`-cycle CTA teardown pulse asserted only when `idx_drained_o == 1'b1` (`cta_clear \|-> idx_drained_o`); resets CTA counters and timestamp state after capture. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#memory-map) | Static DDR aperture size (`16 MiB .. 4 GiB`, `64 B`-aligned); checked in `65`-bit non-wrapping span arithmetic during descriptor validation. |
| `idx_probe_req` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse from Visit 1 RR when `!probe_valid_q && !idx_busy_i`; initiates row-`511` SMEM descriptor snapshot read. |
| `idx_probe_done` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Held level asserted once the `1,024`-bit descriptor snapshot is captured and widened validation completes, until `idx_start_valid` or `idx_probe_abort`. |
| `idx_probe_ok` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Held level valid with `idx_probe_done`; `1` iff version, mode, rows, `q0`, `C`, reserved zero bytes, `J=0` zero-base rule, and `65`-bit DDR spans pass. |
| `idx_start_valid` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 final decision edge when `idx_probe_ok && idx_claimable_i[slot] && (bar_parity_i[slot] == parity)`; promotes probe snapshot to active job. |
| `idx_start` | Input | [idx_start_t](#idx-types) (`9` bits) | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Sampled on `idx_start_valid == 1'b1` (`{wid:3, slot:4, dest:1, parity:1}`). |
| `idx_probe_abort` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 rejection; discards the `1,024`-bit probe snapshot with zero scan, L2, SMEM write, or barrier mutation. |
| `idx_busy_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level set on `idx_start_valid` and held through the final SMEM write ACK edge `e_ack`; clears on `e_ack + 1`. |
| `idx_drained_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Level asserted when zero probe, active job, L2 tag/reply, Operand SRAM read, dot beat, reduction, CSA merge, or unacknowledged SMEM op is active. |
| `idx_arrive_valid` | Output | `1` bit | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | `1`-cycle non-stalling arrival pulse (`1` arrival, `0` bytes) on the exact final export SMEM ACK edge `e_ack = g + 1`. |
| `idx_arrive_slot` | Output | `4` bits | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Locked target barrier slot (`0..15`), valid alongside `idx_arrive_valid`. |
| `idx_smem_rd_req` | Output | `9` bits (`valid`/`ready`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` SMEM row request (`row = 9'd511` for `[0xff80, 0x10000)` descriptor); transfers on `idx_smem_rd_req.fire` (`TC > DXA > IDX > LSU`). |
| `idx_smem_rd_rsp_valid`, `idx_smem_rd_rsp` | Input | `1` bit, `1,024` bits | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#smem-types) | Non-stalling registered `1,024`-bit SMEM line return at `g + 1` after `idx_smem_rd_req.fire` on `g` (bank `0` in `[31:0]`..bank `31` in `[1023:992]`). |
| `idx_smem_wr` | Output | [idx_smem_wr_req_t](#idx-types) (`1,033` bits, `valid`/`ready`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` result row write (`{row:9, data:1024}`) targeting `0xe000 + 0x800*dest`; mutually exclusive with `idx_smem_rd_req`. |
| `idx_smem_wr_ack_valid` | Input | `1` bit | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Registered `1`-cycle commit ACK at `g + 1` after `idx_smem_wr.fire` on `g`. Final row ACK is `e_ack`. |
| `idx_fp4_beat` | Output | [dot_fp4_beat_t](#idx-types) (`289 + 304*DOT_P` bits, `valid`/`ready`) | [TC dot array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-array-ports) | `K64` beat. `idx_fp4_ready` reflects [raw arbitration](#raw-arbitration) before abort suppression. |
| `idx_fp4_rsp_valid`, `idx_fp4_rsp` | Input | `1` bit, [idx_fp4_rsp_t](#idx-types) (`17 + 32*DOT_P` bits) | [TC dot array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-array-ports) | Non-stalling `DOT_P` FP32 `K64` returns at `l + 5` (`{tag:17, data[DOT_P]:32*DOT_P}`) isolated via `fp4_is_idx_q[4]`. |
| `idx_rd_req` | Output | [idx_l2_rd_req_t](#idx-types) (`61` bits, `valid`/`ready`) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | `64 B` DDR read request (`{line_addr:58, burst_tag:3}` with tags `0..3`); transfers on `idx_rd_req.fire`. |
| `idx_rd_rsp` | Input | [idx_l2_rd_rsp_t](#idx-types) (`516` bits, `valid`/`ready`) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | `64 B` DDR reply (`{burst_tag:3, data:512, err:1}`); `idx_rd_rsp.ready = 1'b1` during normal execution (pre-reserved SRAM words). |
| `idx_err_valid_o` | Output | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | `1`-cycle pulse on the detection edge of a live numeric error (`ERR_IDX_DATA = 4'd8`, recorded `err_addr = 64'h0000_0000_0800_ff80`), independent of `abort_i`. |
| `idx_fault_info_o` | Output | [idx_fault_info_t](#idx-types) (`57` bits) | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Latched outside core-local `rst_n` on first `idx_err_valid_o` (`{cookie:32, group:16, lane:6, field:3}`); cleared only on `!platform_rst_n \|\| launch_clear_i`. |
| `idx_step1_reject_i` | Input | `1` bit | `openbpu4_cmd_router` | Selected IDX static rejection pulse, independent of WBU acceptance. |
| `native_k16_fire_i`, `native_k64_fire_i` | Input | `1` bit each | `openbpu4_tc_dot_array` | Committed native `wide_beat.fire` and `fp4_beat.fire` on this edge. |
| `idx_waiter_wake_i` | Input | `1` bit | `openbpu4_barrier_unit` | An earlier waiter wakes on the locked slot's final arrival. |
| `idx_perf_o` | Output | [`idx_perf_t`](#storage-and-counters) (`2,183` bits) | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Current CTA counters, last job timestamps and live stall mask. The cluster captures the CTA and adds its counts to run totals before `cta_clear` resets local state. |

```mermaid
flowchart TB
    RTR["openbpu4_cmd_router (Visit 1/2, 14b probe)"] <-->|"idx_probe_req, idx_probe_done/ok, idx_start (9b), idx_probe_abort, idx_busy_o, idx_drained_o"| CTRL
    SMEM["openbpu4_smem_fabric (TC > DXA > IDX > LSU)"] <-->|"idx_smem_rd_req (9b) / rsp (1024b), idx_smem_wr (1033b) / ack"| CTRL
    CTRL -->|"idx_arrive_valid, idx_arrive_slot (4b) on e_ack"| BAR["openbpu4_barrier_unit (idx_claimable, bar_parity, idx_locked)"]
    CTRL -->|"idx_err_valid_o (code 8), idx_fault_info_o (57b)"| CLU["openbpu4_core_top / openbpu4_cluster_top"]

    subgraph IDX["openbpu4_idx_top (DOT_P, ENABLE_IDX = 1)"]
        CTRL["openbpu4_idx_ctrl (1,024b probe, 351b job_cfg, 57b fault)"]
        FETCH["openbpu4_idx_fetch (4 tags, 106 x 512b Operand SRAM)"]
        ISSUE["openbpu4_idx_issue (Q/B latches, 16*DOT_P partials, masks)"]
        REDUCE["openbpu4_idx_reduce (MSA max banks, P/2 FMA + 1 add)"]
        SELECT["openbpu4_idx_select (512 x 64b W, 512 x 32b Rank, 16-bin radix)"]

        CTRL -->|"job_cfg (351b), grp_fetch_req (22b)"| FETCH
        CTRL -->|"job_cfg (351b), grp_exec_cfg (22b)"| ISSUE
        CTRL -->|"job_cfg (351b), grp_exec_cfg (22b)"| REDUCE
        CTRL -->|"job_cfg (351b), csa_rsv (37b), exp_row_start"| SELECT
        FETCH -->|"setup/slot ready, slot busy"| CTRL
        FETCH <-->|"op_sram_rd (7b -> 512b at a+1)"| ISSUE
        ISSUE -->|"dot_rsp (17+33*DOT_P), hi_bank_alloc"| REDUCE
        REDUCE -->|"hi_bank_free (2b)"| ISSUE
        REDUCE -->|"slot_release (2b)"| FETCH
        ISSUE -->|"issue_num_fault (26b)"| CTRL
        REDUCE -->|"reduce_num_fault (26b), msa_bank_free (2b)"| CTRL
        REDUCE -->|"msa_blk_ready (19b), csa_rank_wr (32b)"| SELECT
        SELECT -->|"exp_word (32b), select_drained_o"| CTRL
    CTRL & FETCH & ISSUE & SELECT -->|"CTA counters, stall and timestamp events"| PERF["Indexer performance counters"]
    end

    RTR -->|"Step 1 reject"| PERF
    BAR -->|"IDX waiter wake"| PERF
    DOT -->|"Native K16 and K64 fires"| PERF
    PERF -->|"idx_perf_o (2183b)"| CLU
    FETCH <-->|"idx_rd_req (61b) / idx_rd_rsp (516b)"| L2["openbpu4_l2_cache (src=IDX, 16 MSHRs)"]
    ISSUE <-->|"idx_fp4_beat (289+304*DOT_P) / idx_fp4_rsp (17+32*DOT_P)"| DOT["openbpu4_tc_dot_array (DOT_P, native K64 > IDX K64)"]
```

## Functionality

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
| `dot_fp4_beat_t` | `tag` (`17`), `a` (`DOT_P × 256`), `b` (`256`), `sa` (`DOT_P × 16`), `sb` (`16`), `c` (`DOT_P × 32`) | `17, 256*DOT_P, 256, 16*DOT_P, 16, 32*DOT_P` | `289 + 304*DOT_P` (`897` @ `P=2`, `1,505` @ `P=4`) | `openbpu4_idx_issue` -> `openbpu4_tc_dot_array` |
| `idx_fp4_rsp_t` | `tag` (`idx_dot_tag_t`), `data` (`DOT_P × 32`) | `17, 32*DOT_P` | `17 + 32*DOT_P` (`81` @ `P=2`, `145` @ `P=4`) | `openbpu4_tc_dot_array` -> `openbpu4_idx_issue` |
| `idx_fault_info_t` | `cookie`, `group`, `lane`, `field` (`0=Qs, 1=Ks, 2=wt, 3=dot, 4=red`) | `32, 16, 6, 3` | `57` | `openbpu4_idx_ctrl` -> `core_top` -> `cluster_top` -> `u250_wrapper` |
| `idx_job_cfg_t` | `mode` (`0=MSA,1=CSA,2=E14`), `rows` (`1..32`), `last_chunk` (`ceil(U/DOT_P)-1`), `forced_block` (`floor(q0/128)`), `total_groups` (`ceil(J/16)`), `live_keys_j` (`J`), `qval_line`, `qscale_line`, `weight_line`, `kval_line`, `kscale_line` | `2, 6, 5, 12, 16, 20, 58, 58, 58, 58, 58` | `351` | `openbpu4_idx_ctrl` -> `fetch`, `issue`, `reduce`, `select` |
| `idx_grp_req_t` | `group` (`0..32,767`), `slot` (`0..1`), `live` (`1..16`) | `16, 1, 5` | `22` | `openbpu4_idx_ctrl` -> `fetch`, `issue`, `reduce` |
| `idx_dot_chk_rsp_t` | `tag` (`idx_dot_tag_t`), `mask` (`DOT_P` live lanes), `data` (`DOT_P × 32`) | `17, DOT_P, 32*DOT_P` | `17 + 33*DOT_P` (`83` @ `P=2`, `149` @ `P=4`) | `openbpu4_idx_issue` -> `openbpu4_idx_reduce` |
| `idx_num_fault_t` | `valid`, `group`, `lane` (`0..63`), `field` (`0..4`) | `1, 16, 6, 3` | `26` | `openbpu4_idx_issue` / `openbpu4_idx_reduce` -> `openbpu4_idx_ctrl` |
| `idx_msa_blk_t` | `block` (`0..4,095`), `bank` (`0..1`), `rows` (`1..32`) | `12, 1, 6` | `19` | `openbpu4_idx_reduce` -> `openbpu4_idx_select` |
| `idx_csa_rsv_t` | `base_id` (`0..131,071`), `count` (`1..16`) | `32, 5` | `37` | `openbpu4_idx_ctrl` -> `openbpu4_idx_select` |

- **Internal `idx_job_cfg_t` derivations:** `openbpu4_idx_ctrl` populates `forced_block = (mode == 2'd1) ? 12'd0 : ((mode == 2'd2) ? 12'd2 : q0[18:7])` (since `q0 + rows <= 524,288` gives `floor(q0 / 128) = q0[18:7]`) and `last_chunk = 5'((U - 7'd1) >> $clog2(DOT_P))` (leaving `dest:1` and `cookie:32` inside `openbpu4_idx_ctrl`), while downstream control bounds derive cleanly from `idx_job_cfg_t`: `j_empty = (total_groups == 16'd0)`, `qval_lines = (mode == 2'd1) ? 7'd64 : (8 * ceil(rows/8))`, `qscale_lines = (mode == 2'd2) ? 3'd0 : ((mode == 2'd1) ? 3'd4 : ceil(rows/16))`, and `weight_lines = (mode == 2'd1) ? 3'd4 : 3'd0`.
- **Internal `openbpu4_idx_*` interconnect contract:**
  - `ctrl` sequences Setup (bypassed when `total_groups == 16'd0`), issues `grp_fetch_req` (`idx_grp_req_t`, `22` bits) per `16`-Key group to `fetch` (and for CSA reserves `{base_id, count}` via `csa_rsv` `idx_csa_rsv_t`, `37` bits, into `select`), starts group execution on `issue` and `reduce` via `grp_exec_start`/`grp_exec_cfg` (`22` bits), and streams result words (`exp_word_valid/idx/data` `32` bits/cycle from `select` on `exp_row_start`/`exp_row_idx`) to SMEM in `128 B` rows, firing `idx_arrive_valid` on the final row's ACK edge `e_ack`.
  - `fetch` drives `setup_ready_o`, `slot_ready_o[1:0]`, and `slot_busy_o[1:0]`, and services `issue`'s `1`-read/cycle Operand SRAM port (`op_sram_rd_en/addr[6:0]` at `a`, `512`-bit `op_sram_rd_data_o` at `a + 1`, usable at `a + 2`).
  - `issue` checks bank availability before offering CSA beat 16, then transfers the bank and weights to `reduce` on the committed fire. It tests live scale and weight candidates on [`would_fire`](openbpu4_idx_issue.md#live-fault-checks) and forwards due `l + 5` responses with tag-derived masks to `reduce`. Both detection paths remain independent of abort.
  - `reduce` checks live `dot` (`field = 3`) and `reduction` (`field = 4`) outputs on capture (`reduce_num_fault_o`, resolved alongside `issue_num_fault_o` in `ctrl` by lowest `(group, lane, field)`), pulses `grp_exec_done_o` to `ctrl` and `slot_release_o[1:0]` to `fetch` on group completion (freeing the Key slot at `e + 1`), drives `msa_bank_free[1:0]` (`2` bits) to `ctrl` and `msa_blk_ready` (`idx_msa_blk_t`, `19` bits) to `select` on MSA block completion (`msa_bank_rel_i` releases the bank at `e + 1`), and streams ordered `32`-bit unsigned CSA ranks (`csa_rank_wr_valid/last_grp/data`) into `select`'s reserved Rank SRAM region.

<a id="enable-idx-delta"></a>

### Authoritative `ENABLE_IDX = 1` vs `ENABLE_IDX = 0` integration delta

No baseline PR #37 document under `doc/openbpu4/**` is modified by this contract; the unified RTL hierarchy parameterizes all 10 integration points below with `parameter bit ENABLE_IDX = 1` (and preserves zero new data ports or scoreboard changes on the 6 unaffected baseline engines/fabrics).

| Scope | `ENABLE_IDX = 1` behavior | `ENABLE_IDX = 0` baseline equivalence |
| --- | --- | --- |
| 1. `openbpu4_pkg` | Defines `custom2_req_t` (`148b` with `funct7_lo = instr[26:25]`), `l2_src_e` (`0=L1D, 1=DXA, 2=IDX, 3=rsv`), `ERR_IDX_DATA = 4'd8`, and all IDX structs. | Same unified package (`funct7_lo[1]` always `0` on routed baseline commands; `l2_src_e` never sees `2`). |
| 2. `openbpu4_simt_core` | Full `opcode = 0x5b` decode (`instr[31:27] == 0`): routes `funct7 = 3, funct3 = 0` (`IDX_SUBMIT`) to `custom2_req`; warps hold issue through `rsp.fire` even for `rd = x0`; writes `0`/`UINT32_MAX` to all 8 lanes. | `funct7 = 3, funct3 = 0` traps as `ERR_ILLEGAL_INSTR = 4`; `funct7 = 2` shuffle and `funct7 in {0, 1}` unchanged (`funct7 >= 4` or `funct7 = 3, funct3 != 0` always trap). |
| 3. `openbpu4_cmd_router` | Two-visit `IDX_SUBMIT` via `14b` `probe_ctx_q`; `req[w].ready` gated on `probe_wid_q`; Step 1 immediate reject; Step 3 bound-DXA `!idx_locked_i`; `all_drained` adds `!probe_valid_q && !idx_busy_i && idx_drained_i && dot_empty_i`. | Preserve baseline ingress during held responses. `probe_valid_q == 0`, `idx_busy_i == 0`, `idx_drained_i == 1`, `idx_locked_i == 16'h0000`. `funct7_lo == 3` impossible (Step 1 reject defense). |
| 4. `openbpu4_barrier_unit` | Exports `idx_claimable_o`, `bar_parity_o`, `idx_locked_o`; sets `idx_locked_q[slot]` on `idx_start_valid`; blocks mutating ops while locked; applies `idx_arrive` on `e_ack` and clears lock on `e_ack + 1`. | `idx_start_valid = 0`, `idx_arrive_valid = 0`, `idx_locked_q = 16'h0000`; `bar_can_arrive_o`, `req_legal`, and `bar_drained_o` behave identically to PR #37. |
| 5. `openbpu4_smem_fabric` | Adds full-row `idx_smem_rd_req` (`9b`) and `idx_smem_wr` (`1,033b`), work-conserving `TC > DXA > IDX > LSU` arbitration, `g + 1` registered rsp/ack, and extended `smem_drained_o`. | Ties `idx_smem_rd_req_valid = 0`, `idx_smem_wr_valid = 0`; `TC > DXA > LSU` grants and `smem_drained_o` collapse to PR #37. |
| 6. `openbpu4_tc_dot_array` | Connects `idx_fp4_beat` / `idx_fp4_rsp` (`l + 5` via `fp4_is_idx_q[4]`); routes `empty_o` to router teardown; counts native vs IDX K64 and concurrent `K16 + IDX K64` fires. | Ties `idx_fp4_beat_valid = 0`; `fp4_is_idx_q` remains `'0`; all K64 cycles belong exclusively to native `fp4_beat`. |
| 7. `openbpu4_l2_cache` | Adds `idx_rd_req/rsp[NUM_CORES]`, `wr_rd_hazard`, `2`-bit `src` in primary and `6b` `sec_waiter[c]`, `idx_rsp_q[NUM_CORES]`, parallel distinct-dest fanout, disaggregated counters, abort discard, extended drain. | Ties `idx_rd_req_valid = '0`, `idx_rd_rsp_ready = '0`; `src` only takes `{L1D, DXA}`; `idx_rsp_q` permanently empty. |
| 8. `openbpu4_async_subsystem_top` & `openbpu4_core_top` | `if (ENABLE_IDX)` instantiates `openbpu4_idx_top #(DOT_P)`, connects `idx_*` and `dot_empty_i`, exports `idx_err_valid_o`, `idx_fault_info_o`, `idx_perf_o`. | `else` branch omits `openbpu4_idx_top` (`0` BRAM/DSP/FF overhead) and drives deterministic idle tie-offs. |
| 9. `openbpu4_cluster_top` | Propagates `ENABLE_IDX`; routes `idx_rd_req/rsp[NUM_CORES]` to L2; adds `ERR_IDX_DATA = 4'd8` (`err_addr = 0x0800_ff80`) to core-fault tier; latches `57b` `idx_fault_info_o`; extends drain & E14 snapshots. | `ERR_IDX_DATA` never pulses; `idx_fault_info_o = '0`; cluster drain and fault tier reduce to PR #37 (`1..7`). |
| 10. `openbpu4_u250_wrapper` | Exposes `ENABLE_IDX` capability CSR bit, `4`-bit fault code + `57`-bit IDX fault CSRs, extended E12/E14 CSRs; targets `50 MHz` SLR0 `DDR[0]` with `18` `RAMB36` sites (`9.0`/core packed; `19` eq conservative). | Capability CSR bit reads `0`; `idx_fault_info` reads `0`; `112` primary `RAMB36` baseline unchanged (`18`/`19` IDX BRAMs absent). |

#### 1. `openbpu4_pkg`
- Keep one unified `openbpu4_pkg` parameterized with `ENABLE_IDX = 1` (zero `#ifdef` forks).
- Widen `custom2_req_t` from `147` to **`148` bits** by replacing `funct7_bit` (`instr[25]`) with `funct7_lo` (`instr[26:25]`).
- Define `typedef enum logic [1:0] { L2_SRC_L1D = 2'd0, L2_SRC_DXA = 2'd1, L2_SRC_IDX = 2'd2, L2_SRC_RSV = 2'd3 } l2_src_e;` replacing the `1`-bit `is_dxa` encoding across Cluster L2 MSHRs.
- Extend `cluster_err_e` (`4` bits) with **`ERR_IDX_DATA = 4'd8`** alongside baseline codes `0..7` (`ERR_NONE = 0`, `ERR_FETCH_OOB = 1`, `ERR_LSU_OOB = 2`, `ERR_MMIO = 3`, `ERR_ILLEGAL_INSTR = 4`, `ERR_AXI_RD_ERR = 5`, `ERR_AXI_WR_ERR = 6`, `ERR_TIMEOUT = 7`).
- Add all shared and internal packed struct typedefs listed in [IDX packed types](#idx-types) (`idx_probe_ctx_t`, `idx_start_t`, `idx_smem_wr_req_t`, `idx_l2_rd_req_t`, `idx_l2_rd_rsp_t`, `idx_dot_tag_t`, `idx_fp4_rsp_t`, `idx_fault_info_t`, `idx_job_cfg_t`, `idx_grp_req_t`, `idx_dot_chk_rsp_t`, `idx_num_fault_t`, `idx_msa_blk_t`, `idx_csa_rsv_t`, `idx_ctrl_perf_t`, `idx_fetch_perf_t`, `idx_issue_perf_t`, `idx_select_perf_t` and [`idx_perf_t`](#storage-and-counters)).

#### 2. `openbpu4_simt_core`
- **Full `opcode = 0x5b` (`CUSTOM-2`) EXU decode:** Check all `7` bits of `funct7` (`instr[31:25]`) and `funct3` (`instr[14:12]`):
  - `instr[31:27] != 5'b00000` (`funct7 >= 7'd4`) or `(funct7 == 7'd3 && funct3 != 3'd0)` or `(funct7 == 7'd2 && funct3 >= 3'd4)`: Always trap as **`ERR_ILLEGAL_INSTR = 4'd4`** (`mcause = 2`), never aliasing upper `funct7` bits.
  - `funct7 == 7'd2 && funct3 inside {0..3}`: Dispatch to `ALU_SIMT` `1`-cycle 8-lane shuffle (`SHFL.{UP, DOWN, BFLY, IDX}`).
  - `funct7 inside {7'd0, 7'd1}`: Route via `148`-bit `custom2_req[w]` (`funct7_lo = instr[26:25]`) to `openbpu4_cmd_router` regardless of `ENABLE_IDX`.
  - `funct7 == 7'd3 && funct3 == 3'd0` (`IDX_SUBMIT`):
    - **`ENABLE_IDX == 1`:** Route via `148`-bit `custom2_req[w]` (`funct7_lo = 2'd3, funct3 = 3'd0`) to `openbpu4_cmd_router`.
    - **`ENABLE_IDX == 0`:** Trap immediately as `ERR_ILLEGAL_INSTR = 4'd4` (`mcause = 2`) without driving `custom2_req[w]`.
- **Warp hold and all-lane status writeback:** Before presenting `IDX_SUBMIT`, wait for any older synchronous `custom2_rsp[w]` and settle prior writes to nonzero `rd`. Hold all younger instructions of warp `w` from `custom2_req[w]` presentation through `custom2_rsp[w].fire` (`42`-bit `custom2_sync_rsp_t` with `is_async_win = 1'b0, park_warp = 1'b0`), **even when `rd == x0`**. On `custom2_rsp[w].fire`, write zero-extended `status` (`64'h0000_0000_0000_0000` on admission or `64'h0000_0000_ffff_ffff` on rejection) into `rd` across **all 8 lanes** regardless of `SIMTMASK` (`rd == x0` suppresses only the register file write).

#### 3. `openbpu4_cmd_router`
- **Probe ownership state (`probe_valid_q`, `probe_ctx_q`):** Holds `1`-bit `probe_valid_q` and `14`-bit `probe_ctx_q : idx_probe_ctx_t` (`{wid:3, rd:5, slot:4, dest:1, parity:1}`), cleared on `!rst_n` (and `0` permanently when `ENABLE_IDX = 0`).
- **Updated `req[w].ready`:**
  `req[w].ready = !req_q[w].valid && !cta_closing_q && !(ENABLE_IDX && ((probe_valid_q && (probe_ctx_q.wid == w)) || rsp_hold_q[w].valid))`
  With IDX enabled a held response or owned probe prevents a second capture for that warp. With IDX disabled, preserve the [baseline](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) one-entry lookahead. A stalled native response still blocks reselection, but an empty request register can buffer the next request.
- **Step 1 immediate rejection for `IDX_SUBMIT` (`funct7_lo == 2'd3 && funct3 == 3'd0`):**
  - Require `simt_mask == 8'hFF && rs1_uniform && rs2_uniform && (rs1 == 64'h0000_0000_0800_ff80) && (rs2[63:6] == 58'd0)`. (Under `ENABLE_IDX == 0`, reject any `funct7_lo == 2'd3` immediately in Step 1 as defense-in-depth.)
  - Pulse `idx_step1_reject_o` to `idx_step1_reject_i` only when the arbiter selects a static IDX failure. A pending, unselected request and a held status produce no pulse.
  - Any failing command is **immediately eligible** (`eligible[w] = 1'b1`) even while `probe_valid_q` or `idx_busy_i` is high, returning `UINT32_MAX` into `rsp_hold_q[w]` without reading SMEM, allocating a probe or changing job or barrier state.
- **Visit 1 (Probe start, `ENABLE_IDX == 1`):**
  - A statically legal `IDX_SUBMIT` in `req_q[w]` (`!rsp_hold_q[w].valid`) is eligible (`eligible[w] = 1'b1`) when `!probe_valid_q && !idx_busy_i`.
  - When selected by the main round-robin arbiter (`rr_ptr_q`), consume `req_q[w]` (`req_q[w].valid <= 1'b0`), latch `probe_valid_q <= 1'b1` and `probe_ctx_q <= {w, req_q[w].rd, rs2[3:0], rs2[4], rs2[5]}`, pulse `idx_probe_req = 1'b1` to `openbpu4_idx_ctrl`, advance `rr_ptr_q <= (w + 1) mod 8`, and leave `rsp_hold_q[w]` unpopulated. Other warps remain fully eligible in RR while `openbpu4_idx_ctrl` reads SMEM row `511` and validates the descriptor.
- **Visit 2 (Final decision edge, `ENABLE_IDX == 1`):**
  - While `probe_valid_q && !idx_probe_done_i`, the probe warp (`probe_wid_q = probe_ctx_q.wid`) cannot re-enter arbitration. Once `probe_valid_q && idx_probe_done_i` (valid even if `idx_probe_ok_i == 0`), warp `probe_wid_q` re-enters the **same main RR arbiter** (`eligible[probe_wid_q] = 1'b1`).
  - The main RR arbiter executes **at most one** Visit 1 probe start, Visit 2 final decision, or other command dispatch per rising edge.
  - On selecting Visit 2 for `probe_wid_q`, evaluate **pre-edge** admission:
    `idx_admit_ok = idx_probe_ok_i && idx_claimable_i[probe_ctx_q.slot] && (bar_parity_i[probe_ctx_q.slot] == probe_ctx_q.parity)`.
    - **If `idx_admit_ok == 1'b1`:** Pulse `idx_start_valid = 1'b1` with `idx_start = {probe_ctx_q.wid, probe_ctx_q.slot, probe_ctx_q.dest, probe_ctx_q.parity}` (`9` bits) to `openbpu4_idx_ctrl` and `openbpu4_barrier_unit`, and drive `rsp[probe_wid_q]` (`rsp_hold_q[probe_wid_q]`) = `{probe_ctx_q.wid, probe_ctx_q.rd, 1'b0, 1'b0, 32'd0}`.
    - **If `idx_admit_ok == 1'b0`:** Pulse `idx_probe_abort = 1'b1` (`1` bit) to discard `openbpu4_idx_ctrl`'s probe snapshot, and drive `rsp[probe_wid_q]` (`rsp_hold_q[probe_wid_q]`) = `{probe_ctx_q.wid, probe_ctx_q.rd, 1'b0, 1'b0, 32'hffff_ffff}`.
    - Clear `probe_valid_q <= 1'b0` independently of `rsp[probe_wid_q].ready` and advance `rr_ptr_q <= (probe_wid_q + 1) mod 8`. Sibling barrier mutations occurring during the probe take effect cleanly before Visit 2.
- **Step 3 bound-DXA barrier check (`DXA_ISSUE_1D`):** Replace baseline `bar_valid_i[bar_slot]` with **`!bar_en || (bar_valid_i[bar_slot] && !idx_locked_i[bar_slot])`**. Unbound `DXA_ISSUE_1D` (`bar_en == 0`) is unaffected.
- **Waits and `all_drained`:** `WAIT_MMA` (`!mma_any_live_i && !commit_any_live_i`) and `WAIT_DXA` (`dxa_drained_i`) remain **native-only**. Extend the `END_WARP` CTA teardown predicate `all_drained` with **`&& !probe_valid_q && !idx_busy_i && idx_drained_i && dot_empty_i`** (capturing per-CTA E14 counters right before `cta_clear_o` pulses).

#### 4. `openbpu4_barrier_unit`
- **Additional per-slot state (`16` FFs):** Registered one-hot-or-zero `idx_locked_q[15:0]`, cleared on `!rst_n || cta_clear`, exported as `idx_locked_o[15:0]`.
- **Claimability and parity exports:**
  - `bar_parity_o[15:0] = parity_q[15:0]`.
  - `idx_claimable_o[s]` (`s = 0..15`):
    `valid_q[s] && (init_arrivals_q[s] == 8'd1) && (rem_arrivals_q[s] == 8'd1) && (tx_bytes_q[s] == 25'sd0) && (commit_slot_count_i[s] == 4'd0) && !dxa_bar_slot_busy_i[s] && !warp_waiting_on_slot[s] && !idx_locked_q[s]`.
- **Lock set and lock exclusions (through `e_ack`):**
  - On `idx_start_valid`, set `idx_locked_q[idx_start.slot] <= 1'b1`.
  - Gate **`bar_can_arrive_o[s]`** with **`&& !idx_locked_q[s]`** (`valid_q[s] && ({1'b0, rem_arrivals_q[s]} >= ({5'd0, commit_slot_count_i[s]} + 9'd1)) && !idx_locked_q[s]`), rejecting `MMA_COMMIT` targeting a locked slot in router Step 3.
  - Reject `BAR_INIT`, `EXPECT_TX`, and `ARRIVE_EXPECT_TX` targeting `idx_locked_q[s] == 1` (`req_legal == 0` -> `UINT32_MAX`, zero mutation), **including on the exact `e_ack` edge** (and reject bound `DXA_ISSUE_1D` via `!idx_locked_o[bar_slot]` in the router). **`PHASE_TEST` and `PHASE_WAIT` remain legal** on a locked slot under baseline rules.
- **Same-edge aggregation on `e_ack` (`idx_arrive_valid`, `idx_arrive_slot`):**
  - On the final SMEM write ACK edge `e_ack`, `idx_arrive_valid` subtracts `1` arrival (`idx_arr_dec = (idx_arrive_valid && (idx_arrive_slot == 4'(s))) ? 8'd1 : 8'd0`) and `0` bytes in the single-cycle aggregator (`rem_arrivals_mid[s] = rem_arrivals_q[s] - {4'd0, commit_arr_cnt[s]} - router_arr_dec - idx_arr_dec`), flipping `parity_d[s] = ~parity_q[s]`, reloading `rem_arrivals_d[s] = init_arrivals_q[s]` (`8'd1`), waking parked `PHASE_WAIT` waiters (`warp_woke_o`), allowing a same-edge `PHASE_WAIT` on the old phase to pass with `park_warp = 0`, and clearing **`idx_locked_q[s] <= 1'b0`** so slot `s` becomes reusable on **`e_ack + 1`**. All unlocked slots continue accepting simultaneous native commit and DXA arrivals normally.
- Pulse `idx_waiter_wake_o` to `idx_waiter_wake_i` on `idx_arrive_valid && warp_waiting_on_slot[idx_arrive_slot]`. Use pre-edge parked waiters. A passing same-edge wait alone does not produce this event.
- **Extended `bar_drained_o` and `cta_clear` SVA:** Extend `bar_drained_o` with **`&& (idx_locked_q == 16'h0000) && !idx_arrive_valid && !idx_start_valid`**; extend `cta_clear` SVA to assert `(idx_locked_q == 16'h0000) && !idx_arrive_valid && !idx_start_valid` alongside `(warp_waiting_q == 8'h00) && (commit_slot_count_i == '0) && (dxa_bar_slot_busy_i == 16'h0000)`.

#### 5. `openbpu4_smem_fabric`
- **Additional full-row channels:** `idx_smem_rd_req` (`valid`/`ready`, `idx_smem_rd_req_row` `9` bits) returning registered `g + 1` `idx_smem_rd_rsp_valid` / `idx_smem_rd_rsp` (`1,024` bits, non-stalling); and `idx_smem_wr` (`valid`/`ready`, `idx_smem_wr_req_t` `1,033` bits: `{row:9, data:1024}`) returning registered `g + 1` `idx_smem_wr_ack_valid` (`1` bit). `openbpu4_idx_ctrl` guarantees `!(idx_smem_rd_req_valid && idx_smem_wr_valid)` (at most 1 outstanding SMEM op).
- **Work-conserving `TC > DXA > IDX > LSU` port arbitration:** With `tc_rd_grant = tc_smem_rd_req.valid` (`tc_row = tc_smem_rd_req.line`) and `dxa_wr_grant = dxa_smem_wr_valid && !(tc_rd_grant && (tc_row == dxa_row))`:
  - **`idx_rd_grant`:** `idx_smem_rd_req_valid && !tc_rd_grant && !(dxa_wr_grant && (dxa_row == idx_rd_row))` (`idx_smem_rd_req_ready = !tc_rd_grant && !(dxa_wr_grant && (dxa_row == idx_rd_row))`).
  - **`idx_wr_grant`:** `idx_smem_wr_valid && !dxa_wr_grant && !(tc_rd_grant && (tc_row == idx_wr_row))` (`idx_smem_wr_ready = !dxa_wr_grant && !(tc_rd_grant && (tc_row == idx_wr_row))`).
  - Thus `IDX_WR` executes concurrently (`1R + 1W`) with `TC_RD` whenever `tc_row != idx_wr_row`, **including** when `dxa_smem_wr_valid` is asserted but same-row-blocked by `tc_rd_grant` on `dxa_row == tc_row`!
- **`LSU` deferral and drain:** Define `full_rd_grant = tc_rd_grant || idx_rd_grant` (`full_rd_row = tc_rd_grant ? tc_row : idx_rd_row`) and `full_wr_grant = dxa_wr_grant || idx_wr_grant` (`full_wr_row = dxa_wr_grant ? dxa_row : idx_wr_row`). `LSU_RD` grants only when `!full_rd_grant` and defers per bank against `full_wr_grant && (lsu_row == full_wr_row)`; `LSU_WR` grants only when `!full_wr_grant` and defers per bank against `full_rd_grant && (lsu_row == full_rd_row)`. Extend `smem_drained_o` with **`&& !idx_rd_rsp_valid_q && !idx_wr_ack_valid_q`** (`smem_lsu_wr_drained_o` for `FENCE.ASYNC.SMEM` remains LSU-only).

<a id="raw-arbitration"></a>

#### 6. `openbpu4_tc_dot_array`
- **`K64` input mux & `l + 5` isolation (`ENABLE_IDX = 1` vs `0`):** Connect `openbpu4_idx_issue` to `idx_fp4_beat` (`289 + 304*DOT_P` bits) and `idx_fp4_rsp_valid` / `idx_fp4_rsp` (`17 + 32*DOT_P` bits) when `ENABLE_IDX = 1` (tie `idx_fp4_beat_valid = 1'b0` when `ENABLE_IDX = 0`).
- Use the native offer before cancellation (`fp4_beat_valid_raw`) and the K64 leaf ready vector before cancellation (`fp4_leaf_req_ready_raw`). The raw offer is the existing native producer's request before any abort gate. Readiness comes from registered pipeline occupancy and always-ready sinks. Neither path depends on the resolved abort or abort-driven core reset. Drive `fp4_beat_ready = &fp4_leaf_req_ready_raw` and `idx_fp4_ready = !fp4_beat_valid_raw && (&fp4_leaf_req_ready_raw)`. The latter connects to `idx_fp4_beat_ready` on `issue`. Native K16 can issue concurrently.
- `issue` derives `would_fire = issue_candidate && idx_fp4_ready` before cancellation. Only a live invalid operand on `would_fire` can raise an issue fault. Keep due dot responses and reducer results visible to detection even on the abort edge. Resolve faults before committing transfers. Suppress all new beat valids into the array on `abort_i`, including `idx_fp4_beat_valid`, and cancel allocations, writes and retirement. Synchronous reset discards pending responses. No cancelled beat creates a return obligation.
- Internal 5-stage `fp4_is_idx_q[4:0]` tracks `idx_fp4_beat.fire` through `S0..S4` so at `l + 5`, responses with `fp4_is_idx_q[4] == 1'b1` route exclusively to `idx_fp4_rsp_valid` / `idx_fp4_rsp` with zero effect on `asm_buf_q`, `d_slice`, D FIFO, TMEM, MMA dependencies, or commit masks.
- Route `empty_o` directly to `openbpu4_cmd_router.dot_empty_i` (alongside `openbpu4_tc_mma_engine.dot_empty_i`) so `cta_clear` waits for any active `K64` pipeline stage.
- Route `native_k16_fire_o = wide_beat.fire` and `native_k64_fire_o = fp4_beat.fire` after cancellation to the corresponding `idx_top` inputs. Count simultaneous wide and IDX transfers at `idx_top`.

#### 7. `openbpu4_l2_cache`
- **Per-core IDX ports (`ENABLE_IDX = 1` active; `idx_rd_req_valid = '0`, `idx_rd_rsp_ready = '0` when `ENABLE_IDX = 0`):** Add `idx_rd_req[NUM_CORES]` (`idx_l2_rd_req_t`, `61` bits) and `idx_rd_rsp[NUM_CORES]` (`idx_l2_rd_rsp_t`, `516` bits).
- **Port arbitration & `wr_rd_hazard`:** Extend `arb_rr_q` below returned-MSHR priority to cover `idx_rd_req[0..NUM_CORES-1]` alongside `dxa_rd_req`, `l1d_rd_req`, and `l1d_wr_req`. Apply **`wr_rd_hazard`** to `idx_rd_req[c]` whenever any live `wr_slot_q[k].valid && (wr_slot_q[k].line_addr == idx_rd_req[c].line_addr)`.
- **2-bit `src` across primary & `6`-bit secondary waiters:** Replace `1`-bit `is_dxa` with `2`-bit `l2_src_e` (`0=L1D, 1=DXA, 2=IDX, 3=rsv`) in both `mshr_q[m].primary_src[1:0]` and `6`-bit per-core `mshr_q[m].sec_waiter[c] = {valid:1, src:2, burst_tag:3}` (`NUM_CORES × 6` bits/MSHR). Coalescing still allows at most one secondary waiter per core per MSHR across all three sources (`L1D`, `DXA`, `IDX`).
- **Dedicated `idx_rsp_q[NUM_CORES]` return register & eviction-safe fanout:** Add `idx_rsp_q[0..NUM_CORES-1]` (`516`-bit payload + valid) alongside `dxa_rsp_q[c]` and `l1d_rsp_q[c]`. On MSHR return (`r_rcvd && !r_err`):
  - Distinct `(core, src)` destinations (including `DXA` + `IDX` on the same core) enqueue in **parallel** on the same grant.
  - On a same-`(core, src)` collision (primary vs `sec_waiter[c]` sharing the same return register), **`primary` enqueues first**.
  - Retain `mshr_q[m].valid` and `mshr_q[m].r_data` **even after the installed SRAM line is evicted** until `installed && !primary_pending && (sec_waiter_valid == '0)` completes every pending fanout.
- **Disaggregated counters, `abort_i`, and `l2_drained_o`:** Disaggregate hits, primary misses, and coalesced secondary hits by `src` (`L1D`, `DXA`, `IDX`) alongside extra fanouts and AXI bytes (cleared on `!rst_n || launch_clear_i`, preserved across `cta_clear`). On `abort_i`, drive `idx_rd_req[c].ready = 1'b0` and `idx_rd_rsp[c].valid = 1'b0`, discard `idx_rsp_q[c]` and IDX waiter bits immediately while keeping AXI4 `AR`/`R` and `AW`/`W`/`B` live through drain. Extend `l2_drained_o` to require all `idx_rsp_q[0..NUM_CORES-1]` empty.

#### 8. `openbpu4_async_subsystem_top` and `openbpu4_core_top`
- Propagate `parameter bit ENABLE_IDX = 1` through `openbpu4_core_top #(HART_ID, DOT_P, ENABLE_IDX)` into `openbpu4_async_subsystem_top #(DOT_P, ENABLE_IDX)` using **`generate if (ENABLE_IDX) ... else ... endgenerate`** (zero `#ifdef` forks).
- **`ENABLE_IDX == 1`:** Instantiates `openbpu4_idx_top #(.DOT_P(DOT_P))`, connects router, barrier, SMEM fabric, `tc_dot_array` and L2 channels, routes the four event pulses in [top ports](#top-ports) and the same-edge `abort_i` to their consumers, routes `tc_dot_array.empty_o` to `openbpu4_cmd_router.dot_empty_i`, and exports `idx_err_valid_o`, `idx_fault_info_o`, and `idx_perf_o` (with `idx_fault_info_o` clocked outside core-local reset).
- **`ENABLE_IDX == 0`:** Omits `openbpu4_idx_top` completely and drives deterministic tie-offs (`idx_probe_done = 1'b0`, `idx_probe_ok = 1'b0`, `idx_busy = 1'b0`, `idx_drained = 1'b1`, `idx_arrive_valid = 1'b0`, `idx_smem_rd_req_valid = 1'b0`, `idx_smem_wr_valid = 1'b0`, `idx_fp4_beat_valid = 1'b0`, `idx_rd_req_valid = 1'b0`, `idx_rd_rsp_ready = 1'b0`, `idx_err_valid = 1'b0`, `idx_fault_info = '0`, `idx_perf = '0`).
- **Unchanged baseline siblings:** **`openbpu4_tc_mma_engine`**, **`openbpu4_tc_commit_tracker`**, **`openbpu4_dxa_engine`**, **`openbpu4_l1d_cache`**, **`openbpu4_tmem_fabric`**, and **`openbpu4_tmem_window`** retain **zero new data ports and zero scoreboard/datapath modifications**.

#### 9. `openbpu4_cluster_top`
- Adds `parameter bit ENABLE_IDX = 1` alongside `NUM_CORES`, `DOT_P`, and `L2_BYTES`, propagating `ENABLE_IDX` to all `NUM_CORES` `openbpu4_core_top` instances and `openbpu4_l2_cache`, and wiring `idx_rd_req[NUM_CORES]` / `idx_rd_rsp[NUM_CORES]`.
- **Core-fault priority tier and `ERR_IDX_DATA = 4'd8`:** Resolves simultaneous faults on any edge strictly as:
  1. **Preload error** (`preload_err_valid_i`: `err_core_id = 0`, `err_addr = preload_err_addr_i`),
  2. **Core faults `{1..4, 8}`:** **lowest `core_id` (`0..NUM_CORES-1`) first**, then **lowest error code within that core** (`1=ERR_FETCH_OOB < 2=ERR_LSU_OOB < 3=ERR_MMIO < 4=ERR_ILLEGAL_INSTR < 8=ERR_IDX_DATA`), ahead of simultaneous L2 AXI faults (`5, 6`) and timeout (`7`),
  3. **L2 AXI read (`5`) before write (`6`)** (`err_core_id = 0`, `err_addr = {line_addr, 6'd0}`),
  4. **Timeout (`7`)** (`err_core_id = 0`, `err_addr = 64'd0`; normal completion on deadline edge `N` beats timeout, while any fault on edge `N` beats normal completion).
- When `ERR_IDX_DATA = 4'd8` wins `first_err_o`, latch `err_core_id_o = winning_core`, **`err_addr_o = 64'h0000_0000_0800_ff80`**, and the winning core's `57`-bit `idx_fault_info_o` (`{cookie:32, group:16, lane:6, field:3}`) outside local core reset (cleared only on `!platform_rst_n || launch_clear_i`). Assert `cluster_abort` / L2 `abort_i` on the detection edge, reset cores synchronously, and drain all AXI4 transactions.
- Extends `cluster_done_o` normal drain (all cores idle including `idx_drained_o`) and E14 `per_cta_snapshot` / cumulative run counters with `idx_perf_o` and L2 `IDX` statistics.

#### 10. `openbpu4_u250_wrapper`
- **Capability & fault CSRs:** Exposes a read-only `ENABLE_IDX` capability CSR bit (`1` on IDX builds, `0` on baseline builds), the `4`-bit `first_err_o` fault code register (`0..8`), and two 32-bit AXI4-Lite fault metadata CSRs exporting the `57`-bit `idx_fault_info_o` (`cookie[31:0]` and `{7'd0, group[15:0], lane[5:0], field[2:0]}`) cleared on `!platform_rst_n || launch_clear_i`.
- **Extended E12/E14 counter CSRs.** Expose per-core snapshots and totals and the [Cluster L2 counters](#storage-and-counters) alongside the baseline E14 registers. Preserve each 64-bit value through readback as two 32-bit AXI4-Lite words, bits `[31:0]` and `[63:32]`. Read both after drain and before the next launch.
- **Floorplan & U250 BRAM prediction (`OpenBPU4FPGAConfig`, `50 MHz` / `20 ns`, `ENABLE_TEST_STALLS = 0`):** Places `openbpu4_l2_cache` and the `512`-bit AXI4 master in **SLR0** adjacent to `DDR[0]`, keeping `openbpu4_tc_dot_array` K64 muxes, `openbpu4_idx_issue` latches, and `openbpu4_idx_reduce` local to each core. Splitting Operand SRAM (`7 RAMB36E2 + 1 RAMB18E2`), Winner SRAM (`1 RAMB36E2`), and Rank SRAM (`1 RAMB18E2` paired into the same `RAMB36` site) yields **`9.0` physical `RAMB36` sites/core (`18` `RAMB36` sites across 2 cores)**, with **`9.5` equivalents/core (`19` equivalents across 2 cores; allow `20` sites if `RAMB18E2` halves do not share)** as the conservative bound (analytical predictions per [AMD UG573](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Simple-Dual-Port-Block-RAM); excludes L1D, L2, RFs, FIFOs, and interconnect).

<a id="storage-and-counters"></a>

### Storage budgets, register payloads, and E12/E14 counters

#### Per-core `12,928 B` SRAM budget (`OpenBPU4SimConfig` & `OpenBPU4FPGAConfig`)

| Memory array | Owner | Logical geometry | Bytes/core | U250 SDP mapping (packed / conservative) |
| --- | --- | --- | ---: | --- |
| Operand SRAM (`1R1W`) | `openbpu4_idx_fetch` | `106 × 512b` (`64` Q val, `4` Q scale, `4` CSA wt, `2 × 17` Key slots) | `6,784` | `7 RAMB36E2 + 1 RAMB18E2` / `8 RAMB36` |
| Winner SRAM `W` (`1R1W`) | `openbpu4_idx_select` | `512 × 64b` (`{rank:32, id:32}` in logical ID order) | `4,096` | `1 RAMB36E2` / `1 RAMB36` |
| Rank SRAM (`1R1W`) | `openbpu4_idx_select` | `512 × 32b` (two `256`-word ping-pong incoming regions) | `2,048` | `1 RAMB18E2` (paired) / `1 RAMB18` |
| **Total new Indexer SRAM** | `openbpu4_idx_top` | `3` logical `1R1W` arrays | **`12,928`** | **`9.0` `RAMB36` sites (`18`/FPGA) / `9.5` eq (`19`/FPGA)** |
| Reused SMEM reservation | `openbpu4_smem_fabric` | `128 B` descriptor (`[0xff80, 0x10000)`) + `2 × 2,048 B` slots (`[0xe000, 0xf000)`) | `4,224` (reused) | `0` extra BRAM (consumes existing `64 KiB` SMEM) |

#### Per-core named FF payload breakdown (analytical prediction)

| Named payload structure | Owner | Bytes/core | `DOT_P = 2` (bits) | `DOT_P = 4` (bits) |
| --- | --- | ---: | ---: | ---: |
| Q operand/scale/weight double latches (`2 × DOT_P × 72 B`) | `openbpu4_idx_issue` | `144 * DOT_P` | `2,304` | `4,608` |
| Low partial dot registers (`16 × DOT_P × 4 B`) | `openbpu4_idx_issue` | `64 * DOT_P` | `1,024` | `2,048` |
| High ping-pong banks + weight snapshots (`2×16×DOT_P×4 B + 2×DOT_P×4 B`) | `openbpu4_idx_reduce` | `136 * DOT_P` | `2,176` | `4,352` |
| Odd & fused term registers (`2 × 16 × (DOT_P/2) × 4 B`) | `openbpu4_idx_reduce` | `64 * DOT_P` | `1,024` | `2,048` |
| B operand & scale latches (`2 × 64 B` B pair + `64 B` Key scale) | `openbpu4_idx_issue` | `192` | `1,536` | `1,536` |
| MSA block maxima (`2 × 32 × 4 B`) | `openbpu4_idx_reduce` | `256` | `2,048` | `2,048` |
| CSA lane sums (`16 × 4 × 4 B`) | `openbpu4_idx_reduce` | `256` | `2,048` | `2,048` |
| Probe/job descriptor snapshot (`1,024b`) | `openbpu4_idx_ctrl` | `128` | `1,024` | `1,024` |
| Output SMEM export row buffer (`1,024b`) | `openbpu4_idx_ctrl` | `128` | `1,024` | `1,024` |
| L2 reply payload capture (`512b`) | `openbpu4_l2_cache` (per-core `idx_rsp_q[c]`) | `64` | `512` | `512` |
| Radix histogram counters (`16 × 10b`) | `openbpu4_idx_select` | `20` | `160` | `160` |
| **Unshared total (`408*DOT_P + 1,044 B`)** | `openbpu4_idx_*` + `idx_rsp_q[c]` | **`408*DOT_P + 1,044`** | **`14,880`** (`1,860 B`) | **`21,408`** (`2,676 B`) |
| **Shared `64 × 32b` array (`408*DOT_P + 788 B`)** | Shares MSA maxima & CSA lane sums | **`408*DOT_P + 788`** | **`12,832`** (`1,604 B`) | **`19,360`** (`2,420 B`) |

- Sharing one `64 × 32`-bit FF array between mutually exclusive MSA maxima (`256 B`) and CSA lane sums (`256 B`) saves **`2,048` FFs/core** (**`4,096` FFs** across 2 FPGA cores) with zero cycle-timing change; control FSMs, tags, FP pipelines (`P/2` II-1 multiply/FMA + `1` adder, planning estimate `P` DSP multipliers/core), and counters add logic outside named payload FFs.

#### Synthesizable E12/E14 counters and timestamps (`idx_perf_o` & Cluster L2)

`openbpu4_idx_top` assembles `idx_perf_t` from the four [external event inputs](#top-ports), local transfer events and the [controller](openbpu4_idx_ctrl.md#ctrl-types), [fetch](openbpu4_idx_fetch.md#fetch-types), [issue](openbpu4_idx_issue.md#latches-and-beat) and [selector](openbpu4_idx_select.md#winner-rank-sram) outputs. Pack the following rows and their fields high to low. The 24 counters and ten timestamps are unsigned 64-bit values. The live mask occupies the low seven bits, giving `34 × 64 + 7 = 2,183` bits.

| Bits | Fields in `idx_perf_o` | Source and sampling rule |
| --- | --- | --- |
| `[2182:1799]` | `idx_submit_accept_cnt`, `idx_submit_reject_cnt`, `idx_rd_req_cnt`, `idx_rd_rsp_cnt`, `idx_rd_req_bytes`, `idx_rd_bytes` | Use the controller's accept count. Add the count of `idx_step1_reject_i` pulses to its Visit 2 reject count. Count request and reply fires separately and take byte totals from fetch in the same order. |
| `[1798:1479]` | `idx_k64_beat_cnt`, `idx_k64_useful_lane_cnt`, `native_k16_beat_cnt`, `native_k64_beat_cnt`, `simul_k16_idx_k64_cnt` | Use the issuer's fire and useful-lane counts. Count `native_k16_fire_i`, `native_k64_fire_i` and `native_k16_fire_i && idx_fp4_beat.fire` independently. |
| `[1478:1095]` | `idx_groups_cnt`, `idx_csa_regions_cnt`, `idx_winners_cnt`, `idx_smem_wr_cnt`, `idx_smem_wr_ack_cnt`, `idx_arrive_cnt` | Use the controller's group, write, ACK and arrival counts and the selector's `csa_regions_done` and `winner_count`. Count retained winners once at first row start, excluding forced IDs, diagnostics and padding. |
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

The first execution edge out of core reset is cycle 1. Advance the timestamp clock across CTA boundaries. At each successful admission record `ts_idx_admit` and clear the other nine fields. Zero denotes an event that has not occurred, including a job without a parked waiter. Keep the latest job visible until the next admission or CTA clear. Simulation monitors may record every event directly. E12 panel and output-store times and the native E14 intervals remain with their baseline owners.

Count on uncancelled edges only. Every CTA source accumulates in 64 bits across jobs. At a successful close the cluster samples the pre-clear bundle once, saves the CTA snapshot and adds only the 24 counters to run totals. Local `cta_clear` resets live counts and job timestamps. Abort discards the unfinished CTA and preserves earlier snapshots. Platform reset and `launch_clear_i` clear cluster snapshots and totals. The disabled build ties the bundle to zero and retains baseline native instrumentation.

With IDX enabled, Cluster L2 exports the following unsigned 64-bit run counters alongside the baseline registers. Reset them on platform reset or `launch_clear_i` and preserve them across `cta_clear`. Do not add these shared totals into per-core CTA counts.

- Increment `l2_hit_cnt`, `l2_miss_cnt` or `l2_coal_cnt` for the requesting source on each accepted read lookup according to its outcome. Count each installation once in `l2_install_cnt` and each subsequent grant for pending replies in `l2_extra_fanout_cnt`.
- Count actual L2 bus traffic, excluding wrapper preload. Add `64'd64` to `l2_axi_rd_bytes` on each `m_axi_r.fire` and independently to `l2_axi_wr_bytes` on each `m_axi_w.fire`, including transfers during drain. A partial `WSTRB` still uses a full beat. AR, AW and B handshakes do not add bytes.

### Reset, drain, and SVA rules

- **Reset hierarchy (`rst_n` vs `platform_rst_n` vs `launch_clear_i` vs `cta_clear`):**
  - Core-local `!rst_n` (`!platform_rst_n || !core_run_en_i || cluster_abort`) synchronously clears all active state across `ctrl`, `fetch`, `issue`, `reduce`, and `select` (probe valid, `idx_busy_q`, tag/slot allocations, Operand/W/Rank control state, dot tracking, reduction valid bits, and SMEM export FSM) while leaving bulk SRAM data untouched.
  - **`idx_fault_info_o`** (`57` bits), saved CTA snapshots and cumulative E14/E12 registers sit **outside core-local `rst_n`**, resetting only on `!platform_rst_n || launch_clear_i` so `cluster_abort` preserves first-fault metadata for host readback.
  - **`cta_clear`** asserts only after `all_drained == 1'b1` (requiring `idx_drained_o == 1'b1 && !idx_busy_i && !probe_valid_q && dot_empty_i`) and synchronously clears live CTA registers after capture without clearing `idx_fault_info_o`, L2 lines, or cumulative run counters.
- **Mandatory SVA properties (`ENABLE_IDX = 1` and `ENABLE_IDX = 0`).** Disable normal transfer, stability, release and delayed-return obligations if local reset or abort intervenes. Check launch clearing, raw fault detection and abort suppression independently of local reset.
  1. **Unified reset & teardown:** `cta_clear |-> (!probe_valid_q && !idx_busy_i && idx_drained_o && dot_empty_i)` and `launch_clear_i |=> (idx_fault_info_o == '0)`.
  2. **Router two-visit exclusion:** `!(idx_probe_req && idx_start_valid)`, `!(idx_probe_req && idx_probe_abort)`, `!(idx_start_valid && idx_probe_abort)`, `idx_probe_req |-> (!probe_valid_q && !idx_busy_o)`, and `(idx_start_valid || idx_probe_abort) |-> (probe_valid_q && idx_probe_done)`.
  3. **Barrier lock & `e_ack -> e_ack + 1` release:** `$onehot0(idx_locked_o)`, `idx_arrive_valid |-> (idx_locked_o[idx_arrive_slot] && idx_busy_o)`, `idx_arrive_valid |=> (!idx_locked_o[$past(idx_arrive_slot)] && !idx_busy_o)`, and `cta_clear |-> (idx_locked_o == 16'h0000) && !idx_arrive_valid`.
  4. **SMEM mutual exclusion & priority:** `!(idx_smem_rd_req.valid && idx_smem_wr.valid)`, `idx_smem_rd_req.fire |-> ##1 idx_smem_rd_rsp_valid`, `idx_smem_wr.fire |-> ##1 idx_smem_wr_ack_valid`, and `idx_smem_wr_valid && !dxa_wr_grant && !(tc_rd_grant && (tc_row == idx_smem_wr.row)) |-> idx_smem_wr_ready`.
  5. **Dot mux & L2 client:** `!(fp4_beat.valid && idx_fp4_beat.fire)`, `idx_fp4_beat.fire |-> ##5 idx_fp4_rsp_valid`, `idx_rd_req.fire |-> (idx_rd_req.burst_tag < 3'd4)`, and when `ENABLE_IDX == 0`: `!idx_probe_done && !idx_busy_o && idx_drained_o && !idx_arrive_valid && !idx_smem_rd_req.valid && !idx_smem_wr.valid && !idx_fp4_beat.valid && !idx_rd_req.valid && !idx_err_valid_o && (idx_fault_info_o == '0)`.
  6. **Abort ordering.** A live invalid operand on `would_fire` raises `issue_num_fault_o.valid` even on a simultaneous L2 error. `abort_i |-> !idx_fp4_beat.valid && !hi_bank_alloc_valid_o && !idx_arrive_valid`. A native K64 winner prevents `would_fire` even if that native transfer is later cancelled.
  7. **Ingress.** `!ENABLE_IDX |-> (req[w].ready == (!req_q[w].valid && !cta_closing_q))` in normal operation. A held response always precludes reselection for that warp.

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | ---: | --- |
| [openbpu4_idx_ctrl](openbpu4_idx_ctrl.md) | `1` | Owns `1,024`-bit probe snapshot, ABI/65-bit span validation, `351`-bit `idx_job_cfg_t`, group sequencer, empty bypass, SMEM row `511` read & `0xe000` export FSM, `idx_arrive_valid` on `e_ack`, and `57`-bit `idx_fault_info_o` latch. |
| [openbpu4_idx_fetch](openbpu4_idx_fetch.md) | `1` | Owns `4`-tag `idx_rd_req`/`idx_rd_rsp` L2 client, Q/Key plane cursor, `106 × 512`-bit `1R1W` Operand SRAM (`6,784 B`), and per-slot presence/release tracking. |
| [openbpu4_idx_issue](openbpu4_idx_issue.md) | `1` | Owns Operand SRAM read scheduler, Q/B/scale latches, `16 × DOT_P` low-half partials, live `Q scale`/`K scale`/`weight` finite checks (`field = 0,1,2`), `idx_fp4_beat` offer, and `l + 5` `idx_fp4_rsp` dispatch (`idx_dot_chk_rsp_t`). |
| [openbpu4_idx_reduce](openbpu4_idx_reduce.md) | `1` | Owns `2 × 32` MSA max banks, `2 × 16 × DOT_P` CSA high banks & weight snapshots, `DOT_P/2` II-1 multiply/FMA + `1` FP32 adder (`6`-cycle RN pipe), live `dot`/`reduction` finite checks (`field = 3,4`), and CSA rank stream. |
| [openbpu4_idx_select](openbpu4_idx_select.md) | `1` | Owns `512 × 64`-bit `1R1W` Winner SRAM `W` (`4,096 B`), `512 × 32`-bit `1R1W` Rank SRAM (`2,048 B`), MSA replacement/forced-block append, 16-bin radix CSA merge, and E14 diagnostic formatting. |

<a id="module-index"></a>

### Module index

All `6` Andante-OpenBPU4 Indexer RTL specifications, the `12` integrated OpenBPU4 PR #37 baseline specifications, and the `9` reused Allegro primitive specifications are indexed below:

#### Andante-OpenBPU4 Indexer RTL specifications

| Module | RTL specification | Scope |
| --- | --- | --- |
| `openbpu4_idx_top` | [openbpu4_idx_top](openbpu4_idx_top.md) | Per-core top wrapper, `ENABLE_IDX = 1/0` 10-module integration delta, packed types, SRAM/FF budgets, and E12/E14 counters. |
| `openbpu4_idx_ctrl` | [openbpu4_idx_ctrl](openbpu4_idx_ctrl.md) | Probe snapshot, descriptor validator, group/empty control, SMEM export sequencer, barrier arrival, and numeric fault latch. |
| `openbpu4_idx_fetch` | [openbpu4_idx_fetch](openbpu4_idx_fetch.md) | Ordered DDR plane fetcher, `4`-tag L2 client, and `106 × 512`-bit `1R1W` Operand SRAM (`6,784 B`). |
| `openbpu4_idx_issue` | [openbpu4_idx_issue](openbpu4_idx_issue.md) | Operand SRAM reader, Q/B/scale latches, low partial buffer, scale/weight fault checks, and `K64` beat issuer. |
| `openbpu4_idx_reduce` | [openbpu4_idx_reduce](openbpu4_idx_reduce.md) | MSA row-max banks, CSA high ping-pong banks, `DOT_P/2` II-1 multiply/FMA + `1` FP32 adder, and dot/reduction fault checks. |
| `openbpu4_idx_select` | [openbpu4_idx_select](openbpu4_idx_select.md) | `512 × 64`-bit Winner SRAM `W`, `512 × 32`-bit Rank SRAM, MSA worst-replacement, 16-bin radix CSA merge, and result export stream. |

#### Integrated OpenBPU4 PR #37 baseline specifications

| Subsystem | OpenBPU4 baseline specification | `ENABLE_IDX = 1` integration status |
| --- | --- | --- |
| `top` | [openbpu4_cluster_top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md), [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md) | Modified (`openbpu4_pkg`, `simt_core`, `cmd_router`, `async_subsystem_top`, `core_top`, `cluster_top`, `u250_wrapper`; see [integration delta](#enable-idx-delta)). |
| `barrier` | [openbpu4_barrier_unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md) | Modified (`idx_claimable_o`, `bar_parity_o`, `idx_locked_o`, locked-slot exclusion, `idx_arrive` on `e_ack`). |
| `smem` | [openbpu4_smem_fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md) | Modified (full-row `idx_smem_rd`/`wr` ports, work-conserving `TC > DXA > IDX > LSU`, `smem_drained_o`). |
| `tensor_core` | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Connected (`idx_fp4_beat`/`idx_fp4_rsp` wired, `empty_o` routed to router teardown, `K64` counters split). |
| `cache` | [openbpu4_l2_cache](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md) | Modified (`idx_rd_req/rsp[NUM_CORES]`, `2`-bit `src`, `idx_rsp_q`, eviction-safe fanout, abort & counters). |
| `tensor_core` (unchanged) | [openbpu4_tc_mma_engine](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md), [openbpu4_tc_commit_tracker](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_commit_tracker.md) | Zero new data ports or scoreboard changes; native-only `WAIT_MMA` preserved. |
| `dxa`, `cache`, `tmem` (unchanged) | [openbpu4_dxa_engine](../../openbpu4/rtl_specs/dxa/openbpu4_dxa_engine.md), [openbpu4_l1d_cache](../../openbpu4/rtl_specs/cache/openbpu4_l1d_cache.md), [openbpu4_tmem_fabric](../../openbpu4/rtl_specs/tmem/openbpu4_tmem_fabric.md), [openbpu4_tmem_window](../../openbpu4/rtl_specs/tmem/openbpu4_tmem_window.md) | Zero new data ports or scoreboard changes; native-only `WAIT_DXA` and window interlocks preserved. |

#### Reused Allegro primitives

| Subsystem | Allegro RTL specification | OpenBPU4 / Andante use |
| --- | --- | --- |
| `base` | [blackwell_banked_sram](../../allegro/rtl_specs/base/blackwell_banked_sram.md) | `32`-bank `SMEM` (`32 × 512 × 32b`) and `16`-bank `TMEM` (`16 × 256 × 128b`). |
| `base` | [blackwell_fifo](../../allegro/rtl_specs/base/blackwell_fifo.md) | `8`-entry DXA snapshot FIFO (`88b`) and depth-2 D writeback FIFO (`1,036b`). |
| `base` | [blackwell_pipeline_reg](../../allegro/rtl_specs/base/blackwell_pipeline_reg.md) | Elastic pipeline stages across `F16`/`FP4` dot datapaths and fabric skid stages. |
| `dot` | [blackwell_f16tf32_dot](../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` per-core `5`-stage wide `K16` (`BF16`/`FP16`) pipelines (concurrent consumer). |
| `dot` | [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `DOT_P` per-core `5`-stage `MXFP4 K64` pipelines shared via `K64` mux (`native > IDX`). |
| `dot` | [blackwell_dot_align_fixed_rz](../../allegro/rtl_specs/dot/blackwell_dot_align_fixed_rz.md) | Fixed-point RZ magnitude alignment leaf inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_emax_tree](../../allegro/rtl_specs/dot/blackwell_dot_emax_tree.md) | Signed exponent maximum reduction tree inside `f16tf32_dot` and `fp4_dot`. |
| `dot` | [blackwell_dot_fp32_pack](../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract) | Combinational FP32 special-value resolution and RZ truncation pack leaf. |
| `dot` | [blackwell_dot_signed_reduce_tree](../../allegro/rtl_specs/dot/blackwell_dot_signed_reduce_tree.md) | Carry-save signed integer reduction tree inside `f16tf32_dot` and `fp4_dot`. |
