# openbpu4_idx_ctrl

## Description

Per-core Indexer controller and sequencer inside `openbpu4_idx_top #(DOT_P)` (`ENABLE_IDX = 1`), parameterizing both **`OpenBPU4SimConfig` (`DOT_P = 4`)** and **`OpenBPU4FPGAConfig` (`DOT_P = 2`)** from one unified SystemVerilog hierarchy with **zero `#ifdef` forks**. Owns the sole local `1,024`-bit (`128 B`) descriptor snapshot `desc_snap_q` shared safely between the two-visit [command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) probe and the active job, the sequential multi-cycle widened (`33`-bit / `65`-bit) descriptor validator, the `351`-bit `idx_job_cfg_t` broadcast (`last_chunk = ceil(U / DOT_P) - 1`), the `J == 0` empty-history bypass, double-buffered group fetch/execute orchestration across [openbpu4_idx_fetch](openbpu4_idx_fetch.md), [openbpu4_idx_issue](openbpu4_idx_issue.md), [openbpu4_idx_reduce](openbpu4_idx_reduce.md), and [openbpu4_idx_select](openbpu4_idx_select.md), the single-outstanding `1,024`-bit [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) client (`row 511` descriptor read + `128 B` result export write via `out_row_buf_q`), the non-stalling [barrier](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) arrival pulse `idx_arrive_valid` on final export ACK `e_ack`, and the `57`-bit first numeric fault latch (`ERR_IDX_DATA = 4'd8`) held outside local core reset (`!platform_rst_n || launch_clear_i`). See [architecture proposal](../proposal.md#4-command-and-data-movement), [submission ABI](../supported_instructions.md#submit), [ownership](../verification.md#1-rtl-ownership), and [openbpu4_idx_top](openbpu4_idx_top.md#top-ports).

<a id="ctrl-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples FSM state, `desc_snap_q`, validator steps, `out_row_buf_q`, fault latch, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low core synchronous reset (including cluster abort); clears FSM, probe/job state, SMEM request state, and `idx_busy_o` without clearing `idx_fault_info_q`. |
| `platform_rst_n` | Input | `1` bit | Platform reset | Active-low synchronous platform reset. Clear `err_latched_q` and `idx_fault_info_q` independently of local reset. |
| `launch_clear_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | A pulse on an accepted, drained launch clears `err_latched_q` and `idx_fault_info_q`. The cluster clears its run totals on this edge. |
| `abort_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Cluster fault abort level; suppresses new SMEM, fetch, execute, reservation, and barrier actions while fault detection remains independent of `abort_i`. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | `1`-cycle CTA teardown pulse asserted only when `idx_drained_o == 1'b1`; clears live CTA state after the cluster takes its snapshot and preserves `idx_fault_info_q`. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#memory-map) | Static `64 B`-aligned DDR aperture size (`16 MiB .. 4 GiB`); checked in `65`-bit non-wrapping plane bounds during `ST_PROBE_CHK`. |
| `idx_probe_req` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 1 (`e_probe`) when `ST_IDLE` accepts a statically legal probe; transitions `ST_IDLE -> ST_PROBE_RD`. |
| `idx_probe_done` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level (`ST_PROBE_WAIT`); held high once descriptor validation completes until Visit 2 (`idx_start_valid` or `idx_probe_abort`). |
| `idx_probe_ok` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level valid alongside `idx_probe_done`; `1` iff header, scalar bounds, `33`-bit `q0+rows`, reserved zeros, `J=0` zero-bases, and `65`-bit spans pass. |
| `idx_start_valid` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 when `idx_probe_ok` and dynamic barrier checks pass; promotes `desc_snap_q`, locks slot, asserts `idx_busy_o <= 1`, and pulses `job_init_valid`. |
| `idx_start` | Input | [`idx_start_t`](#ctrl-types) (`9` bits) | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Sampled on `idx_start_valid == 1'b1` (`{wid:3, slot:4, dest:1, parity:1}`). |
| `idx_probe_abort` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 rejection (`!idx_probe_ok` or barrier mismatch); discards `desc_snap_q` and returns `ST_PROBE_WAIT -> ST_IDLE`. |
| `idx_busy_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level set on `idx_start_valid` and cleared on the final export ACK edge `e_ack` so the next probe may start at `e_ack + 1`. |
| `idx_drained_o` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Level asserted when `ST_IDLE`, `!idx_busy_o`, zero pending SMEM/arrival/fetch offers, and all four peer `*_drained_i` inputs are high. |
| `idx_arrive_valid` | Output | `1` bit | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | `1`-cycle non-stalling pulse (`ST_PUBLISH && idx_smem_wr_ack_valid` at `e_ack = g + 1`, zero ready); delivers `ARRIVE(1)`, `0` bytes, and clears slot lock. |
| `idx_arrive_slot` | Output | `4` bits | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Registered `active_slot_q` (`0..15`) driven alongside `idx_arrive_valid`. |
| `idx_smem_rd_req` | Output (`valid`/`ready`) | `row` (`9` bits) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` SMEM read request (`row = 9'd511`, `0xff80`) valid starting `e_probe + 1` until `idx_smem_rd_req.fire` (`g_desc`). |
| `idx_smem_rd_rsp` | Input | `idx_smem_rd_rsp_valid` (`1` bit), `data` (`1,024` bits) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#smem-types) | Non-stalling registered descriptor line return at `g_desc + 1`; captures `desc_snap_q <= data` (`bank 0` in `[31:0]`..`bank 31` in `[1023:992]`). |
| `idx_smem_wr` | Output (`valid`/`ready`) | [`idx_smem_wr_req_t`](#ctrl-types) (`1,033` bits: `{row:9, data:1024}`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` export row store (`row = 9'd448 + {4'd0, dest_q, row_idx_q[3:0]}`, `data = out_row_buf_q`); held stable until `idx_smem_wr.fire` (`g`). |
| `idx_smem_wr_ack_valid` | Input | `1` bit | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Registered `1`-cycle commit ACK at `g + 1` after `idx_smem_wr.fire` at `g`; advances row or pulses `idx_arrive_valid` on final `e_ack`. |
| `job_init_valid` | Output | `1` bit | [fetch](openbpu4_idx_fetch.md#fetch-ports), [issue](openbpu4_idx_issue.md#issue-ports), [reduce](openbpu4_idx_reduce.md#reduce-ports), [select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse coinciding with `idx_start_valid` (`!abort_i && !idx_err_valid_o`); initializes peer state and latches `job_cfg`. |
| `job_cfg` | Output | [`idx_job_cfg_t`](#ctrl-types) (`351` bits) | [fetch](openbpu4_idx_fetch.md#fetch-ports), [issue](openbpu4_idx_issue.md#issue-ports), [reduce](openbpu4_idx_reduce.md#reduce-ports), [select](openbpu4_idx_select.md#select-ports) | Derived from `desc_snap_q` (`{mode:2, rows:6, last_chunk:5, forced_block:12, total_groups:16, live_keys_j:20, 5×58b lines}`); valid on `job_init_valid` and held stable across the job. |
| `grp_fetch_req` | Output (`valid`/`ready`) | [`idx_grp_req_t`](#ctrl-types) (`22` bits: `{group:16, slot:1, live:5}`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Transfer on `grp_fetch_req.fire`; requests group `0` (`slot 0`) on `ST_SETUP -> ST_FILL` and `group + 1` (`~slot`) when `group` starts in `ST_SCAN`. |
| `setup_ready_i` | Input | `1` bit | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered level asserted after all Q value, Q scale, and CSA weight setup lines have landed in Operand SRAM. |
| `slot_ready_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered per-slot Key readiness (`slot 0`, `slot 1`); asserted when all `17` (`16` in E14) Key lines have landed. |
| `slot_busy_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered per-slot busy flags (`slot 0`, `slot 1`); set on `grp_fetch_req.fire` and cleared by `slot_release` on `grp_exec_done_i` (`e`), first reusable at `e + 1`. |
| `fetch_drained_i` | Input | `1` bit | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered-state level asserted when Setup cursor, held L2 offer, all `4` tags, and both Key slots are idle. |
| `grp_exec_start` | Output | `1` bit | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports), [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | `1`-cycle pulse starting group `grp_exec_cfg` execution (`ST_FILL -> ST_SCAN` for group `0`, or next ready group in `ST_SCAN`). |
| `grp_exec_cfg` | Output | [`idx_grp_req_t`](#ctrl-types) (`22` bits) | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports), [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Sampled on `grp_exec_start` (`{group:16, slot:1, live:5}`). |
| `grp_exec_done_i` | Input | `1` bit | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | `1`-cycle pulse on edge `e` indicating active group completion (`rel 14 + 32*G` for MSA/E14 so `grp_exec_start` on `e + 1 = rel 15 + 32*G` yields exact `T_M = 16 + 32*G` cadence; `t_last + 119` for CSA, two edges of margin in the start-to-start budget when unstalled). |
| `msa_bank_ready_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Registered `msa_bank_free_o[1:0]`; bit `group[3]` must be `1` before starting an MSA/E14 **block-start** group (`group[2:0] == 3'd0`) into `max_bank[group[3]]`; groups `1..7` of the same block continue using the already-locked active bank. |
| `issue_num_fault_i` | Input | [`idx_num_fault_t`](#ctrl-types) (`26` bits) | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports) | Detection pulse `{valid:1, group:16, lane:6, field:3}` (`field in {0, 1, 2}`); sampled independently of `abort_i`. |
| `reduce_num_fault_i` | Input | [`idx_num_fault_t`](#ctrl-types) (`26` bits) | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Detection pulse `{valid:1, group:16, lane:6, field:3}` (`field in {3, 4}`); sampled independently of `abort_i`. |
| `issue_drained_i` | Input | `1` bit | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports) | Level asserted when `openbpu4_idx_issue` holds no active group, SRAM read in flight, or pending dot beat. |
| `reduce_drained_i` | Input | `1` bit | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Level asserted when `openbpu4_idx_reduce` holds no active group, FP pipeline traffic, rank stream, or frozen `max_bank`. |
| `csa_rsv_valid` | Output | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Pre-group CSA rank reservation offer (`mode == 1`); held stable with `csa_rsv_payload` until `csa_rsv.fire` (`csa_rsv_valid && csa_rsv_ready`). |
| `csa_rsv_ready` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Pre-edge Rank SRAM capacity level independent of `csa_rsv_valid`; gates CSA group start alongside `slot_ready_i`. |
| `csa_rsv_payload` | Output | [`idx_csa_rsv_t`](#ctrl-types) (`37` bits: `{base_id:32, count:5}`) | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Driven from candidate group state (`base_id = 16 * group`, `count = live` in `1..16`); held stable while `csa_rsv_valid && !csa_rsv_ready`. |
| `select_drained_i` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Level asserted when MSA updates, CSA Rank SRAM regions/merges, and export streamer are all idle; gates `ST_FINISH -> ST_EXPORT_BUILD`. |
| `exp_row_start` | Output | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse on entering `ST_EXPORT_BUILD` for row `row_idx_q` (`!exp_started_q`). |
| `exp_row_idx` | Output | `4` bits | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Registered `row_idx_q` (`0..15`), held stable from `exp_row_start` through `exp_row_done_i`. |
| `exp_word_valid` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Non-stalling word write enable (`32` cycles per row) from `openbpu4_idx_select` during `ST_EXPORT_BUILD`. |
| `exp_word_idx` | Input | `5` bits | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Word offset `0..31` within `out_row_buf_q`, valid alongside `exp_word_valid`. |
| `exp_word_data` | Input | `32` bits | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Little-endian ID, `32'hffff_ffff` padding, or E14 FP32 maximum written to `out_row_buf_q[32*exp_word_idx +: 32]`. |
| `exp_row_done_i` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse on the final word (`exp_word_idx == 5'd31`) completing row assembly; transitions `ST_EXPORT_BUILD -> ST_EXPORT_WR`. |
| `idx_err_valid_o` | Output | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Combinational `1`-cycle trigger (`!err_latched_q && (issue_num_fault_i.valid \|\| reduce_num_fault_i.valid)`) raising `ERR_IDX_DATA = 4'd8` independently of `abort_i`. |
| `idx_fault_info_o` | Output | [`idx_fault_info_t`](#ctrl-types) (`57` bits: `{cookie:32, group:16, lane:6, field:3}`) | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Latched outside core `rst_n` on first `idx_err_valid_o` (bypassed on detection edge, then held in `idx_fault_info_q`); cleared only on `!platform_rst_n \|\| launch_clear_i`. |
| `idx_ctrl_perf_o` | Output | [`idx_ctrl_perf_t`](#ctrl-types) (`640` bits) | [openbpu4_idx_top](openbpu4_idx_top.md#storage-and-counters) | Ten 64-bit CTA counters. Sample before `cta_clear` and reset on `!rst_n` or `cta_clear`. |
| `ctrl_stall_mask_o` | Output | `4` bits | `openbpu4_idx_top` | Same-edge `{waiting_for_fetch, waiting_for_sink, smem_grant, no_slot}` indications for stall attribution. |

```mermaid
flowchart LR
    IDLE["ST_IDLE (idx_busy_o = 0)"] -->|"idx_probe_req (Visit 1)"| PRD["ST_PROBE_RD (SMEM row 511 rd)"]
    PRD -->|"idx_smem_rd_rsp_valid (g_desc + 1)"| PCHK["ST_PROBE_CHK (header + 5x 65b planes)"]
    PCHK -->|"step == 5"| PWT["ST_PROBE_WAIT (hold probe_done / ok)"]
    PWT -->|"idx_probe_abort (Visit 2 reject)"| IDLE
    PWT -->|"idx_start_valid (J == 0 bypass)"| EBLD["ST_EXPORT_BUILD (32w -> out_row_buf_q)"]
    PWT -->|"idx_start_valid (J > 0)"| SETUP["ST_SETUP (wait setup_ready_i)"]
    SETUP -->|"grp_fetch_req.fire (g=0, s=0)"| FILL["ST_FILL (wait slot 0 ready & sink)"]
    FILL -->|"grp_exec_start (g=0) + fetch (g=1, s=1)"| SCAN["ST_SCAN (ping-pong fetch / exec)"]
    SCAN -->|"grp_exec_done_i (last group)"| FIN["ST_FINISH (wait all *_drained_i)"]
    FIN -->|"all drained"| EBLD
    EBLD -->|"exp_row_done_i"| EWR["ST_EXPORT_WR (SMEM row 448 + dest*16 + r)"]
    EWR -->|"non-final ACK (g + 1)"| EBLD
    EWR -->|"final row grant (g)"| PUB["ST_PUBLISH (wait final ACK)"]
    PUB -->|"idx_smem_wr_ack_valid (e_ack = g + 1) -> idx_arrive_valid"| IDLE
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`), `ENABLE_IDX = 1` (single unified hierarchy with zero `#ifdef` forks), `DDR_BASE = 64'h0000_0001_0000_0000`, `DESC_ROW = 9'd511` (`0xff80`), and `EXPORT_BASE_ROW = 9'd448` (`0xe000`). Clocking, synchronous active-low reset, `fire = valid && ready` pre-edge handshakes, high-to-low struct packing, and `e -> e + 1` resource release follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="ctrl-types"></a>

### Packed controller interface and telemetry types

All packed structs order fields strictly **high to low (`MSB..LSB`)**:

| Type | Packed fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `idx_start_t` | `wid` (`[8:6]`), `slot` (`[5:2]`), `dest` (`[1]`), `parity` (`[0]`) | `3, 4, 1, 1` | `9` |
| `idx_smem_wr_req_t` | `row` (`[1032:1024]`), `data` (`[1023:0]`) | `9, 1,024` | `1,033` |
| `idx_job_cfg_t` | `mode` (`[350:349]`), `rows` (`[348:343]`), `last_chunk` (`[342:338]`), `forced_block` (`[337:326]`), `total_groups` (`[325:310]`), `live_keys_j` (`[309:290]`), `qval_line` (`[289:232]`), `qscale_line` (`[231:174]`), `weight_line` (`[173:116]`), `kval_line` (`[115:58]`), `kscale_line` (`[57:0]`) | `2, 6, 5, 12, 16, 20, 58, 58, 58, 58, 58` | `351` |
| `idx_grp_req_t` | `group` (`[21:6]`), `slot` (`[5]`), `live` (`[4:0]`) | `16, 1, 5` | `22` |
| `idx_num_fault_t` | `valid` (`[25]`), `group` (`[24:9]`), `lane` (`[8:3]`), `field` (`[2:0]`) | `1, 16, 6, 3` | `26` |
| `idx_csa_rsv_t` | `base_id` (`[36:5]`), `count` (`[4:0]`) | `32, 5` | `37` |
| `idx_fault_info_t` | `cookie` (`[56:25]`), `group` (`[24:9]`), `lane` (`[8:3]`), `field` (`[2:0]`) | `32, 16, 6, 3` | `57` |
| `idx_ctrl_perf_t` | `idx_accept_cnt` (`[639:576]`), `idx_reject_cnt` (`[575:512]`), `idx_groups_cnt` (`[511:448]`), `idx_smem_rd_cnt` (`[447:384]`), `idx_smem_wr_cnt` (`[383:320]`), `idx_smem_ack_cnt` (`[319:256]`), `idx_arrive_cnt` (`[255:192]`), `stall_setup_fetch_cycles` (`[191:128]`), `stall_sink_cycles` (`[127:64]`), `stall_smem_grant_cycles` (`[63:0]`) | `10 × 64` | `640` |

Count only on `rst_n && !abort_i && !cta_clear`. Increment the first seven fields on `idx_start_valid`, `idx_probe_abort`, `grp_exec_start`, `idx_smem_rd_req.fire`, `idx_smem_wr.fire`, `idx_smem_wr_ack_valid` and `idx_arrive_valid`, respectively. The router sends Step 1 rejections separately to `openbpu4_idx_top`. Never reset CTA counts at job admission.

Drive `ctrl_stall_mask_o` from the same pre-edge conditions. Its first three fields increment the corresponding local stall counters. All four bits are zero on cancelled edges.

- `waiting_for_fetch` covers `ST_SETUP` without `setup_ready_i`, `ST_FILL` without `slot_ready_i[0]`, or `ST_SCAN` with no active group and no ready successor slot.
- `waiting_for_sink` covers a candidate ready to start except for CSA rank capacity or a required MSA block-start bank, and `ST_FINISH` edges waiting for reducer or selector drain.
- `smem_grant` indicates a held descriptor read or export write without a grant.
- `no_slot` indicates a pending group fetch blocked by an occupied Key slot, or a ready successor waiting for its own successor's Key slot under condition 3 of `ST_SCAN`. This bit carries no information about software readers of result slots.

<a id="descriptor-format"></a>

### Sole `1,024`-bit descriptor snapshot lifecycle and derived `idx_job_cfg_t`

`openbpu4_idx_ctrl` maintains **only one** `1,024`-bit (`128 B`) descriptor flip-flop array `desc_snap_q[1023:0]` shared cleanly between `Probe` and the active job:

- **Why single-snapshot sharing is hazard-free:** `openbpu4_cmd_router` guarantees at most one active probe and initiates `idx_probe_req` only when `openbpu4_idx_ctrl` is in `ST_IDLE` (`!idx_busy_o`). Throughout `ST_PROBE_RD`, `ST_PROBE_CHK`, and `ST_PROBE_WAIT`, `desc_snap_q` holds the provisional descriptor under validation while no job runs. On Visit 2 `idx_start_valid`, `desc_snap_q` promotes in place to the active job (`idx_busy_o <= 1'b1`) and remains immutable (including `desc_snap_q.cookie`) through `ST_PUBLISH` final ACK `e_ack` because `idx_busy_o == 1'b1` blocks any younger `idx_probe_req` until `e_ack + 1`. On Visit 2 `idx_probe_abort`, leaving `ST_PROBE_WAIT -> ST_IDLE` discards the provisional snapshot with zero downstream effect.

#### `128 B` SMEM descriptor layout (`[0xff80, 0x10000)`, SMEM row `511`)

Little-endian ascending bytes occupy ascending bit slices in `desc_snap_q[1023:0]`:

| Byte offset | Bits (`desc_snap_q`) | Width (bits) | Type | Field | Architectural definition |
| ---: | --- | ---: | --- | --- | --- |
| `0..1` | `[15:0]` | `16` | `u16` | `version` | Descriptor ABI version; must equal `16'd1`. |
| `2` | `[23:16]` | `8` | `u8` | `mode` | `0 = MSA`, `1 = CSA`, `2 = E14 diagnostic MSA`, `>= 3` illegal. |
| `3` | `[31:24]` | `8` | `u8` | `rows` | Job query row count (`1..32` for MSA; `1` for CSA and E14). |
| `4..7` | `[63:32]` | `32` | `u32` | `q0` | First original query position (`q0 + rows <= 524,288`; `383` for E14). |
| `8..11` | `[95:64]` | `32` | `u32` | `C` | CSA compressed Key capacity (`0..131,072` for CSA; `0` for MSA and E14). |
| `12..15` | `[127:96]` | `32` | `u32` | `cookie` | Software trace ID echoed only into `idx_fault_info_q` on numeric fault. |
| `16..23` | `[191:128]` | `64` | `u64` | `qval` | Physical DDR byte base of query values plane (`0` if `J == 0`). |
| `24..31` | `[255:192]` | `64` | `u64` | `qscale` | Physical DDR byte base of query scales (`0` if E14 or `J == 0`). |
| `32..39` | `[319:256]` | `64` | `u64` | `weight` | Physical DDR byte base of CSA head weights (`0` if MSA/E14 or `J == 0`). |
| `40..47` | `[383:320]` | `64` | `u64` | `kval` | Physical DDR byte base of index Key values (`0` if `J == 0`). |
| `48..55` | `[447:384]` | `64` | `u64` | `kscale` | Physical DDR byte base of index Key scales (`0` if E14 or `J == 0`). |
| `56..127` | `[1023:448]` | `576` | `bytes[71:0]` | `reserved` | Must equal `576'd0` (`72` zero bytes). |

#### Derived job parameters (`idx_job_cfg_t`, `351` bits)

From a validated `desc_snap_q` (`mode <= 2`), `openbpu4_idx_ctrl` derives:

- **Query vector count `U` (`7` bits, `1..64`):** `U = (mode == 2'd0) ? {1'b0, rows[5:0]} : ((mode == 2'd1) ? 7'd64 : 7'd1)`. The six-bit `job_cfg.rows` always carries the validated descriptor row count. For CSA it is `1` and the mode selects `64` query heads.
- **Live Key count `J` (`live_keys_j`, `20` bits, `0..524,160`):**
  - `MSA` (`mode == 2'd0`): `J = {q0[18:7], 7'd0}` (`128 * floor(q0 / 128)`).
  - `CSA` (`mode == 2'd1`): compute `q_avail_33 = ({1'b0, q0} + 33'd1) >> 2` (`floor((q0 + 1) / 4)`); `J = ({1'b0, C} <= q_avail_33) ? C[19:0] : q_avail_33[19:0]` (`min(C, floor((q0 + 1) / 4))`, `<= 131,072`).
  - `E14` (`mode == 2'd2`): `J = 20'd384`.
- **`last_chunk` (`5` bits, `0..31`):** `5'((U - 7'd1) >> $clog2(DOT_P))` (`ceil(U / DOT_P) - 1`; `0..7` MSA / `15` CSA / `0` E14 for `DOT_P = 4`, and `0..15` MSA / `31` CSA / `0` E14 for `DOT_P = 2`).
- **`forced_block` (`12` bits, `0..4,095`):** `(mode == 2'd1) ? 12'd0 : q0[18:7]` (`floor(q0 / 128)`; `12'd2` for E14 since `q0 == 383`).
- **`total_groups` (`16` bits, `0..32,760`):** `16'(({1'b0, J} + 21'd15) >> 4)` (`ceil(J / 16)`; `0` when `J == 0`).
- **Physical line bases (`58` bits each):** `qval_line = qval[63:6]`, `qscale_line = qscale[63:6]`, `weight_line = weight[63:6]`, `kval_line = kval[63:6]`, `kscale_line = kscale[63:6]` (each `58'd0` when unused or `J == 0`; `rows` in `idx_job_cfg_t` carries `desc_snap_q.rows[5:0]`).

<a id="probe-validation"></a>

### Two-visit probe handshake and sequential `33`/`65`-bit plane-by-plane validator

1. **Router Visit 1 (`idx_probe_req` on edge `e_probe` -> `ST_PROBE_RD`):**
   - Upon `idx_probe_req` in `ST_IDLE`, transition `ST_IDLE -> ST_PROBE_RD`, clear `probe_done_q`, `probe_ok_q`, `probe_rd_sent_q`, and `probe_chk_step_q`.
   - Drive `idx_smem_rd_req_valid = (state_q == ST_PROBE_RD) && !probe_rd_sent_q && !abort_i && !idx_err_valid_o` with `row = 9'd511` (`0xff80`) starting on **`e_probe + 1`** (**never combinationally on `e_probe`**).
   - Hold `idx_smem_rd_req_valid` and `row = 9'd511` unchanged until `idx_smem_rd_req.fire` on grant edge `g_desc` (`TC_RD` or same-row `DXA_WR` may stall the grant per [SMEM arbitration](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration)).
   - On `g_desc`, set `probe_rd_sent_q <= 1'b1` (deasserting `idx_smem_rd_req_valid` at `g_desc + 1`). On **`g_desc + 1`**, `idx_smem_rd_rsp_valid == 1'b1` arrives non-stalling; latch `desc_snap_q <= idx_smem_rd_rsp_data`, initialize `probe_chk_step_q <= 3'd0`, `probe_acc_ok_q <= 1'b1`, and transition `ST_PROBE_RD -> ST_PROBE_CHK`.

2. **Sequential multi-cycle validator (`ST_PROBE_CHK`, `6` fixed cycles):**
   - **Step `0` (`probe_chk_step_q == 3'd0`, header & scalar bounds):** Evaluate and latch `probe_acc_ok_q <= hdr_ok`, requiring all seven conditions:
     1. `version == 16'd1`
     2. `mode <= 8'd2`
     3. `rows` bounds: `(mode == 8'd0) ? (rows >= 8'd1 && rows <= 8'd32) : (rows == 8'd1)`
     4. `C` bounds: `(mode == 8'd1) ? (C <= 32'd131072) : (C == 32'd0)`
     5. **`33`-bit overflow-free `q0 + rows` bound:** `{1'b0, q0} + {25'd0, rows} <= 33'd524288`
     6. **Mode-specific `q0` constraint:**
        - `MSA` (`mode == 8'd0`): `{1'b0, q0[6:0]} + {1'b0, rows} <= 8'd128` (guarantees `q0` and `q0 + rows - 1` occupy the same `128`-token block `floor(q / 128)`)
        - `E14` (`mode == 8'd2`): `q0 == 32'd383`
     7. **Reserved zero check:** `desc_snap_q[1023:448] == 576'd0` (bytes `56..127 == 0`).
     Advance `probe_chk_step_q <= 3'd1` and latch derived `J` (`probe_j_q`).

   - **Steps `1..5` (`probe_chk_step_q == 3'd1 .. 3'd5`, 5-cycle plane-by-plane `65`-bit check):**
     Each cycle selects one plane via a single shared `65`-bit adder and `65`-bit end-exclusive comparator (`ddr_end_65 = 65'h0000_0001_0000_0000 + {1'b0, ddr_bytes_i}`):

     | `probe_chk_step_q` | Plane | Descriptor slice | Used when `J > 0` | `span_65` (bytes) when used |
     | ---: | --- | --- | --- | --- |
     | `1` | `qval` | `desc_snap_q[191:128]` | `mode in {0, 1, 2}` | `MSA`: `64 * up(U, 8)`; `CSA`: `65'd4096`; `E14`: `65'd512` |
     | `2` | `qscale` | `desc_snap_q[255:192]` | `mode in {0, 1}` (`E14` unused) | `MSA`: `4 * up(U, 16)`; `CSA`: `65'd256` |
     | `3` | `weight` | `desc_snap_q[319:256]` | `mode == 1` (`CSA` only) | `CSA`: `65'd256` |
     | `4` | `kval` | `desc_snap_q[383:320]` | `mode in {0, 1, 2}` | `MSA`/`CSA`: `64 * up(J, 32)`; `E14`: `65'd24576` (`64 * 384`) |
     | `5` | `kscale` | `desc_snap_q[447:384]` | `mode in {0, 1}` (`E14` unused) | `MSA`/`CSA`: `4 * up(J, 16)` |

     Where `up(n, a) = a * ceil(n / a)` (`((n + a - 1) >> log2(a)) << log2(a)` in widened bits). Notice `kval` validates `up(J, 32)` even when the final group has `live < 16` (`J mod 32 != 0`), covering the full `2,048 B` aligned `32`-Key packing stride.
     - **If `J == 0` OR `!used`:** require `base == 64'd0` (so `J == 0` requires **all five** bases `== 64'd0`; unused planes `qscale` in E14, `weight` in MSA/E14, and `kscale` in E14 must be `64'd0`).
     - **Otherwise (`J > 0 && used`):** require all three conditions using `65`-bit arithmetic without wrap:
       1. `base[5:0] == 6'd0` (`64 B` aligned),
       2. `base >= 64'h0000_0001_0000_0000` (`DDR_BASE`),
       3. `{1'b0, base} + span_65 <= ddr_end_65` (end-exclusive equality `end_65 == ddr_end_65` is **legal**).
     Accumulate `probe_acc_ok_q <= probe_acc_ok_q && plane_ok` across steps `1..5`. On step `5`, transition `ST_PROBE_CHK -> ST_PROBE_WAIT`, asserting `probe_done_q <= 1'b1` and `probe_ok_q <= probe_acc_ok_q && plane_ok`.

3. **Router Visit 2 (`ST_PROBE_WAIT`):**
   - Hold `{idx_probe_done, idx_probe_ok}` (`= {probe_done_q, probe_ok_q}`) completely stable until the probe warp wins main arbitration again (`openbpu4_cmd_router` rechecks `idx_probe_ok && idx_claimable_i[slot] && (bar_parity_i[slot] == parity)` against pre-edge barrier state):
     - **`idx_start_valid` (`idx_probe_ok == 1` and barrier checks pass):** Promote `desc_snap_q` in place to the active job, set `idx_busy_q <= 1'b1`, latch `{active_wid_q, active_slot_q, dest_q, expected_parity_q} <= idx_start`, broadcast derived `job_cfg` alongside `job_init_valid = 1'b1`, clear `probe_done_q`/`probe_ok_q`, compute `exp_last_row_q`, and enter `ST_EXPORT_BUILD` (`J == 0`) or `ST_SETUP` (`J > 0`).
     - **`idx_probe_abort` (`idx_probe_ok == 0` or barrier check fails):** Clear `probe_done_q <= 1'b0`, `probe_ok_q <= 1'b0`, discard `desc_snap_q` by returning `ST_PROBE_WAIT -> ST_IDLE`, keep `idx_busy_o == 0`, and produce zero L2 reads, zero SMEM writes, zero `job_init_valid`, and zero barrier mutations.

<a id="job-fsm"></a>

### Job orchestration FSM (`ST_IDLE .. ST_PUBLISH`)

`openbpu4_idx_ctrl` implements an `11`-state synchronous FSM (`ST_IDLE`, `ST_PROBE_RD`, `ST_PROBE_CHK`, `ST_PROBE_WAIT`, `ST_SETUP`, `ST_FILL`, `ST_SCAN`, `ST_FINISH`, `ST_EXPORT_BUILD`, `ST_EXPORT_WR`, `ST_PUBLISH`):

1. **`J == 0` empty-history bypass (`ST_PROBE_WAIT -> ST_EXPORT_BUILD` on `idx_start_valid`):**
   - When `idx_start_valid` promotes a validated job with `live_keys_j == 20'd0` (`total_groups == 16'd0`, meaning the job FSM transitions from idle ownership directly to export without scanning), `openbpu4_idx_ctrl` pulses `job_init_valid = 1'b1` (initializing empty lengths in `openbpu4_idx_select`; `openbpu4_idx_fetch` remains idle and drained) and jumps directly **`ST_PROBE_WAIT -> ST_EXPORT_BUILD`**, initializing `row_idx_q <= 4'd0`, `exp_started_q <= 1'b0`, `exp_word_mask_q <= 32'd0`, and `wr_granted_q <= 1'b0`. Zero L2 reads (`idx_rd_req`) and zero `K64` dot beats occur (`MSA` exports `forced_block = 0` + padding per row; `CSA` exports `512` `32'hffff_ffff` padding words).
2. **`ST_SETUP -> ST_FILL` (`J > 0`):**
   - Wait in `ST_SETUP` until `setup_ready_i == 1'b1` (all Q values, Q scales, and optional CSA weights resident in Operand SRAM words `0..71`).
   - Drive `grp_fetch_req_valid = (state_q == ST_SETUP) && setup_ready_i && !abort_i && !idx_err_valid_o` with `grp_fetch_req_payload = {group: 16'd0, slot: 1'b0, live: live(0)}` (`live(g) = (J - 16*g >= 16) ? 5'd16 : 5'(J - 16*g)`).
   - On `grp_fetch_req.fire`, latch `cand_group_q <= 16'd0`, `cand_slot_q <= 1'b0`, `exec_active_q <= 1'b0`, `fetch_req_pending_q <= 1'b0`, and transition **`ST_SETUP -> ST_FILL`**.
3. **`ST_FILL -> ST_SCAN`:**
   - Wait in `ST_FILL` for group `0` (`slot 0`):
     - Require `slot_ready_i[0] && issue_drained_i`.
     - If `mode == 2'd1` (`CSA`): assert `csa_rsv_valid = 1'b1` with `csa_rsv_payload = {base_id: 32'd0, count: live(0)}` once both conditions hold (holding stable until `csa_rsv_ready == 1'b1`), and proceed on `csa_rsv.fire`;
     - If `mode inside {2'd0, 2'd2}` (`MSA`/`E14`): require `msa_bank_ready_i[0] == 1'b1` (`max_bank[0]` free).
   - On that start edge:
     - Pulse `grp_exec_start = 1'b1` with `grp_exec_cfg = {group: 16'd0, slot: 1'b0, live: live(0)}`.
     - Register `exec_group_q <= 16'd0`, `exec_slot_q <= 1'b0`, `exec_active_q <= 1'b1`.
     - If `total_groups > 16'd1`: immediately offer `grp_fetch_req` for `{group: 16'd1, slot: 1'b1, live: live(1)}` (if `!grp_fetch_req_ready`, latch into `fetch_req_pending_q` and hold `grp_fetch_req_valid` until `grp_fetch_req.fire`).
     - Transition **`ST_FILL -> ST_SCAN`**.
4. **`ST_SCAN` (double-buffered fetch/execute overlap):**
   - **Active group retirement (`exec_active_q == 1'b1`):** Wait for `grp_exec_done_i` on edge `e`. On edge `e`:
     - `openbpu4_idx_reduce` pulses `slot_release` for `exec_slot_q`, clearing `slot_busy_i[exec_slot_q]` and `slot_ready_i[exec_slot_q]` in `openbpu4_idx_fetch` so **`exec_slot_q` is first reusable on `e + 1`**.
     - Clear `exec_active_q <= 1'b0`.
     - If `exec_group_q + 16'd1 == total_groups`, transition **`ST_SCAN -> ST_FINISH`** on edge `e`.
   - **Next group start (`!exec_active_q`, `next_grp = exec_group_q + 16'd1 < total_groups`, `next_slot = ~exec_slot_q`):**
     - Require ALL four pre-edge conditions:
       1. `!exec_active_q && issue_drained_i` (the prior group retired at `e`, so the earliest next start is `e + 1`),
       2. `slot_ready_i[next_slot] == 1'b1` (prefetched Keys in `~slot` complete),
       3. `!(next_grp + 16'd1 < total_groups) || (!slot_busy_i[exec_slot_q] && !fetch_req_pending_q)` (when `group + 2 < total_groups`, alternate slot `slot` must already report `!slot_busy_i[slot]`, guaranteed from `e + 1` onward after `slot_release` on `e`),
       4. Sink readiness: in `CSA`, assert `csa_rsv_valid = 1'b1` (`{base_id: {12'd0, next_grp, 4'd0}, count: live(next_grp)}`) once (1)–(3) hold and proceed on `csa_rsv_ready == 1'b1`; in `MSA`/`E14`, require `(next_grp[2:0] != 3'd0) || msa_bank_ready_i[next_grp[3]] == 1'b1` (only block-start groups with `group[2:0] == 3'd0` acquire a free `max_bank`; groups `1..7` proceed into the already-locked bank). For MSA/E14 with a ready successor and no stalls, `grp_exec_done_i` and `slot_release` pulse on `rel 14 + 32*G`. `openbpu4_idx_ctrl` sees `!exec_active_q`, `issue_drained_i`, `!slot_busy_i[exec_slot_q]`, and `(next_grp[2:0] != 3'd0) || msa_bank_ready_i[next_grp[3]]` on the single handoff edge `rel 15 + 32*G` and pulses the next `grp_exec_start` on `rel 15 + 32*G` (`16 + 32*G` exact start-to-start MSA group cadence).
     - On that start edge (`>= e + 1`):
       - Pulse `grp_exec_start = 1'b1` with `grp_exec_cfg = {group: next_grp, slot: next_slot, live: live(next_grp)}`.
       - Update `exec_group_q <= next_grp`, `exec_slot_q <= next_slot`, `exec_active_q <= 1'b1`.
       - If `next_grp + 16'd1 < total_groups` (`group + 2 < total_groups`): immediately issue `grp_fetch_req` for `{group: next_grp + 16'd1, slot: ~next_slot, live: live(next_grp + 1)}` (holding in `fetch_req_pending_q` if `!grp_fetch_req_ready`).
   - **CSA spacing.** From `grp_exec_start` at `s`, relative edge 0 is `s + 1`. The last high fire is `s + 10 + 32*G`, then `t_last` is six edges later. Retire on `t_last + 119` and start a ready successor one edge later. With no stalls this gives `136 + 32*G` edges between starts (648 Sim, 1,160 FPGA). The model budgets `138 + 32*G` without inserting two idle cycles.
5. **`ST_FINISH -> ST_EXPORT_BUILD`:**
   - Wait in `ST_FINISH` until `fetch_drained_i && issue_drained_i && reduce_drained_i && select_drained_i` (all outstanding L2 tags, dot beats, reductions, MSA block updates, and CSA 16-bin radix merges quiescent in Winner SRAM `W`).
   - Transition **`ST_FINISH -> ST_EXPORT_BUILD`** with `row_idx_q <= 4'd0`, `exp_started_q <= 1'b0`, `exp_word_mask_q <= 32'd0`, and `wr_granted_q <= 1'b0`.

<a id="smem-export-ctrl"></a>

### Single-outstanding SMEM export sequencer and `e_ack` publication

- **Single-outstanding SMEM invariant:** `openbpu4_idx_ctrl` never asserts `idx_smem_rd_req_valid` and `idx_smem_wr_valid` together (`!(idx_smem_rd_req_valid && idx_smem_wr_valid)`). Reads occur solely in `ST_PROBE_RD`, writes occur solely in `ST_EXPORT_WR`, and each clears its request valid on `.fire` and awaits its `g + 1` return (`idx_smem_rd_rsp_valid` / `idx_smem_wr_ack_valid`) before issuing another SMEM request.
- **Total export rows (`exp_last_row_q`, zero-based max row index):**
  - `MSA` (`mode == 2'd0`): `ceil(rows / 2)` rows (`1..16`), so `exp_last_row_q = 4'((rows - 6'd1) >> 1)` (`0..15`).
  - `CSA` (`mode == 2'd1`): `16` rows (`2,048 B`), so `exp_last_row_q = 4'd15`.
  - `E14` (`mode == 2'd2`): `1` row (`128 B`), so `exp_last_row_q = 4'd0`.
- **`ST_EXPORT_BUILD` (row assembly into `out_row_buf_q[1023:0]`):**
  - On entering row `row_idx_q` (`!exp_started_q`), pulse `exp_row_start = !exp_started_q && !abort_i && !idx_err_valid_o` with `exp_row_idx = row_idx_q` (`4` bits) and set `exp_started_q <= 1'b1`.
  - On each cycle with `exp_word_valid == 1'b1`, latch `out_row_buf_q[32 * exp_word_idx +: 32] <= exp_word_data` (`word 0` in `[31:0]` .. `word 31` in `[1023:992]`) and set `exp_word_mask_q[exp_word_idx] <= 1'b1`.
  - On `exp_row_done_i == 1'b1` (concurrent with the `32`nd word `exp_word_idx == 5'd31`), capture that word into `out_row_buf_q`, clear `wr_granted_q <= 1'b0`, and transition **`ST_EXPORT_BUILD -> ST_EXPORT_WR`**.
- **`ST_EXPORT_WR` (aligned `128 B` SMEM write and ACK wait):**
  - Drive `idx_smem_wr_valid = (state_q == ST_EXPORT_WR) && !wr_granted_q && !abort_i && !idx_err_valid_o` with `row = 9'd448 + {4'd0, dest_q, row_idx_q[3:0]}` (byte offset `0xe000 + 0x800*dest_q + 128*row_idx_q`) and `data = out_row_buf_q`. Hold valid and payload unchanged through `idx_smem_wr.fire` (`g`).
  - **Non-final row (`row_idx_q != exp_last_row_q`):** On grant `g`, set `wr_granted_q <= 1'b1`. On `idx_smem_wr_ack_valid` at `g + 1`, increment `row_idx_q <= row_idx_q + 4'd1`, clear `wr_granted_q`, `exp_started_q`, and `exp_word_mask_q`, and return **`ST_EXPORT_WR -> ST_EXPORT_BUILD`**. Under immediate grant (`TC_RD` idle or distinct row and `DXA_WR` not granting), each row completes in **`36` cycles** (`32` word slots + `2` pipeline/drain edges + `1` grant + `1` ACK).
  - **Final row (`row_idx_q == exp_last_row_q`):** On grant `g`, transition **`ST_EXPORT_WR -> ST_PUBLISH`** (**never assert `idx_arrive_valid` on `g`**).
- **`ST_PUBLISH` (barrier arrival on `e_ack = g + 1`):**
  - `idx_smem_wr_valid` stays `0`. On `idx_smem_wr_ack_valid` at **`e_ack = g + 1`**:
    - Pulse **`idx_arrive_valid = 1'b1`** (gated by `!abort_i && !idx_err_valid_o`) alongside **`idx_arrive_slot = active_slot_q`** (`4` bits) into [openbpu4_barrier_unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation), subtracting `1` arrival and `0` bytes in that cycle's aggregator, flipping parity, and waking parked waiters.
    - Clear **`idx_busy_q <= 1'b0`** (`idx_busy_o` drops to `0` at `e_ack + 1`) and transition **`ST_PUBLISH -> ST_IDLE`**, allowing the next `idx_probe_req` starting on **`e_ack + 1`**.

<a id="live-fault-latch"></a>

### Live numeric fault combiner and `57`-bit fault latch

1. **Combinational priority combiner (independent of `abort_i`):**
   - `issue_num_fault_i` reports live `Q scale` (`field = 3'd0`), `K scale` (`3'd1`), or `weight` (`3'd2`) faults on [`would_fire`](openbpu4_idx_issue.md#live-fault-checks), the issue decision before abort suppression. This path ignores prefetched L2 replies. `reduce_num_fault_i` reports live `dot` (`3'd3`) or `reduction` (`3'd4`) nonfinite results on capture in `openbpu4_idx_reduce`.
   - Evaluate both channels independently of `abort_i` and abort-driven core reset. A clean candidate drives zero valid. A fault cancels the actual beat transfer on the detection edge. When both `issue_num_fault_i.valid` and `reduce_num_fault_i.valid` assert on the same rising edge, select the minimum `25`-bit unsigned tuple `{group, lane, field}` (`lowest group`, then `lowest lane`, then `lowest field` `0..4`):
     ```systemverilog
     pick_issue     = issue_num_fault_i.valid && (!reduce_num_fault_i.valid ||
                      ({issue_num_fault_i.group, issue_num_fault_i.lane, issue_num_fault_i.field} <=
                       {reduce_num_fault_i.group, reduce_num_fault_i.lane, reduce_num_fault_i.field}));
     win_fault      = pick_issue ? issue_num_fault_i : reduce_num_fault_i;
     idx_err_valid_o = !err_latched_q && (issue_num_fault_i.valid || reduce_num_fault_i.valid);
     ```
2. **First-fault `57`-bit latch outside local core reset:**
   - On the first detection edge (`idx_err_valid_o == 1'b1`), latch `err_latched_q <= 1'b1` and `idx_fault_info_q <= {desc_snap_q[127:96], win_fault.group, win_fault.lane, win_fault.field}` (`57` bits: `{cookie:32, group:16, lane:6, field:3}`).
   - Drive `idx_fault_info_o = idx_err_valid_o ? {desc_snap_q[127:96], win_fault.group, win_fault.lane, win_fault.field} : idx_fault_info_q`. Only the detection edge bypasses the register. The output is zero before the first fault even when an unreset descriptor still contains a prior cookie. The cluster samples this tuple on the winning edge with `ERR_IDX_DATA = 4'd8` and `err_addr = 64'h0000_0000_0800_ff80`.
   - **Reset scoping:** `err_latched_q` and `idx_fault_info_q` reset **ONLY on `!platform_rst_n || launch_clear_i`**. They are **preserved** across core-local `rst_n` (including cluster abort) and across `cta_clear`.
   - **Same-edge action suppression:** Whenever `idx_err_valid_o || abort_i`, combinationally suppress `idx_smem_rd_req_valid`, `idx_smem_wr_valid`, `grp_fetch_req_valid`, `grp_exec_start`, `csa_rsv_valid`, `exp_row_start`, `idx_arrive_valid`, and `job_init_valid` (`0`) on that exact edge while core `rst_n` / abort clears active job state and Cluster L2 finishes in-flight AXI4 traffic.

### Reset, drain, and SVA rules

- **Reset hierarchy:**
  - **`!rst_n`** (core synchronous reset, including cluster abort): clears `state_q <= ST_IDLE`, `probe_done_q`, `probe_ok_q`, `probe_rd_sent_q`, `probe_chk_step_q`, `probe_acc_ok_q`, `idx_busy_q`, `active_*_q`, `exec_active_q`, `exec_group_q`, `exec_slot_q`, `fetch_req_pending_q`, `row_idx_q`, `exp_last_row_q`, `exp_started_q`, `exp_word_mask_q`, and `wr_granted_q` to `0` (`desc_snap_q` and `out_row_buf_q` payloads may stay unreset behind invalid state; `err_latched_q` and `idx_fault_info_q` are **not** reset by `rst_n`).
  - **`!platform_rst_n || launch_clear_i`** synchronously clears `err_latched_q <= 1'b0` and `idx_fault_info_q <= 57'd0`. The cluster resets run totals on these same events.
  - **`cta_clear`**: asserts only when `idx_drained_o == 1'b1`; clears live CTA state after capture and preserves `err_latched_q` and `idx_fault_info_q`.
- **`idx_drained_o` definition:**
  ```systemverilog
  idx_drained_o = (state_q == ST_IDLE) && !idx_busy_q && !probe_done_q &&
                  !fetch_req_pending_q && !idx_smem_rd_req_valid &&
                  !idx_smem_wr_valid && !idx_arrive_valid &&
                  fetch_drained_i && issue_drained_i &&
                  reduce_drained_i && select_drained_i;
  ```
- **Rising-edge assertions.** Cancel normal transfer and progress obligations when reset or abort intervenes. Check fault detection, suppression and metadata in rules 9 and 11 even on the edge where abort drives `rst_n` low.
  1. `idx_probe_req |-> (state_q == ST_IDLE) && !idx_busy_o` and `idx_busy_o |-> !(state_q inside {ST_PROBE_RD, ST_PROBE_CHK, ST_PROBE_WAIT})`.
  2. `(state_q == ST_IDLE) && idx_probe_req |-> !idx_smem_rd_req_valid`, and `idx_smem_rd_req_valid |-> (state_q == ST_PROBE_RD) && !probe_rd_sent_q && (idx_smem_rd_req_row == 9'd511)`.
  3. `idx_probe_done && !(idx_start_valid || idx_probe_abort) |=> idx_probe_done && $stable(idx_probe_ok)`.
  4. `!(idx_smem_rd_req_valid && idx_smem_wr_valid)`, `idx_smem_wr_valid |-> (state_q == ST_EXPORT_WR) && !wr_granted_q`, and stalled SMEM valid/payload remain `$stable` until `.fire` (or `!rst_n || abort_i || idx_err_valid_o`).
  5. `(state_q == ST_EXPORT_WR) && idx_smem_wr.fire |-> !idx_arrive_valid`; `(state_q == ST_PUBLISH) && idx_smem_wr_ack_valid && !abort_i && !idx_err_valid_o |-> idx_arrive_valid && (idx_arrive_slot == active_slot_q)` and `|=> (state_q == ST_IDLE) && !idx_busy_o`.
  6. `idx_start_valid && (job_cfg.live_keys_j == 20'd0) && !abort_i && !idx_err_valid_o |=> (state_q == ST_EXPORT_BUILD)` with zero `grp_fetch_req_valid`, zero `grp_exec_start`, and zero `csa_rsv_valid`.
  7. `grp_exec_start |-> !exec_active_q && issue_drained_i && slot_ready_i[grp_exec_cfg.slot]` and `(job_cfg.mode == 2'd1) ? (csa_rsv_valid && csa_rsv_ready) : ((grp_exec_cfg.group[2:0] != 3'd0) || msa_bank_ready_i[grp_exec_cfg.group[3]])`.
  8. `(state_q == ST_EXPORT_BUILD) && exp_row_done_i |-> (&(exp_word_mask_q | (exp_word_valid ? (32'd1 << exp_word_idx) : 32'd0)))`.
  9. `idx_err_valid_o |-> !err_latched_q && (issue_num_fault_i.valid || reduce_num_fault_i.valid)`; `(idx_err_valid_o || abort_i) |-> !idx_smem_rd_req_valid && !idx_smem_wr_valid && !grp_fetch_req_valid && !grp_exec_start && !csa_rsv_valid && !exp_row_start && !idx_arrive_valid && !job_init_valid`; and across core `rst_n` or `cta_clear` (`platform_rst_n && !launch_clear_i`): `err_latched_q |=> err_latched_q && $stable(idx_fault_info_q)`.
  10. `cta_clear |-> idx_drained_o`.
  11. Check fault metadata even under core reset. `launch_clear_i |=> (idx_fault_info_o == '0)`, `!err_latched_q && !idx_err_valid_o |-> (idx_fault_info_o == '0)` after platform initialization, and `idx_err_valid_o |=> err_latched_q && (idx_fault_info_q == $past(idx_fault_info_o))` unless platform reset or a new launch intervenes.

## Submodules

None. `openbpu4_idx_ctrl` is a leaf controller coordinating [openbpu4_idx_fetch](openbpu4_idx_fetch.md), [openbpu4_idx_issue](openbpu4_idx_issue.md), [openbpu4_idx_reduce](openbpu4_idx_reduce.md), [openbpu4_idx_select](openbpu4_idx_select.md), [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md), [openbpu4_barrier_unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md), and [openbpu4_smem_fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md) directly.
