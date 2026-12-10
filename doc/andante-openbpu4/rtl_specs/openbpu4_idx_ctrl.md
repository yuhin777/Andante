# openbpu4_idx_ctrl

## Description

The controller owns one 128 B descriptor snapshot per core. It validates the descriptor, promotes it on admission, sequences double-buffered Key groups and [publishes](#smem-export-ctrl) the result on the final SMEM ACK. A rejected probe never takes the barrier lock. The first [numeric fault](#live-fault-latch) survives core reset. The same implementation serves Sim (`DOT_P = 4`) and FPGA (`DOT_P = 2`). See the [submission ABI](../supported_instructions.md#submit) and [integration contract](openbpu4_idx_top.md#enable-idx-delta).

<a id="ctrl-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples FSM state, `desc_snap_q`, validator steps, `out_row_buf_q`, fault latch, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low core synchronous reset (including cluster abort); clears FSM, probe/job state, SMEM request state, and `idx_busy_o` without clearing `idx_fault_info_q`. |
| `platform_rst_n` | Input | `1` bit | Platform reset | Active-low synchronous platform reset. Clear `err_latched_q` and `idx_fault_info_q` independently of local reset. |
| `launch_clear_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | A pulse on an accepted, drained launch clears `err_latched_q` and `idx_fault_info_q`. The cluster clears its run totals on this edge. |
| `abort_i` | Input | `1` bit | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) | Cluster fault abort level; suppresses new SMEM, fetch, execute, reservation, and barrier actions while fault detection remains independent of `abort_i`. |
| `cta_active_i` | Input | 1 bit | [Top](openbpu4_idx_top.md#storage-and-counters) | Qualifies local CTA counts. Warp 0 can submit between CTAs. |
| `cta_clear` | Input | 1 bit | [Router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Synchronous close pulse after drain. Clear live CTA state after snapshot and preserve fault metadata. |
| `ddr_bytes_i` | Input | `64` bits | [Cluster top](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#memory-map) | Static `64 B`-aligned DDR aperture size (`16 MiB .. 4 GiB`); checked in `65`-bit non-wrapping plane bounds during `ST_PROBE_CHK`. |
| `idx_probe_req` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 1 (`e_probe`) when `ST_IDLE` accepts a statically legal probe; transitions `ST_IDLE -> ST_PROBE_RD`. |
| `idx_probe_done` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level (`ST_PROBE_WAIT`); held high once descriptor validation completes until Visit 2 (`idx_start_valid` or `idx_probe_abort`). |
| `idx_probe_ok` | Output | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Registered level valid alongside `idx_probe_done`; `1` iff header, scalar bounds, `33`-bit `q0+rows`, reserved zeros, `J=0` zero-bases, and `65`-bit spans pass. |
| `idx_start_valid` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 when `idx_probe_ok` and dynamic barrier checks pass; promotes `desc_snap_q`, locks slot, asserts `idx_busy_o <= 1`, and pulses `job_init_valid`. |
| `idx_start` | Input | [`idx_start_t`](#ctrl-types) (`9` bits) | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | Sampled on `idx_start_valid == 1'b1` (`{wid:3, slot:4, dest:1, parity:1}`). |
| `idx_probe_abort` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#admission-order) | `1`-cycle pulse on Visit 2 rejection (`!idx_probe_ok` or barrier mismatch); discards `desc_snap_q` and returns `ST_PROBE_WAIT -> ST_IDLE`. |
| `idx_busy_o` | Output | 1 bit | Router | Set on admission and clear on `e_ack`. Busy is low throughout the probe. |
| `idx_drained_o` | Output | 1 bit | Router | Idle controller and all four peers drained, from pre-edge state. |
| `idx_arrive_valid` | Output | `1` bit | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | On `run && state_q == ST_PUBLISH && idx_smem_wr_ack_valid` at `e_ack = g + 1`, deliver one arrival and zero bytes and release the lock. No ready input. |
| `idx_arrive_slot` | Output | `4` bits | [Barrier unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Registered `active_slot_q` (`0..15`) driven alongside `idx_arrive_valid`. |
| `idx_smem_rd_req` | Output payload and valid, input ready | `row` (`9` bits) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` SMEM read request (`row = 9'd511`, `0xff80`) valid starting `e_probe + 1` until `idx_smem_rd_req.fire` (`g_desc`). |
| `idx_smem_rd_rsp_valid`, `idx_smem_rd_rsp` | Input | 1 and 1,024 bits | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#smem-types) | Non-stalling return at `g_desc + 1`. Capture the whole line with bank 0 in `[31:0]` and bank 31 in `[1023:992]`. |
| `idx_smem_wr` | Output payload and valid, input ready | [`idx_smem_wr_req_t`](#ctrl-types) (`1,033` bits: `{row:9, data:1024}`) | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Aligned `128 B` export row store (`row = 9'd448 + {4'd0, dest_q, row_idx_q[3:0]}`, `data = out_row_buf_q`). Hold stable until `idx_smem_wr.fire` (`g`). |
| `idx_smem_wr_ack_valid` | Input | `1` bit | [SMEM fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) | Registered `1`-cycle commit ACK at `g + 1` after `idx_smem_wr.fire` at `g`; advances row or pulses `idx_arrive_valid` on final `e_ack`. |
| `job_init_valid` | Output | `1` bit | [fetch](openbpu4_idx_fetch.md#fetch-ports), [issue](openbpu4_idx_issue.md#issue-ports), [reduce](openbpu4_idx_reduce.md#reduce-ports), [select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse coinciding with `idx_start_valid` (`!abort_i && !idx_err_valid_o`); initializes peer state and latches `job_cfg`. |
| `job_cfg` | Output | [`idx_job_cfg_t`](#ctrl-types) (`351` bits) | [fetch](openbpu4_idx_fetch.md#fetch-ports), [issue](openbpu4_idx_issue.md#issue-ports), [reduce](openbpu4_idx_reduce.md#reduce-ports), [select](openbpu4_idx_select.md#select-ports) | Derived from `desc_snap_q` (`{mode:2, rows:6, last_chunk:5, forced_block:12, total_groups:16, live_keys_j:20, 5×58b lines}`); valid on `job_init_valid` and held stable across the job. |
| `grp_fetch_req` | Output payload and valid, input ready | [`idx_grp_req_t`](#ctrl-types) (`22` bits: `{group:16, slot:1, live:5}`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | On `grp_fetch_req.fire`, request group `0` (`slot 0`) on `ST_SETUP -> ST_FILL` and `group + 1` (`~slot`) on each non-final start in `ST_FILL` or `ST_SCAN`. |
| `setup_ready_i` | Input | `1` bit | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered level asserted after all Q value, Q scale, and CSA weight setup lines have landed in Operand SRAM. |
| `slot_ready_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered per-slot Key readiness (`slot 0`, `slot 1`); asserted when all `17` (`16` in E14) Key lines have landed. |
| `slot_busy_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered per-slot busy flags (`slot 0`, `slot 1`); set on `grp_fetch_req.fire` and cleared by `slot_release` on `grp_exec_done_i` (`e`), first reusable at `e + 1`. |
| `fetch_drained_i` | Input | `1` bit | [openbpu4_idx_fetch](openbpu4_idx_fetch.md#fetch-ports) | Registered-state level asserted when Setup cursor, held L2 offer, all `4` tags, and both Key slots are idle. |
| `grp_exec_start` | Output | `1` bit | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports), [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | `1`-cycle pulse starting group `grp_exec_cfg` execution (`ST_FILL -> ST_SCAN` for group `0`, or next ready group in `ST_SCAN`). |
| `grp_exec_cfg` | Output | [`idx_grp_req_t`](#ctrl-types) (`22` bits) | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports), [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Sampled on `grp_exec_start` (`{group:16, slot:1, live:5}`). |
| `grp_exec_done_i` | Input | `1` bit | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | `1`-cycle pulse on edge `e` indicating active group completion (`rel 14 + 32*G` for MSA/E14 so `grp_exec_start` on `e + 1 = rel 15 + 32*G` yields exact `T_M = 16 + 32*G` cadence; `t_last + 119` for CSA, two edges of margin in the start-to-start budget when unstalled). |
| `msa_bank_ready_i` | Input | `2` bits (`[1:0]`) | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Registered `msa_bank_free_o[1:0]`. Bit `group[3]` must be `1` before starting an MSA/E14 **block-start** group (`group[2:0] == 3'd0`) into `max_bank[group[3]]`. Groups `1..7` of the same block continue using the already-locked active bank. |
| `issue_num_fault_i` | Input | [`idx_num_fault_t`](#ctrl-types) (`26` bits) | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports) | Detection pulse `{valid:1, group:16, lane:6, field:3}` (`field in {0, 1, 2}`); sampled independently of `abort_i`. |
| `reduce_num_fault_i` | Input | [`idx_num_fault_t`](#ctrl-types) (`26` bits) | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | Detection pulse `{valid:1, group:16, lane:6, field:3}` (`field in {3, 4}`); sampled independently of `abort_i`. |
| `issue_drained_i` | Input | `1` bit | [openbpu4_idx_issue](openbpu4_idx_issue.md#issue-ports) | Level asserted when `openbpu4_idx_issue` holds no active group, SRAM read in flight, or pending dot beat. |
| `reduce_drained_i` | Input | `1` bit | [openbpu4_idx_reduce](openbpu4_idx_reduce.md#reduce-ports) | No group, arithmetic, rank stream, block handoff or owned bank remains. |
| `csa_rsv_valid` | Output | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Pre-group CSA rank reservation offer (`mode == 1`); held stable with `csa_rsv_payload` until `csa_rsv.fire` (`csa_rsv_valid && csa_rsv_ready`). |
| `csa_rsv_ready` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Pre-edge Rank SRAM capacity level independent of `csa_rsv_valid`; gates CSA group start alongside `slot_ready_i`. |
| `csa_rsv_payload` | Output | [`idx_csa_rsv_t`](#ctrl-types) (`37` bits: `{base_id:32, count:5}`) | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Driven from candidate group state (`base_id = 16 * group`, `count = live` in `1..16`); held stable while `csa_rsv_valid && !csa_rsv_ready`. |
| `select_drained_i` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Level asserted when MSA updates, CSA Rank SRAM regions/merges, and export streamer are all idle; gates `ST_FINISH -> ST_EXPORT_BUILD`. |
| `exp_row_start` | Output | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse on entering `ST_EXPORT_BUILD` for row `row_idx_q` (`!exp_started_q`). |
| `exp_row_idx` | Output | `4` bits | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Registered `row_idx_q` (`0..15`), held stable from `exp_row_start` through `exp_row_done_i`. |
| `exp_word_valid` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Non-stalling word write enable (`32` cycles per row) from `openbpu4_idx_select` during `ST_EXPORT_BUILD`. |
| `exp_word_idx` | Input | `5` bits | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | Word offset `0..31` within `out_row_buf_q`, valid alongside `exp_word_valid`. |
| `exp_word_data` | Input | 32 bits | [Selector](openbpu4_idx_select.md#select-ports) | Little-endian ID, padding, E14 FP32 maximum or E14 zero tail. |
| `exp_row_done_i` | Input | `1` bit | [openbpu4_idx_select](openbpu4_idx_select.md#select-ports) | `1`-cycle pulse on the final word (`exp_word_idx == 5'd31`) completing row assembly; transitions `ST_EXPORT_BUILD -> ST_EXPORT_WR`. |
| `idx_err_valid_o` | Output | 1 bit | [Cluster](openbpu4_idx_top.md#enable-idx-delta) | Same-edge first numeric fault, independent of abort and abort-driven core reset. |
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
    FILL -->|"Start group 0 and fetch group 1 if present"| SCAN["ST_SCAN (ping-pong fetch / exec)"]
    SCAN -->|"grp_exec_done_i (last group)"| FIN["ST_FINISH (wait all *_drained_i)"]
    FIN -->|"all drained"| EBLD
    EBLD -->|"exp_row_done_i"| EWR["ST_EXPORT_WR (SMEM row 448 + dest*16 + r)"]
    EWR -->|"non-final ACK (g + 1)"| EBLD
    EWR -->|"final row grant (g)"| PUB["ST_PUBLISH (wait final ACK)"]
    PUB -->|"idx_smem_wr_ack_valid (e_ack = g + 1) -> idx_arrive_valid"| IDLE
```

## Functionality

The controller takes only `DOT_P` (4 for Sim and 2 for FPGA). Use `openbpu4_pkg::DdrBase` and local constants `DESC_ROW = 9'd511` (`0xff80`) and `EXPORT_BASE_ROW = 9'd448` (`0xe000`). Clocking, synchronous active-low reset, `fire = valid && ready` pre-edge handshakes, high-to-low struct packing, and `e -> e + 1` resource release follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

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

Increment CTA counters only on `run && cta_active_i`, where `run = rst_n && !cta_clear && !abort_i && !idx_err_valid_o`. For the first seven fields count `idx_start_valid`, `idx_probe_abort`, `grp_exec_start`, `idx_smem_rd_req.fire`, `idx_smem_wr.fire`, `idx_smem_wr_ack_valid` and `idx_arrive_valid` respectively. Keep these events and the stall mask visible to [top](openbpu4_idx_top.md#storage-and-counters) on every `run` edge, including between CTAs. Count each decision once even when the router holds its response. The router reports static rejections separately. Admission preserves counts.

Drive `ctrl_stall_mask_o` from the same pre-edge conditions. Its first three fields increment the corresponding local stall counters. All four bits are zero on cancelled edges.

- `waiting_for_fetch` covers `ST_SETUP` without `setup_ready_i`, `ST_FILL` without `slot_ready_i[0]`, or `ST_SCAN` with no active group and no ready successor slot.
- `waiting_for_sink` covers a candidate ready to start except for CSA rank capacity or a required MSA block-start bank, and `ST_FINISH` edges waiting for reducer or selector drain.
- `smem_grant` indicates a held descriptor read or export write without a grant.
- `no_slot` indicates a blocked group 0 allocation or an otherwise ready candidate with a successor whose alternate Key slot is occupied. The fixed two-slot schedule below normally leaves this bit clear. Software owns result-slot reuse.

<a id="descriptor-format"></a>

### Sole `1,024`-bit descriptor snapshot lifecycle and derived `idx_job_cfg_t`

The router reserves its 14-bit context on Visit 1. `idx_busy_o` stays low until admission, so the router must also test that it owns no probe. `desc_snap_q` is invalid until the granted read returns. That edge is its only write. Keep the line immutable through validation, any arbitration delay and, on success, the final ACK. On rejection release the snapshot on the decision edge. A younger probe can start on the following edge even while the router holds the older status for a different warp.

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
  - MSA uses `J = {1'b0, q0[18:7], 7'd0}`, or `128 * floor(q0 / 128)`.
  - `CSA` (`mode == 2'd1`): compute `q_avail_33 = ({1'b0, q0} + 33'd1) >> 2` (`floor((q0 + 1) / 4)`); `J = ({1'b0, C} <= q_avail_33) ? C[19:0] : q_avail_33[19:0]` (`min(C, floor((q0 + 1) / 4))`, `<= 131,072`).
  - `E14` (`mode == 2'd2`): `J = 20'd384`.
- **`last_chunk` (`5` bits, `0..31`):** `5'((U - 7'd1) >> $clog2(DOT_P))` (`ceil(U / DOT_P) - 1`; `0..7` MSA / `15` CSA / `0` E14 for `DOT_P = 4`, and `0..15` MSA / `31` CSA / `0` E14 for `DOT_P = 2`).
- **`forced_block` (`12` bits, `0..4,095`):** `(mode == 2'd1) ? 12'd0 : q0[18:7]` (`floor(q0 / 128)`; `12'd2` for E14 since `q0 == 383`).
- **`total_groups` (`16` bits, `0..32,760`):** `16'(({1'b0, J} + 21'd15) >> 4)` (`ceil(J / 16)`; `0` when `J == 0`).
- **Physical line bases (`58` bits each):** `qval_line = qval[63:6]`, `qscale_line = qscale[63:6]`, `weight_line = weight[63:6]`, `kval_line = kval[63:6]`, `kscale_line = kscale[63:6]` (each `58'd0` when unused or `J == 0`; `rows` in `idx_job_cfg_t` carries `desc_snap_q.rows[5:0]`).

<a id="probe-validation"></a>

### Two-visit probe handshake and sequential `33`/`65`-bit plane-by-plane validator

1. **Visit 1 and snapshot.** The [router](openbpu4_idx_top.md#enable-idx-delta) selects a statically legal pending request only when there is no probe or active job. A busy producer makes the request wait. A selected static failure returns a rejection without a probe. On `idx_probe_req` at `e_probe` enter `ST_PROBE_RD` and clear the read-sent and validation flags. This visit consumes the buffered request once and produces no status or barrier mutation.

   From `e_probe + 1`, drive `idx_smem_rd_req_valid = run && state_q == ST_PROBE_RD && !probe_rd_sent_q` with row 511. Hold until grant `g_desc`. Any TC read or a granted same-row DXA write can delay it. Set `probe_rd_sent_q` on grant. At `g_desc + 1` capture `idx_smem_rd_rsp` into `desc_snap_q`, clear the sent flag, set `probe_chk_step_q = 0` and enter `ST_PROBE_CHK`.

2. **Sequential multi-cycle validator (`ST_PROBE_CHK`, `6` fixed cycles):**
   - **Step `0` (`probe_chk_step_q == 3'd0`, header & scalar bounds):** Evaluate and latch `probe_acc_ok_q <= hdr_ok`, requiring all seven conditions:
     1. `version == 16'd1`
     2. `mode <= 8'd2`
     3. `rows` bounds: `(mode == 8'd0) ? (rows >= 8'd1 && rows <= 8'd32) : (rows == 8'd1)`
     4. `C` bounds: `(mode == 8'd1) ? (C <= 32'd131072) : (C == 32'd0)`
     5. **`33`-bit overflow-free `q0 + rows` bound:** `{1'b0, q0} + {25'd0, rows} <= 33'd524288`
     6. **Mode-specific `q0` constraint:**
        - MSA requires `{2'd0, q0[6:0]} + {1'b0, rows} <= 9'd128`. This keeps the entire query range in one 128-token block.
        - `E14` (`mode == 8'd2`): `q0 == 32'd383`
     7. **Reserved zero check:** `desc_snap_q[1023:448] == 576'd0` (bytes `56..127 == 0`).
     Advance to step 1 and latch the derived `J` in `probe_j_q`. Use zero for invalid headers. Increment the step on each check through step 5.

   - **Steps `1..5` (`probe_chk_step_q == 3'd1 .. 3'd5`, 5-cycle plane-by-plane `65`-bit check):**
     Each cycle selects one plane via a single shared `65`-bit adder and `65`-bit end-exclusive comparator (`ddr_end_65 = 65'h0000_0001_0000_0000 + {1'b0, ddr_bytes_i}`):

     | `probe_chk_step_q` | Plane | Descriptor slice | Used when `J > 0` | `span_65` (bytes) when used |
     | ---: | --- | --- | --- | --- |
     | `1` | `qval` | `desc_snap_q[191:128]` | `mode in {0, 1, 2}` | `MSA`: `64 * up(U, 8)`; `CSA`: `65'd4096`; `E14`: `65'd512` |
     | `2` | `qscale` | `desc_snap_q[255:192]` | `mode in {0, 1}` (`E14` unused) | `MSA`: `4 * up(U, 16)`; `CSA`: `65'd256` |
     | `3` | `weight` | `desc_snap_q[319:256]` | `mode == 1` (`CSA` only) | `CSA`: `65'd256` |
     | `4` | `kval` | `desc_snap_q[383:320]` | `mode in {0, 1, 2}` | `MSA`/`CSA`: `64 * up(J, 32)`; `E14`: `65'd24576` (`64 * 384`) |
     | `5` | `kscale` | `desc_snap_q[447:384]` | `mode in {0, 1}` (`E14` unused) | `MSA`/`CSA`: `4 * up(J, 16)` |

     Compute `up(n,a) = a * ceil(n/a)` by widening to 65 unsigned bits before adding `a-1`, masking the low bits and shifting to bytes. Check the whole 32-Key allocation even if only its first 16-Key group is requested. Read-only planes may alias. The five steps always execute, including after an invalid header.
     - **If `J == 0` OR `!used`:** require `base == 64'd0` (so `J == 0` requires **all five** bases `== 64'd0`; unused planes `qscale` in E14, `weight` in MSA/E14, and `kscale` in E14 must be `64'd0`).
     - **Otherwise (`J > 0 && used`):** require all three conditions using `65`-bit arithmetic without wrap:
       1. `base[5:0] == 6'd0` (`64 B` aligned),
       2. `base >= 64'h0000_0001_0000_0000` (`DdrBase`),
       3. `{1'b0, base} + span_65 <= ddr_end_65` (end-exclusive equality `end_65 == ddr_end_65` is **legal**).
     Accumulate `probe_acc_ok_q <= probe_acc_ok_q && plane_ok` across steps `1..5`. On step `5`, transition `ST_PROBE_CHK -> ST_PROBE_WAIT`, asserting `probe_done_q <= 1'b1` and `probe_ok_q <= probe_acc_ok_q && plane_ok`.

3. **Visit 2 and status.** Steps 0 through 5 sample on `g_desc + 2` through `g_desc + 7`. Hold `idx_probe_done` and the final `idx_probe_ok` in `ST_PROBE_WAIT` starting at `g_desc + 8`, as early as `e_probe + 9`. The original warp re-enters the main round robin even on validation failure. Losing arbitration leaves both fields and the snapshot unchanged. On selection use the saved slot and parity and the barrier's pre-edge state. A reservation released on this edge still counts against claimability.

   - If `idx_probe_ok && idx_claimable_i[slot] && (bar_parity_i[slot] == parity)`, the router pulses `idx_start_valid` with `idx_start` to both the controller and barrier. Latch the slot and destination, set busy, compute `exp_last_row_q` and broadcast `job_init_valid` with the validated configuration **on this edge**. Keep `probe_j_q` and the decoded fields stable through publication. The barrier locks the slot on the same edge. No extra copy of the descriptor, warp ID or parity is needed for execution.
   - Otherwise `idx_probe_abort` discards the snapshot and returns to `ST_IDLE`. This is a local rejection. There is no retry of this probe, job initialization, lock, L2 request, export, arrival or numeric fault.
   - Either decision clears the done and OK flags and releases the router's probe ownership. The router presents status on the decision edge and retains it only for `!rsp_ready[wid]`. In the integrated core SIMT takes it immediately and uses `saved_q/answered_q` if register writeback must wait. The controller never waits for status transfer. A cluster abort cancels either decision and any held response.

<a id="job-fsm"></a>

### Job orchestration FSM (`ST_IDLE .. ST_PUBLISH`)

Use pre-edge state throughout. The following normal transitions require `run`. Each start and retirement is a pulse. The first eligible edge is mandatory.

1. **Admission.** Initialize row index, row-start flag, grant flag and `exec_active_q` to zero. If `total_groups == 0`, enter `ST_EXPORT_BUILD` directly. The selector has zero lengths and the first row starts on the next edge. Setup, group allocation, ranks and dots remain idle. Otherwise enter `ST_SETUP`.
2. **Setup.** Wait for `setup_ready_i` and offer group 0 in slot 0. Hold the payload until `grp_fetch_req.fire` and enter `ST_FILL` on that transfer. Each group `g < total_groups` uses slot `g[0]`. Compute `left = live_keys_j - {g, 4'd0}` in unsigned 20 bits and `live = left >= 20'd16 ? 5'd16 : left[4:0]`. Form the fetch and execution payloads identically. Only the final CSA group can be short.
3. **Candidate.** In `ST_FILL` the candidate is group 0. In `ST_SCAN` after retirement it is `exec_group_q + 16'd1`. There is no candidate during execution. For candidate `g` require `issue_drained_i && slot_ready_i[g[0]]`. If `g + 16'd1 < total_groups`, also require `!slot_busy_i[g[0] ^ 1'b1]`. Test the following sink conditions once these prerequisites hold.

   - For MSA/E14 require `msa_bank_ready_i[g[3]]` only when `g[2:0] == 0`. The remaining seven groups use the same allocated bank. Do not gate group start on global reducer drain. The other bank can still be frozen.
   - For CSA offer `csa_rsv_valid` with `base_id = {12'd0, g, 4'd0}` and `count = live`. Hold the candidate and payload until ready. Start **iff** the reservation transfers. A stalled reservation cannot launch an execution or prefetch.

4. **Start.** Pulse `grp_exec_start` with `grp_exec_cfg` to both issue and reduce. Save `exec_group_q = g`, set `exec_active_q` and enter or remain in `ST_SCAN`. On this same edge, if a successor exists, offer `grp_fetch_req` for `g + 16'd1` in the alternate slot. The [fetcher](openbpu4_idx_fetch.md#plane-cursors) accepts unconditionally for this pre-edge free slot with setup complete. Assert that this offer fires. The start logic uses registered slot ownership, so it needs no combinational feedback from fetch ready or extra pending-request buffer.
5. **Retire.** On `grp_exec_done_i` at `e` clear `exec_active_q`. Reduce releases the current Key slot to fetch on `e`. It is first reusable on `e + 1`. A successor that has finished fetching can start then, including when it must fetch yet another group into the just-released slot. The final retirement enters `ST_FINISH`.
6. **Finish.** Wait for `fetch_drained_i && issue_drained_i && reduce_drained_i && select_drained_i`. This includes a pending block handoff, every frozen max bank and both CSA regions. When all four levels are high, enter `ST_EXPORT_BUILD` and initialize row 0. The first row starts one edge later.

For an unstalled start at `s` set `G = {1'b0, job_cfg.last_chunk} + 6'd1`. Relative edge 0 is `s + 1`. Consecutive fires from `s + 11` put the last high fire at `s + 10 + 32G`. The [reducer](openbpu4_idx_reduce.md#msa-reduction) retires MSA/E14 on its return at `s + 15 + 32G`. For a block-ending group it hands off the frozen bank at `e + 1`, even if another group starts then. For [CSA](openbpu4_idx_reduce.md#csa-reduction), `t_last` is six edges after the actual last high fire. Retirement is `t_last + 119` even for short groups. With all successor conditions met at `e + 1`, start intervals are `16 + 32G` and `136 + 32G` respectively. The CSA [model](../analysis.md#5-stage-model) budgets two extra edges. Missing operands or capacity and interrupted issue extend the schedule.

<a id="smem-export-ctrl"></a>

### Single-outstanding SMEM export sequencer and `e_ack` publication

- **Single-outstanding SMEM invariant:** `openbpu4_idx_ctrl` never asserts `idx_smem_rd_req_valid` and `idx_smem_wr_valid` together (`!(idx_smem_rd_req_valid && idx_smem_wr_valid)`). Reads occur solely in `ST_PROBE_RD`, writes occur solely in `ST_EXPORT_WR`, and each clears its request valid on `.fire` and awaits its `g + 1` return (`idx_smem_rd_rsp_valid` / `idx_smem_wr_ack_valid`) before issuing another SMEM request.
- **Total export rows (`exp_last_row_q`, zero-based max row index):**
  - `MSA` (`mode == 2'd0`): `ceil(rows / 2)` rows (`1..16`), so `exp_last_row_q = 4'((rows - 6'd1) >> 1)` (`0..15`).
  - `CSA` (`mode == 2'd1`): `16` rows (`2,048 B`), so `exp_last_row_q = 4'd15`.
  - `E14` (`mode == 2'd2`): `1` row (`128 B`), so `exp_last_row_q = 4'd0`.
- **`ST_EXPORT_BUILD` (row assembly into `out_row_buf_q[1023:0]`):**
  - Pulse `exp_row_start = run && state_q == ST_EXPORT_BUILD && !exp_started_q` and set `exp_started_q`. The selector samples `exp_row_idx = row_idx_q` and issues word 0 on this same edge `a`.
  - At `a + 2` through `a + 33` capture `exp_word_data` into `out_row_buf_q[32 * exp_word_idx +: 32]` for consecutive indices 0 through 31. A verification monitor can track the written mask. The fixed stream needs no synthesized mask or row-buffer reset.
  - On `exp_row_done_i == 1'b1` (concurrent with the `32`nd word `exp_word_idx == 5'd31`), capture that word into `out_row_buf_q`, clear `wr_granted_q <= 1'b0`, and transition **`ST_EXPORT_BUILD -> ST_EXPORT_WR`**.
- **`ST_EXPORT_WR` (aligned `128 B` SMEM write and ACK wait):**
  - Drive `idx_smem_wr_valid = run && state_q == ST_EXPORT_WR && !wr_granted_q` with `row = 9'd448 + {4'd0, dest_q, row_idx_q[3:0]}` and `data = out_row_buf_q`. Hold both until grant `g`, first possible at `a + 34`. A granted DXA write or same-row TC read blocks this grant. A DXA offer blocked by TC on another row does not.
  - **Non-final row.** Set `wr_granted_q` on grant. At `g + 1` the ACK advances `row_idx_q` and clears `wr_granted_q` and `exp_started_q`. Return to `ST_EXPORT_BUILD` for the next row start at `g + 2`. Immediate grant gives 36 edges per row, from row start through ACK inclusive.
  - **Final row (`row_idx_q == exp_last_row_q`):** On grant `g`, transition **`ST_EXPORT_WR -> ST_PUBLISH`** (**never assert `idx_arrive_valid` on `g`**).
- **`ST_PUBLISH` (barrier arrival on `e_ack = g + 1`):**
  - `idx_smem_wr_valid` stays `0`. On `idx_smem_wr_ack_valid` at **`e_ack = g + 1`**:
    - Drive `idx_arrive_valid = run && state_q == ST_PUBLISH && idx_smem_wr_ack_valid` and `idx_arrive_slot = active_slot_q`. The [barrier](openbpu4_idx_top.md#enable-idx-delta) accepts one arrival and zero bytes without backpressure. It reloads one arrival, flips parity and wakes prior waiters. A simultaneous phase test reads old parity. A legal wait naming the old phase passes, while one naming the new phase parks. Mutations of this slot still see the lock.
    - Clear busy and return to `ST_IDLE`. Both the lock and producer become available at `e_ack + 1`. Software controls destination reuse independently. An abort on `e_ack` suppresses publication, even if SMEM already contains all result bytes.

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
     idx_err_valid_o = platform_rst_n && !launch_clear_i && !err_latched_q &&
                       (issue_num_fault_i.valid || reduce_num_fault_i.valid);
     ```
2. **First-fault `57`-bit latch outside local core reset:**
   - On the first detection edge (`idx_err_valid_o == 1'b1`), latch `err_latched_q <= 1'b1` and `idx_fault_info_q <= {desc_snap_q[127:96], win_fault.group, win_fault.lane, win_fault.field}` (`57` bits: `{cookie:32, group:16, lane:6, field:3}`).
   - Drive `idx_fault_info_o = idx_err_valid_o ? {desc_snap_q[127:96], win_fault.group, win_fault.lane, win_fault.field} : idx_fault_info_q`. Bypass on detection so the cluster can sample the new tuple before local reset. Use the Q row or CSA head for fields 0, 2 and 3, and the zero-extended local Key index for fields 1 and 4. The per-core latch records the first local numeric fault even when another fault wins. Only a winning IDX fault sets the cluster metadata and address `64'h0000_0000_0800_ff80` under [cluster priority](../proposal.md#drain).
   - **Reset scoping:** `err_latched_q` and `idx_fault_info_q` reset **ONLY on `!platform_rst_n || launch_clear_i`**. They are **preserved** across core-local `rst_n` (including cluster abort) and across `cta_clear`.
   - **Same-edge action suppression:** Whenever `idx_err_valid_o || abort_i`, combinationally suppress `idx_smem_rd_req_valid`, `idx_smem_wr_valid`, `grp_fetch_req_valid`, `grp_exec_start`, `csa_rsv_valid`, `exp_row_start`, `idx_arrive_valid`, and `job_init_valid` (`0`) on that exact edge while core `rst_n` / abort clears active job state and Cluster L2 finishes in-flight AXI4 traffic.

### Reset, drain, and SVA rules

- **Reset and close.** The async subsystem drives the IDX-local `rst_n = core_rst_n && !abort_i`. The cluster registers the failure before distributing the native reset. On `!rst_n` suppress all normal actions and synchronously reset local control and counters. Otherwise `cta_clear` has priority over job updates and clears the same local state after a successful snapshot. Return to `ST_IDLE` with all probe flags, busy, active group, row-start and grant state clear. Invalidate the snapshot and row buffer without resetting their payloads. Apply the separate fault-latch reset above.
- **Drain.** Drive `idx_drained_o = (state_q == ST_IDLE) && !idx_busy_q && fetch_drained_i && issue_drained_i && reduce_drained_i && select_drained_i` from registered state. Idle excludes any live probe, SMEM operation, offer or publication. On Visit 1 the router still owns a pending request. While the probe runs the controller stays undrained even with busy low. After rejection or publication the router must independently drain any held response. The router samples its complete drain predicate while closing and emits the registered `cta_clear` on the next edge.
- **Progress.** Main arbitration must eventually select eligible requests. Assume finite higher-priority SMEM and native K64 traffic, eventual L2 request service and replies, and eventual writeback acceptance for teardown. Selection runs independently of new groups. No completion waits for the submitting warp or a software reader. These assumptions give no fixed latency under contention.
- **Rising-edge assertions.** Cancel normal transfer and progress obligations when reset or abort intervenes. Check fault detection, suppression and metadata in rules 9 and 11 even on the edge where abort drives `rst_n` low.
  1. `idx_probe_req |-> (state_q == ST_IDLE) && !idx_busy_o` and `idx_busy_o |-> !(state_q inside {ST_PROBE_RD, ST_PROBE_CHK, ST_PROBE_WAIT})`.
  2. `(state_q == ST_IDLE) && idx_probe_req |-> !idx_smem_rd_req_valid`, and `idx_smem_rd_req_valid |-> (state_q == ST_PROBE_RD) && !probe_rd_sent_q && (idx_smem_rd_req_row == 9'd511)`.
  3. `idx_probe_done && !(idx_start_valid || idx_probe_abort) |=> idx_probe_done && $stable(idx_probe_ok)`.
  4. `!(idx_smem_rd_req_valid && idx_smem_wr_valid)`, `idx_smem_wr_valid |-> (state_q == ST_EXPORT_WR) && !wr_granted_q`, and stalled SMEM valid/payload remain `$stable` until `.fire` (or `!rst_n || abort_i || idx_err_valid_o`).
  5. `(state_q == ST_EXPORT_WR) && idx_smem_wr.fire |-> !idx_arrive_valid`; `(state_q == ST_PUBLISH) && idx_smem_wr_ack_valid && !abort_i && !idx_err_valid_o |-> idx_arrive_valid && (idx_arrive_slot == active_slot_q)` and `|=> (state_q == ST_IDLE) && !idx_busy_o`.
  6. `idx_start_valid && (job_cfg.live_keys_j == 20'd0) && !abort_i && !idx_err_valid_o |=> (state_q == ST_EXPORT_BUILD)` with zero `grp_fetch_req_valid`, zero `grp_exec_start`, and zero `csa_rsv_valid`.
  7. `grp_exec_start |-> !exec_active_q && issue_drained_i && slot_ready_i[grp_exec_cfg.slot]` and `(job_cfg.mode == 2'd1) ? (csa_rsv_valid && csa_rsv_ready) : ((grp_exec_cfg.group[2:0] != 3'd0) || msa_bank_ready_i[grp_exec_cfg.group[3]])`.
  8. Require 32 consecutive words in index order starting two edges after `exp_row_start`. Assert `exp_row_done_i` exactly with word 31. No write may be offered until the following edge.
  9. `idx_err_valid_o |-> !err_latched_q && (issue_num_fault_i.valid || reduce_num_fault_i.valid)`; `(idx_err_valid_o || abort_i) |-> !idx_smem_rd_req_valid && !idx_smem_wr_valid && !grp_fetch_req_valid && !grp_exec_start && !csa_rsv_valid && !exp_row_start && !idx_arrive_valid && !job_init_valid`; and across core `rst_n` or `cta_clear` (`platform_rst_n && !launch_clear_i`): `err_latched_q |=> err_latched_q && $stable(idx_fault_info_q)`.
  10. Require `cta_clear |-> idx_drained_o`. Check that every non-final start fires exactly one successor fetch, every CSA start coincides with its sole reservation and every retirement releases the matching slot. Check setup and job initialization separately.
  11. Check fault metadata even under core reset. `launch_clear_i |=> (idx_fault_info_o == '0)`, `!err_latched_q && !idx_err_valid_o |-> (idx_fault_info_o == '0)` after platform initialization, and `idx_err_valid_o |=> err_latched_q && (idx_fault_info_q == $past(idx_fault_info_o))` unless platform reset or a new launch intervenes.

## Submodules

None. `openbpu4_idx_ctrl` is a leaf controller coordinating [openbpu4_idx_fetch](openbpu4_idx_fetch.md), [openbpu4_idx_issue](openbpu4_idx_issue.md), [openbpu4_idx_reduce](openbpu4_idx_reduce.md), [openbpu4_idx_select](openbpu4_idx_select.md), [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md), [openbpu4_barrier_unit](../../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md), and [openbpu4_smem_fabric](../../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md) directly.
