# openbpu4_idx_issue

## Description

Executes the per-core Indexer `MXFP4` operand scheduling, latch staging, `K64` beat assembly, `low_part_q` partial accumulation, and live numeric scale/weight fault detection inside `openbpu4_core_top #(HART_ID, DOT_P)`. Parameterized by `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) from one unified SystemVerilog hierarchy with **zero `#ifdef` forks** (`ENABLE_IDX` gates core-level instantiation and ties off `idx_fp4_beat` when disabled), the module drives all `DOT_P` existing `K64` pipelines in [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#allegro-adaptation) at initiation interval `II = 1` concurrently with native `K16` attention while yielding strict `K64` arbitration priority to native `fp4_beat`. For each active `16`-Key group triggered by `openbpu4_idx_ctrl`, `openbpu4_idx_issue` steps through `G = ceil(U / DOT_P)` `32`-beat chunks (`16` low `K[0:64]` beats followed by `16` high `K[64:128]` beats per chunk) over a `10`-cycle startup and `a -> a + 1 -> a + 2` registered Operand SRAM read pipeline (`<= 1` read/edge, stall-safe capture, zero speculative reads, and BRAM address setup independent of native `K64` arbitration). It injects constant `E14` mode-2 scales (`qs = [126, 128, 126, 128]`, `ks = [127, 127, 127, 127]`), applies safe zero/unit-scale masking to inactive Q lanes and padding Keys, gates CSA `beat_q == 16` on `hi_bank_free_i`, detects live `ERR_IDX_DATA` faults (`Q scale`, `K scale`, `weight`) strictly on `idx_fp4_beat.fire`, captures `l + 5` low-half partials into `16 × DOT_P` FP32 registers, and forwards both halves (`high = 0, 1`) with tag-derived live lane/key masks to `openbpu4_idx_reduce`. See [Andante-OpenBPU4 proposal](../proposal.md), [instruction ABI](../supported_instructions.md#planes), and [E14 verification](../verification.md#e14).

<a id="issue-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core top | Rising edge samples FSM state, SRAM read pipeline, operand latches, `low_part_q`, `outstanding_rsp_cnt_q`, and performance counters. |
| `rst_n` | Input | `1` bit | Core top | Active-low synchronous reset; clears FSM, active group/job metadata, SRAM read pipeline valid, outstanding response count, and perf counters without clearing bulk latch payloads. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse after full drain (`issue_drained_o == 1`); clears residual job/group state and CTA-scoped perf counters. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on job admission (`idx_start_valid`); latches `mode_q`, `U_q`, and `last_chunk_q` from `job_cfg` while preserving CTA-scoped perf counters (`J == 0` never asserts `grp_exec_start`). |
| `job_cfg` | Input | [`idx_job_cfg_t`](openbpu4_idx_ctrl.md#ctrl-types) (`351` bits) | `openbpu4_idx_ctrl` | Sampled on `job_init_valid`; supplies `mode` (`0=MSA, 1=CSA, 2=E14`), `rows` (`U = rows` for MSA, `64` for CSA, `1` for E14), `last_chunk`, and `live_keys_j`. |
| `grp_exec_start` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse starting execution of one ready `16`-Key group when `issue_drained_o == 1`; transitions `ST_IDLE -> ST_STARTUP` (`init_step_q <= 0`). |
| `grp_exec_cfg` | Input | [`idx_grp_req_t`](#latches-and-beat) (`22` bits) | `openbpu4_idx_ctrl` | Sampled on `grp_exec_start` (`{group:16, slot:1, live:5}`), fixing logical group ID, Operand SRAM Key slot `0/1`, and live Key count `1..16`. |
| `issue_num_fault_o` | Output | [`idx_num_fault_t`](#latches-and-beat) (`26` bits) | `openbpu4_idx_ctrl` | Combinational `1`-cycle detection pulse (`{valid:1, group:16, lane:6, field:3}`) on `idx_fp4_beat.fire` for live `Q scale`/`K scale`/`weight` faults; independent of `abort_i`. |
| `issue_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered-state level: `(state_q == ST_IDLE) && !sram_rd_pipe_valid_q && (outstanding_rsp_cnt_q == 3'd0)`. |
| `op_sram_rd_en_o` | Output | `1` bit | `openbpu4_idx_fetch` | Synchronous read enable to `106 × 512b` Operand SRAM; active in scheduled `ST_STARTUP` cycles (`0..6`, `8`) and gated on `idx_fp4_beat.fire` during `ST_ISSUE`. |
| `op_sram_rd_addr_o` | Output | `7` bits | `openbpu4_idx_fetch` | Word address `0..105` decoded purely from registered `{state_q, init_step_q, chunk_q, beat_q, key_slot_q}` (`mode_q`); independent of native `K64` arbitration. |
| `op_sram_rd_data_i` | Input | `512` bits | `openbpu4_idx_fetch` | Synchronous Operand SRAM read data arriving at `a + 1` for a read granted at `a`; captured into the pre-reserved latch at `a + 1`. |
| `idx_fp4_beat` | Output | [`dot_fp4_beat_t`](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-types) (`289 + 304*DOT_P` bits: `1,505` / `897`) | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | `valid`/`ready` channel (`fire = valid && ready`). Held stable under native `K64` stalls (`ready = !fp4_beat_valid && (&fp4_leaf_req_ready)`). |
| `idx_fp4_rsp_valid` | Input | `1` bit | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Non-stalling return pulse at `l + 5` for each beat accepted on `idx_fp4_beat.fire` at edge `l` (no backpressure input). |
| `idx_fp4_rsp` | Input | [`idx_fp4_rsp_t`](#latches-and-beat) (`17 + 32*DOT_P` bits: `145` / `81`) | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Delivered at `l + 5` alongside `idx_fp4_rsp_valid` (`{tag:17, data[DOT_P]:32*DOT_P}`). |
| `hi_bank_free_i` | Input | `2` bits | `openbpu4_idx_reduce` | Pre-edge availability level for CSA `16 × DOT_P` high-result banks `0` and `1`; gates CSA `beat_q == 16` offer (`hi_bank_free_i[chunk_q[0]]`). |
| `hi_bank_alloc_valid_o` | Output | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse on CSA (`mode_q == 2'd1`) `beat_q == 16` fire (`idx_fp4_beat.fire`); reserves bank `chunk_q[0]` and transfers `DOT_P` weights. |
| `hi_bank_alloc_par_o` | Output | `1` bit | `openbpu4_idx_reduce` | Target CSA high-result bank parity `chunk_q[0]`, driven alongside `hi_bank_alloc_valid_o`. |
| `hi_bank_weights_o` | Output | `DOT_P × 32` bits (`128` / `64` bits) | `openbpu4_idx_reduce` | `DOT_P` FP32 CSA weights from `q_latch_q[chunk_q[0]][0..DOT_P-1].weight`, driven alongside `hi_bank_alloc_valid_o`. |
| `dot_rsp_valid_o` | Output | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse forwarding every `l + 5` `idx_fp4_rsp_valid` (both `high == 0` and `high == 1`) with zero backpressure. |
| `dot_rsp_o` | Output | [`idx_dot_chk_rsp_t`](#latches-and-beat) (`17 + 33*DOT_P` bits: `149` / `83`) | `openbpu4_idx_reduce` | Driven alongside `dot_rsp_valid_o` (`{tag:17, mask:DOT_P, data:32*DOT_P}`); `mask[p]` derived from `tag.chunk` and `tag.t`. |
| `idx_issue_perf_o` | Output | [`idx_issue_perf_t`](#latches-and-beat) (`160` bits) | Core perf snapshot | Five `32`-bit CTA-scoped registered counters (`k64_fires`, `useful_lanes`, and cycle stalls: `missing_operand`, `native_prio`, `hi_bank_credit`). |

```mermaid
flowchart LR
    CTRL["idx_ctrl: job_init_valid / grp_exec_start"] --> FSM["Registered State (state_q, init_step_q, chunk_q, beat_q, key_slot_q)"]
    FSM -->|"op_sram_rd_addr_o (registered decode)"| SRAM["106 x 512b Operand SRAM in idx_fetch (grant a -> data a+1)"]
    FSM -->|"ST_STARTUP or fire-gated op_sram_rd_en_o"| SRAM
    SRAM -->|"op_sram_rd_data_i at a+1"| LATCH["Latches: B_latch[0:1], K_scale_latch, Q_latch[0:1]"]
    LATCH -->|"Read at a+2 + E14 scale override"| BUILD["Beat Builder, Lane/Key Masking, CSA Credit Gate (beat 16)"]
    LOWQ["16 x DOT_P FP32 low_part_q"] -->|"C = +0 (high=0) or low_part_q[t] (high=1)"| BUILD
    BUILD -->|"On idx_fp4_beat.fire"| FAULT["Live Fault Check (Q scale, K scale, weight) -> issue_num_fault_o"]
    BUILD -->|"idx_fp4_beat (valid/ready, K64 mux)"| DOT["openbpu4_tc_dot_array (K64, l -> l+5)"]
    BUILD -->|"CSA beat 16 fire"| HALLOC["hi_bank_alloc_* + hi_bank_weights_o -> idx_reduce"]
    DOT -->|"idx_fp4_rsp_valid + idx_fp4_rsp at l+5"| RSP["Tag Capture (!tag.high -> low_part_q[tag.t]) & Mask Forward"]
    RSP -->|"dot_rsp_valid_o + dot_rsp_o (high=0,1)"| RED["openbpu4_idx_reduce"]
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) with **zero `#ifdef` forks**, `MAX_U = 64`, `KEY_GRP_SIZE = 16`, `BEATS_PER_CHUNK = 32`, and `DOT_LATENCY = 5`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="sram-read-schedule"></a>

### Registered Operand SRAM read schedule (`a -> a + 1 -> a + 2`) and stall safety

`openbpu4_idx_issue` reads from the `106 × 512`-bit synchronous `1R1W` Operand SRAM (`words 0..105`) housed in `openbpu4_idx_fetch` over a deterministic `2`-cycle read-to-offer pipeline:

- **Edge `a` (read grant):** `op_sram_rd_addr_o[6:0]` is decoded purely from registered state (`{state_q, init_step_q, chunk_q, beat_q, key_slot_q}` and `mode_q`) with **zero combinational dependency on `idx_fp4_beat_ready`** or native `K64` arbitration, preserving full-cycle BRAM address setup. During `ST_ISSUE`, `op_sram_rd_en_o` is gated on `idx_fp4_beat.fire` (`rd_cand && idx_fp4_beat_valid && idx_fp4_beat_ready`), issuing at most `1` read per edge and **zero speculative reads while stalled**.
- **Edge `a + 1` (latch capture):** `sram_rd_pipe_valid_q` and `sram_rd_pipe_dst_q` (latched on edge `a` whenever `op_sram_rd_en_o == 1'b1`) unconditionally capture `op_sram_rd_data_i` into the pre-reserved alternate latch on rising edge `a + 1`, independent of any stall at `a + 1`.
- **Edge `a + 2` (registered offer):** The newly written latch exits flip-flops directly into the beat builder at `a + 2` with **zero combinational SRAM-to-dot bypass**.

#### Operand SRAM address decode (`0..105`)

Let `slot_base = key_slot_q ? 7'd89 : 7'd72` (`slot 0` = words `72..88`; `slot 1` = words `89..105`). For vector pair start `v_pair = {chunk, p_pair, 1'b0}` (even vector index `0, 2, ..., 62`) and half `z ∈ {0, 1}`, and for `v_base = chunk * DOT_P`:

- **Q values (`words 0..63`):** `addr_q(v_pair, z) = 7'({v_pair[5:3], z[0], v_pair[2:1]})`, matching `8 * floor(v_pair / 8) + 4 * z + floor((v_pair mod 8) / 2)`. Even vector `v_pair` occupies `[255:0]`; odd vector `v_pair + 1` occupies `[511:256]`.
- **Q scales (`words 64..67`):** `addr_qscale(v_base) = 7'd64 + {5'd0, v_base[5:4]}` (`64 + (v_base >> 4)`). Vector `v = v_base + p` extracts `[32 * v[3:0] +: 32]` (`[15:0]` for `z = 0`, `[31:16]` for `z = 1`). Because `DOT_P ∈ {2, 4}` divides `16`, all `DOT_P` vectors of one chunk share one `qscale` line.
- **CSA weights (`words 68..71`, `mode_q == 2'd1` only):** `addr_weight(v_base) = 7'd68 + {5'd0, v_base[5:4]}` (`68 + (v_base >> 4)`). Head `v = v_base + p` extracts `[32 * v[3:0] +: 32]`.
- **Key values (`slot_base + 0..15`):** `slot_base + 7'({z[0], t_pair})` for half `z ∈ {0, 1}` and Key pair `t_pair = t[3:1] ∈ 0..7` (`[255:0]` for even Key `2*t_pair`; `[511:256]` for odd Key `2*t_pair + 1`).
- **Key scales (`slot_base + 16`):** `slot_base + 7'd16` (word `88` or `105`). Key `t ∈ 0..15` extracts `[32 * t +: 32]` (`[15:0]` for `z = 0`, `[31:16]` for `z = 1`).

#### Exact startup `0..9` cycle schedule (chunk `0` of every group)

When `grp_exec_start` pulses in `ST_IDLE`, `openbpu4_idx_issue` latches `{active_group_q, key_slot_q, active_live_q} <= grp_exec_cfg` and enters `ST_STARTUP` at `init_step_q = 4'd0` on the following clock edge (`relative edge 0`). Startup executes `10` deterministic cycles (`0..9`) and enters `ST_ISSUE` (`chunk_q = 5'd0`, `beat_q = 5'd0`) on `relative edge 10`:

| Relative edge (`init_step_q`) | SRAM read issued at edge `a` (`op_sram_rd_en_o`, `op_sram_rd_addr_o`) | Latch capture / override on edge `a` |
| ---: | --- | --- |
| `0` | `en = (mode_q != 2'd2)`, `addr = slot_base + 7'd16` (`K scale`, skipped in E14) | E14 (`mode_q == 2'd2`) writes `k_scale_latch_q <= {16{32'h7f7f_7f7f}}` |
| `1` | `en = (mode_q != 2'd2)`, `addr = 7'd64` (`Q scale`: `64 + (0 >> 4)`, skipped in E14) | Capture `op_sram_rd_data_i` -> `k_scale_latch_q` (if `mode_q != 2'd2`); E14 writes `q_latch_q[0][0].sa <= 32'h807e_807e` |
| `2` | `en = (mode_q == 2'd1)`, `addr = 7'd68` (`CSA weight`: `68 + (0 >> 4)`, mode `1` only) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][0..DOT_P-1].sa` (if `mode_q != 2'd2`) |
| `3` | `en = 1'b1`, `addr = 7'd0` (`Q pair 0, z = 0`: `v = 0, 1`) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][0..DOT_P-1].weight` (if `mode_q == 2'd1`) |
| `4` | `en = 1'b1`, `addr = 7'd4` (`Q pair 0, z = 1`: `v = 0, 1`) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][0..1].q_lo` |
| `5` | `en = (DOT_P == 4)`, `addr = 7'd1` (`Q pair 1, z = 0`: `v = 2, 3`, `DOT_P == 4` only) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][0..1].q_hi` |
| `6` | `en = (DOT_P == 4)`, `addr = 7'd5` (`Q pair 1, z = 1`: `v = 2, 3`, `DOT_P == 4` only) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][2..3].q_lo` (if `DOT_P == 4`) |
| `7` | `en = 1'b0` (latch capture alignment cycle) | Capture `op_sram_rd_data_i` -> `q_latch_q[0][2..3].q_hi` (if `DOT_P == 4`) |
| `8` | `en = 1'b1`, `addr = slot_base + 7'd0` (`B-pair 0 prefetch`, `z = 0, t = 0, 1`) | None |
| `9` | `en = 1'b0`; transitions `ST_STARTUP -> ST_ISSUE` (`chunk_q <= 0, beat_q <= 0`) | Capture `op_sram_rd_data_i` -> `b_latch_q[0]` (`B_latch[0]`) |

On relative edge `10`, `B_latch[0]`, `k_scale_latch_q`, and `Q_latch[0]` (`q_latch_q[0]`) are all registered and valid, so `idx_fp4_beat_valid` asserts for chunk `0`, beat `0`.

#### `32`-beat chunk loop (`beat_q = 0..31`) and ping-pong prefetch schedule

Within each chunk `chunk_q = 0..last_chunk_q`, define `high = beat_q[4]`, `t = beat_q[3:0]`, `k = beat_q[4:1]` (`0..15`), `has_next_chunk = (chunk_q < last_chunk_q)`, and `next_v_base = (chunk_q + 5'd1) * DOT_P`:

| Beat parity / index (`beat_q = 0..31`) | Active B latch read | Operand SRAM read on `idx_fp4_beat.fire` (`a`) | Capture target at `a + 1` |
| --- | --- | --- | --- |
| Even `beat_q = 2*k` (`k = 0..6`, `high = 0`) | `b_latch_q[k[0]][255:0]` | Always read `slot_base + k + 1` (low B pairs `1..7`) | `b_latch_q[~k[0]]` |
| Even `beat_q = 14` (`k = 7`, `high = 0`) | `b_latch_q[1][255:0]` | Always read `slot_base + 8` (high B pair `0`: `z = 1, t = 0, 1`) | `b_latch_q[0]` (`~k[0]`) |
| Even `beat_q = 2*k` (`k = 8..14`, `high = 1`) | `b_latch_q[k[0]][255:0]` | Always read `slot_base + k + 1` (high B pairs `9..15`) | `b_latch_q[~k[0]]` |
| Even `beat_q = 30` (`k = 15`, `high = 1`) | `b_latch_q[1][255:0]` | If `has_next_chunk`: read `slot_base + 0`; if `chunk_q == last_chunk_q`: suppress (`en = 0`) | `b_latch_q[0]` (if `has_next_chunk`) |
| Odd `beat_q = 1` (next Q scale) | `b_latch_q[0][511:256]` (releases `b_latch_q[0]`) | If `has_next_chunk && (mode_q != 2'd2)`: read `64 + (next_v_base >> 4)` | `q_latch_q[~chunk_q[0]][0..DOT_P-1].sa` |
| Odd `beat_q = 3` (next CSA weight) | `b_latch_q[1][511:256]` (releases `b_latch_q[1]`) | If `has_next_chunk && (mode_q == 2'd1)`: read `68 + (next_v_base >> 4)` | `q_latch_q[~chunk_q[0]][0..DOT_P-1].weight` |
| Odd `beat_q = 5` (next Q pair 0, `z = 0`) | `b_latch_q[0][511:256]` (releases `b_latch_q[0]`) | If `has_next_chunk`: read `addr_q(next_v_base, z=0)` | `q_latch_q[~chunk_q[0]][0..1].q_lo` |
| Odd `beat_q = 7` (next Q pair 0, `z = 1`) | `b_latch_q[1][511:256]` (releases `b_latch_q[1]`) | If `has_next_chunk`: read `addr_q(next_v_base, z=1)` | `q_latch_q[~chunk_q[0]][0..1].q_hi` |
| Odd `beat_q = 9` (next Q pair 1, `z = 0`) | `b_latch_q[0][511:256]` (releases `b_latch_q[0]`) | If `has_next_chunk && (DOT_P == 4)`: read `addr_q(next_v_base + 2, z=0)` | `q_latch_q[~chunk_q[0]][2..3].q_lo` |
| Odd `beat_q = 11` (next Q pair 1, `z = 1`) | `b_latch_q[1][511:256]` (releases `b_latch_q[1]`) | If `has_next_chunk && (DOT_P == 4)`: read `addr_q(next_v_base + 2, z=1)` | `q_latch_q[~chunk_q[0]][2..3].q_hi` |
| Odd `beat_q = 13..31` | `b_latch_q[k[0]][511:256]` (releases `b_latch_q[k[0]]`) | None (`en = 0`) | None |

**Stall safety across arbitrary native `K64` priority and CSA `hi_bank` credit stalls:**

1. **Zero read/write latch conflict at `a + 1`:** Every even fire at `a` writes `b_latch_q[~k[0]]` at `a + 1`, while edge `a + 1` presents `beat_q = 2*k + 1`, which reads exclusively from `b_latch_q[k[0]]`. Even if `beat_q = 2*k + 1` stalls for arbitrarily many cycles at `a + 1`, the returning read at `a + 1` safely captures into the already-released `b_latch_q[~k[0]]`, and no speculative SRAM read issues while stalled (`!idx_fp4_beat.fire`).
2. **Zero Q prefetch conflict or bubble:** Every odd fire `beat_q ∈ {1, 3, 5, 7, 9, 11}` writes only into the inactive alternate Q latch `q_latch_q[~chunk_q[0]]`, whose previous chunk (`chunk_q - 1`) already completed all beats and handed off `hi_bank_weights_o` on its `beat_q == 16` fire. The latest Q prefetch (`beat_q == 11`) captures at `a + 1` and settles `>= 20` beats before `chunk_q + 1` starts; the `chunk_q + 1` B-pair 0 prefetch (`beat_q == 30`) captures at `a + 1` (while `beat_q == 31` occupies at least `a + 1`) and is valid at `a + 2` before `chunk_q + 1` `beat_q == 0` can offer.

<a id="latches-and-beat"></a>

### Latch storage, packed types, beat construction, masking, and `l + 5` response routing

#### Local latch and register storage (`192 + 208 * DOT_P` bytes)

| Storage element | Organization | Bytes (`DOT_P = 4` / `DOT_P = 2`) | Role and lifetime |
| --- | --- | ---: | --- |
| `b_latch_q[0:1]` | `2 × 512` bits (`2 × 64 B`) | `128 B` / `128 B` | Ping-pong Key pair buffers `(t = 2k, 2k+1)` for active half `z`. Alternating B latch frees on odd fire and refills on next even fire. |
| `k_scale_latch_q` | `512` bits (`64 B`) | `64 B` / `64 B` | `16 × 32b` Key scales (`t = 0..15`) loaded once at startup step `0` (or `16'h7f7f` override in E14) and held for the group. |
| `q_latch_q[0:1][0:DOT_P-1]` | `2 × DOT_P × 72 B` (`64 B` Q + `4 B` `sa` + `4 B` `weight` per lane) | `576 B` / `288 B` | Ping-pong chunk Q/scale/weight buffers indexed by `chunk_q[0]`; active bank holds current chunk through `beat_q == 31`, alternate bank prefetches `chunk_q + 1` on odd fires `1..11`. |
| `low_part_q[0:15][0:DOT_P-1]` | `16 × DOT_P × 32` bits | `256 B` / `128 B` | FP32 low-half intermediates `u_t[p] = R_DOT64(Q[0:64], K[0:64], qs[0:2], ks[0:2], +0)` written at `e_lo(t) + 5` and read at `e_hi(t)`. |
| **Total named storage** | `192 + 208 * DOT_P` bytes | **`1,024 B` / `608 B`** | Matches [U250 storage budget](../verification.md#2-u250-implementation-prediction) (`144P + 64P + 192` bytes). |

#### Packed interface types (`openbpu4_pkg`, high to low)

All fields pack MSB-to-LSB with array element `0` in low bits and little-endian byte order:

1. **`idx_grp_req_t` (`22` bits):**

   | Field | Bits | Position | Definition |
   | --- | ---: | ---: | --- |
   | `group` | `16` | `[21:6]` | Logical `16`-Key group index (`0..32,759`). |
   | `slot` | `1` | `[5]` | Operand SRAM Key slot (`0` -> words `72..88`; `1` -> words `89..105`). |
   | `live` | `5` | `[4:0]` | Active Key count in group (`1..16`; Key `t` live iff `{1'b0, t} < live`). |

2. **`idx_dot_tag_t` (`17` bits, carried inside `dot_fp4_beat_t.tag` and `idx_fp4_rsp_t.tag`):**

   | Field | Bits | Position | Definition |
   | --- | ---: | ---: | --- |
   | `zero` | `6` | `[16:11]` | Reserved zero (`6'd0`). |
   | `key_slot` | `1` | `[10]` | Active Key slot (`key_slot_q`). |
   | `chunk` | `5` | `[9:5]` | Chunk ordinal within group (`0..31`). |
   | `high` | `1` | `[4]` | K64 half selector (`0 = K[0:64]` low, `1 = K[64:128]` high). |
   | `t` | `4` | `[3:0]` | Local Key ordinal within group (`0..15`). |

3. **`dot_fp4_beat_t` (`289 + 304 * DOT_P` bits: `1,505` for `DOT_P = 4`, `897` for `DOT_P = 2`), `idx_fp4_rsp_t` (`17 + 32 * DOT_P` bits: `145` / `81`), `idx_dot_chk_rsp_t` (`17 + 33 * DOT_P` bits: `149` / `83`), `idx_num_fault_t` (`26` bits), and `idx_issue_perf_t` (`160` bits):**

   | Type | Packed fields (high to low) | Bit counts | Total bits |
   | --- | --- | --- | ---: |
   | `dot_fp4_beat_t` | `tag` (`idx_dot_tag_t`), `a` (`DOT_P × 256b`), `b` (`256b`), `sa` (`DOT_P × 16b`), `sb` (`16b`), `c` (`DOT_P × 32b`) | `17`, `256*DOT_P`, `256`, `16*DOT_P`, `16`, `32*DOT_P` | `289 + 304*DOT_P` |
   | `idx_fp4_rsp_t` | `tag` (`idx_dot_tag_t`), `data` (`DOT_P × 32b`) | `17`, `32*DOT_P` | `17 + 32*DOT_P` |
   | `idx_dot_chk_rsp_t` | `tag` (`idx_dot_tag_t`), `mask` (`DOT_P` bits), `data` (`DOT_P × 32b`) | `17`, `DOT_P`, `32*DOT_P` | `17 + 33*DOT_P` |
   | `idx_num_fault_t` | `valid` (`[25]`), `group` (`[24:9]`), `lane` (`[8:3]`), `field` (`[2:0]`) | `1`, `16`, `6`, `3` | `26` |
   | `idx_issue_perf_t` | `k64_fires` (`[159:128]`), `useful_lanes` (`[127:96]`), `stall_missing_operand_cycles` (`[95:64]`), `stall_native_prio_cycles` (`[63:32]`), `stall_hi_bank_credit_cycles` (`[31:0]`) | `32`, `32`, `32`, `32`, `32` | `160` |

   The five CTA-scoped performance counters in `idx_issue_perf_o` are mutually exclusive and partition every active cycle (`state_q != ST_IDLE`): `stall_missing_operand_cycles` counts `state_q == ST_STARTUP` cycles (`0..9`); `stall_hi_bank_credit_cycles` counts `ST_ISSUE` cycles gated by `(mode_q == 2'd1) && (beat_q == 5'd16) && !hi_bank_free_i[chunk_q[0]]`; `stall_native_prio_cycles` counts `ST_ISSUE` cycles with `idx_fp4_beat_valid && !idx_fp4_beat_ready`; and `k64_fires` / `useful_lanes` increment on `idx_fp4_beat.fire` (`useful_lanes` adds popcount of `lane_live & {DOT_P{key_live}}`). `openbpu4_core_top` snapshots CTA totals right before `cta_clear`, accumulates 64-bit run totals across CTAs, and derives simultaneous `K16`/`IDX` fires from `wide_beat.fire && idx_fp4_beat.fire`.

#### E14 mode-2 override, beat construction, and safe masking

- **E14 mode-2 override (`mode_q == 2'd2`):** Skip Key scale, Q scale, and weight SRAM reads (`op_sram_rd_en_o = 1'b0` in startup steps `0..2`). On live lane `p = 0` (`v = 0`, `U_q = 1`), inject `qs = [126, 128, 126, 128]` -> `sa = 16'h807e` (`{8'd128, 8'd126}`) for both halves `z = 0, 1` (`q_latch_q[0][0].sa = 32'h807e_807e`), and inject `ks = [127, 127, 127, 127]` -> `sb = 16'h7f7f` (`{8'd127, 8'd127}`) for both halves (`k_scale_latch_q = {16{32'h7f7f_7f7f}}`).
- **Beat construction (`state_q == ST_ISSUE`):**
  Let `high = beat_q[4]`, `t = beat_q[3:0]`, `k = beat_q[4:1]`, `key_live = ({1'b0, t} < active_live_q)`, and for each lane `p = 0..DOT_P-1`:
  - `v[p] = (DOT_P == 4) ? {chunk_q[3:0], p[1:0]} : {chunk_q[4:0], p[0]}` (`6` bits, `0..63`)
  - `lane_live[p] = ({1'b0, v[p]} < U_q)`
  - `lane_beat_live[p] = lane_live[p] && key_live`
  Drive `idx_fp4_beat` fields directly from registered latches:
  - `tag = {6'd0, key_slot_q, chunk_q, high, t}`
  - `b = key_live ? (t[0] ? b_latch_q[k[0]][511:256] : b_latch_q[k[0]][255:0]) : 256'd0`
  - `sb = key_live ? (high ? k_scale_latch_q[32*t + 16 +: 16] : k_scale_latch_q[32*t +: 16]) : 16'h7f7f`
  - For each `p = 0..DOT_P-1`:
    - `a[p] = lane_beat_live[p] ? (high ? q_latch_q[chunk_q[0]][p].q_hi : q_latch_q[chunk_q[0]][p].q_lo) : 256'd0`
    - `sa[p] = lane_beat_live[p] ? (high ? q_latch_q[chunk_q[0]][p].sa[31:16] : q_latch_q[chunk_q[0]][p].sa[15:0]) : 16'h7f7f`
    - `c[p] = (lane_beat_live[p] && high) ? low_part_q[t][p] : 32'h0000_0000` (injecting `+0.0` on low beats `high = 0` and masked lanes/keys, and `low_part_q[t][p]` on live high beats `high = 1`).
  Safe zeros and unit scales (`16'h7f7f`, `2^0 = 1.0`) guarantee that masked lanes and padding Keys evaluate cleanly to `+0.0` in [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) with zero special-value contamination.

#### Credit & sink reservations, CSA `hi_bank` gating, and `l + 5` response routing

1. **Intra-chunk and inter-chunk `low_part_q` hazard safety:**
   - Within chunk `chunk_q`, low beat `t` fires at `e_lo(t)` and writes `low_part_q[t]` on rising edge `e_lo(t) + 5` (register value visible at `e_lo(t) + 6`). Because beats `0..31` issue strictly sequentially, high beat `t` (`beat_q = 16 + t`) fires at `e_hi(t) >= e_lo(t) + 16`, providing **`>= 11` cycles** of margin from capture (`e_lo(t) + 5`) to read (`e_hi(t)`) with zero intra-chunk feedback bubbles.
   - Across consecutive chunks `chunk_q -> chunk_q + 1`, chunk `chunk_q + 1` starts `beat_q = 0` only after chunk `chunk_q` has fired all `16` high beats (`e_hi(15)`). Even with zero inter-chunk bubble (beat `0` of `chunk_q + 1` firing at `e_hi(15) + 1`), all `16` prior high responses from `chunk_q` return by `e_hi(15) + 5`, strictly before `chunk_q + 1`'s earliest `low_part_q[0]` capture at `e_hi(15) + 6` (`e_next_lo(t) + 5 >= e_hi(t) + 21`). `openbpu4_idx_issue` maintains `outstanding_rsp_cnt_q[2:0]` (`0..5`, updated on every `idx_fp4_beat.fire` / `idx_fp4_rsp_valid`) and per-beat `hi_rsp_pending_q[15:0]` (for the *current* chunk's `t = 0..15`) alongside `prev_hi_rsp_pending_q[15:0]` (tracking unreturned high responses from the *previous* chunk) to assert that every `low_part_q[t]` write sees zero unreturned prior-chunk high responses and zero unreturned same-index (`t`) current-chunk high responses while preserving the exact zero-bubble `16 + 32*G` (MSA) and `10 + 32*G + 128` (CSA) group cadence. Groups never overlap in `openbpu4_idx_issue` (`idx_ctrl` waits for `issue_drained_o == 1` with `outstanding_rsp_cnt_q == 3'd0` before starting the next group).
2. **CSA `hi_bank` reservation (`mode_q == 2'd1`):**
   - Low beats (`beat_q = 0..15`) issue regardless of `hi_bank_free_i`.
   - At `beat_q == 5'd16` (`high = 1, t = 0`), `idx_fp4_beat_valid` is gated on **`hi_bank_free_i[chunk_q[0]] == 1'b1`**. If `hi_bank_free_i[chunk_q[0]] == 1'b0`, `idx_fp4_beat_valid` stays `1'b0` (causing no spurious offer or native stall attribution). Because `openbpu4_idx_issue` is the sole allocator of both high-result banks, once `hi_bank_free_i[chunk_q[0]] == 1'b1` it remains high until `beat_q == 16` fires.
   - On `beat_q == 5'd16` fire (`idx_fp4_beat.fire` in CSA mode), pulse `hi_bank_alloc_valid_o = 1'b1` with `hi_bank_alloc_par_o = chunk_q[0]` and `hi_bank_weights_o = {q_latch_q[chunk_q[0]][DOT_P-1].weight, ..., q_latch_q[chunk_q[0]][0].weight}`, reserving bank `chunk_q[0]` for all `16` high beats (`beat_q = 16..31`) of the chunk.
3. **Non-stalling `l + 5` response capture and forwarding (`idx_fp4_rsp_valid`):**
   - When `idx_fp4_rsp_valid == 1'b1`:
     - If `!idx_fp4_rsp.tag.high` (`high == 0`), write `low_part_q[idx_fp4_rsp.tag.t][p] <= idx_fp4_rsp.data[p]` for `p = 0..DOT_P-1`.
     - Assert `dot_rsp_valid_o = 1'b1` for **both** `tag.high == 0` and `tag.high == 1`, driving `dot_rsp_o.tag = idx_fp4_rsp.tag`, `dot_rsp_o.data = idx_fp4_rsp.data`, and `dot_rsp_o.mask[p] = rsp_lane_live[p] && rsp_key_live`.
     - **Tag-derived mask invariant:** `rsp_lane_live[p]` MUST use **`idx_fp4_rsp.tag.chunk`** (`((DOT_P == 4 ? {tag.chunk[3:0], p[1:0]} : {tag.chunk[4:0], p[0]}) < U_q)`) rather than `chunk_q`, and `rsp_key_live` uses `{1'b0, tag.t} < active_live_q`. During a zero-bubble chunk transition, beats `27..31` of `chunk_q - 1` return at `l + 5` after `chunk_q` has already incremented; deriving `mask` from `tag.chunk` prevents tail-lane mask corruption on partial final chunks.

<a id="live-fault-checks"></a>

### Live `ERR_IDX_DATA` numeric fault detection

Per [drain and failure rules](../proposal.md#drain), `openbpu4_idx_issue` detects illegal live input scales and nonfinite live CSA weights **strictly on `idx_fp4_beat.fire`** (`(state_q == ST_ISSUE) && idx_fp4_beat_valid && idx_fp4_beat_ready`), **never** on returning L2 replies, prefetched alternate latches (`q_latch_q[~chunk_q[0]]`), idle Key slots, masked tail lanes (`!lane_live[p]`), or masked padding Keys (`!key_live[t]`):

| Field code | Target field | Active condition on `idx_fp4_beat.fire` | `lane[5:0]` reported | Fault predicate |
| --- | --- | --- | --- | --- |
| `3'd0` | `Q scale` | `lane_live[p] && key_live[t] && (mode_q != 2'd2)` | `v[p]` (`chunk_q * DOT_P + p`, `0..63`) | Active `sa` halfword has `8'hFF` in either `UE8M0` byte: `(sa_raw[p][7:0] == 8'hFF) \|\| (sa_raw[p][15:8] == 8'hFF)` (`qscale_lo` on `high=0` checked from `beat_q == 0`, `qscale_hi` on `high=1` checked from `beat_q == 16`). |
| `3'd1` | `K scale` | `key_live[t] && (mode_q != 2'd2)` | `{2'd0, t}` (`0..15`) | Active `sb` halfword has `8'hFF` in either `UE8M0` byte: `(sb_raw[7:0] == 8'hFF) \|\| (sb_raw[15:8] == 8'hFF)` (`kscale_lo` on `high=0`, `kscale_hi` on `high=1`). |
| `3'd2` | `weight` | `lane_live[p] && key_live[t] && (mode_q == 2'd1)` | `v[p]` (`chunk_q * DOT_P + p`, `0..63`) | IEEE binary32 NaN or Inf exponent: `q_latch_q[chunk_q[0]][p].weight[30:23] == 8'hFF`. |

- **Deterministic `(lane, field)` tie-breaking:** On every `idx_fp4_beat.fire`, multiple lanes `p = 0..DOT_P-1` and fields `{0, 1, 2}` may fault simultaneously. Resolve the winning fault by **lowest `lane` first, then lowest `field`** (`0 -> 1 -> 2`):
  1. For each `p = 0..DOT_P-1`, field `3'd0` (`Q scale`) precedes `3'd2` (`weight`). Since `v[0] < v[1] < ... < v[DOT_P-1]`, priority-encoding the lowest active `p` directly yields the minimum `(best_p_lane, best_p_field)`.
  2. Compare `(best_p_lane, best_p_field)` against `( {2'd0, t}, 3'd1 )`: select `(best_p_lane, best_p_field)` iff `!kscale_err || (best_p_lane < {2'd0, t}) || ((best_p_lane == {2'd0, t}) && (best_p_field == 3'd0))`; otherwise select `({2'd0, t}, 3'd1)`.
- **Abort independence:** Emit `issue_num_fault_o = {1'b1, active_group_q, min_lane, min_field}` combinationally on `idx_fp4_beat.fire` (and `26'd0` otherwise) **without gating on any cluster/core `abort_i` signal**, avoiding combinational fault/abort feedback loops and preserving exact lowest-`(group, lane, field)` arbitration in `openbpu4_idx_ctrl`.

### Reset, drain, and SVA rules

- **`rst_n` and `cta_clear`:** Synchronous active-low `!rst_n` and synchronous `cta_clear` reset `state_q <= ST_IDLE`, `init_step_q <= 4'd0`, `chunk_q <= 5'd0`, `beat_q <= 5'd0`, `mode_q <= 2'd0`, `U_q <= 7'd0`, `last_chunk_q <= 5'd0`, `active_group_q <= 16'd0`, `key_slot_q <= 1'b0`, `active_live_q <= 5'd0`, `sram_rd_pipe_valid_q <= 1'b0`, `sram_rd_pipe_dst_q <= '0`, `outstanding_rsp_cnt_q <= 3'd0`, `hi_rsp_pending_q <= 16'h0000`, `prev_hi_rsp_pending_q <= 16'h0000`, and all five `idx_issue_perf_o` counters to `'0`. Bulk operand latches (`b_latch_q`, `k_scale_latch_q`, `q_latch_q`, `low_part_q`) need no reset. `job_init_valid` updates `mode_q`, `U_q`, and `last_chunk_q` without resetting CTA-scoped `idx_issue_perf_o` counters.
- **Drain predicate (`issue_drained_o`):** `issue_drained_o = (state_q == ST_IDLE) && !sram_rd_pipe_valid_q && (outstanding_rsp_cnt_q == 3'd0)`. `openbpu4_idx_ctrl` asserts `grp_exec_start` only when `issue_drained_o == 1'b1`, and CTA teardown (`cta_clear`) requires `issue_drained_o == 1'b1` (which covers `J = 0` empty bypass where `state_q` remains `ST_IDLE`).
- **SVA properties (checked on rising `clk` when `rst_n` is high):**
  1. **Single-port SRAM and stall discipline:** At most `1` read per edge (`op_sram_rd_en_o` active only in valid `ST_STARTUP` cycles `{0..6, 8}` or on `idx_fp4_beat.fire` during `ST_ISSUE`); `(state_q == ST_ISSUE && !(idx_fp4_beat_valid && idx_fp4_beat_ready)) |-> !op_sram_rd_en_o`; and `op_sram_rd_addr_o` is invariant to `idx_fp4_beat_ready`.
  2. **CSA credit gate and single allocation:** `(state_q == ST_ISSUE && mode_q == 2'd1 && beat_q == 5'd16 && !hi_bank_free_i[chunk_q[0]]) |-> !idx_fp4_beat_valid`; and `hi_bank_alloc_valid_o == ((state_q == ST_ISSUE) && (mode_q == 2'd1) && (beat_q == 5'd16) && idx_fp4_beat.fire)`.
  3. **Stable stalled offer:** `(idx_fp4_beat_valid && !idx_fp4_beat_ready) |=> idx_fp4_beat_valid && $stable(idx_fp4_beat_payload)`.
  4. **Masking and fault isolation:** Whenever `!lane_live[p]`, `idx_fp4_beat.a[p] == 256'd0 && idx_fp4_beat.sa[p] == 16'h7f7f && idx_fp4_beat.c[p] == 32'd0`; whenever `!key_live[t]`, `idx_fp4_beat.b == 256'd0 && idx_fp4_beat.sb == 16'h7f7f`; `issue_num_fault_o.valid |-> (state_q == ST_ISSUE && idx_fp4_beat_valid && idx_fp4_beat_ready)` and never fires on masked lanes, masked Keys, `E14` mode `2`, or prefetched latches (`q_latch_q[~chunk_q[0]]`); and `issue_num_fault_o` has no dependency on `abort_i`.
  5. **Partial register safety and accounting:** `outstanding_rsp_cnt_q <= 3'd5`; `(idx_fp4_rsp_valid && !idx_fp4_rsp.tag.high) |-> (!hi_rsp_pending_q[idx_fp4_rsp.tag.t] && (prev_hi_rsp_pending_q == 16'h0000))`; every high beat fires at least `16` cycles after its matching low beat (`e_hi(t) >= e_lo(t) + 16`); `grp_exec_start |-> issue_drained_o`; and `cta_clear |-> issue_drained_o`.

## Submodules

None.
