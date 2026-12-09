# openbpu4_idx_issue

## Description

The issue unit reads the [fetcher's operand SRAM](openbpu4_idx_fetch.md), stages the active Q vectors and Key pairs, and drives the existing [K64 port](../../../rtl/openbpu4/baseline/openbpu4_tc_dot_array.sv). One group contains up to 16 live Keys. Let `U` be the number of MSA rows, 64 CSA heads or one E14 row. After ten startup edges, each of `G = ceil(U / DOT_P)` chunks launches 16 low halves followed by 16 high halves. The unit stores low results for feedback and forwards both halves with live masks to [the reducer](openbpu4_idx_reduce.md). A single implementation supports `DOT_P = 4` (Sim) and `2` (FPGA).

<a id="issue-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core top | Rising edge samples FSM state, SRAM read pipeline, operand latches, `low_part_q`, `outstanding_rsp_cnt_q`, and performance counters. |
| `rst_n` | Input | `1` bit | Core top | Active-low synchronous local reset, including cluster abort. Clears control, outstanding responses and CTA counters while bulk payloads may remain stale. |
| `abort_i` | Input | `1` bit | [IDX top](openbpu4_idx_top.md) | Includes the same-edge cluster fault. Cancels new actions and held offers while preserving combinational fault detection and responses due on this edge. |
| `cta_active_i` | Input | `1` bit | [IDX top](openbpu4_idx_top.md) | Qualifies updates to local CTA counters only. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse after full drain (`issue_drained_o == 1`); clears residual job/group state and CTA-scoped perf counters. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on job admission (`idx_start_valid`); latches `mode_q`, `U_q`, and `last_chunk_q` from `job_cfg` while preserving CTA-scoped perf counters (`J == 0` never asserts `grp_exec_start`). |
| `job_cfg` | Input | [`idx_job_cfg_t`](openbpu4_idx_ctrl.md#ctrl-types) (`351` bits) | `openbpu4_idx_ctrl` | Sample `mode`, `rows[5:0]` and `last_chunk` on `job_init_valid`. MSA (mode 0) zero-extends `rows` (1..32) to `U_q[6:0]`. CSA (mode 1) and E14 (mode 2) both encode `rows = 1`. Mode selects `U_q = 7'd64` for CSA and `7'd1` for E14. |
| `grp_exec_start` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse starting execution of one ready `16`-Key group when `issue_drained_o == 1`; transitions `ST_IDLE -> ST_STARTUP` (`init_step_q <= 0`). |
| `grp_exec_cfg` | Input | [`idx_grp_req_t`](#latches-and-beat) (`22` bits) | `openbpu4_idx_ctrl` | Sampled on `grp_exec_start` (`{group:16, slot:1, live:5}`), fixing logical group ID, Operand SRAM Key slot `0/1`, and live Key count `1..16`. |
| `issue_num_fault_o` | Output | [`idx_num_fault_t`](#latches-and-beat) (`26` bits) | `openbpu4_idx_ctrl` | Combinational live input fault on `would_fire`, independent of `abort_i` and local `rst_n`. Drive zero when no fault qualifies. |
| `issue_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered-state level: `(state_q == ST_IDLE) && !sram_rd_pipe_valid_q && (outstanding_rsp_cnt_q == 3'd0)`. |
| `op_sram_rd_en_o` | Output | `1` bit | `openbpu4_idx_fetch` | Read enable for scheduled startup steps or a scheduled prefetch on `idx_fp4_beat.fire`. Suppressed on reset or abort. |
| `op_sram_rd_addr_o` | Output | `7` bits | `openbpu4_idx_fetch` | Word address `0..105` decoded purely from registered `{state_q, init_step_q, chunk_q, beat_q, key_slot_q}` (`mode_q`); independent of native `K64` arbitration. |
| `op_sram_rd_data_i` | Input | `512` bits | `openbpu4_idx_fetch` | Synchronous Operand SRAM read data arriving at `a + 1` for a read granted at `a`; captured into the pre-reserved latch at `a + 1`. |
| `idx_fp4_beat_valid` | Output | `1` bit | Dot array via IDX top and tensor | Offer the payload when eligible and uncancelled. |
| `idx_fp4_beat` | Output | [`dot_fp4_beat_t`](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-types) (`289 + 304*DOT_P` bits, `1,505` / `897`) | [Dot array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Hold valid and payload through stalls until fire or cancellation. Only a committed fire creates a response obligation. |
| `idx_fp4_beat_ready` | Input | `1` bit | Dot array | Raw arbitration result from the tensor wrapper based on native K64 priority and leaf capacity, independent of IDX valid, `abort_i` and local `rst_n`. |
| `idx_fp4_rsp_valid` | Input | `1` bit | Dot array | Non-stalling return at `l + 5` for each fire at `l` unless cancelled earlier. A return already due is visible even on the abort edge. |
| `idx_fp4_rsp` | Input | [`idx_fp4_rsp_t`](#latches-and-beat) (`17 + 32*DOT_P` bits: `145` / `81`) | [openbpu4_tc_dot_array](../../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md) | Delivered at `l + 5` alongside `idx_fp4_rsp_valid` (`{tag:17, data[DOT_P]:32*DOT_P}`). |
| `hi_bank_free_i` | Input | `2` bits | `openbpu4_idx_reduce` | Pre-edge availability level for CSA `16 × DOT_P` high-result banks `0` and `1`; gates CSA `beat_q == 16` offer (`hi_bank_free_i[chunk_q[0]]`). |
| `hi_bank_alloc_valid_o` | Output | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse on CSA (`mode_q == 2'd1`) `beat_q == 16` fire (`idx_fp4_beat.fire`); reserves bank `chunk_q[0]` and transfers `DOT_P` weights. |
| `hi_bank_alloc_par_o` | Output | `1` bit | `openbpu4_idx_reduce` | Target CSA high-result bank parity `chunk_q[0]`, driven alongside `hi_bank_alloc_valid_o`. |
| `hi_bank_weights_o` | Output | `DOT_P × 32` bits (`128` / `64` bits) | `openbpu4_idx_reduce` | `DOT_P` FP32 CSA weights from `q_latch_q[chunk_q[0]][0..DOT_P-1].weight`, driven alongside `hi_bank_alloc_valid_o`. |
| `dot_rsp_valid_o` | Output | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse forwarding every `l + 5` `idx_fp4_rsp_valid` (both `high == 0` and `high == 1`) with zero backpressure. |
| `dot_rsp_o` | Output | [`idx_dot_chk_rsp_t`](#latches-and-beat) (`17 + 33*DOT_P` bits: `149` / `83`) | `openbpu4_idx_reduce` | Driven alongside `dot_rsp_valid_o` (`{tag:17, mask:DOT_P, data:32*DOT_P}`); `mask[p]` derived from `tag.chunk` and `tag.t`. |
| `idx_issue_perf_o` | Output | [`idx_issue_perf_t`](#latches-and-beat) (`320` bits) | `openbpu4_idx_top` | Five registered `64`-bit CTA counters for K64 fires, useful lanes and three stall causes. |
| `useful_lanes_inc_o[2:0]` | Output | `3` bits | `openbpu4_idx_top` | Number of live lanes on a committed fire, zero otherwise. |
| `issue_stall_mask_o[2:0]` | Output | `3` bits | `openbpu4_idx_top` | Combinational `{missing_operand, native_prio, hi_bank_credit}` for same-edge attribution. |

```mermaid
flowchart LR
    CTRL["idx_ctrl: job_init_valid / grp_exec_start"] --> FSM["Registered State (state_q, init_step_q, chunk_q, beat_q, key_slot_q)"]
    FSM -->|"op_sram_rd_addr_o (registered decode)"| SRAM["106 x 512b Operand SRAM in idx_fetch (grant a -> data a+1)"]
    FSM -->|"ST_STARTUP or fire-gated op_sram_rd_en_o"| SRAM
    SRAM -->|"op_sram_rd_data_i at a+1"| LATCH["Latches: B_latch[0:1], K_scale_latch, Q_latch[0:1]"]
    LATCH -->|"Read at a+2 + E14 scale override"| BUILD["Beat Builder, Lane/Key Masking, CSA Credit Gate (beat 16)"]
    LOWQ["16 x DOT_P FP32 low_part_q"] -->|"C = +0 (high=0) or low_part_q[t] (high=1)"| BUILD
    BUILD -->|"issue_candidate"| CHECK["would_fire"]
    ARB["Raw native priority and leaf capacity"] -->|"idx_fp4_beat_ready"| CHECK
    CHECK --> FAULT["Live scale and weight checks -> issue_num_fault_o"]
    FAULT --> ABORT["Cluster abort"]
    ABORT -->|"Cancel new work"| COMMIT["Gate valid, commit on ready"]
    BUILD -->|"issue_candidate and payload"| COMMIT
    ARB -->|"idx_fp4_beat_ready"| COMMIT
    COMMIT -->|"idx_fp4_beat.fire"| DOT["openbpu4_tc_dot_array (K64, l -> l+5)"]
    COMMIT -->|"CSA beat 16 fire"| HALLOC["hi_bank_alloc_* + hi_bank_weights_o -> idx_reduce"]
    DOT -->|"idx_fp4_rsp_valid + idx_fp4_rsp at l+5"| RSP["Tag Capture (!tag.high -> low_part_q[tag.t]) & Mask Forward"]
    RSP -->|"dot_rsp_valid_o + dot_rsp_o (high=0,1)"| RED["openbpu4_idx_reduce"]
```

## Functionality

Pass `DOT_P` (4 for Sim and 2 for FPGA) from the parent. Use local constants `MAX_U = 64`, `KEY_GRP_SIZE = 16`, `BEATS_PER_CHUNK = 32`, and `DOT_LATENCY = 5`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

### Arbitration, cancellation and issue progress

Compute the following from pre-edge state. `operands_valid` requires all operands used by this beat, including the low partial for each live high lane. Masked operands and E14 constants need no SRAM data. The schedule below makes `operands_valid` true throughout normal `ST_ISSUE` operation. Use registered bank availability even on a bank release or abort edge.

```text
needs_bank          = (mode_q == 2'd1) && (beat_q == 5'd16)
credit_ok           = !needs_bank || hi_bank_free_i[chunk_q[0]]
issue_candidate     = (state_q == ST_ISSUE) && operands_valid && credit_ok
idx_fp4_beat_ready  = !fp4_beat_valid_raw && (&fp4_leaf_req_ready_raw)
would_fire          = issue_candidate && idx_fp4_beat_ready
cancel              = !rst_n || abort_i || cta_clear
idx_fp4_beat_valid  = issue_candidate && !cancel
idx_fp4_beat.fire   = idx_fp4_beat_valid && idx_fp4_beat_ready
```

In the [MMA engine](../../../rtl/openbpu4/baseline/openbpu4_tc_mma_engine.sv), `fp4_beat_valid_raw` denotes the existing `operands_ready && cmd.fmt == 2'd2`. Include same-edge SMEM forwarding, registered TMEM operands and first-beat D credit. A queued native command without those operands or credit does not claim K64. The [dot array](../../../rtl/openbpu4/baseline/openbpu4_tc_dot_array.sv) connects every leaf's response ready to one. Each [elastic stage](../../../rtl/allegro/common/blackwell_pipeline_reg.sv) computes `in_ready = !out_valid || out_ready`, so all lanes are ready every edge. The raw native offer and leaf capacity precede all abort and local reset gates. Neither `issue_candidate` nor `would_fire` depends on `cancel` or the committed beat. A [live fault](#live-fault-checks) can therefore assert `abort_i` on its detection edge without removing its own cause.

Only `idx_fp4_beat.fire` advances the beat, launches an issue-stage prefetch or allocates a CSA high bank. Beat `31` advances to beat `0` of the next chunk or returns to `ST_IDLE` after the last chunk. Keep group metadata valid through the final response. Cancellation suppresses startup reads too and discards pending local work at the edge. The schedules below assume no cancellation.

#### Shared issue and independent returns

The [baseline tensor wrapper](../../../rtl/openbpu4/baseline/openbpu4_tensor.sv) ties off the IDX ports. With IDX enabled route them through tensor and the asynchronous subsystem without adding a request or response register. Preserve the native wide path and K64 priority mux. With IDX disabled retain the tie-offs.

| Native offer | IDX candidate on a normal edge | Accepted transactions | Responses five edges later |
| --- | --- | --- | --- |
| None | Yes | IDX K64 | IDX only |
| K16 | Yes | Native K16 and IDX K64 | Native assembler and IDX, independently |
| K64 | Yes | Native K64, IDX holds its offer | Native assembler only |
| Either format | No | Native only | Native assembler only |

At fire `l`, the array shifts the K64 source into `is_idx_q[0]` and the opaque tag into `f_tag_q[0]`. The five [FP4 stages](../../../rtl/allegro/dot/blackwell_fp4_dot.sv) and matching metadata advance through `l+4`. At `l+5`, route `f_rsp[0] && is_idx_q[4]` to IDX with `{f_tag_q[4], f_data}`. The native assembler sees only `w_rsp[0] || (f_rsp[0] && !is_idx_q[4])`. The native issuer offers one format per edge, so the two native sources cannot collide. If a K16 slice ends on an IDX return, enqueue its D slice even when the IDX tag's low bit is zero. An IDX return alone leaves a partially assembled native slice unchanged, even if its tag looks like a native last beat. IDX consumes no D credit, dependency record, TMEM port or native commit bit.

For example, with no native work, launch one IDX beat at `l`. At `l+1`, [WAIT_MMA](../../../rtl/openbpu4/baseline/openbpu4_cmd_router.sv) sees `!mma_any_live_i && !commit_any_live_i`, while combined `empty_o` stays low through `l+5`. In the [tensor integration](openbpu4_idx_top.md#raw-arbitration), drive `native_empty_o = !(|w_valid_q) && !(|(f_valid_q & ~is_idx_q)) && !assembling_q` at the array. Use it for the tensor's native assertion and the engine's `dot_empty_i`, preserving the existing D-FIFO check. Route combined `empty_o` through `tensor.dot_empty_o` to `router.dot_empty_i`. Require both combined emptiness and IDX drain for CTA close. A final launch can see pre-edge emptiness, so emptiness by itself cannot authorize teardown. Ordinary `cta_clear` leaves the shared stages intact. Synchronous core reset invalidates both pipelines and source history, including on abort.

Without cancellation, one K64 opportunity per pending IDX beat suffices for progress. The timed attention consumer issues K16 only. A continuous stream of native K64 offers can starve IDX. There is no finite bound under arbitrary contention. No native requester waits for IDX to surrender a credit or complete a return.

<a id="sram-read-schedule"></a>

### Registered Operand SRAM read schedule (`a -> a + 1 -> a + 2`) and stall safety

`openbpu4_idx_issue` reads from the `106 × 512`-bit synchronous `1R1W` Operand SRAM (`words 0..105`) housed in `openbpu4_idx_fetch` over a deterministic `2`-cycle read-to-offer pipeline:

- **Edge `a` (read grant):** `op_sram_rd_addr_o[6:0]` is decoded purely from registered state (`{state_q, init_step_q, chunk_q, beat_q, key_slot_q}` and `mode_q`) with **zero combinational dependency on `idx_fp4_beat_ready`** or native `K64` arbitration, preserving full-cycle BRAM address setup. During `ST_ISSUE`, `op_sram_rd_en_o` is gated on `idx_fp4_beat.fire` (`rd_cand && idx_fp4_beat_valid && idx_fp4_beat_ready`), issuing at most `1` read per edge and **zero speculative reads while stalled**.
- **Edge `a + 1` (latch capture):** `sram_rd_pipe_valid_q` and `sram_rd_pipe_dst_q` (latched on edge `a` whenever `op_sram_rd_en_o == 1'b1`) capture `op_sram_rd_data_i` into the reserved latch unless cancelled on rising edge `a + 1`, independent of any stall at `a + 1`.
- **Edge `a + 2` (registered offer):** The newly written latch exits flip-flops directly into the beat builder at `a + 2` with **zero combinational SRAM-to-dot bypass**.

#### Operand SRAM address decode (`0..105`)

Let `slot_base = key_slot_q ? 7'd89 : 7'd72` (`slot 0` = words `72..88`; `slot 1` = words `89..105`). For each half `z ∈ {0, 1}`, use six-bit vector indices `v_base = chunk * DOT_P` and `v_pair = v_base + 2 * p_pair`. The pair index `p_pair` ranges from `0` through `DOT_P / 2 - 1` (only `0` for `DOT_P = 2`, `0` or `1` for `DOT_P = 4`).

- **Q values (`words 0..63`):** `addr_q(v_pair, z) = 7'({v_pair[5:3], z[0], v_pair[2:1]})`, matching `8 * floor(v_pair / 8) + 4 * z + floor((v_pair mod 8) / 2)`. Even vector `v_pair` occupies `[255:0]`; odd vector `v_pair + 1` occupies `[511:256]`.
- **Q scales (`words 64..67`):** `addr_qscale(v_base) = 7'd64 + {5'd0, v_base[5:4]}` (`64 + (v_base >> 4)`). Vector `v = v_base + p` extracts `[32 * v[3:0] +: 32]` (`[15:0]` for `z = 0`, `[31:16]` for `z = 1`). Because `DOT_P ∈ {2, 4}` divides `16`, all `DOT_P` vectors of one chunk share one `qscale` line.
- **CSA weights (`words 68..71`, `mode_q == 2'd1` only):** `addr_weight(v_base) = 7'd68 + {5'd0, v_base[5:4]}` (`68 + (v_base >> 4)`). Head `v = v_base + p` extracts `[32 * v[3:0] +: 32]`.
- **Key values (`slot_base + 0..15`):** `slot_base + 7'({z[0], t_pair})` for half `z ∈ {0, 1}` and Key pair `t_pair = t[3:1] ∈ 0..7` (`[255:0]` for even Key `2*t_pair`; `[511:256]` for odd Key `2*t_pair + 1`).
- **Key scales (`slot_base + 16`):** `slot_base + 7'd16` (word `88` or `105`). Key `t ∈ 0..15` extracts `[32 * t +: 32]` (`[15:0]` for `z = 0`, `[31:16]` for `z = 1`).

#### Exact startup `0..9` cycle schedule (chunk `0` of every group)

Sample `grp_exec_start` in `ST_IDLE` at relative edge `-1` and latch `{active_group_q, key_slot_q, active_live_q} <= grp_exec_cfg`. The first edge with `state_q == ST_STARTUP` and `init_step_q == 0` is relative edge `0`. After ten startup steps, the first `ST_ISSUE` edge is `10` with `chunk_q = beat_q = 0`.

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

On relative edge `10`, `B_latch[0]`, `k_scale_latch_q`, and `Q_latch[0]` (`q_latch_q[0]`) are all registered and valid, so `issue_candidate` asserts for chunk `0`, beat `0`.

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

1. **Zero read/write latch conflict at `a + 1`:** Each even fire with a scheduled prefetch at `a` writes `b_latch_q[~k[0]]` at `a + 1`, while edge `a + 1` presents `beat_q = 2*k + 1`, which reads exclusively from `b_latch_q[k[0]]`. Even if `beat_q = 2*k + 1` stalls for arbitrarily many cycles at `a + 1`, the returning read at `a + 1` safely captures into the already-released `b_latch_q[~k[0]]`, and no speculative SRAM read issues while stalled (`!idx_fp4_beat.fire`).
2. **Zero Q prefetch conflict or bubble:** Each scheduled Q prefetch on an odd fire `beat_q ∈ {1, 3, 5, 7, 9, 11}` writes only into the inactive alternate Q latch `q_latch_q[~chunk_q[0]]`, whose previous chunk (`chunk_q - 1`) already completed all beats and handed off `hi_bank_weights_o` on its `beat_q == 16` fire. The latest Q prefetch (`beat_q == 11`) captures at `a + 1` and settles `>= 20` beats before `chunk_q + 1` starts; the `chunk_q + 1` B-pair 0 prefetch (`beat_q == 30`) captures at `a + 1` (while `beat_q == 31` occupies at least `a + 1`) and is valid at `a + 2` before `chunk_q + 1` `beat_q == 0` can offer.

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

#### Packed interface types and local views

Fields pack MSB-to-LSB with element 0 in the low bits. Use the package for fixed widths. Define `dot_fp4_beat_t`, `idx_fp4_rsp_t` and `idx_dot_chk_rsp_t` locally at the endpoints of their `DOT_P`-dependent packed vectors. In the array, the request is a packed vector. Its local native `dot_fp4_beat_t` has an identically sized tag with different semantics. The internal source bit travels separately. No extra tag bit crosses the interface. For half `z`, each scale byte `i=0,1` covers low-to-high nibble indices `32i..32i+31`. The existing decoder replicates that byte for both 16-element groups. Preserve the native fixed-point alignment and [truncating FP32 pack](../../../rtl/allegro/dot/blackwell_dot_fp32_pack.sv) on **each** half, including signed underflow. Feed the low FP32 bits unchanged to the high half.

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

3. **`dot_fp4_beat_t` (`289 + 304 * DOT_P` bits: `1,505` for `DOT_P = 4`, `897` for `DOT_P = 2`), `idx_fp4_rsp_t` (`17 + 32 * DOT_P` bits: `145` / `81`), `idx_dot_chk_rsp_t` (`17 + 33 * DOT_P` bits: `149` / `83`), `idx_num_fault_t` (`26` bits), and `idx_issue_perf_t` (`320` bits):**

   | Type | Packed fields (high to low) | Bit counts | Total bits |
   | --- | --- | --- | ---: |
   | `dot_fp4_beat_t` | `tag` (`idx_dot_tag_t`), `a` (`DOT_P × 256b`), `b` (`256b`), `sa` (`DOT_P × 16b`), `sb` (`16b`), `c` (`DOT_P × 32b`) | `17`, `256*DOT_P`, `256`, `16*DOT_P`, `16`, `32*DOT_P` | `289 + 304*DOT_P` |
   | `idx_fp4_rsp_t` | `tag` (`idx_dot_tag_t`), `data` (`DOT_P × 32b`) | `17`, `32*DOT_P` | `17 + 32*DOT_P` |
   | `idx_dot_chk_rsp_t` | `tag` (`idx_dot_tag_t`), `mask` (`DOT_P` bits), `data` (`DOT_P × 32b`) | `17`, `DOT_P`, `32*DOT_P` | `17 + 33*DOT_P` |
   | `idx_num_fault_t` | `valid` (`[25]`), `group` (`[24:9]`), `lane` (`[8:3]`), `field` (`[2:0]`) | `1`, `16`, `6`, `3` | `26` |
   | `idx_issue_perf_t` | `k64_fires` (`[319:256]`), `useful_lanes` (`[255:192]`), `stall_missing_operand_cycles` (`[191:128]`), `stall_native_prio_cycles` (`[127:64]`), `stall_hi_bank_credit_cycles` (`[63:0]`) | `64`, `64`, `64`, `64`, `64` | `320` |

#### CTA accounting and stall attribution

On each uncancelled `ST_STARTUP` or `ST_ISSUE` edge with `cta_active_i`, increment exactly one of the four local cycle counters by `64'd1`. Drive `issue_stall_mask_o[2:0] = {missing_operand, native_prio, hi_bank_credit}` on every uncancelled startup or issue edge regardless of CTA ownership. Drive zero otherwise.

| Cycle counter | Condition | Mask |
| --- | --- | --- |
| `stall_missing_operand_cycles` | Startup steps `0..9` or `ST_ISSUE` with `!operands_valid` | `100` |
| `stall_hi_bank_credit_cycles` | `ST_ISSUE` with `operands_valid && !credit_ok` | `001` |
| `stall_native_prio_cycles` | `issue_candidate && !idx_fp4_beat_ready` | `010` |
| `k64_fires` | `idx_fp4_beat.fire` | `000` |

Drive `useful_lanes_inc_o` with the three-bit popcount of `lane_live & {DOT_P{key_live}}` on each fire and zero otherwise. With `cta_active_i`, zero-extend it to 64 bits and add it to the local `useful_lanes` counter. Preserve all five counters across jobs until `cta_clear` or reset. The fire, lane increment and stall mask reach [IDX top](openbpu4_idx_top.md#storage-and-counters) on the event edge regardless of `cta_active_i`. They also account for work outside a CTA in the run totals. A pre-clear snapshot must never be added a second time. Count overlap only on `native_k16_fire_i && idx_fp4_beat.fire`.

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
   - Across consecutive chunks `chunk_q -> chunk_q + 1`, chunk `chunk_q + 1` starts `beat_q = 0` only after chunk `chunk_q` has fired all `16` high beats (`e_hi(15)`). Even with zero inter-chunk bubble (beat `0` of `chunk_q + 1` firing at `e_hi(15) + 1`), all `16` prior high responses from `chunk_q` return by `e_hi(15) + 5`, strictly before `chunk_q + 1`'s earliest `low_part_q[0]` capture at `e_hi(15) + 6` (`e_next_lo(t) + 5 >= e_hi(t) + 21`). Track outstanding IDX returns with `outstanding_rsp_cnt_q[2:0]` in `0..5`. Increment for fire alone, decrement for response alone and hold for both or neither. A response requires a nonzero pre-edge count, including when a new beat fires. At count five the oldest return is due on this edge, so a simultaneous fire needs no bubble. The counter falls to zero on the last response edge. Only the following edge sees drain. Group state stays live across any issue-idle response tail.

   With uninterrupted issue and fixed-latency returns, the last beat fires at relative edge `9 + 32*G` and returns at `14 + 32*G`. A successor may start one edge after [reduction completes](openbpu4_idx_reduce.md), provided its Keys, any required alternate slot and its sink are ready. Measured from `grp_exec_start` at relative edge `-1`, the resulting spacing is as follows.

   | Mode | Completion edge | Earliest successor start | Start-to-start spacing |
   | --- | --- | --- | --- |
   | MSA / E14 | `14 + 32*G` | `15 + 32*G` | `16 + 32*G` |
   | CSA | `134 + 32*G` | `135 + 32*G` | `136 + 32*G` (`648` Sim / `1,160` FPGA) |

   The CSA budget of `10 + 32*G + 128` (`650` / `1,162`) includes two edges of slack. Start at the first eligible edge without inserting that slack.

2. **CSA `hi_bank` reservation (`mode_q == 2'd1`):**
   - Low beats (`beat_q = 0..15`) issue regardless of `hi_bank_free_i`.
   - At `beat_q == 5'd16` (`high = 1, t = 0`), `idx_fp4_beat_valid` is gated on **`hi_bank_free_i[chunk_q[0]] == 1'b1`**. If `hi_bank_free_i[chunk_q[0]] == 1'b0`, `idx_fp4_beat_valid` stays `1'b0` (causing no spurious offer or native stall attribution). Because `openbpu4_idx_issue` is the sole allocator of both high-result banks, once `hi_bank_free_i[chunk_q[0]] == 1'b1` it remains high until `beat_q == 16` fires or the group is cancelled.
   - On `beat_q == 5'd16` fire (`idx_fp4_beat.fire` in CSA mode), pulse `hi_bank_alloc_valid_o = 1'b1` with `hi_bank_alloc_par_o = chunk_q[0]` and `hi_bank_weights_o = {q_latch_q[chunk_q[0]][DOT_P-1].weight, ..., q_latch_q[chunk_q[0]][0].weight}`, reserving bank `chunk_q[0]` for all `16` high beats (`beat_q = 16..31`) of the chunk.
3. **Non-stalling `l + 5` response capture and forwarding (`idx_fp4_rsp_valid`):**
   - Drive `dot_rsp_valid_o = idx_fp4_rsp_valid` for both halves and forward the tag, data and mask independently of `abort_i` and local `rst_n`. This preserves numeric checks for a return due on the detection edge. Reset takes priority over local writes and invalidates later pending returns.
   - On `idx_fp4_rsp_valid && !cancel && !idx_fp4_rsp.tag.high`, write `low_part_q[idx_fp4_rsp.tag.t][p] <= idx_fp4_rsp.data[p]` for all lanes.
   - Set `dot_rsp_o.mask[p] = rsp_lane_live[p] && rsp_key_live` using the returned tag. Compute `rsp_lane_live[p]` from `tag.chunk * DOT_P + p < U_q` and `rsp_key_live` from `{1'b0, tag.t} < active_live_q`. In a zero-bubble transition the last five responses of the prior chunk return after `chunk_q` advances. Using `chunk_q` would corrupt their mask on a partial final chunk.

<a id="live-fault-checks"></a>

### Live `ERR_IDX_DATA` numeric fault detection

Under the [drain and failure rules](../proposal.md#drain), check the active beat only on `would_fire`. A native priority stall, missing operand or missing credit postpones the check. Never inspect a prefetched chunk, an idle slot or a returning L2 line for faults. Use the scalar `key_live = ({1'b0, t} < active_live_q)` and the active half selected by `high`.

| Field | Eligible input | Reported lane | Fault predicate |
| --- | --- | --- | --- |
| `3'd0` Q scale | `lane_live[p] && key_live && (mode_q != 2'd2)` | `v[p]` | Either byte of the selected Q scale halfword is `8'hFF`. |
| `3'd1` K scale | `key_live && (mode_q != 2'd2)` | `{2'd0, t}` | Either byte of the selected K scale halfword is `8'hFF`. |
| `3'd2` weight | `lane_live[p] && key_live && (mode_q == 2'd1)` | `v[p]` | `q_latch_q[chunk_q[0]][p].weight[30:23] == 8'hFF`. |

Set `best_p_valid` when any eligible Q scale or weight faults. Among those lanes select the lowest `v[p]`, taking field `0` before `2` for that lane. Set `kscale_err` only for an eligible K scale fault. Resolve the two candidates by unsigned `(lane, field)` order.

| `best_p_valid` | `kscale_err` | Selected `(min_lane, min_field)` |
| --- | --- | --- |
| `0` | `0` | No candidate. Drive the entire fault record to zero. |
| `0` | `1` | `({2'd0, t}, 3'd1)` regardless of any inactive Q or weight payload. |
| `1` | `0` | `(best_p_lane, best_p_field)` |
| `1` | `1` | Take the smaller lane. For equal lanes, Q scale wins over K scale and K scale wins over weight. |

Drive `issue_num_fault_o = {1'b1, active_group_q, min_lane, min_field}` exactly when `would_fire && (best_p_valid || kscale_err)`, otherwise drive `26'd0`. The controller compares this candidate with any same-edge reducer fault. Detection remains independent of `abort_i` and local `rst_n` even when another fault wins. For example, an illegal high K scale on CSA beat `16` with credit and raw ready raises the fault and cancels the offer, bank allocation and next B read on that edge.

### Reset, drain, and SVA rules

- **`rst_n` and `cta_clear`:** On `cancel` synchronously reset `state_q <= ST_IDLE`, `init_step_q <= 4'd0`, `chunk_q <= 5'd0`, `beat_q <= 5'd0`, `mode_q <= 2'd0`, `U_q <= 7'd0`, `last_chunk_q <= 5'd0`, `active_group_q <= 16'd0`, `key_slot_q <= 1'b0`, `active_live_q <= 5'd0`, `sram_rd_pipe_valid_q <= 1'b0`, `sram_rd_pipe_dst_q <= '0`, `outstanding_rsp_cnt_q <= 3'd0`, and all five `idx_issue_perf_o` counters to `'0`. Bulk operand latches (`b_latch_q`, `k_scale_latch_q`, `q_latch_q`, `low_part_q`) need no reset. `job_init_valid` updates `mode_q`, `U_q`, and `last_chunk_q` without resetting CTA-scoped `idx_issue_perf_o` counters.
- **Drain predicate (`issue_drained_o`):** `issue_drained_o = (state_q == ST_IDLE) && !sram_rd_pipe_valid_q && (outstanding_rsp_cnt_q == 3'd0)`. `openbpu4_idx_ctrl` asserts `grp_exec_start` only when `issue_drained_o == 1'b1`, and CTA teardown (`cta_clear`) requires `issue_drained_o == 1'b1` (which covers `J = 0` empty bypass where `state_q` remains `ST_IDLE`).
- **Rising-edge assertions.** Check the raw detection and suppression rules even on the abort edge using valid pre-edge state. Cancel outstanding hold, read, response and progress obligations on `cancel`. A response due on the cancellation edge still participates in fault detection.
  1. Assert `issue_num_fault_o.valid == (would_fire && (best_p_valid || kscale_err))`. Check the selected tuple and all-zero invalid record. Neither local reset nor abort may affect this result or the forwarding of a due response.
  2. Assert `cancel |-> !idx_fp4_beat_valid && !op_sram_rd_en_o && !hi_bank_alloc_valid_o`. Otherwise permit at most one read, only at a scheduled startup step or on a scheduled issue fire. Address decode is independent of ready.
  3. Assert `(idx_fp4_beat_valid && !idx_fp4_beat_ready) |=> cancel || (idx_fp4_beat_valid && $stable(idx_fp4_beat))`. Check `hi_bank_alloc_valid_o == (idx_fp4_beat.fire && needs_bank)` and `!credit_ok |-> !idx_fp4_beat_valid`.
  4. On a candidate, each `!lane_beat_live[p]` gives `a[p] == 256'd0 && sa[p] == 16'h7f7f && c[p] == 32'd0`. A padding Key gives `b == 256'd0 && sb == 16'h7f7f`. Masked inputs and E14 constants cannot raise an input fault. A faulty shared B scale cancels the entire live offer.
  5. During normal execution check `outstanding_rsp_cnt_q <= 3'd5`, a matching response five edges after each fire, `e_hi(t) >= e_lo(t) + 16`, and no outstanding high response from the previous chunk on any low capture. Check this with a verification-only five-edge fire/tag history. No synthesized per-Key pending bitmap is needed. Both `grp_exec_start` and `cta_clear` require `issue_drained_o`.
  6. On each uncancelled startup or issue edge, assert `$onehot({idx_fp4_beat.fire, issue_stall_mask_o})`. Check that `useful_lanes_inc_o` is zero without fire and bounded by `DOT_P` on fire. Assert no local increment while `!cta_active_i`.

## Submodules

None.
