# openbpu4_idx_reduce

## Description

Each core reduces the [issue unit's](openbpu4_idx_issue.md) K64 responses. MSA and E14 compute one signed maximum per row and block. CSA fuses weighted head pairs, sums them in the prescribed lane order and emits a rank per live Key. The same implementation serves `DOT_P = 4` (Sim) and `2` (FPGA). The [arithmetic schedule](#csa-reduction) uses dedicated seven-stage FP32 pipelines. Neither the native warp FPU nor the K64 leaves perform the weighted reduction.

The two modes share a 64-word FP32 accumulator file. MSA uses two banks of 32 rows, CSA uses four lanes of 16 Keys. Mode changes require a drained job. Sharing saves 2,048 payload bits per core relative to separate arrays. Keep the [nonfinite checks](#live-fault-checks) active for all due results, including the edge that triggers an abort.

See [Andante-OpenBPU4 architecture](../proposal.md), [instruction and kernel ABI](../supported_instructions.md), and [common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="reduce-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
|---|---|---|---|---|
| `clk` | Input | `1` bit | Core top | Rising edge samples all sequential control, pipeline, and accumulator state. |
| `rst_n` | Input | `1` bit | Core top | Synchronous active-low core reset, including same-edge cluster abort. Clears control FSMs, bank ownership (`msa_bank_free_o <= 2'b11`, `hi_bank_free_o <= 2'b11`), and pipeline valid bits. Bulk payloads stay unreset. |
| `cta_clear` | Input | `1` bit | [openbpu4_cmd_router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Synchronous CTA teardown pulse after drain (`reduce_drained_o == 1'b1`); resets active job/group control and bank ownership. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | Single-cycle pulse on job admission; latches `job_cfg` and resets `msa_bank_q <= 1'b0`, `msa_bank_free_o <= 2'b11`, `hi_bank_free_o <= 2'b11` (`J == 0` triggers no `grp_exec_start`). |
| `job_cfg` | Input | [idx_job_cfg_t](openbpu4_idx_ctrl.md#ctrl-types) (`351` bits) | `openbpu4_idx_ctrl` | Sampled on `job_init_valid`. Supplies validated job mode (`0 = MSA`, `1 = CSA`, `2 = E14`), query row count (`1..32` MSA, `1` E14 or CSA), and total group count. |
| `grp_exec_start` | Input | `1` bit | `openbpu4_idx_ctrl` | Single-cycle pulse starting one `16`-Key group when `idx_reduce` is ready (`msa_bank_free_o[msa_bank_q]` for MSA/E14 block start, idle CSA tree/rank output). |
| `grp_exec_cfg` | Input | [idx_grp_req_t](#reduce-types) (`22` bits) | `openbpu4_idx_ctrl` | Sampled on `grp_exec_start`; packed `{group:16, slot:1, live:5}` (`1..16` live Keys in `group`). |
| `grp_exec_done_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Pulses on the final MSA/E14 high response (`rel 14 + 32*G` without stalls) or at `t_last + 119` in CSA. |
| `reduce_num_fault_o` | Output | [idx_num_fault_t](#reduce-types) (`26` bits) | `openbpu4_idx_ctrl` | Combinational on capture edge: `{valid:1, group:16, lane:6, field:3}` reporting lowest `(group, lane, field)` live `dot` (`3'd3`) or `reduction` (`3'd4`) nonfinite fault, independent of `abort_i`. |
| `reduce_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Level. Asserted when idle with no active group, empty Mul/FMA and `acc_add` pipelines, no pending rank stream, `hi_bank_free_o == 2'b11`, and `msa_bank_free_o == 2'b11`. |
| `slot_release_o` | Output | `2` bits | `openbpu4_idx_fetch` | One-hot release of `active_slot_q` on the same edge as `grp_exec_done_o`. The slot is reusable on the following edge. |
| `hi_bank_free_o` | Output | `2` bits | `openbpu4_idx_issue` | Registered level (`hi_bank_free_q[1:0]`). Bit `b` clears on `hi_bank_alloc_valid_i && (hi_bank_alloc_par_i == b)` and sets on `t_c + 31` (first usable at `t_c + 32`, no combinational bypass). |
| `hi_bank_alloc_valid_i` | Input | `1` bit | `openbpu4_idx_issue` | Pulse only on committed CSA beat `16` fire. Reserve bank `hi_bank_alloc_par_i` and latch `hi_bank_weights_i` on that edge. |
| `hi_bank_alloc_par_i` | Input | `1` bit | `openbpu4_idx_issue` | Valid with `hi_bank_alloc_valid_i`; chunk parity `c[0] ∈ {0, 1}`. |
| `hi_bank_weights_i` | Input | `DOT_P × 32` bits | `openbpu4_idx_issue` | Valid with `hi_bank_alloc_valid_i`; `DOT_P` binary32 weights (`128` bits Sim, `64` bits FPGA) latched into `weight_snap_q[hi_bank_alloc_par_i]`. |
| `dot_rsp_valid_i` | Input | `1` bit | `openbpu4_idx_issue` | Raw response due at `l + 5` for every committed IDX `K64` beat, including a response due on the abort edge (`tag.high == 0` intermediate `u` and `tag.high == 1` final `d`). No backpressure. |
| `dot_rsp_i` | Input | [idx_dot_chk_rsp_t](#reduce-types) (`17 + 33*DOT_P` bits) | `openbpu4_idx_issue` | Sampled on `dot_rsp_valid_i`; packed `{tag:17, mask:DOT_P, data:32*DOT_P}` (`149` bits Sim, `83` bits FPGA). |
| `msa_bank_free_o` | Output | `2` bits | `openbpu4_idx_ctrl` | Registered level (`msa_bank_free_q[1:0]`). Bit `b` clears when bank `b` starts a block (`group[2:0] == 3'd0`) and sets on `msa_bank_rel_i[b]` (usable on the following edge). |
| `msa_blk_ready_valid_o` | Output | `1` bit | `openbpu4_idx_select` | Pulses one edge after the final high response of a block-ending group (`group[2:0] == 3'd7`, handoff at `rel 15 + 32*G` without stalls). |
| `msa_blk_ready_o` | Output | [idx_msa_blk_t](#reduce-types) (`19` bits) | `openbpu4_idx_select` | Valid with `msa_blk_ready_valid_o`; packed `{block:12, bank:1, rows:6}`. |
| `msa_max_rd_addr_i` | Input | `6` bits | `openbpu4_idx_select` | Combinational read address `{bank:1, row:5}` indexing `acc_arr_q[{bank, row}]` only for a frozen bank after its handoff and through the last selector read. |
| `msa_max_rd_data_o` | Output | `32` bits | `openbpu4_idx_select` | Combinational read data directly from `acc_arr_q[msa_max_rd_addr_i]`. |
| `msa_bank_rel_i` | Input | `2` bits | `openbpu4_idx_select` | One-hot single-cycle pulse releasing `msa_bank_free_q[b] <= 1'b1` (usable on the following edge). |
| `csa_rank_wr_valid_o` | Output | `1` bit | `openbpu4_idx_select` | Single-cycle pulse per live Key (`k = 0 .. active_live - 1`) during `t_last + 103..118`, writing one rank/cycle into the reserved rank SRAM region. |
| `csa_rank_wr_last_grp_o` | Output | `1` bit | `openbpu4_idx_select` | Driven with `csa_rank_wr_valid_o`; asserted (`1'b1`) on the final live rank (`k == active_live - 1`) of the final CSA group (`group == last_group`) to close the region. |
| `csa_rank_wr_data_o` | Output | `32` bits | `openbpu4_idx_select` | Valid with `csa_rank_wr_valid_o`; ascending 32-bit rank converted from `-0.0 -> +0.0` canonicalized `s[k][1]`. |

```mermaid
flowchart LR
    DRSP["dot_rsp_i (17 + 33*DOT_P bits)"] -->|"l+5 capture"| DCHK["Live dot finite check (field = 3)"]
    DRSP -->|"tag.high == 1, mode 0/2"| MMAX["DOT_P signed FP32 max (-0 -> +0)"]
    DRSP -->|"tag.high == 1, mode 1"| HBNK["hi_bank_q[0:1] + weight_snap_q[0:1]"]
    HBNK -->|"t_c + 0..31"| MFMA["DOT_P/2 x 7-stage II=1 RN Mul/FMA"]
    MFMA -->|"t_c + 7..22"| ODD["odd_reg_q (16 x DOT_P/2)"]
    ODD -->|"t_c + 16..31"| MFMA
    MFMA -->|"t_c + 23..38 (key_we[15:0])"| FUSED["fused_reg_q (16 x DOT_P/2)"]
    FUSED -->|"t_c + 24..55"| ADD["1 x 7-stage II=1 RN FP32 acc_add"]
    MMAX -->|"MSA/E14 write"| ACC["Shared 64 x 32b acc_arr_q[0:63]"]
    ADD <-->|"CSA lane sums and tree"| ACC
    DCHK & MMAX & MFMA & ADD -->|"capture nonfinite"| FAULT["reduce_num_fault_o (lowest group, lane, field)"]
    ACC -->|"CSA t_last + 103..118"| RANK["-0 -> +0 canonicalizer + fp32_to_rank"]
    ACC -->|"MSA combinational read"| SEL["openbpu4_idx_select"]
    RANK -->|"csa_rank_wr_valid_o / data_o"| SEL
```

## Functionality

Pass `DOT_P` (4 for Sim and 2 for FPGA) from the parent. Use local constants `PAIR_LANES = DOT_P / 2` (`2` for Sim, `1` for FPGA), `CSA_CHUNKS = 64 / DOT_P` (`16` for Sim, `32` for FPGA), and `FP_LAT = 7` (`II = 1`, input accepted at `s`, captured at `s + 7`, reusable at `s + 8`). All packed structs order fields high-to-low with index `0` in low bits.

<a id="reduce-types"></a>

### Packed reducer interface structs

| Type | Packed fields (high to low) | Bit counts | Total bits |
|---|---|---|---:|
| `idx_grp_req_t` | `group`, `slot`, `live` | `16, 1, 5` | `22` |
| `idx_num_fault_t` | `valid`, `group`, `lane`, `field` | `1, 16, 6, 3` | `26` |
| `idx_dot_chk_rsp_t` | `tag` (`{zero:6, key_slot:1, chunk:5, high:1, t:4}`), `mask`, `data` | `17, DOT_P, 32*DOT_P` | `17 + 33*DOT_P` |
| `idx_msa_blk_t` | `block`, `bank`, `rows` | `12, 1, 6` | `19` |

On `job_init_valid`, latch `mode_q[1:0]` and `live_rows_q[5:0] = job_cfg.rows` from [`idx_job_cfg_t`](openbpu4_idx_ctrl.md#ctrl-types). MSA has `1..32` query rows. E14 and CSA each have one. CSA derives `U = 64` heads from the mode and uses `G = 64 / DOT_P` independently of the row count. For nonempty jobs latch `last_grp_idx_q[15:0] = job_cfg.total_groups - 16'd1`. On each `grp_exec_start`, latch `{active_group_q, active_slot_q, active_live_q} = grp_exec_cfg` and whether this is the last group. Retain this context through completion. A start cannot overlap the previous group's completion. A pending MSA handoff has its own saved context and can coincide with the next start.

<a id="msa-reduction"></a>

### MSA and diagnostic E14 reduction

In `MSA` (`mode_q == 2'd0`) and diagnostic `E14` (`mode_q == 2'd2`), each 128-token block spans `8` consecutive groups (`group[2:0] = 0..7`), with `G = ceil(live_rows_q / DOT_P)` chunks per group (`last_chunk = 5'((live_rows_q - 6'd1) / DOT_P)`). `openbpu4_idx_reduce` executes all `G` chunks of `16` Keys (`t = 0..15`) in order, maintaining `DOT_P` parallel signed IEEE binary32 max comparators:

1. **`-0.0 -> +0.0` canonicalization and signed max comparison:**
   - Ignore intermediate `u` responses (`tag.high == 1'b0`) in the max datapath (they still undergo the [live `dot` finite check](#live-fault-checks)).
   - On every final high response (`dot_rsp_valid_i && dot_rsp_i.tag.high`), for each lane `p ∈ {0 .. DOT_P - 1}` with `dot_rsp_i.mask[p] == 1'b1` (which guarantees row `v = tag.chunk * DOT_P + p < live_rows_q` and `tag.t < active_live_q`):
     - Canonicalize zero signs before signed comparison: `d_canon = (dot_rsp_i.data[p] == 32'h8000_0000) ? 32'h0000_0000 : dot_rsp_i.data[p]`.
     - Map any non-NaN canonicalized FP32 word `x` to an unsigned monotonic key `ord(x) = x[31] ? ~x : (x ^ 32'h8000_0000)` (`+0.0` maps to `0x8000_0000`, negative finite values to `< 0x8000_0000`, positive finite values to `> 0x8000_0000`).
     - On `active_group_q[2:0] == 3'd0 && tag.t == 4'd0`, initialize `acc_arr_q[{msa_bank_q, v[4:0]}] <= d_canon` directly from the first live token so `acc_arr_q` never retains `-0.0` or stale prior-block data.
     - Otherwise (`active_group_q[2:0] != 3'd0 || tag.t != 4'd0`), update `acc_arr_q[{msa_bank_q, v[4:0]}] <= d_canon` iff `!is_nan(d_canon)` (`!(d_canon[30:23] == 8'hFF && d_canon[22:0] != 23'd0)`) and `ord(d_canon) > ord(acc_arr_q[{msa_bank_q, v[4:0]}])`.
2. **Ping-pong bank freezing, handoff, and `T_M = 16 + 32*G` cadence:**
   - Before starting `group[2:0] == 3'd0`, `msa_bank_free_o[grp_exec_cfg.group[3]]` (`msa_bank_free_o[msa_bank_q]`) must be `1'b1`; on `grp_exec_start` for `group[2:0] == 3'd0`, `msa_bank_free_q[grp_exec_cfg.group[3]] <= 1'b0` (matching `msa_bank_q == grp_exec_cfg.group[3]`).
   - Let `rel 0` be the edge after `grp_exec_start`. Let `e` be the actual final high response (`dot_rsp_valid_i && tag.high && tag.chunk == last_chunk && tag.t == 4'd15`). On `e`, commit the final maximum and pulse `grp_exec_done_o` and `slot_release_o[active_slot_q]`.
   - Only if `active_group_q[2:0] == 3'd7`, set `msa_blk_handoff_pend_q`, latch `{msa_handoff_blk_q, msa_handoff_bank_q} <= {active_group_q[14:3], msa_bank_q}`, and toggle `msa_bank_q` on `e`. On `e + 1`, pulse `msa_blk_ready_valid_o` with `{msa_handoff_blk_q, msa_handoff_bank_q, live_rows_q}` and clear the pending bit. This handoff proceeds even if the next group stalls or no group remains. Groups `0..6` within each block keep the same bank and produce no handoff.
   - With `32*G` consecutive fires from `rel 10` and returns at `l + 5`, `e = rel 14 + 32*G`. If a successor exists and [all start conditions](openbpu4_idx_ctrl.md#job-fsm) hold on `e + 1` (issue drained, Keys and any required fetch slot ready, and a free bank at block start), the next `grp_exec_start` coincides with that edge. This gives `T_M = 16 + 32*G` start-to-start. Issue stalls shift `e`, and missing successor resources delay only the next start.
   - `msa_bank_free_q[b]` remains `0` while `openbpu4_idx_select` reads `acc_arr_q[{b, row[4:0]}]` combinationally via `msa_max_rd_addr_i` / `msa_max_rd_data_o`. Only when `msa_bank_rel_i[b]` pulses does `msa_bank_free_q[b] <= 1'b1` register, making bank `b` usable on the **following** edge.
   - In `E14` diagnostic mode (`mode_q == 2'd2`, `live_rows_q == 6'd1`, `24` groups), blocks `0`, `1`, and `2` each execute identically (`G = 1`), delivering canonicalized `+0.0` (never `-0.0`) on exact-zero maxima in `acc_arr_q[{b, 5'd0}]`.

<a id="csa-reduction"></a>

### CSA fused reduction, pipeline timing, and hazard proofs

A group covers 64 heads in `G = 64 / DOT_P` chunks and 1 to 16 live Keys. Always schedule all 16 Key positions. On a high return write the addressed bank and Key, replacing each masked datum with positive zero. A padding Key has no numeric checks or rank write. Masking never shortens the schedule. The [score definition](../proposal.md#3-score-and-selection-semantics) fixes the order of binary32 operations.

<a id="fp32-pipeline"></a>

#### Dedicated FP32 pipelines

Use the FP32 `VX_fma_unit_rtl` leaf in the baseline's [prepared Vortex sources](../../../integration/openbpu4/baseline/prepare-fpu.sh). The script pins Vortex v3.0 at `7fe19369587c087f902c3e2bc2add612aa910a95`, includes [the FMA fixes](../../../integration/openbpu4/baseline/vortex-fpu.patch) for zero addends and subnormal alignment, and packages the leaf with its dependencies. The [SIMT FPU](../../../rtl/openbpu4/baseline/openbpu4_simt_fpu.sv) has eight shared transaction tags, a two-clock front-end issue interval and a backpressured return. The dedicated [IDX instance](../../../rtl/openbpu4/andante/openbpu4_idx_reduce.sv) requires concurrent MUL/MADD and ADD launches every clock with fixed returns while native attention runs. Keep these leaves separate from the SIMT backend, destination scoreboard, architectural flags and writeback arbitration.

Instantiate `PAIR_LANES = DOT_P/2` instances for MUL/MADD and one dedicated ADD instance. Set `MAN_BITS=23`, `EXP_BITS=8`, `SUBNORM_ENABLE=1`, `EXCEPT_ENABLE=1`, `USE_DSP=1`, `LATENCY=7`, `fmt=2'b00` and `frm=INST_FRM_RNE`. Use raw 32-bit operands. For finite `d`, form `x = d[31] ? 32'd0 : d` before MUL or MADD. For pair `j` in the chunk, let `o = 2j+1`, `i = 2j`, and `w` be the snapshot for that chunk.

| Operation | `op_type` | `dataa`, `datab`, `datac` | Result |
| --- | --- | --- | --- |
| Odd head | `INST_FPU_MUL` | `x[o], w[o], 0` | Round the product once, preserving its sign even for zero. |
| Even head | `INST_FPU_MADD` | `x[i], w[i], odd` | Add the registered odd term to the unrounded product, then round once. |
| Accumulation and tree | `INST_FPU_ADD` | `lhs, rhs, 0` | The leaf forms `lhs × 1 + rhs` internally, with exactly one rounding. |

Preserve gradual underflow and signed zeros through every operation. MUL supplies its own product-signed zero addend. Replacing it with MADD and a positive zero would turn `(+0) × (−1)` into positive zero. Canonicalize the **final** signed zero only at rank conversion. Ignore `fflags` for architectural state. Test result bits for nonfinite values before committing any dependent action.

For FP32 the leaf computes `MUL_LATENCY = LATENCY − (1 + 1 + 1 + 1 + 2)` and requires at least one multiply stage. The nominal default of six fails this check. Seven gives one register each for classification, 24 × 24 multiplication, alignment, accumulation and normalization, followed by two round/pack registers. The 48-bit product feeds 51-bit aligned terms and a 52-bit accumulator, with 10-bit signed internal exponents. Removing the last register could put the final subnormal rounding, exception mux and fault detection on one path to the destination write enables. That would require a modified leaf and timing validation. The schedule below fits the unmodified seven-stage interface.

Tie `enable=1`. Drive `reset = !rst_n || cta_clear` and assert `mask` only for an uncancelled launch. Advance a seven-stage valid and destination pipeline every edge, including bubbles. All pair lanes share a launch and destination Key. Carry MUL versus MADD and the Key for that pipeline, and the six-bit physical destination for ADD. The leaf has no response handshake. An input sampled at `s` advances through the seven registers on `s..s+6`. Sample `result` with its delayed tag and valid at `s+7`, then read the destination FF from `s+8`. New operands may launch at `s+1`. Never infer validity from retained payload or gate a due result with the current input mask.

The seven source-level register widths are `101, 48+53, 123, 78, 70, 105, 37` bits, including operation metadata and flags. Each leaf also has seven mask bits, giving `615+7=622` bits before constant propagation or mapping into DSP registers. This excludes the external valid and destination pipelines. The ADD operand fixed at 1.0 permits multiplier simplification. See the [resource estimates](../verification.md#2-u250-implementation-prediction) for assumptions to check in synthesis.

#### Storage and ownership

| Per-core storage | Payload in bytes, Sim / FPGA | Lifetime |
| --- | ---: | --- |
| `hi_bank_q[2][16][DOT_P]` | 512 / 256 | Check registered free bit for parity `c[0]` before offering high Key 0. Allocate only on its fire. Capture all high responses by Key. |
| `weight_snap_q[2][DOT_P]` | 32 / 16 | Sample on the same allocation edge, release with that bank after the final even-head read. |
| `odd_reg_q[16][PAIR_LANES]` | 128 / 64 | Write MUL products and read for MADD. |
| `fused_reg_q[16][PAIR_LANES]` | 128 / 64 | Write both pairs together when present, using a separate enable per Key. Read one pair per edge. |

The total is `200 × DOT_P` bytes plus the shared 256-byte accumulator file. Use independent enables for the two high banks. A release of one bank may coincide with a stalled chunk finally acquiring the other.

#### Cycle offsets and control

Let `l_hi15(c)` be the actual fire of chunk `c`'s last high beat. Its [five-edge return](openbpu4_idx_issue.md#latches-and-beat) completes the bank at `l_hi15(c)+5`. Start the arithmetic at `t_c = l_hi15(c)+6`. Define `t_last` as the final chunk's `t_c`. Consecutive starts are at least 32 edges apart since the next chunk issues 16 low and 16 high beats. Use the **returned** chunk number. Native contention can lengthen the interval arbitrarily.

Launch a 32-edge pair sequence from the registered high-Key-15 event. Launch the adder sequence from its offset 24 with a separate latched chunk number and counter. Keep both sequences running independently of dot stalls. At minimum spacing the next pair sequence begins while the previous adder sequence is still active. Allow back-to-back sequences on each unit, retaining the previous operation's writeback tag through all seven stages. Use the final-chunk flag to schedule the three tree passes and rank stream.

Each range iterates Key `k = 0..15` in order. Let `lane(j) = (c × PAIR_LANES + j) mod 4`. For `c < 4/PAIR_LANES` the prior lane sum is positive zero. Subsequent visits use the registered value for that lane and Key.

| Input edges | Operation | Capture edges | Destination |
| --- | --- | --- | --- |
| `t_c + 0..15` | MUL for every odd head | `t_c + 7..22` | `odd_reg_q[k][j]` |
| `t_c + 16..31` | MADD for every even head with `odd_reg_q[k][j]` | `t_c + 23..38` | `fused_reg_q[k][j]` with `key_we[k]` |
| `t_c + 24..39` | ADD prior sum and pair 0 | `t_c + 31..46` | `s[k][lane(0)]` |
| `t_c + 40..55` for `DOT_P = 4` | ADD prior sum and pair 1 | `t_c + 47..62` | `s[k][lane(1)]` |
| `t_last + 63..78` | ADD `s[k][0] + s[k][1]` | `t_last + 70..85` | `p01[k]` in dead `s[k][0]` |
| `t_last + 79..94` | ADD `s[k][2] + s[k][3]` | `t_last + 86..101` | `p23[k]` in dead `s[k][2]` |
| `t_last + 95..110` | ADD `p01[k] + p23[k]` | `t_last + 102..117` | `score[k]` in dead `s[k][1]` |

At `t_last + 103 + k`, read the registered score and present one rank iff `k < active_live_q`. For the canonicalized score `x`, use `x[31] ? ~x : (x ^ 32'h8000_0000)`. Pulse `csa_rank_wr_last_grp_o` only with the last live rank of the job. The selector also closes a full region independently. Complete and release the slot at `t_last + 119`, including for a short group.

#### Resource hazards and cadence

1. **High banks.** Release parity `c[0]` on the last MADD input at `t_c+31`. The free bit is readable at `t_c+32`. The first high fire of `c+2` is at least `l_hi15(c)+49 = t_c+43`, leaving 11 edges of margin. Neither weight nor data need a bypass.
2. **Odd products.** Key `k` is readable at `t_c+8+k` and consumed at `t_c+16+k`. The last read at `t_c+31` precedes the earliest next write at `t_c+39`.
3. **Fused terms.** Key `k` becomes readable at `t_c+24+k`, exactly when pair 0 needs it. Pair 1 reads at `t_c+40+k`. The next chunk writes this Key no earlier than `t_c+55+k`. At minimum spacing, offset 55 reads Key 15 of the old chunk and writes Key 0 of the new chunk. A whole-array write enable would corrupt the remaining data. With two dot lanes there is only pair 0.
4. **Lane sums.** The next adder sequence begins no earlier than `t_c+56`. A given lane and Key is revisited after at least 64 edges for four lanes or 128 for two. Concurrent adder read and write within a pass differ by seven Keys. Across consecutive pair passes they target distinct lanes. Even with a variable gap, the next chunk accesses a different lane set. The last capture at offset 62 (46 for two lanes) is readable before or on the first tree input at 63.
5. **Group timing.** With the group start at relative edge `−1`, the first fire is at 10, the last at `9+32G`, and `t_last = 15+32G`. Completion at `134+32G` permits the next start at `135+32G` if all [start conditions](openbpu4_idx_ctrl.md#job-fsm) hold. This is `136+32G` start-to-start, 648 or 1,160 cycles. The [planning budget](../analysis.md) adds two cycles. Never insert them in hardware.

<a id="shared-acc-array"></a>

### Shared accumulator access

Use 64 FP32 FF words with combinational reads and independent write enables. MSA addresses `{bank, row[4:0]}`, supporting up to `DOT_P` simultaneous read-modify-writes and an independent selector read from the frozen bank. CSA addresses `{lane[1:0], key[3:0]}`, with one adder write, up to two adder reads and one rank read per edge. The peak three reads coincide at `t_last+103..110`. Payload sharing does not reduce the read-port requirement.

Each tree pass finishes reading a Key before overwriting its dead input seven edges later. The first and second passes read disjoint lane pairs. At offset `95+k`, both partials have been readable since offsets `71+k` and `87+k` respectively. Any simultaneous second-pass write targets a later Key. The last pass reads lanes 0 and 2 while overwriting lane 1. On a full group, offsets 103 through 117 read lane 1 Key `k` for ranking while writing Key `k+1`. Offset 118 reads Key 15 with no simultaneous write. No multiported SRAM or same-address bypass is assumed.

<a id="live-fault-checks"></a>

### Live numeric error checks (`ERR_IDX_DATA`)

Live scale (`0`, `1`) and weight (`2`) faults are checked on active-chunk consumption inside `openbpu4_idx_issue`. `openbpu4_idx_reduce` checks **live `dot` (`3'd3`) and `reduction` (`3'd4`) outputs on capture**, completely **independent of `abort_i`**, and outputs `reduce_num_fault_o` combinationally on the capture edge so `openbpu4_idx_ctrl` latches `{cookie:32, group:16, lane:6, field:3}` (`57` bits) outside local reset on the first detection edge and suppresses all publication/retirement on that edge (see [Andante-OpenBPU4 §7](../proposal.md#drain)):

| `field` | Checked event (on capture edge) | Live guard | Trigger condition | Exported `lane[5:0]` |
|---|---|---|---|---|
| `3'd3` (`dot`) | Every `dot_rsp_valid_i` (`l + 5` capture), for **both** intermediate `u` (`tag.high == 0`) and final `d` (`tag.high == 1`) | `dot_rsp_i.mask[p] == 1'b1` | `dot_rsp_i.data[p][30:23] == 8'hFF` | `6'(dot_rsp_i.tag.chunk * DOT_P + p)` (`v ∈ 0..63`) |
| `3'd4` (`reduction`) | CSA captures: `odd` (`t_c + 7..22`), `fused` (`t_c + 23..38`), `s[l]` (`t_c + 31..46`, `47..62`), `p01` (`t_last + 70..85`), `p23` (`t_last + 86..101`), `score` (`t_last + 102..117`) | Delayed valid and destination Key `k < active_live_q` | `result[30:23] == 8'hFF` | `{2'b00, k[3:0]}` (`t ∈ 0..15`) |
| `3'd4` (`reduction`) | `MSA`/`E14` max capture on `dot_rsp_valid_i && dot_rsp_i.tag.high` | `(\|dot_rsp_i.mask) && (dot_rsp_i.tag.t < active_live_q)` | Any live lane `p` (`mask[p] == 1`) updated/selected max `next_max[p][30:23] == 8'hFF` | `{2'b00, dot_rsp_i.tag.t[3:0]}` (`t ∈ 0..15`) |

- **Simultaneous fault resolution:** Across all active `dot` lanes and live `reduction` capture ports firing on the same edge (for example, `fused` capture on Key `8 + j` coinciding with `s[l]` capture on Key `j` and a `dot_rsp_valid_i` capture for chunk `c + 1`), `openbpu4_idx_reduce` selects the candidate with the lowest `(group, lane, field)` (`group = active_group_q`, lowest `lane[5:0]`, then `field = 3'd3` ahead of `3'd4`). `openbpu4_idx_ctrl` applies the identical `(group, lane, field)` total order against `openbpu4_idx_issue` (`fields 0..2`).
- **Fault containment.** MSA/E14 checks each block's final maximum before the next-edge handoff. CSA checks `score[k]` at `t_last + 102 + k` before its own rank write at `t_last + 103 + k`. A fault on Key `k + 1` can coincide with the scheduled write of Key `k`. Abort suppresses that write and cancels the job before export.

### Reset, drain, and SVA rules

- **Reset (`rst_n`) and `cta_clear`:** Synchronous `!rst_n` or `cta_clear` resets active job/group registers, `msa_bank_q <= 1'b0`, `msa_bank_free_q <= 2'b11`, `hi_bank_free_q <= 2'b11`, `mf_*`, `add_*`, `rank_wr_*`, `msa_blk_handoff_pend_q`, `msa_handoff_blk_q`, `msa_handoff_bank_q`, and the valid stages of `mul_fma` and `acc_add`. Payload arrays (`hi_bank_q`, `weight_snap_q`, `odd_reg_q`, `fused_reg_q`, `acc_arr_q`) stay unreset behind valid/ownership masks. `cta_clear` does not reset `openbpu4_idx_ctrl`'s `57`-bit first-fault latch.
- **Detection and cancellation.** Compute `reduce_num_fault_o` from the raw `dot_rsp_valid_i`, pre-edge arithmetic pipeline valid bits, live masks and candidate results. No check depends on a write enable, `rst_n` or `abort_i`. Same-edge cluster abort drives core `rst_n` low. Only `rst_n && !cta_clear` permits normal writes, allocations, pipeline launches, group completion, slot release, block handoff or rank publication. Reset discards pending work.
- **Drain (`reduce_drained_o`):** Asserted iff no group is active (`!active_q`), no `mul_fma` or `acc_add` stage holds valid work, no rank stream, done/ready pulse, or MSA block handoff is pending (`!msa_blk_handoff_pend_q`, so `ST_FINISH` waits for the pending handoff), `hi_bank_free_o == 2'b11`, and `msa_bank_free_o == 2'b11` (all frozen MSA banks released by `openbpu4_idx_select`).
- **SVA assertions for `DOT_P ∈ {2, 4}`.** Cancel outstanding normal timing and ownership obligations on `!rst_n || cta_clear`. Check fault detection and action suppression on the cancellation edge itself.
  1. **No `hi_bank` overwrite before `t_c + 32`:** `hi_bank_alloc_valid_i |-> hi_bank_free_o[hi_bank_alloc_par_i]`; `dot_rsp_valid_i && (mode_q == 2'd1) && dot_rsp_i.tag.high |-> !hi_bank_free_o[dot_rsp_i.tag.chunk[0]]`; and `hi_bank_free_o[b]` remains `0` through `t_c + 31`, transitioning `0 -> 1` only from `t_c + 32` (never bypassed combinationally on `t_c + 31`).
  2. **No `fused_reg_q` same-Key R/W hazard:** On any edge where `fused_cap_valid` drives `key_we[k_wr]` (`1'b1`) and `acc_add` reads `fused_reg_q[k_rd]`, assert `k_wr != k_rd` (covering `t_c + 55` for `DOT_P = 4`), and assert `odd_reg_q` capture Key != read Key.
  3. **Independent accesses.** At most one requester drives `acc_add` per edge. For each enabled `acc_arr_q` write, require a distinct address for every concurrent independent read, including active selector reads against MSA writes and CSA accumulation, tree and rank reads against adder writeback. A max comparator's own read of the pre-edge FF and conditional writeback to that row form one legal read-modify-write.
  4. **MSA/E14.** On the actual final high response `e`, assert completion and slot release. At `e + 1` require `msa_blk_ready_valid_o` iff the completed group had `group[2:0] == 3'd7`. For `0..6` assert no handoff and no bank toggle. Every handoff must follow a block-ending completion. At block start require `msa_bank_q == grp_exec_cfg.group[3]` and `msa_bank_free_o[msa_bank_q]`. Require `msa_bank_rel_i[b] |-> !msa_bank_free_o[b]`.
  5. **CSA and cadence.** Require exactly `active_live_q` ordered rank writes from `t_last + 103` and completion and slot release at `t_last + 119`. Check start intervals of `16 + 32*G` for MSA/E14 and `136 + 32*G` for CSA only with uninterrupted issue from `rel 10`, `l + 5` returns and all successor start conditions met at `e + 1`.
  6. **Drain and faults.** Require `cta_clear |-> reduce_drained_o`. On every live nonfinite due event, assert the winning fault on that edge even on abort. On `!rst_n || cta_clear`, assert no owned-array writes, completion, release, handoff or rank pulses. Internal leaf payload registers may retain or advance invalid data under reset. Assert that every arithmetic capture matches a launch seven edges earlier without an intervening reset, and that bubbles never publish stale payloads.

## Submodules

Instantiate `DOT_P/2 + 1` [FP32 Vortex leaves](#fp32-pipeline). The accumulator file, schedule, validity tracking and fault logic are local to the reducer.
