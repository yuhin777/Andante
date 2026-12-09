# openbpu4_idx_select

## Description

Owns the core-private scalar retained selection engine, `512 × 64`-bit Winner SRAM `W`, `512 × 32`-bit two-region Rank SRAM, and result word streamer for the Andante Indexer inside each `openbpu4_core_top #(HART_ID, DOT_P)`. Parameterized by `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) from one unified SystemVerilog hierarchy with **zero `#ifdef` forks**, the module maintains identical `1R1W` `W` and Rank SRAM geometry across both cluster profiles while honoring `DOT_P`-scaled MSA/CSA arrival budgets. Supports three modes (`0 = MiniMax M3 MSA`, `1 = DeepSeek V4 Flash CSA`, `2 = E14 diagnostic MSA`) plus `J = 0` empty-history bypass: (1) updates per-row ascending-ID MSA winner lists (`cap = 15`, or `cap = 1` + `3 × 32`-bit canonicalized FP32 `diag_max_q[0..2]` in E14 mode) in `<= 36` edges per row breaking ties toward smaller IDs, (2) buffers incoming `1..16`-entry CSA rank groups across two alternating `256`-word Rank SRAM regions and executes a deterministic `8`-pass nibble radix cutoff + Pass 9 `2`-edge delayed compaction (`<= 7,058` scan/compaction edges, breaking ties toward larger IDs), and (3) streams `32`-bit result words per `128 B` SMEM row into `openbpu4_idx_ctrl` with strict single-writer `1R1W` `read_addr != write_addr` discipline. See [architecture proposal](../proposal.md#6-bounded-selection-and-publication), [instruction ABI](../supported_instructions.md#2-descriptor-and-result-abi), [sizing model](../analysis.md#2-local-throughput-and-capacity), and [E14 plan](../verification.md#e14).

<a id="select-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples FSMs, `1R1W` SRAM ports, pipeline capture registers, region state, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous core reset, including same-edge cluster abort. Clears FSMs, lengths, region metadata, histogram bins, and perf counters without clearing bulk SRAM arrays. |
| `cta_clear` | Input | `1` bit | [Command router](../../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse after drain; clears selector state, lengths, region metadata, and CTA-scoped perf counters. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on final job admission; initializes `msa_len_q`, `w_len_q`, `diag_max_q`, region state, `fill_reg_q`, `merge_ptr_q`, and `hist_bin_q`. |
| `job_cfg` | Input | [`idx_job_cfg_t`](#winner-rank-sram) (`351` bits) | `openbpu4_idx_ctrl` | Latched on `job_init_valid` and held stable across the active job (`mode`, `rows`, `last_chunk`, `forced_block`, `total_groups`, `live_keys_j`, and plane lines). |
| `csa_rsv_valid_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pre-group CSA rank reservation offer (`csa_rsv.fire = csa_rsv_valid_i && csa_rsv_ready_o`). |
| `csa_rsv_ready_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Pre-edge capacity is `(reg_state_q[fill_reg_q] inside {REG_FREE, REG_FILLING}) && (({1'b0, rsv_cnt_q[fill_reg_q]} + {5'd0, csa_rsv_payload_i.count}) <= 10'd256)`. |
| `csa_rsv_payload_i` | Input | [`idx_csa_rsv_t`](#winner-rank-sram) (`37` bits) | `openbpu4_idx_ctrl` | Registered pre-group `{base_id:32, count:5}` (`1 <= count <= 16`) held stable while `csa_rsv_valid_i && !csa_rsv_ready_o`. |
| `exp_row_start_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pulse in `ST_EXPORT_BUILD` on cycle `0` of the `34`-edge stream for `exp_row_idx_i`. |
| `exp_row_idx_i` | Input | `4` bits | `openbpu4_idx_ctrl` | Target `128 B` SMEM row index `0..15` (`0..ceil(rows/2)-1` MSA, `0..15` CSA, `0` E14), valid on `exp_row_start_i`. |
| `exp_word_valid_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `32` registered `1`-cycle pulses per row (`a + 2` for words `0..31`); zero backpressure (`idx_ctrl` holds an empty `128 B` row buffer). |
| `exp_word_idx_o` | Output | `5` bits | `openbpu4_idx_ctrl` | Word offset `0..31` within the `128 B` SMEM row, valid alongside `exp_word_valid_o`. |
| `exp_word_data_o` | Output | `32` bits | `openbpu4_idx_ctrl` | Exported `32`-bit ID, `forced_block`, `32'hffff_ffff` padding, canonicalized E14 `diag_max_q[0..2]`, or zero pad, valid with `exp_word_valid_o`. |
| `exp_row_done_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse asserted concurrently with the `32`nd `exp_word_valid_o` (`exp_word_idx_o == 5'd31`). |
| `select_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered-state level asserted when MSA update, CSA regions/merge, and export streamer are all idle (`0` pending merges or writes). |
| `msa_blk_ready_valid_i` | Input | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse after an MSA/E14 block's final maximum writes to `msa_max_bank[bank]`. |
| `msa_blk_ready_i` | Input | [`idx_msa_blk_t`](#winner-rank-sram) (`19` bits) | `openbpu4_idx_reduce` | Sampled on `msa_blk_ready_valid_i` (`{block:12, bank:1, rows:6}`). |
| `msa_max_rd_addr_o` | Output | `6` bits | `openbpu4_idx_reduce` | Combinational read address `{bank:1, row:5}` addressing `openbpu4_idx_reduce`'s frozen max bank `0..1`, row `0..31`. |
| `msa_max_rd_data_i` | Input | `32` bits | `openbpu4_idx_reduce` | Raw FP32 block maximum from `msa_max_bank[bank][row]` matching `msa_max_rd_addr_o`. |
| `msa_bank_rel_o` | Output | `2` bits | `openbpu4_idx_reduce` | `1`-cycle release pulse (`msa_bank_rel_o[bank]`) freeing `msa_max_bank[bank]` on the final row completion edge, including E14 block `2` diagnostic capture. |
| `csa_rank_wr_valid_i` | Input | `1` bit | `openbpu4_idx_reduce` | `1`-cycle pulse per live Key rank (`1..16` sequential cycles per group) writing `csa_rank_wr_data_i` into `RankSRAM[{fill_reg_q, wr_cnt_q[7:0]}]`. |
| `csa_rank_wr_last_grp_i` | Input | `1` bit | `openbpu4_idx_reduce` | Sampled on `csa_rank_wr_valid_i` for the final live Key of the final group (`last_grp`), transitioning `FILLING -> QUEUED` even if `< 256`. |
| `csa_rank_wr_data_i` | Input | `32` bits | `openbpu4_idx_reduce` | `32`-bit unsigned ascending rank converted by `openbpu4_idx_reduce`, valid with `csa_rank_wr_valid_i`. |
| `sel_close_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on MSA/E14 block handoff or CSA region close (`REG_FILLING -> REG_QUEUED`). |
| `sel_merge_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on MSA/E14 bank release or CSA region release (`REG_MERGING -> REG_FREE`). |
| `idx_select_perf_o` | Output | [`idx_select_perf_t`](#winner-rank-sram) (`320` bits) | `openbpu4_idx_top` | Five registered `64`-bit CTA counters sampled before successful CTA teardown. |

```mermaid
flowchart LR
    MRED["msa_blk_ready_valid_i / msa_max_rd_data_i"] --> MFSM["MSA update FSM (mode 0 / 2, cap 15 or 1)"]
    MFSM -->|"msa_bank_rel_o[1:0]"| MREL["Release msa_max_bank"]
    CRSV["csa_rsv_valid_i / csa_rank_wr_valid_i"] --> RCTL["CSA 2x256 Rank SRAM (512x32b, 1R1W)"]
    RCTL -->|"REG_QUEUED -> REG_MERGING"| CFSM["8-pass radix + Pass 9 compaction FSM"]
    MFSM -->|"Exclusive phase 1R1W"| WSRAM["512x64b Winner SRAM W ({rank:32, id:32})"]
    CFSM -->|"Exclusive phase 1R1W (a+2 write)"| WSRAM
    WSRAM -->|"32 word slots + 2 drain"| EXP["Export word streamer (MSA / CSA / E14 / J=0)"]
    MFSM -->|"diag_max_q[0..2]"| EXP
    EXP -->|"exp_word_valid_o / exp_row_done_o"| CTRL["openbpu4_idx_ctrl"]
    MFSM & RCTL & CFSM -->|"close / release"| PERF["CTA counters and event pulses"]
    PERF -->|"idx_select_perf_o, sel_close_o, sel_merge_o"| TOP["openbpu4_idx_top"]
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) with **zero `#ifdef` forks**, `MAX_MSA_ROWS = 32`, `MSA_CAP = 15`, `E14_CAP = 1`, `WIN_DEPTH = 512`, `RANK_DEPTH = 512`, and `RANK_REG_DEPTH = 256`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="winner-rank-sram"></a>

### `512 × 64b` Winner SRAM `W`, `512 × 32b` Rank SRAM, packed types, and `1R1W` pipeline

#### Packed interface types (`openbpu4_pkg`)

All fields pack high-to-low (`MSB..LSB`):

1. **`idx_job_cfg_t` (`351` bits):**

   | Field | Bits | Position | Definition |
   | --- | ---: | ---: | --- |
   | `mode` | `2` | `[350:349]` | `2'd0 = MSA`, `2'd1 = CSA`, `2'd2 = E14 diagnostic MSA`, `2'd3` reserved. |
   | `rows` | `6` | `[348:343]` | Live query rows (`1..32` in MSA; `1` in CSA and E14). |
   | `last_chunk` | `5` | `[342:338]` | Last active `DOT_P`-row chunk index `ceil(U / DOT_P) - 1` (`0..31`). |
   | `forced_block` | `12` | `[337:326]` | `floor(q0 / 128)` (`0..4,095`; `12'd0` in CSA, `12'd2` in E14). |
   | `total_groups` | `16` | `[325:310]` | `ceil(J / 16)` (`0..32,760`; `16'd0` iff `J == 0` empty-history bypass). |
   | `live_keys_j` | `20` | `[309:290]` | Live Key count `J` (`0..524,160`; `20'd0` iff `J == 0` empty-history bypass). |
   | `qval_line` | `58` | `[289:232]` | `64 B`-aligned physical line address `qval[63:6]`. |
   | `qscale_line` | `58` | `[231:174]` | `64 B`-aligned physical line address `qscale[63:6]` (zero if unused). |
   | `weight_line` | `58` | `[173:116]` | `64 B`-aligned physical line address `weight[63:6]` (zero if unused). |
   | `kval_line` | `58` | `[115:58]` | `64 B`-aligned physical line address `kval[63:6]`. |
   | `kscale_line` | `58` | `[57:0]` | `64 B`-aligned physical line address `kscale[63:6]` (zero if unused). |

2. **`idx_csa_rsv_t` (`37` bits), `idx_msa_blk_t` (`19` bits), and `idx_select_perf_t` (`320` bits):**

   | Type | Packed fields (high to low) | Bit counts | Total bits |
   | --- | --- | --- | ---: |
   | `idx_csa_rsv_t` | `base_id` (`[36:5]`), `count` (`[4:0]`, `1..16`) | `32`, `5` | `37` |
   | `idx_msa_blk_t` | `block` (`[18:7]`), `bank` (`[6]`), `rows` (`[5:0]`, `1..32`) | `12`, `1`, `6` | `19` |
   | `idx_select_perf_t` | `csa_regions_done` (`[319:256]`), `msa_blocks_done` (`[255:192]`), `winner_count` (`[191:128]`), `select_busy_cycles` (`[127:64]`), `rsv_backpressure_cycles` (`[63:0]`) | `5 × 64` | `320` |

   On each `rst_n && !cta_clear` edge, [top](openbpu4_idx_top.md#storage-and-counters) samples the event pulses directly for `ts_last_sel_close` and `ts_last_sel_merge`. Generate both from the current events, without registering a delay. If different regions close and release together, assert both pulses. Neither pulses for empty history.

   | Mode | `sel_close_o` | `sel_merge_o` and counter increment |
   | --- | --- | --- |
   | MSA/E14 | Accept `msa_blk_ready_valid_i` | `\|msa_bank_rel_o` on final row completion, including E14 block `2`. Increment `msa_blocks_done`. |
   | CSA | Commit the rank that queues a full or final partial region | Free the region after direct append or compaction drains. Increment `csa_regions_done`. |

   On the same enabled edges, increment `select_busy_cycles` when `!select_drained_o` and `rsv_backpressure_cycles` when `csa_rsv_valid_i && !csa_rsv_ready_o`. Each counts every qualifying cycle independently.

   Add to `winner_count` exactly once per job on `exp_row_start_i && exp_row_idx_i == 4'd0`. Zero-extend the selected count to `64` bits. MSA sums `msa_len_q[0..rows-1]` in at least nine bits over live rows (at most `480` historical IDs), E14 adds its one historical winner (`msa_len_q[0]`), CSA counts `w_len_q` (up to `512`), and `J == 0` contributes zero. Exclude forced blocks, diagnostic words and padding. Intermediate drain, later export rows and SMEM stalls do not add winners.

#### Synchronous `1R1W` memory architecture and U250 packing

| Logical SRAM | Geometry & payload | Entry format & partition | U250 primitive mapping |
| --- | --- | --- | --- |
| Winner SRAM `W` | `512 × 64` bits (`4,096 B`), `1R1W` | `{rank:32 ([63:32]), id:32 ([31:0])}` stored strictly in ascending logical ID order (`W[16*r .. 16*r + 15]` for MSA row `r`; `W[0 .. w_len_q - 1]` for CSA and E14). | `1 RAMB36E2` SDP (`512 × 72` max, ECC off). |
| Rank SRAM | `512 × 32` bits (`2,048 B`), `1R1W` | `32`-bit unsigned rank per word. `region 0` = words `0..255` (`addr[8] == 0`); `region 1` = words `256..511` (`addr[8] == 1`). | `1 RAMB18E2` SDP (`512 × 36` max, ECC off), packable with Operand SRAM's `1 RAMB18E2` slice into `1` `RAMB36` site. |

- **Per-region Rank SRAM metadata (`reg = 0, 1`):**
  - `reg_state_q[reg]` (`2` bits): `REG_FREE -> REG_FILLING -> REG_QUEUED -> REG_MERGING -> REG_FREE`.
  - `reg_base_id_q[reg]` (`32` bits): logical ID of region entry `0`, latched on the first accepted `csa_rsv` into a `REG_FREE` region. Entry `i` (`0..255`) implicitly carries logical ID `reg_base_id_q[reg] + {24'd0, i}`.
  - `rsv_cnt_q[reg]` (`9` bits, `0..256`): cumulative reserved rank slots in the region.
  - `wr_cnt_q[reg]` (`9` bits, `0..256`): sequential rank writes committed into the region.
  - `reg_count_q[reg]` (`9` bits, `0..256`): final valid rank count frozen on `REG_FILLING -> REG_QUEUED`.
  - `reg_last_grp_q[reg]` (`1` bit): indicates the region contains the final live Key of the job (`csa_rank_wr_last_grp_i`).
- **Single-writer exclusive phase rule and `2`-cycle read-to-write pipeline (`a -> a + 1 -> a + 2`):**
  - Both `W` and Rank SRAM provide **one read port (`rd_en, rd_addr, sram_rd_q`)** and **one write port (`wr_en, wr_addr, wr_data`)** sampled on the rising edge of `clk` with strict **`rd_en && wr_en |-> (rd_addr != wr_addr)`** exclusion on every edge.
  - Only **one** functional phase owns `W` at a time: (1) MSA row update (`mode in {0, 2}`), (2) CSA direct append or radix merge (`mode == 1`), or (3) export streaming (`exp_row_start_i`, permitted only after `select_drained_o == 1`).
  - Only `csa_rank_wr_valid_i` writes Rank SRAM (targeting `fill_reg_q`), and only the CSA merge FSM reads Rank SRAM (targeting `merge_ptr_q` while `reg_state_q[merge_ptr_q] == REG_MERGING`). Because `fill_reg_q` can never reserve or write a `REG_MERGING` region, `r_rd_addr[8] != r_wr_addr[8]` holds unconditionally whenever both ports are active.
  - Every SRAM read uses a uniform **`2`-cycle read-to-write/consume pipeline**:
    - **Edge `a` (read address sample):** SRAM samples `rd_en = 1'b1` and `rd_addr`, setting stage-1 valid `s1_vld_q <= 1'b1`.
    - **Edge `a + 1` (output capture):** `sram_rd_q` holds the read word from `rd_addr`. The capture register latches `cap_q <= sram_rd_q` and advances stage-2 valid `s2_vld_q <= s1_vld_q`.
    - **Edge `a + 2` (compacted write / consume / export):** Combinational comparison/muxing over `cap_q` commits a write to `W` (`w_wr_en = 1'b1`, `w_wr_addr`, `w_wr_data`), updates a histogram counter, or presents a registered export word (`exp_word_valid_o`).

<a id="msa-update"></a>

### MSA (`mode == 0`) & E14 (`mode == 2`) block update (`<= 36` edges/row)

Triggered by `msa_blk_ready_valid_i`, which latches `{block_q, bank_q, rows_q} <= msa_blk_ready_i`. Because `36 * R <= 8 * T_M` holds across all `(R, DOT_P)` (`T_M = 16 + 32 * ceil(R / DOT_P)`; e.g., `36 * 32 = 1,152 <= 2,176` at `DOT_P = 4, R = 32`), the selector always retires block `b` before block `b + 1` completes. A `1`-entry holding buffer (`msa_pend_vld_q`, `msa_pend_blk_q`) is nonetheless provided so a ready pulse on the alternate bank during active processing is never dropped.

1. **Capacity and raw score canonicalization:**
   - `cap = (job_cfg_q.mode == 2'd2) ? 4'd1 : 4'd15` (`1` for E14, `15` for MSA).
   - While processing row `r` (`0 .. rows_q - 1`), `msa_max_rd_addr_o = {bank_q, r[4:0]}` addresses `openbpu4_idx_reduce`'s frozen max bank.
   - Canonicalize negative zero to positive zero and convert the finite FP32 value to an ascending `32`-bit unsigned rank:
     ```systemverilog
     canon_fp32 = (msa_max_rd_data_i == 32'h8000_0000) ? 32'h0000_0000 : msa_max_rd_data_i;
     new_rank   = canon_fp32[31] ? ~canon_fp32 : (canon_fp32 ^ 32'h8000_0000);
     ```
2. **E14 block `2` bypass and diagnostic capture (`mode == 2`):**
   - If `mode == 2` and `block_q == 12'd2`: drive `msa_max_rd_addr_o = {bank_q, 5'd0}`, latch `diag_max_q[2] <= canon_fp32`, pulse `msa_bank_rel_o[bank_q] = 1'b1`, and return to `MSA_IDLE` without reading or writing `W`.
   - For `mode == 2` and `block_q in {12'd0, 12'd1}`: latch `diag_max_q[block_q[0]] <= canon_fp32` AND run the normal row-`0` update against `W[0]` with `cap = 1` (also keeping `w_len_q` synchronized to `msa_len_q[0]`).
3. **Normal row `r` update (`r = 0 .. rows_q - 1`, `len = msa_len_q[r]`, `base = {r[4:0], 4'd0}`):**
   - **Case `len < cap` (`1` write edge):**
     - Assert `w_wr_en = 1'b1`, `w_wr_addr = base + {5'd0, len}`, `w_wr_data = {new_rank, 20'd0, block_q}` (with `w_rd_en = 1'b0`).
     - Update `msa_len_q[r] <= len + 4'd1` (and `w_len_q <= 10'd1` when `mode == 2`).
   - **Case `len == cap` (`Pass 1` + optional `Pass 2`):**
     - **Pass 1 (`cap` reads + `2` drain = `17` edges for `cap = 15`, `3` edges for `cap = 1`):**
       - On cycles `0 .. cap - 1`, read `w_rd_addr = base + idx` (`idx = 0 .. cap - 1`, `w_wr_en = 1'b0`), capturing `w_sram_q` at `a + 1` and evaluating at `a + 2`.
       - For `idx == 0`: initialize `worst_rank_q <= cap_q[63:32]`, `worst_idx_q <= 4'd0`.
       - For `idx = 1 .. cap - 1`: if `cap_q[63:32] <= worst_rank_q`, update `worst_rank_q <= cap_q[63:32]`, `worst_idx_q <= idx[3:0]`. Because `W[base .. base + cap - 1]` holds entries in strictly ascending logical ID order, `<=` finds the lowest rank while breaking ties toward the **largest** retained ID.
       - On the `2`nd drain edge (`idx = cap - 1` evaluation): if `new_rank_q <= worst_rank_q_eff`, **reject** the incoming block (smaller retained ID wins ties) and advance immediately to row `r + 1` (or finish the block if `r == rows_q - 1`). Total cost on reject: `17` edges (`cap = 15`).
     - **Pass 2 (`1` ctrl + `cap` reads + `2` drain + `1` append = `19` edges for `cap = 15`, `5` edges for `cap = 1`):** Executed only when `new_rank_q > worst_rank_q_eff`:
       - **Edge `0` (`1` ctrl):** Register settled `worst_idx_q` and clear pipeline valid flags (`w_rd_en = 1'b0`, `w_wr_en = 1'b0`).
       - **Edges `1 .. cap` (`cap` reads):** Stream reads `idx = 0 .. cap - 1` at `w_rd_addr = base + idx`. Capture `entry[idx]` at `a + 1`. At `a + 2` (for `k = idx - 2`), whenever `k > worst_idx_q`, assert `w_wr_en = 1'b1`, `w_wr_addr = base + k - 1`, `w_wr_data = cap_q`. Because `k >= 1` and `w_rd_addr = base + idx`, **`w_wr_addr = base + idx - 3 <= w_rd_addr - 2`**, strictly guaranteeing `w_rd_addr != w_wr_addr` on every edge.
       - **Edges `cap + 1 .. cap + 2` (`2` drain):** `w_rd_en = 1'b0`; complete captures and writes for `k = cap - 2, cap - 1`.
       - **Edge `cap + 3` (`1` append):** `w_rd_en = 1'b0`; assert `w_wr_en = 1'b1`, `w_wr_addr = base + cap - 1`, `w_wr_data = {new_rank_q, 20'd0, block_q}`.
       - Total worst-case row cost: `17 + 19 =` **`36` edges/row** (`<= 8` edges/row in E14 mode).
4. **Bank release.** On the final write or Pass 1 reject of row `rows_q - 1`, pulse `msa_bank_rel_o[bank_q] = 1'b1` for `1` cycle and increment `msa_blocks_done_q` (launching `msa_pend_blk_q` next if pending, else returning to `MSA_IDLE`).

<a id="csa-radix-merge"></a>

### CSA (`mode == 1`) `2 × 256` Rank SRAM intake and `8`-pass radix merge

1. **Region reservation and sequential rank intake:**
   - Before a CSA group starts (`openbpu4_idx_ctrl`), `openbpu4_idx_ctrl` presents `csa_rsv_valid_i` with `csa_rsv_payload_i = {base_id, count}` (`1 <= count <= 16`).
   - `csa_rsv_ready_o = (reg_state_q[fill_reg_q] inside {REG_FREE, REG_FILLING}) && (({1'b0, rsv_cnt_q[fill_reg_q]} + {5'd0, csa_rsv_payload_i.count}) <= 10'd256)`. Because `count` comes from registered group state in `openbpu4_idx_ctrl`, `csa_rsv_ready_o` has no combinational loop back from `csa_rsv_valid_i`.
   - On `csa_rsv.fire`:
     - If `reg_state_q[fill_reg_q] == REG_FREE`: latch `reg_base_id_q[fill_reg_q] <= csa_rsv_payload_i.base_id` and transition `reg_state_q[fill_reg_q] <= REG_FILLING`.
     - Store the low `9` bits of the unsigned `10`-bit sum in `rsv_cnt_q[fill_reg_q]`. An accepted sum is at most `256`, so bit `9` is zero.
   - On each `csa_rank_wr_valid_i` pulse (`1..16` sequential pulses per reserved group):
     - Write `RankSRAM[{fill_reg_q, wr_cnt_q[fill_reg_q][7:0]}] <= csa_rank_wr_data_i` and increment `wr_cnt_q[fill_reg_q] <= wr_cnt_q[fill_reg_q] + 9'd1`.
     - If `(wr_cnt_q[fill_reg_q] + 9'd1 == 9'd256) || (csa_rank_wr_last_grp_i && (wr_cnt_q[fill_reg_q] + 9'd1 == rsv_cnt_q[fill_reg_q]))`: freeze `reg_count_q[fill_reg_q] <= wr_cnt_q[fill_reg_q] + 9'd1`, latch `reg_last_grp_q[fill_reg_q] <= csa_rank_wr_last_grp_i`, transition `reg_state_q[fill_reg_q] <= REG_QUEUED`, and toggle `fill_reg_q <= ~fill_reg_q`.
     - Waiting until `wr_cnt_q + 1 == 256` (all reserved entries written) before entering `REG_QUEUED` ensures no unpopulated entry can be merged and keeps `fill_reg_q` equal to the sole writer's target region at all times. If the alternate region is still `REG_MERGING`, `csa_rsv_ready_o` deasserts cleanly until that merge finishes (`REG_MERGING -> REG_FREE`).

2. **Ordered region merge (`merge_ptr_q`: `0 -> 1 -> 0`):**
   - While `merge_state_q == MERGE_IDLE` and `reg_state_q[merge_ptr_q] == REG_QUEUED`, transition `reg_state_q[merge_ptr_q] <= REG_MERGING`. Let `m_cnt = reg_count_q[merge_ptr_q]` (`1..256`), `m_base = {merge_ptr_q, 8'd0}`, `m_base_id = reg_base_id_q[merge_ptr_q]`, and `n = {1'b0, w_len_q} + {2'b0, m_cnt}` (`1..768`).
   - Because `W[0 .. w_len_q - 1]` and `RankSRAM[m_base .. m_base + m_cnt - 1]` come from strictly consecutive groups, the concatenated logical stream of length `n` is **already in strictly ascending logical ID order**.
   - **Direct append (`n <= 11'd512`):**
     - Stream reads `idx = 0 .. m_cnt - 1` from `RankSRAM[m_base + idx[7:0]]` (`w_rd_en = 1'b0`), capture at `a + 1`, and write `{r_cap_q, m_base_id + {24'd0, idx[7:0]}}` to `W[w_len_q[8:0] + {1'b0, idx[7:0]}]` at `a + 2` (`m_cnt + 2 <= 258` edges total; zero `W` reads). Update `w_len_q <= n[9:0]`.
   - **`8`-pass nibble radix cutoff + Pass 9 compaction (`n > 11'd512`, i.e., `513..768`):**
     1. **Initialization:** Set `k_rem_q <= 10'd512`, `prefix_q <= 32'd0`, `pass_q <= 3'd0`, `found_q <= 1'b0`, `hist_bin_q[0..15] <= '0`.
     2. **Histogram scan (`pass = 0..7`, `n + 2` edges per pass):**
        - Stream `idx = 0 .. n - 1`: read `W[idx[8:0]]` when `idx < w_len_q` (`w_rd_en = 1`), or `RankSRAM[{merge_ptr_q, idx_sub[7:0]}]` (`idx_sub = idx - w_len_q`) when `idx >= w_len_q` (`r_rd_en = 1`). Hold `w_wr_en = 1'b0`.
        - Capture `scan_rank_q` at `a + 1`. At `a + 2`, let `prefix_mask = ~(32'hffff_ffff >> (4 * pass_q))` (matching `rank[31 : 32 - 4*pass]` for `pass > 0` and unconditionally matching for `pass == 0`). If `((scan_rank_q ^ prefix_q) & prefix_mask) == 32'd0`, increment `hist_bin_q[scan_rank_q[28 - 4*pass_q +: 4]] <= hist_bin_q[...] + 10'd1`.
     3. **Fixed `16`-edge bin walk (`b = 15` down to `0`):**
        - On each cycle `b = 15 .. 0` (`16` cycles):
          - If `!found_q && (hist_bin_q[b] < k_rem_q)`: `k_rem_q <= k_rem_q - hist_bin_q[b]`.
          - Else if `!found_q && (hist_bin_q[b] >= k_rem_q)`: set `found_q <= 1'b1`, `prefix_q[28 - 4*pass_q +: 4] <= b[3:0]`, and when `pass_q == 3'd7` save `m_cov_q <= hist_bin_q[b]` and `k_cov_q <= k_rem_q`.
          - **Unconditionally clear `hist_bin_q[b] <= 10'd0` on every cycle `b = 15..0`**, including cycles after `found_q` asserts, so `hist_bin_q[0..15] == '0` holds on entry to every subsequent pass and merge.
        - On `b == 0` of `pass_q < 3'd7`: advance `pass_q <= pass_q + 3'd1`, `found_q <= 1'b0`, and start the next scan.
        - On `b == 0` of `pass_q == 3'd7`: register `cutoff_q <= (!found_q ? {prefix_q[31:4], 4'd0} : prefix_q)`, `discard_rem_q <= (!found_q ? (hist_bin_q[0] - k_rem_q) : (m_cov_q - k_cov_q))`, `wr_idx_q <= 10'd0`, and enter Pass 9.
     4. **Pass 9 compaction (`n + 2` edges):**
        - Stream `idx_rd = 0 .. n - 1`: read `W[idx_rd[8:0]]` for `idx_rd < w_len_q` (`w_rd_en = 1`) and `RankSRAM[{merge_ptr_q, idx_sub[7:0]}]` for `idx_rd >= w_len_q` (`r_rd_en = 1`, constructing `{rank, reg_base_id_q[merge_ptr_q] + {24'd0, idx_sub[7:0]}}`).
        - Capture entry at `a + 1`. At `a + 2` (processing stream item `idx_proc = idx_rd - 2`):
          - If `rank > cutoff_q`: keep (`keep = 1'b1`).
          - Else if `(rank == cutoff_q) && (discard_rem_q == 10'd0)`: keep (`keep = 1'b1`).
          - Else if `(rank == cutoff_q) && (discard_rem_q != 10'd0)`: discard (`keep = 1'b0`) and decrement `discard_rem_q <= discard_rem_q - 10'd1` (discarding the first `m_cov - k_cov` tied elements so the **largest** tied logical IDs survive).
          - Else (`rank < cutoff_q`): discard (`keep = 1'b0`).
          - When `keep == 1'b1`: assert `w_wr_en = 1'b1`, `w_wr_addr = wr_idx_q[8:0]`, `w_wr_data = cap_q`, and increment `wr_idx_q <= wr_idx_q + 10'd1`.
        - **Same-word `1R1W` safety proof:** Whenever `idx_rd < w_len_q`, at most `idx_rd - 2` prior items have completed capture and written, so **`wr_idx_q <= idx_rd - 2`** holds even with zero discards—guaranteeing **`w_wr_addr <= w_rd_addr - 2`** (`w_rd_addr != w_wr_addr`). Once `idx_rd >= w_len_q` (and during the `2` drain edges), `w_rd_en == 1'b0` (`0` `W` reads occur).
        - After drain edge `2`: update `w_len_q <= 10'd512`.
     5. **Exact merge latency bound:** At maximum `n = 768`, the `8` radix passes plus Pass 9 compaction cost exactly **`8 × (768 + 2 + 16) + (768 + 2) = 7,058` scan/compaction edges** (well within the `7,168`-edge architectural budget including FSM transitions, and below the fastest full-region arrival interval of `16 × 648 = 10,368` edges under [unstalled Sim service](openbpu4_idx_reduce.md#csa-reduction)). A short final region may queue while the previous region merges.
   - **Region completion:** Clear `reg_state_q[merge_ptr_q] <= REG_FREE`, `rsv_cnt_q[merge_ptr_q] <= 9'd0`, `wr_cnt_q[merge_ptr_q] <= 9'd0`, `reg_count_q[merge_ptr_q] <= 9'd0`, `reg_last_grp_q[merge_ptr_q] <= 1'b0`, toggle `merge_ptr_q <= ~merge_ptr_q`, increment `csa_regions_done_q`, and return to `MERGE_IDLE`.

<a id="export-stream"></a>

### Export word streaming and `J = 0` empty-history bypass

For `J > 0`, the [controller](openbpu4_idx_ctrl.md#job-fsm) waits for drain before `ST_FINISH -> ST_EXPORT_BUILD`. For `J == 0`, admission takes `ST_PROBE_WAIT -> ST_EXPORT_BUILD` directly. On the edge after empty-job admission, the controller pulses the first `exp_row_start_i` in `ST_EXPORT_BUILD` with the initialized zero lengths.

Each `exp_row_start_i` marks cycle `0` of the `34`-edge row stream. The controller pulses it once per `128 B` SMEM result row `r = exp_row_idx_i` (`0..ceil(rows/2)-1` for MSA, `0..15` for CSA, `0` for E14) and collects `32` sequential `32`-bit words into its holding row buffer before requesting the SMEM write.

- **Pipeline timing (`32` word slots + `2` drain edges = `34` edges)**
  - Cycles `0..31` (`j = 0..31`): issue `W` read at `a` whenever word `j` selects a retained `W` ID (`w_rd_en = 1'b1`); otherwise `w_rd_en = 1'b0` and synthesize the constant/register word directly.
  - Cycles `1..32` (`a + 1`): capture `w_sram_q[31:0]` (for `W` words) or the synthesized `32`-bit word into `exp_word_data_q`, alongside `exp_word_valid_q <= 1'b1`, `exp_word_idx_q <= j[4:0]`, and `exp_row_done_q <= (j == 5'd31)`.
  - Cycles `2..33` (`a + 2`): drive registered `exp_word_valid_o`, `exp_word_idx_o`, `exp_word_data_o`, and `exp_row_done_o` (`1` on `j = 31`). `w_wr_en == 1'b0` throughout export.
- **Word mapping per `128 B` SMEM row `r` (`j = 0..31`):**

  | Mode | Word range `j` | Selection condition | `W` read | Exported `32`-bit `exp_word_data_o` |
  | --- | --- | --- | --- | --- |
  | MSA (`mode == 0`) | `0..15` (`h = 0`), `16..31` (`h = 1`) | Half-row `u = 2*r + h`, `k = j[3:0]`: `u >= job_cfg_q.rows` | No | `32'hffff_ffff` (trailing odd half-row) |
  | MSA (`mode == 0`) | `0..15` (`h = 0`), `16..31` (`h = 1`) | `u < job_cfg_q.rows` and `k < msa_len_q[u]` | `W[{u[4:0], k[3:0]}]` | `W[16*u + k].id` (ascending historical block IDs) |
  | MSA (`mode == 0`) | `0..15` (`h = 0`), `16..31` (`h = 1`) | `u < job_cfg_q.rows` and `k == msa_len_q[u]` | No | `{20'd0, job_cfg_q.forced_block}` (`forced_block`) |
  | MSA (`mode == 0`) | `0..15` (`h = 0`), `16..31` (`h = 1`) | `u < job_cfg_q.rows` and `k > msa_len_q[u]` | No | `32'hffff_ffff` (unused ID padding) |
  | CSA (`mode == 1`) | `0..31` | `g = {r[3:0], j[4:0]}` (`0..511`): `g < w_len_q` | `W[g]` | `W[g].id` (ascending compressed IDs) |
  | CSA (`mode == 1`) | `0..31` | `g >= w_len_q` | No | `32'hffff_ffff` (unused ID padding) |
  | E14 (`mode == 2`, `r == 0`) | `0` | `w_len_q > 10'd0` / `w_len_q == 10'd0` | `W[0]` if `w_len_q > 0` | `(w_len_q > 0) ? W[0].id : 32'hffff_ffff` |
  | E14 (`mode == 2`, `r == 0`) | `1` | Always | No | `32'd2` (forced local block `2`) |
  | E14 (`mode == 2`, `r == 0`) | `2..15` | Always | No | `32'hffff_ffff` (first half-row padding) |
  | E14 (`mode == 2`, `r == 0`) | `16..18` (`bytes 64..75`) | Always | No | `diag_max_q[0]`, `diag_max_q[1]`, `diag_max_q[2]` (canonicalized `-0 -> +0` FP32 bits) |
  | E14 (`mode == 2`, `r == 0`) | `19..31` (`bytes 76..127`) | Always | No | `32'h0000_0000` (zero tail) |

- **`J = 0` empty-history bypass (`job_cfg_q.total_groups == 16'd0`):**
  - `job_init_valid` initializes `msa_len_q[0..31] <= 4'd0` and `w_len_q <= 10'd0`.
  - For `J = 0` in MSA mode, `q0 < 128` so `forced_block = job_cfg_q.forced_block == 12'd0`; each live half-row exports `[32'd0, 32'hffff_ffff, ..., 32'hffff_ffff]` and an odd trailing half-row exports `[32'hffff_ffff, ...]`.
  - For `J = 0` in CSA mode, `w_len_q == 10'd0`; all `16` rows (`512` words) export `32'hffff_ffff`.
  - Because `k < msa_len_q[u]` (`msa_len_q[u] == 0`) and `g < w_len_q` (`w_len_q == 0`) are always false, **zero `W` SRAM reads and zero Rank SRAM reads** occur (`w_rd_en == 1'b0`, `r_rd_en == 1'b0`).

### Reset, drain, and SVA rules

- **`rst_n` vs `cta_clear`:**
  - Active-low synchronous `!rst_n` and active-high synchronous `cta_clear` clear `msa_state_q`, `msa_pend_vld_q`, `merge_state_q`, `exp_state_q`, `msa_len_q`, `w_len_q`, `diag_max_q`, `reg_state_q`, `reg_base_id_q`, `rsv_cnt_q`, `wr_cnt_q`, `reg_count_q`, `reg_last_grp_q`, `fill_reg_q`, `merge_ptr_q`, `hist_bin_q`, `exp_word_valid_q`, `exp_row_done_q`, and CTA-scoped `idx_select_perf_o` counters (`csa_regions_done`, `msa_blocks_done`, `winner_count`, `select_busy_cycles`, `rsv_backpressure_cycles`) without clearing bulk Winner SRAM `W` or Rank SRAM arrays ([top](openbpu4_idx_top.md#storage-and-counters) samples the pre-clear counters on successful CTA close).
  - On `!rst_n || cta_clear`, reset takes priority over all updates. Suppress SRAM enables, release and export pulses, `sel_close_o`, `sel_merge_o` and counter increments. Cluster abort asserts core reset on the detection edge and discards the unfinished CTA without a successful close.
  - `job_init_valid` initializes job-scoped state (`job_cfg_q`, `msa_len_q`, `w_len_q`, `diag_max_q`, `reg_state_q`, `rsv_cnt_q`, `wr_cnt_q`, `reg_count_q`, `reg_last_grp_q`, `fill_reg_q`, `merge_ptr_q`, `hist_bin_q`) while preserving CTA-scoped perf counters across sequential jobs within one CTA.
- **`select_drained_o` predicate:**
  - `select_drained_o = (msa_state_q == MSA_IDLE) && !msa_pend_vld_q && (reg_state_q[0] == REG_FREE) && (reg_state_q[1] == REG_FREE) && (merge_state_q == MERGE_IDLE) && (exp_state_q == EXP_IDLE)` (derived purely from registered state; gates `openbpu4_idx_ctrl`'s `ST_FINISH -> ST_EXPORT_BUILD` transition and `END_WARP -> cta_clear` teardown).
- **SVA properties.** Check normal operation on `rst_n && !cta_clear` edges. Cancel pending progress obligations on reset or teardown, and check suppression on that edge.
  1. `w_rd_en && w_wr_en |-> (w_rd_addr != w_wr_addr)` (never read and write the same `W` word on one edge across MSA Pass 2, CSA Pass 9, and Export).
  2. `r_rd_en && r_wr_en |-> (r_rd_addr != r_wr_addr)` and `(r_rd_addr[8] != r_wr_addr[8])` (Rank SRAM reads and writes always address opposite `256`-word regions).
  3. `w_len_q <= 10'd512` and, for every `r in 0..31`, `msa_len_q[r] <= 4'd15` (`<= 4'd1` when `job_cfg_q.mode == 2'd2`).
  4. `hist_bin_q == '0` at the start of every radix pass (`pass = 0..7`) and whenever `merge_state_q == MERGE_IDLE`.
  5. Every CSA radix merge scan/compaction executes in `<= 7,058` scan/compaction edges (`<= 7,168` total region-merge cycles), and every MSA row update executes in `<= 36` edges (`36 * rows <= 8 * (16 + 32 * ceil(rows / DOT_P))` for `DOT_P in {2, 4}`).
  6. `J == 0` export (`job_cfg_q.total_groups == 16'd0`) performs zero `W` or Rank SRAM reads/writes (`!w_rd_en && !w_wr_en && !r_rd_en && !r_wr_en`).
  7. Assert the close and merge pulses exactly on the events above. Require one row-zero start per exported job and check the `winner_count` delta there, with zero delta on other enabled edges even when `select_drained_o` remains high.
  8. `cta_clear |-> select_drained_o`. On reset or teardown assert no SRAM enables, bank releases, export pulses or selector timestamp pulses, and check that the CTA counters clear.

## Submodules

None. `openbpu4_idx_select` directly instantiates the `512 × 64b` `1R1W` Winner SRAM `W` and `512 × 32b` `1R1W` Rank SRAM primitives.
