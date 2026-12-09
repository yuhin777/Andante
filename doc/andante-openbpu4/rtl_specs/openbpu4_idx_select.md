# openbpu4_idx_select

## Description

The selector maintains the retained IDs in ascending logical order and streams the result to [control](openbpu4_idx_ctrl.md#smem-export-ctrl). MSA keeps up to 15 historical blocks per row, favoring smaller IDs on score ties. E14 keeps one historical block and records three diagnostic maxima. CSA keeps up to 512 compressed Keys, favoring larger IDs on ties. Both Sim and FPGA use the same 512 × 64-bit Winner SRAM `W` and two regions of one 512 × 32-bit Rank SRAM. See [selection semantics](../proposal.md#6-bounded-selection-and-publication), the [result ABI](../supported_instructions.md#2-descriptor-and-result-abi) and the [sizing model](../analysis.md#2-local-throughput-and-capacity).

<a id="select-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples FSMs, `1R1W` SRAM ports, pipeline capture registers, region state, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous core reset, including same-edge cluster abort. Clears FSMs, lengths, region metadata, histogram bins, and perf counters without clearing bulk SRAM arrays. |
| `cta_active_i` | Input | 1 bit | [Top](openbpu4_idx_top.md#storage-and-counters) | Gate local CTA counting only. |
| `cta_clear` | Input | 1 bit | Router | Synchronous close pulse after drain. Clear selector control and CTA counters. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on final job admission; initializes `msa_len_q`, `w_len_q`, `diag_max_q`, region state, `fill_reg_q`, `merge_ptr_q`, and `hist_bin_q`. |
| `job_cfg` | Input | [`idx_job_cfg_t`](#winner-rank-sram) (`351` bits) | `openbpu4_idx_ctrl` | Latched on `job_init_valid` and held stable across the active job (`mode`, `rows`, `last_chunk`, `forced_block`, `total_groups`, `live_keys_j`, and plane lines). |
| `csa_rsv_valid_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pre-group CSA rank reservation offer (`csa_rsv.fire = csa_rsv_valid_i && csa_rsv_ready_o`). |
| `csa_rsv_ready_o` | Output | 1 bit | Controller | [Pre-edge capacity](#csa-radix-merge) for the full group. Low on reset or close. |
| `csa_rsv_payload_i` | Input | [`idx_csa_rsv_t`](#winner-rank-sram) (`37` bits) | `openbpu4_idx_ctrl` | Derived from registered group state, `{base_id:32, count:5}` (`1 <= count <= 16`) held stable while `csa_rsv_valid_i && !csa_rsv_ready_o`. |
| `exp_row_start_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pulse in `ST_EXPORT_BUILD` on cycle `0` of the `34`-edge stream for `exp_row_idx_i`. |
| `exp_row_idx_i` | Input | `4` bits | `openbpu4_idx_ctrl` | Target `128 B` SMEM row index `0..15` (`0..ceil(rows/2)-1` MSA, `0..15` CSA, `0` E14), valid on `exp_row_start_i`. |
| `exp_word_valid_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `32` registered `1`-cycle pulses per row (`a + 2` for words `0..31`); zero backpressure (`idx_ctrl` holds an empty `128 B` row buffer). |
| `exp_word_idx_o` | Output | `5` bits | `openbpu4_idx_ctrl` | Word offset `0..31` within the `128 B` SMEM row, valid alongside `exp_word_valid_o`. |
| `exp_word_data_o` | Output | `32` bits | `openbpu4_idx_ctrl` | Exported `32`-bit ID, `forced_block`, `32'hffff_ffff` padding, canonicalized E14 `diag_max_q[0..2]`, or zero pad, valid with `exp_word_valid_o`. |
| `exp_row_done_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse asserted concurrently with the `32`nd `exp_word_valid_o` (`exp_word_idx_o == 5'd31`). |
| `select_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered-state level asserted when MSA update, CSA regions/merge, and export streamer are all idle (`0` pending merges or writes). |
| `msa_blk_ready_valid_i` | Input | 1 bit | [Reducer](openbpu4_idx_reduce.md#msa-reduction) | One edge after the final maximum write in group 7 of each block. |
| `msa_blk_ready_i` | Input | [`idx_msa_blk_t`](#winner-rank-sram) (`19` bits) | `openbpu4_idx_reduce` | Sampled on `msa_blk_ready_valid_i` (`{block:12, bank:1, rows:6}`). |
| `msa_max_rd_addr_o` | Output | `6` bits | `openbpu4_idx_reduce` | Combinational read address `{bank:1, row:5}` addressing `openbpu4_idx_reduce`'s frozen max bank `0..1`, row `0..31`. |
| `msa_max_rd_data_i` | Input | `32` bits | `openbpu4_idx_reduce` | Raw FP32 block maximum from `msa_max_bank[bank][row]` matching `msa_max_rd_addr_o`. |
| `msa_bank_rel_o` | Output | `2` bits | `openbpu4_idx_reduce` | `1`-cycle release pulse (`msa_bank_rel_o[bank]`) freeing `msa_max_bank[bank]` on the final row completion edge, including E14 block `2` diagnostic capture. |
| `csa_rank_wr_valid_i` | Input | 1 bit | [Reducer](openbpu4_idx_reduce.md#csa-reduction) | One non-stalling pulse per live Key on consecutive edges starting at `t_last + 103`. |
| `csa_rank_wr_last_grp_i` | Input | `1` bit | `openbpu4_idx_reduce` | Sampled on `csa_rank_wr_valid_i` for the final live Key of the final group (`last_grp`), transitioning `FILLING -> QUEUED` even if `< 256`. |
| `csa_rank_wr_data_i` | Input | `32` bits | `openbpu4_idx_reduce` | `32`-bit unsigned ascending rank converted by `openbpu4_idx_reduce`, valid with `csa_rank_wr_valid_i`. |
| `sel_close_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on MSA/E14 block handoff or CSA region close (`REG_FILLING -> REG_QUEUED`). |
| `sel_merge_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on MSA/E14 bank release or CSA region release (`REG_MERGING -> REG_FREE`). |
| `sel_winners_o` | Output | 10 bits | [Top](openbpu4_idx_top.md#storage-and-counters) | Unsigned winner-count increment on row 0 start. Zero on every other edge. |
| `idx_select_perf_o` | Output | [idx_select_perf_t](#winner-rank-sram) (320 bits) | Top | Five registered 64-bit CTA counters sampled before successful CTA teardown. |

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
    PERF -->|"idx_select_perf_o, sel_close_o, sel_merge_o, sel_winners_o"| TOP["openbpu4_idx_top"]
```

## Functionality

Pass `DOT_P` (4 for Sim and 2 for FPGA) from the parent. Use local constants `MAX_MSA_ROWS = 32`, `MSA_CAP = 15`, `E14_CAP = 1`, `WIN_DEPTH = 512`, `RANK_DEPTH = 512`, and `RANK_REG_DEPTH = 256`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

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

   Let `run = rst_n && !cta_clear`. Drive events combinationally on each `run` edge, including between CTAs. [Top](openbpu4_idx_top.md#storage-and-counters) can count CSA merges from `sel_merge_o` and the job mode. Assert both pulses if distinct regions close and release together. Neither pulses for empty history. Only `run && cta_active_i` increments local CTA counters.

   | Mode | `sel_close_o` | `sel_merge_o` and counter increment |
   | --- | --- | --- |
   | MSA/E14 | Accept `msa_blk_ready_valid_i` | `\|msa_bank_rel_o` on final row completion, including E14 block `2`. Increment `msa_blocks_done`. |
   | CSA | Commit the rank that queues a full or final partial region | Free the region after direct append or compaction drains. Increment `csa_regions_done`. |

   Count `!select_drained_o` and `csa_rsv_valid_i && !csa_rsv_ready_o` independently in `select_busy_cycles` and `rsv_backpressure_cycles`.

   Drive `sel_winners_o` on `run && exp_row_start_i && exp_row_idx_i == 4'd0` and zero otherwise. Add its zero-extended value to `winner_count` on CTA counting edges. Exclude forced IDs, diagnostic words and padding. MSA counts `rows * min(15, forced_block)` historical winners, at most 480. This equals the sum of the row lengths because every complete block visits every live row. An implementation can accumulate one per successful length increase in a nine-bit job counter, avoiding a 32-input adder at export. E14 uses `msa_len_q[0]` and CSA uses `w_len_q`, up to 512. Empty history contributes zero.

#### Synchronous 1R1W memory architecture and predicted U250 packing

| Logical SRAM | Geometry & payload | Entry format & partition | U250 primitive mapping |
| --- | --- | --- | --- |
| Winner SRAM `W` | `512 × 64` bits (`4,096 B`), `1R1W` | `{rank:32 ([63:32]), id:32 ([31:0])}` stored strictly in ascending logical ID order (`W[16*r .. 16*r + 15]` for MSA row `r`; `W[0 .. w_len_q - 1]` for CSA and E14). | `1 RAMB36E2` SDP (`512 × 72` max, ECC off). |
| Rank SRAM | `512 × 32` bits (`2,048 B`), `1R1W` | `32`-bit unsigned rank per word. `region 0` = words `0..255` (`addr[8] == 0`); `region 1` = words `256..511` (`addr[8] == 1`). | `1 RAMB18E2` SDP (`512 × 36` max, ECC off), packable with Operand SRAM's `1 RAMB18E2` slice into `1` `RAMB36` site. |

- **Per-region Rank SRAM metadata (`reg = 0, 1`):**
  - `reg_state_q[reg]` (`2` bits): `REG_FREE -> REG_FILLING -> REG_QUEUED -> REG_MERGING -> REG_FREE`.
  - `reg_base_id_q[reg]` (`32` bits): logical ID of region entry `0`, latched on the first accepted `csa_rsv` into a `REG_FREE` region. Entry `i` (`0..255`) implicitly carries logical ID `reg_base_id_q[reg] + {24'd0, i}`.
  - `rsv_cnt_q[reg]` (`9` bits, `0..256`): cumulative reserved rank slots in the region.
  - `wr_cnt_q[reg]` (`9` bits, `0..256`): sequential rank writes committed into the region.
  - Freeze `wr_cnt_q` at close and use it as the final merge count. It equals `rsv_cnt_q` then. No duplicate length or last-group flag is needed.
- **Single-writer exclusive phase rule and `2`-cycle read-to-write pipeline (`a -> a + 1 -> a + 2`):**
  - Both `W` and Rank SRAM provide **one read port (`rd_en, rd_addr, sram_rd_q`)** and **one write port (`wr_en, wr_addr, wr_data`)** sampled on the rising edge of `clk` with strict **`rd_en && wr_en |-> (rd_addr != wr_addr)`** exclusion on every edge.
  - Only **one** functional phase owns `W` at a time: (1) MSA row update (`mode in {0, 2}`), (2) CSA direct append or radix merge (`mode == 1`), or (3) export streaming (`exp_row_start_i`, permitted only after `select_drained_o == 1`).
  - Only `csa_rank_wr_valid_i` writes Rank SRAM (targeting `fill_reg_q`), and only the CSA merge FSM reads Rank SRAM (targeting `merge_ptr_q` while `reg_state_q[merge_ptr_q] == REG_MERGING`). Because `fill_reg_q` can never reserve or write a `REG_MERGING` region, `r_rd_addr[8] != r_wr_addr[8]` holds unconditionally whenever both ports are active.
  - **Read pipeline.** At `a` sample the address and tag the read with its source, logical index and valid bit. At `a + 1` use the delayed source to select the SRAM output, capture the entry and advance the index and valid. At `a + 2` use that captured item for comparison, histogram update, compaction or export. A Rank SRAM entry uses its delayed region offset to synthesize the logical ID. Keep advancing valid bits through the two drain edges. Never infer the returning item from a cursor that can stop, wrap or change source on that edge.

<a id="msa-update"></a>

### MSA (`mode == 0`) & E14 (`mode == 2`) block update (`<= 36` edges/row)

On handoff `h`, one edge after the last block maximum commits, latch `{block_q, bank_q, rows_q} = msa_blk_ready_i` and start processing row 0 at `h + 1`. Advance directly to the next row after each update. The max-bank read is combinational and the update has no external stalls. Even at `DOT_P = 4` the two handoffs are separated by at least `8 * (16 + 32 * ceil(R/4)) > 36R` edges for every `R` from 1 to 32. At 32 rows this gives 2,176 edges for at most 1,152 processing edges. At capacity 15 the last release occurs by `h + 36R`. A single active block register suffices. Assert idle on each handoff.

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
       - Read indices 0 through `cap - 1` on consecutive edges. On the first read also capture `new_rank_q` from the frozen row. Use a five-bit scan counter so the drain and append positions fit even for capacity 15. Use nine-bit unsigned W addresses and extend the row offset before arithmetic.
       - At each evaluation let `k` be the delayed read index. Select the incoming entry as the effective worst when `k == 0` or `cap_q[63:32] <= worst_rank_q`. Otherwise keep the previous worst. Save both the selected rank and index. With IDs in increasing order, the last minimum is the largest retained ID at that rank.
       - On the final evaluation use this **effective** pair, including the current item even for capacity 1. If `new_rank_q <= worst_rank_eff` reject the new, larger ID and finish the row. Otherwise keep `worst_idx_eff` for Pass 2.
     - **Pass 2** takes one control edge, `cap` reads, two drain edges and one append. This is 19 edges for capacity 15 or 5 for capacity 1.
       - On control edge 0 clear pipeline valid flags and preserve the settled worst index.
       - On edges 1 through `cap` read indices 0 through `cap - 1`. Two edges after each valid read of `k`, write its entry to `base + k - 1` only if `k > worst_idx_q`. Earlier entries stay in place. During overlapping reads and writes the current read index is `k + 2`, so the write is three words behind it.
       - On edges `cap + 1` and `cap + 2` finish processing valid returns without reading. With capacity 1 there is only one return and no shift write.
       - **Edge `cap + 3` (`1` append):** `w_rd_en = 1'b0`; assert `w_wr_en = 1'b1`, `w_wr_addr = base + cap - 1`, `w_wr_data = {new_rank_q, 20'd0, block_q}`.
       - Total worst-case row cost: `17 + 19 =` **`36` edges/row** (`<= 8` edges/row in E14 mode).
4. **Bank release.** On the last row's final write, rejection or diagnostic bypass, pulse `msa_bank_rel_o[bank_q]` and `sel_merge_o` and return to `MSA_IDLE`. The [reducer](openbpu4_idx_reduce.md#msa-reduction) can reacquire that bank on the next edge. A new block may have started in the other bank on `h`.

<a id="csa-radix-merge"></a>

### CSA (`mode == 1`) `2 × 256` Rank SRAM intake and `8`-pass radix merge

1. **Region reservation and sequential rank intake:**
   - The controller supplies `base_id = 16 * group` and `count = live` in 1..16. Hold the offer until it fires on exactly the group start edge. Drive `csa_rsv_ready_o = run && (reg_state_q[fill_reg_q] inside {REG_FREE, REG_FILLING}) && (({1'b0, rsv_cnt_q[fill_reg_q]} + {5'd0, csa_rsv_payload_i.count}) <= 10'd256)`. Readiness is independent of valid. The controller drives the count from the candidate even while waiting. A region released on this edge still appears busy.
   - Prior groups have written their full reservations before another group can start. On each reservation require `wr_cnt_q == rsv_cnt_q` in the target region, and for a filling region require `base_id = reg_base_id_q + zero_extend(rsv_cnt_q)`. All non-final groups have 16 ranks and 256 is divisible by 16, so a group never has to split or wait for an incomplete region to close.
   - On `csa_rsv.fire`:
     - If `reg_state_q[fill_reg_q] == REG_FREE`: latch `reg_base_id_q[fill_reg_q] <= csa_rsv_payload_i.base_id` and transition `reg_state_q[fill_reg_q] <= REG_FILLING`.
     - Store the low `9` bits of the unsigned `10`-bit sum in `rsv_cnt_q[fill_reg_q]`. An accepted sum is at most `256`, so bit `9` is zero.
   - On each `csa_rank_wr_valid_i` pulse (`1..16` sequential pulses per reserved group):
     - Write `RankSRAM[{fill_reg_q, wr_cnt_q[fill_reg_q][7:0]}] <= csa_rank_wr_data_i` and increment `wr_cnt_q[fill_reg_q] <= wr_cnt_q[fill_reg_q] + 9'd1`.
     - The reducer emits only the `count` live ranks, in order starting at `t_last + 103`. Require `wr_cnt_q < rsv_cnt_q` before each write. Assert `csa_rank_wr_last_grp_i` only with the final live rank of the entire job. A short group may finish writing before its fixed retirement at `t_last + 119`.
     - When the new written count equals 256 or the last-group flag is set, require that count to equal the reservation count. Queue the region, pulse `sel_close_o` and toggle `fill_reg_q` exactly once, including when both conditions hold. No merge can read the closing region on the same edge. Intake can continue in the other region once it is free.

2. **Ordered region merge (`merge_ptr_q`: `0 -> 1 -> 0`):**
   - On the first edge with `merge_state_q == MERGE_IDLE` and `reg_state_q[merge_ptr_q] == REG_QUEUED`, mark that region merging and initialize the append or radix pass. The earliest such edge is one after close. Start reads on the following edge. Use `m_cnt = wr_cnt_q[merge_ptr_q]` (1..256), `m_base = {merge_ptr_q, 8'd0}`, `m_base_id = reg_base_id_q[merge_ptr_q]` and `n = {1'b0, w_len_q} + {2'b0, m_cnt}` (1..768). Use ten-bit unsigned stream indices and compute the Rank offset as `idx - w_len_q` before taking its low eight bits.
   - The W prefix can have gaps after previous compactions. Its IDs remain strictly increasing and all precede the new region's base ID. Concatenating W and the new ranks therefore gives increasing logical ID order. Preserve this order when compacting.
   - **Direct append (`n <= 11'd512`):**
     - Read the `m_cnt` ranks consecutively, beginning at `m_base`. For each delayed offset `k` write `{r_cap_q, m_base_id + {24'd0, k[7:0]}}` to `W[w_len_q[8:0] + {1'b0, k[7:0]}]` two edges after its read. There are no W reads. The last write sets `w_len_q = n[9:0]`. This takes `m_cnt + 2` data edges, at most 258.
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
        - Capture each entry at `a + 1` and evaluate that entry at `a + 2`, including the last two after reads stop.
          - If `rank > cutoff_q`: keep (`keep = 1'b1`).
          - Else if `(rank == cutoff_q) && (discard_rem_q == 10'd0)`: keep (`keep = 1'b1`).
          - Else if `(rank == cutoff_q) && (discard_rem_q != 10'd0)`: discard (`keep = 1'b0`) and decrement `discard_rem_q <= discard_rem_q - 10'd1` (discarding the first `m_cov - k_cov` tied elements so the **largest** tied logical IDs survive).
          - Else (`rank < cutoff_q`): discard (`keep = 1'b0`).
          - When `keep == 1'b1`: assert `w_wr_en = 1'b1`, `w_wr_addr = wr_idx_q[8:0]`, `w_wr_data = cap_q`, and increment `wr_idx_q <= wr_idx_q + 10'd1`.
        - A simultaneous W read and write requires `idx_rd >= 2` and `wr_idx_q <= idx_rd - 2`. When reading the Rank region and during both drain edges, W has no read. The delayed write cannot overwrite unread data.
        - On the last drain edge require exactly 512 retained entries including the current keep and zero remaining discards after this item. Set `w_len_q = 10'd512`. For 513 equal scores the first ID is discarded and the largest 512 IDs survive, including when the cutoff's low nibble is zero.
     5. **Service bound.** With no bubbles between scans and walks, at most `8 × (768 + 2 + 16) + 768 + 2 = 7,058` data and walk edges follow the initialization edge. This fits the 7,168-edge [model budget](../analysis.md#5-stage-model) from merge start through release. The fastest full-region arrivals are `16 × 648 = 10,368` edges apart. A short final region can queue behind a full region. Queue wait is separate from its own merge time.
   - **Completion.** On the final data drain edge of append or compaction, commit any last write, pulse `sel_merge_o`, mark the merging region free, clear its two counts, toggle `merge_ptr_q` and return to idle. The next queued region can start and the released region can accept a reservation from the next edge. A concurrent close of the other region updates that region independently. No future rank or controller action is required to complete a queued merge.

<a id="export-stream"></a>

### Export word streaming and `J = 0` empty-history bypass

For `J > 0`, the [controller](openbpu4_idx_ctrl.md#job-fsm) waits for drain before `ST_FINISH -> ST_EXPORT_BUILD`. For `J == 0`, admission takes `ST_PROBE_WAIT -> ST_EXPORT_BUILD` directly. On the edge after empty-job admission, the controller pulses the first `exp_row_start_i` in `ST_EXPORT_BUILD` with the initialized zero lengths.

Each `exp_row_start_i` marks edge 0 of a 34-edge row stream. Use the incoming `exp_row_idx_i` immediately for word 0 and latch it for the rest of the row. The maximum row index is `ceil(rows/2) - 1` for MSA, 15 for CSA and 0 for E14. Issue a word slot every edge, including synthesized constants. Keep the export FSM busy through consumption of word 31 at edge 33.

- **Pipeline timing (`32` word slots + `2` drain edges = `34` edges)**
  - On edges 0..31 issue the W read for word `j` if it selects a stored ID. Register the index and source selection every edge. For all other words register the synthesized value and suppress the read.
  - On edges 1..32 capture the selected W output or delayed constant in `exp_word_data_q` alongside the corresponding delayed index, valid and `j == 31` indication.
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

- **Reset and close.** Assert `run = 0` on `!rst_n` or `cta_clear`. Suppress SRAM enables, reservation ready, bank releases, export valid and done, event pulses and winner deltas on that edge. Reset all FSMs to idle, both regions to free and the two pointers, counts, lengths, histogram bins, pipeline valids, diagnostics and CTA counters to zero. Bulk memories need no reset. Cluster abort asserts core reset on its detection edge.
- **Job initialization.** On `job_init_valid` require the selector drained, sample the mode and required configuration fields, and initialize the same job state while preserving CTA counters. No reservation, rank, block handoff or export start accompanies initialization.
- **Drain.** Assert `select_drained_o` exactly when the MSA, merge and export FSMs are idle, both regions are free and all read and export pipeline valid bits are clear. Derive it from registered state. The controller checks reducer drain separately to cover a pending block handoff. Between export rows the selector can be drained while the controller still owns a store or ACK.
- **SVA properties.** Check normal operation on `rst_n && !cta_clear` edges. Cancel pending progress obligations on reset or teardown, and check suppression on that edge.
  1. `w_rd_en && w_wr_en |-> (w_rd_addr != w_wr_addr)` (never read and write the same `W` word on one edge across MSA Pass 2, CSA Pass 9, and Export).
  2. `r_rd_en && r_wr_en |-> (r_rd_addr[8] != r_wr_addr[8])`. Simultaneous Rank reads and writes use opposite regions.
  3. `w_len_q <= 10'd512` and, for every `r in 0..31`, `msa_len_q[r] <= 4'd15` (`<= 4'd1` when `job_cfg_q.mode == 2'd2`).
  4. `hist_bin_q == '0` at the start of every radix pass (`pass = 0..7`) and whenever `merge_state_q == MERGE_IDLE`.
  5. Every CSA radix merge scan/compaction executes in `<= 7,058` scan/compaction edges (`<= 7,168` total region-merge cycles), and every MSA row update executes in `<= 36` edges (`36 * rows <= 8 * (16 + 32 * ceil(rows / DOT_P))` for `DOT_P in {2, 4}`).
  6. `J == 0` export (`job_cfg_q.total_groups == 16'd0`) performs zero `W` or Rank SRAM reads/writes (`!w_rd_en && !w_wr_en && !r_rd_en && !r_wr_en`).
  7. Assert the close and merge pulses exactly on the events above. Require one row-zero start per exported job. Check `sel_winners_o` there and zero on all other edges. Check that CTA counters increment only under `run && cta_active_i`.
  8. `cta_clear |-> select_drained_o`. On reset or teardown assert no SRAM enables, bank releases, export pulses or selector timestamp pulses, and check that the CTA counters clear.

## Submodules

None. `openbpu4_idx_select` directly instantiates the `512 × 64b` `1R1W` Winner SRAM `W` and `512 × 32b` `1R1W` Rank SRAM primitives.
