# openbpu4_idx_select

## Revision 2

Use the [five fixed SMEM regions](../supported_instructions.md#local-storage) and [service budget](../analysis.md#merge-service). Replace revision 1's W and rank SRAMs, 256-entry closure rule and export interface. Keep one scalar digit update or one compaction decision per active edge. The only private bulk storage here is five 128 B line registers. Keep valid counts, run metadata, pending transaction, 16 counters, threshold, skip and packing state separately.

### Reservation and closure

- Each physical run has states `free → filling → sealed → merging → free`. Alternate runs in order. Store a 19-bit first logical ID, a 12-bit length through 2,048, and the final flag. Use 20 bits for the exclusive next ID through 524,288. Retained count needs 12 bits. Candidate count, histogram, need, skip and inclusive source progress need **13 bits**, including 4,096 on an all-equal merge.
- Reserve 1..16 contiguous positions on the same edge as group start. Guard capacity using the pre-edge run state, ingress occupancy and outstanding reservation. The first group in a run records its base. A reservation never crosses a 32-word line since all nonfinal groups have 16 live keys. Consume one reserved position per rank in order. An unfinished ingress register cannot be shared by two runs.
- Flush each full line and any final partial line. Zero unused lanes and retain the valid length. Freeze the register until its write ACK, then reuse from the next edge. No new group starts while a flush is pending. Mark the run sealed on its final ACK, including an exactly full final run. Start its merge no earlier than the next edge. Continue reserving into a filling run while the other merges. If one is sealed and the other is merging, stall reservations until release. Earlier merges must make progress independently of future input.
- Use one outstanding operation across all reads and writes. Choose a waiting ingress flush before a new merge transaction. Never withdraw a presented request on an ordinary stall. Hold its source register and tag from dispatch through grant g and the response at g+1. Capture that response exactly once. Four budgeted clocks per transaction cover dispatch, grant, response and transition. Count any additional delay. At scalar line boundaries suspend merge progress for ingress without losing a pending return, digit update, remaining tie count or packed output. A stalled operation cannot be preempted.

### Threshold

Let `w` be the old winner count, `b` the sealed length and `m=w+b`. Visit the w old ranks and b new ranks separately, in ascending logical order, masking unused lanes by each source's length. If `m≤k` keep all valid items, still completing final padding. Otherwise set `need=k` and start with zero bins and an empty prefix.

1. Scan eight four-bit digits from most to least significant. Read one rank line, then issue one valid position per clock. Register the prefix match and digit before incrementing its bin. Handle a continuous stream into the same bin at II 1. Drain all pending increments before walking. Use the chosen higher digits only.
2. Walk bins 15 through 0, one per edge. Subtract counts strictly smaller than the residual need until the first covering bin. Latch its digit, count and residual, freeze that choice and finish clearing all bins. The chosen prefix is visible on the next pass. At the final walk the prefix is the cutoff and `skip=count−need`.
3. All scores strictly above the cutoff survive. Skip the first `skip` equal ranks, then retain every later equal. With k=2,048 and a prefix of 4,096 equal candidates, select IDs 2,048..4,095.

### Stable writeback and terminal ACK

Read the old rank and ID lines into their two source registers before any overwrite. For run entries generate IDs from base plus ordinal. Issue scalar comparisons in order, advance `skip` only for a discarded equal, and append the survivor to the two output lines. Keep the comparison and count stages separate. Freeze the next candidate at a flush if the pack register is unavailable. Each full pair writes ranks then IDs in the same destination order. Require both ACKs before reuse. A destination line never overtakes its captured source because compaction only removes entries. Test this even if the packed line becomes full in the middle of a later source line.

Commit the new length `min(m,k)` only after the entire source walk and its writes. A nonfinal run has 2,048 entries and leaves exactly k winners. Its ranks and IDs remain private to the job. On a final run omit rank stores, fill unused ID positions through k with −1 and keep the last ID line in its output register. The empty job synthesizes the same padding without a run. Final ID rows are 0..15 or 0..63 relative to the destination. Do not write the rest of a small slot.

**The last line may fill early.** If IDs 0..2,047 all outrank the second run, the last line fills before examining any incoming rank. Keep it frozen, continue consuming and checking the discarded suffix, require zero residual skip and exactly the expected number of survivors, then drain earlier requests. Never wait for the held line to retire in order to finish the source walk. Mark only this deferred write as terminal. Its ACK releases the last run and returns completion to [control](openbpu4_idx_ctrl.md#revision-2). A previous write to that same address cannot publish. On cancellation discard line valids, reservations, locks and counts without publishing. Clear or reinitialize bins before a new job.

## Revision 1 implementation

The rest of this file describes the [existing CSA build](../revision-1.md). Its fixed fields, capacities, timing and assertions apply to revision 1. For revision 2 use the changes above and only the explicitly retained mechanisms below.

### Description

The selector maintains up to 512 retained CSA Key IDs in ascending logical order, favoring larger IDs on ties, and streams the result to [control](openbpu4_idx_ctrl.md#smem-export-ctrl). Both Sim and FPGA use the same 512 × 64-bit Winner SRAM `W` and two regions of one 512 × 32-bit Rank SRAM. See [selection semantics](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/proposal.md#6-bounded-selection-and-publication), the [result ABI](../revision-1.md#2-descriptor-and-result-abi) and the [sizing model](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#2-local-throughput-and-capacity).

<a id="select-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples FSMs, `1R1W` SRAM ports, pipeline capture registers, region state, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous core reset, including same-edge cluster abort. Clears FSMs, lengths, region metadata, histogram bins, and perf counters without clearing bulk SRAM arrays. |
| `cta_active_i` | Input | 1 bit | [Top](openbpu4_idx_top.md#storage-and-counters) | Gate local CTA counting only. |
| `cta_clear` | Input | 1 bit | Router | Synchronous close pulse after drain. Clear selector control and CTA counters. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on final job admission; initializes `w_len_q`, region state, `fill_reg_q`, `merge_ptr_q`, and `hist_bin_q`. |
| `job_cfg` | Input | [`idx_job_cfg_t`](#winner-rank-sram) (`326` bits) | `openbpu4_idx_ctrl` | Latched on `job_init_valid` (`total_groups`, `live_keys_j`, and plane lines). |
| `csa_rsv_valid_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pre-group CSA rank reservation offer (`csa_rsv.fire = csa_rsv_valid_i && csa_rsv_ready_o`). |
| `csa_rsv_ready_o` | Output | 1 bit | Controller | [Pre-edge capacity](#csa-radix-merge) for the full group. Low on reset or close. |
| `csa_rsv_payload_i` | Input | [`idx_csa_rsv_t`](#winner-rank-sram) (`37` bits) | `openbpu4_idx_ctrl` | Derived from registered group state, `{base_id:32, count:5}` (`1 <= count <= 16`) held stable while `csa_rsv_valid_i && !csa_rsv_ready_o`. |
| `exp_row_start_i` | Input | `1` bit | `openbpu4_idx_ctrl` | Pulse in `ST_EXPORT_BUILD` on cycle `0` of the `34`-edge stream for `exp_row_idx_i`. |
| `exp_row_idx_i` | Input | `4` bits | `openbpu4_idx_ctrl` | Target `128 B` SMEM row index `0..15`, valid on `exp_row_start_i`. |
| `exp_word_valid_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `32` registered `1`-cycle pulses per row (`a + 2` for words `0..31`); zero backpressure (`idx_ctrl` holds an empty `128 B` row buffer). |
| `exp_word_idx_o` | Output | `5` bits | `openbpu4_idx_ctrl` | Word offset `0..31` within the `128 B` SMEM row, valid alongside `exp_word_valid_o`. |
| `exp_word_data_o` | Output | `32` bits | `openbpu4_idx_ctrl` | Exported `32`-bit ID or `32'hffff_ffff` padding, valid with `exp_word_valid_o`. |
| `exp_row_done_o` | Output | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse asserted concurrently with the `32`nd `exp_word_valid_o` (`exp_word_idx_o == 5'd31`). |
| `select_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered-state level asserted when CSA regions/merge and export streamer are all idle (`0` pending merges or writes). |
| `csa_rank_wr_valid_i` | Input | 1 bit | [Reducer](openbpu4_idx_reduce.md#csa-reduction) | One non-stalling pulse per live Key on consecutive edges starting at `t_last + 103`. |
| `csa_rank_wr_last_grp_i` | Input | `1` bit | `openbpu4_idx_reduce` | Sampled on `csa_rank_wr_valid_i` for the final live Key of the final group (`last_grp`), transitioning `FILLING -> QUEUED` even if `< 256`. |
| `csa_rank_wr_data_i` | Input | `32` bits | `openbpu4_idx_reduce` | `32`-bit unsigned ascending rank converted by `openbpu4_idx_reduce`, valid with `csa_rank_wr_valid_i`. |
| `sel_close_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on CSA region close (`REG_FILLING -> REG_QUEUED`). |
| `sel_merge_o` | Output | `1` bit | `openbpu4_idx_top` | Same-edge pulse on CSA region release (`REG_MERGING -> REG_FREE`). |
| `sel_winners_o` | Output | 10 bits | [Top](openbpu4_idx_top.md#storage-and-counters) | Unsigned winner-count increment on row 0 start. Zero on every other edge. |
| `idx_select_perf_o` | Output | [idx_select_perf_t](#winner-rank-sram) (256 bits) | Top | Four registered 64-bit CTA counters sampled before successful CTA teardown. |

```mermaid
flowchart LR
    CRSV["csa_rsv_valid_i / csa_rank_wr_valid_i"] --> RCTL["CSA 2x256 Rank SRAM (512x32b, 1R1W)"]
    RCTL -->|"REG_QUEUED -> REG_MERGING"| CFSM["Direct append / 8-pass radix + Pass 9 compaction FSM"]
    CFSM -->|"Exclusive phase 1R1W (a+2 write)"| WSRAM["512x64b Winner SRAM W ({rank:32, id:32})"]
    WSRAM -->|"32 word slots + 2 drain"| EXP["Export word streamer (CSA / J=0)"]
    EXP -->|"exp_word_valid_o / exp_row_done_o"| CTRL["openbpu4_idx_ctrl"]
    RCTL & CFSM -->|"close / release"| PERF["CTA counters and event pulses"]
    PERF -->|"idx_select_perf_o, sel_close_o, sel_merge_o, sel_winners_o"| TOP["openbpu4_idx_top"]
```

### Functionality

Pass `DOT_P` (4 for Sim and 2 for FPGA) from the parent. Use local constants `WIN_DEPTH = 512`, `RANK_DEPTH = 512`, and `RANK_REG_DEPTH = 256`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [OpenBPU4 common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="winner-rank-sram"></a>

### `512 × 64b` Winner SRAM `W`, `512 × 32b` Rank SRAM, packed types, and `1R1W` pipeline

#### Packed interface types (`openbpu4_pkg`)

All fields pack high-to-low (`MSB..LSB`):

1. **`idx_job_cfg_t` (`326` bits):**

   | Field | Bits | Position | Definition |
   | --- | ---: | ---: | --- |
   | `total_groups` | `16` | `[325:310]` | `ceil(J / 16)` (`0..8,192`; `16'd0` iff `J == 0` empty-history bypass). |
   | `live_keys_j` | `20` | `[309:290]` | Live Key count `J` (`0..131,072`; `20'd0` iff `J == 0` empty-history bypass). |
   | `qval_line` | `58` | `[289:232]` | `64 B`-aligned physical line address `qval[63:6]`. |
   | `qscale_line` | `58` | `[231:174]` | `64 B`-aligned physical line address `qscale[63:6]` (zero if `J == 0`). |
   | `weight_line` | `58` | `[173:116]` | `64 B`-aligned physical line address `weight[63:6]` (zero if `J == 0`). |
   | `kval_line` | `58` | `[115:58]` | `64 B`-aligned physical line address `kval[63:6]`. |
   | `kscale_line` | `58` | `[57:0]` | `64 B`-aligned physical line address `kscale[63:6]` (zero if `J == 0`). |

2. **`idx_csa_rsv_t` (`37` bits) and `idx_select_perf_t` (`256` bits):**

   | Type | Packed fields (high to low) | Bit counts | Total bits |
   | --- | --- | --- | ---: |
   | `idx_csa_rsv_t` | `base_id` (`[36:5]`), `count` (`[4:0]`, `1..16`) | `32`, `5` | `37` |
   | `idx_select_perf_t` | `csa_regions_done` (`[255:192]`), `winner_count` (`[191:128]`), `select_busy_cycles` (`[127:64]`), `rsv_backpressure_cycles` (`[63:0]`) | `4 × 64` | `256` |

   Let `run = rst_n && !cta_clear`. Drive events combinationally on each `run` edge, including between CTAs. Assert both `sel_close_o` (when committing the rank that queues a full or final partial region) and `sel_merge_o` (when freeing a region after direct append or compaction drains, while incrementing `csa_regions_done`) if distinct regions close and release together. Neither pulses for empty history. Only `run && cta_active_i` increments local CTA counters.

   Count `!select_drained_o` and `csa_rsv_valid_i && !csa_rsv_ready_o` independently in `select_busy_cycles` and `rsv_backpressure_cycles`.

   Drive `sel_winners_o = run && exp_row_start_i && (exp_row_idx_i == 4'd0) ? w_len_q : 10'd0`, adding its zero-extended value to `winner_count` on CTA counting edges (`<= 512` winners; `0` on empty history).

#### Synchronous 1R1W memory architecture and predicted U250 packing

| Logical SRAM | Geometry & payload | Entry format & partition | U250 primitive mapping |
| --- | --- | --- | --- |
| Winner SRAM `W` | `512 × 64` bits (`4,096 B`), `1R1W` | `{rank:32 ([63:32]), id:32 ([31:0])}` stored strictly in ascending logical ID order (`W[0 .. w_len_q - 1]`). | `1 RAMB36E2` SDP (`512 × 72` max, ECC off). |
| Rank SRAM | `512 × 32` bits (`2,048 B`), `1R1W` | `32`-bit unsigned rank per word. `region 0` = words `0..255` (`addr[8] == 0`); `region 1` = words `256..511` (`addr[8] == 1`). | `1 RAMB18E2` SDP (`512 × 36` max, ECC off), packable with Operand SRAM's `1 RAMB18E2` slice into `1` `RAMB36` site. |

- **Per-region Rank SRAM metadata (`reg = 0, 1`):**
  - `reg_state_q[reg]` (`2` bits): `REG_FREE -> REG_FILLING -> REG_QUEUED -> REG_MERGING -> REG_FREE`.
  - `reg_base_id_q[reg]` (`32` bits): logical ID of region entry `0`, latched on the first accepted `csa_rsv` into a `REG_FREE` region. Entry `i` (`0..255`) implicitly carries logical ID `reg_base_id_q[reg] + {24'd0, i}`.
  - `rsv_cnt_q[reg]` (`9` bits, `0..256`): cumulative reserved rank slots in the region.
  - `wr_cnt_q[reg]` (`9` bits, `0..256`): sequential rank writes committed into the region.
  - Freeze `wr_cnt_q` at close and use it as the final merge count. It equals `rsv_cnt_q` then. No duplicate length or last-group flag is needed.
- **Single-writer exclusive phase rule and `2`-cycle read-to-write pipeline (`a -> a + 1 -> a + 2`):**
  - Both `W` and Rank SRAM provide **one read port (`rd_en, rd_addr, sram_rd_q`)** and **one write port (`wr_en, wr_addr, wr_data`)** sampled on the rising edge of `clk` with strict **`rd_en && wr_en |-> (rd_addr != wr_addr)`** exclusion on every edge.
  - Only **one** functional phase owns `W` at a time: (1) CSA direct append or radix merge, or (2) export streaming (`exp_row_start_i`, permitted only after `select_drained_o == 1`).
  - Only `csa_rank_wr_valid_i` writes Rank SRAM (targeting `fill_reg_q`), and only the CSA merge FSM reads Rank SRAM (targeting `merge_ptr_q` while `reg_state_q[merge_ptr_q] == REG_MERGING`). Because `fill_reg_q` can never reserve or write a `REG_MERGING` region, `r_rd_addr[8] != r_wr_addr[8]` holds unconditionally whenever both ports are active.
  - **Read pipeline.** At `a` sample the address and tag the read with its source, logical index and valid bit. At `a + 1` use the delayed source to select the SRAM output, capture the entry and advance the index and valid. At `a + 2` use that captured item for comparison, histogram update, compaction or export. A Rank SRAM entry uses its delayed region offset to synthesize the logical ID. Keep advancing valid bits through the two drain edges. Never infer the returning item from a cursor that can stop, wrap or change source on that edge.

<a id="csa-radix-merge"></a>

### `2 × 256` Rank SRAM intake and `8`-pass radix merge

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
     5. **Service bound.** With no bubbles between scans and walks, at most `8 × (768 + 2 + 16) + 768 + 2 = 7,058` data and walk edges follow the initialization edge. This fits the 7,168-edge [model budget](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#5-stage-model) from merge start through release. The fastest full-region arrivals are `16 × 648 = 10,368` edges apart. A short final region can queue behind a full region. Queue wait is separate from its own merge time.
   - **Completion.** On the final data drain edge of append or compaction, commit any last write, pulse `sel_merge_o`, mark the merging region free, clear its two counts, toggle `merge_ptr_q` and return to idle. The next queued region can start and the released region can accept a reservation from the next edge. A concurrent close of the other region updates that region independently. No future rank or controller action is required to complete a queued merge.

<a id="export-stream"></a>

### Export word streaming and `J = 0` empty-history bypass

For `J > 0`, the [controller](openbpu4_idx_ctrl.md#job-fsm) waits for drain before `ST_FINISH -> ST_EXPORT_BUILD`. For `J == 0`, admission takes `ST_PROBE_WAIT -> ST_EXPORT_BUILD` directly. On the edge after empty-job admission, the controller pulses the first `exp_row_start_i` in `ST_EXPORT_BUILD` with the initialized zero lengths.

Each `exp_row_start_i` marks edge 0 of a 34-edge row stream. Use the incoming `exp_row_idx_i` immediately for word 0 and latch it for the rest of the row (`0..15`, covering all `16` rows / `512` words). Issue a word slot every edge, including synthesized constants. Keep the export FSM busy through consumption of word 31 at edge 33.

- **Pipeline timing (`32` word slots + `2` drain edges = `34` edges)**
  - On edges 0..31 issue the W read for word `j` if it selects a stored ID. Register the index and source selection every edge. For all other words register the synthesized value and suppress the read.
  - On edges 1..32 capture the selected W output or delayed constant in `exp_word_data_q` alongside the corresponding delayed index, valid and `j == 31` indication.
  - Cycles `2..33` (`a + 2`): drive registered `exp_word_valid_o`, `exp_word_idx_o`, `exp_word_data_o`, and `exp_row_done_o` (`1` on `j = 31`). `w_wr_en == 1'b0` throughout export.
- **Word mapping per `128 B` SMEM row `r` (`j = 0..31`, `exp_addr = {r[3:0], j[4:0]}`):**

  | Word range `j` | Selection condition (`exp_stored`) | `W` read | Exported `32`-bit `exp_word_data_o` |
  | --- | --- | --- | --- |
  | `0..31` | `{1'b0, exp_addr} < w_len_q` | `W[exp_addr]` | `W[exp_addr].id` (ascending compressed IDs) |
  | `0..31` | `{1'b0, exp_addr} >= w_len_q` | No | `32'hffff_ffff` (`exp_const` unused ID padding) |

- **`J = 0` empty-history bypass (`job_cfg.total_groups == 16'd0`):**
  - `job_init_valid` initializes `w_len_q <= 10'd0`.
  - All `16` rows (`512` words) export `32'hffff_ffff`.
  - Because `{1'b0, exp_addr} < w_len_q` (`w_len_q == 0`) is always false, **zero `W` SRAM reads and zero Rank SRAM reads** occur (`w_rd_en == 1'b0`, `r_rd_en == 1'b0`).

### Reset, drain, and SVA rules

- **Reset and close.** Assert `run = 0` on `!rst_n` or `cta_clear`. Suppress SRAM enables, reservation ready, export valid and done, event pulses and winner deltas on that edge. Reset merge and export FSMs to idle, both regions to free and the two pointers, counts, `w_len_q`, histogram bins, pipeline valids and CTA counters to zero. Bulk memories need no reset. Cluster abort asserts core reset on its detection edge.
- **Job initialization.** On `job_init_valid` require the selector drained and initialize job state while preserving CTA counters. No reservation, rank or export start accompanies initialization.
- **Drain.** Assert `select_drained_o` when `merge_state_q == MERGE_IDLE`, both Rank SRAM regions are `REG_FREE`, and all export and read-pipeline valid bits (`exp_active_q`, `rd_valid_q`, `cap_valid_q`) are clear. Between export rows the selector can be drained while the controller still owns a store or ACK.
- **SVA properties.** Check normal operation on `rst_n && !cta_clear` edges. Cancel pending progress obligations on reset or teardown, and check suppression on that edge.
  1. `w_rd_en && w_wr_en |-> (w_rd_addr != w_wr_addr)` (never read and write the same `W` word on one edge across CSA Pass 9 and Export).
  2. `r_rd_en && r_wr_en |-> (r_rd_addr[8] != r_wr_addr[8])`. Simultaneous Rank reads and writes use opposite regions.
  3. `w_len_q <= 10'd512`.
  4. `hist_bin_q == '0` at the start of every radix pass (`pass = 0..7`) and whenever `merge_state_q == MERGE_IDLE`.
  5. Every CSA radix merge scan/compaction executes in `<= 7,058` scan/compaction edges (`<= 7,168` total region-merge cycles).
  6. `J == 0` export (`empty_job_q`) performs zero `W` or Rank SRAM reads/writes (`!w_rd_en && !w_wr_en && !r_rd_en && !r_wr_en`).
  7. Assert the close and merge pulses (`sel_close_o`, `sel_merge_o`) on region close/release, require `exp_row_start_i |-> select_drained_o` with one row-zero start per exported job, check `sel_winners_o` there and zero on all other edges, and check that CTA counters increment only under `run && cta_active_i`.
  8. `cta_clear |-> select_drained_o`. On `!run`, assert no SRAM enables, export pulses or selector event pulses, and check that the CTA counters clear.

### Submodules

None. `openbpu4_idx_select` directly instantiates the `512 × 64b` `1R1W` Winner SRAM `W` and `512 × 32b` `1R1W` Rank SRAM primitives.
