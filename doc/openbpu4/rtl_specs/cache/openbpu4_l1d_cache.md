# openbpu4_l1d_cache

## Description

Per-core private `16 KiB` L1 data cache (`64 sets × 4 ways × 64 B` lines) servicing all `8`-lane RV64 `LSU` global DDR accesses in `[0x0000_0001_0000_0000, 0x0000_0001_0000_0000 + ddr_bytes)`. Implements a simplified **Write-Through, Write-Update-on-Hit, No-Write-Allocate (`WT-WNA`)** coherence policy with **`0` dirty bits**, zero RFO refills, zero eviction writebacks, flip-flop-backed `valid_q[63:0][3:0]` (`256` FFs for `1`-cycle flash invalidation), a `1`-entry load refill MSHR, a `4`-entry `64 B` coalescing write buffer (`wb_q[3:0]`), `1`-cycle `64 B` coalesced `LSU` service (ascending-lane `0..7` multi-line replay), and full `FENCE.GMEM` drain-plus-invalidate sequencing against [openbpu4_l2_cache](openbpu4_l2_cache.md). See [OpenBPU4 microarchitecture](../../proposal.md#cluster-memory-hierarchy-and-u250-physical-planning).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples tag/data SRAMs, `valid_q`, write buffer, refill MSHR, and fence FSM. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset; clears `valid_q`, write buffer, refill MSHR, and replay state. |
| `lsu_gmem_req` | Input | [lsu_gmem_req_t](#l1d-types) (`1,049` bits) | `openbpu4_simt_core` LSU | Transfer on `lsu_gmem_req.fire`. Accepts `8`-lane RV64 global loads/stores (`sb`/`sh`/`sw`/`sd`). |
| `lsu_gmem_rsp` | Output | [lsu_gmem_rsp_t](#l1d-types) (`520` bits) | `openbpu4_simt_core` LSU | Transfer on `lsu_gmem_rsp.fire`. Delivers read lane data (`1` cycle on non-conflicting/coalesced hit). |
| `l2_rd_req` | Output | [l1d_l2_rd_req_t](#l1d-types) (`58` bits) | [Cluster L2](openbpu4_l2_cache.md#l2-types) | Transfer on `l2_rd_req.fire`. Issues `64 B` read-miss refill (`{line_addr:58}`). |
| `l2_rd_rsp` | Input | [l1d_l2_rd_rsp_t](#l1d-types) (`513` bits) | [Cluster L2](openbpu4_l2_cache.md#l2-types) | Transfer on `l2_rd_rsp.fire` (`ready = 1'b1`). Returns `{data:512, err:1}` for the active refill. AXI4 errors trigger [L2 abort](openbpu4_l2_cache.md#run-control) before fanout, so delivered responses have `err = 0`. |
| `l2_wr_req` | Output | [l1d_l2_wr_req_t](#l1d-types) (`634` bits) | [Cluster L2](openbpu4_l2_cache.md#l2-types) | Transfer on `l2_wr_req.fire`. Drains head entry of `4`-entry write buffer (`{line_addr:58, wdata:512, wstrb:64}`). |
| `l2_core_wr_drained_i` | Input | `1` bit | [Cluster L2](openbpu4_l2_cache.md#axi-ordering) | Level (`l2_core_wr_drained_o[HART_ID]`). Asserted when L2 has `0` pending AXI writes for this core. |
| `fence_req` | Input | Event without payload | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Transfer on `fence_req.fire` when warp executes `FENCE.GMEM` (`fence_req_ready = (fence_state_q == ST_RUN)`). |
| `fence_done_o` | Output | `1` bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | `1`-cycle pulse after write-buffer drain, `l2_core_wr_drained_i`, and `valid_q <= '0` flash clear. |
| `l1d_drained_o` | Output | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | High only in `ST_RUN` with no replay, refill, pending LSU response or buffered write, and with `l2_core_wr_drained_i` high. |

```mermaid
flowchart LR
    REQ["lsu_gmem_req (8-lane RV64)"] --> COAL["1-cycle 64 B Coalescer & Replay (lanes 0..7)"]
    COAL -->|"Tag lookup + FF valid_q[64][4]"| TAG["4-way Tag & Data Arrays (16 KiB, 0 dirty bits)"]
    TAG -->|"Load hit & !wb_match"| RSP["lsu_gmem_rsp (520b)"]
    TAG -->|"Load miss & !wb_match"| MSHR["1-entry Refill MSHR"]
    MSHR <-->|"58b / 513b"| L2R["Cluster L2 Read"]
    MSHR -->|"Fill way"| TAG
    COAL -->|"Store grant after refill priority"| HITU["Write-Update-on-Hit (Miss = No-Allocate)"]
    HITU --> TAG
    HITU -->|"Tail merge if !tail.sent"| WB["4-entry 64 B Coalescing Write Buffer"]
    WB -->|"634b"| L2W["Cluster L2 Write"]
    FENCE["FENCE.GMEM FSM"] -->|"Wait wb==0 & l2_core_wr_drained_i"| CLR["1-cyc Flash Clear valid_q <= 0"]
```

## Functionality

Clocking, active-low synchronous reset `rst_n`, and `fire = valid && ready` handshakes follow [common protocol](../top/openbpu4_cluster_top.md#common-protocol).

<a id="l1d-types"></a>

### Cache geometry, storage, and interface types

| Parameter / structure | Specification | Detail |
| --- | --- | --- |
| Cache geometry | `16 KiB`, `4`-way set-associative | `64` sets (`idx = paddr[11:6]`), `4` ways, `64 B` line (`off = paddr[5:0]`), `52`-bit tag (`paddr[63:12]`). |
| Line validity (`valid_q`) | `64 × 4 = 256` flip-flops | `valid_q[63:0][3:0]`; cleared synchronously on `!rst_n` or `FENCE.GMEM` flash invalidation (`0` dirty bits). |
| Tag & replacement state | `64 × 4 × 52b` tag array + `64 × 3b` PLRU | `0` dirty bits. Single-cycle tag compare across all `4` ways; tree-PLRU victim selection on refill. |
| Data array | `64 × 4 × 512b` (`16 KiB`) with `64`-bit byte enable | Each way has one write port shared by full-line refills and byte-masked store hits. A refill has priority on its way. |
| Coalescing write buffer | `4` entries (`wb_q[3:0]`) | Holds `{valid:1, sent:1, line_addr:58, wdata:512, wstrb:64}` (`636` bits/entry). |
| Refill tracker | `1` MSHR entry | Holds `{valid:1, ar_sent:1, line_addr:58, lane_mask:8, lane_off[7:0], lane_size[7:0], victim_way:2}`. |

All packed channel structures order fields high-to-low:

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `l1d_l2_rd_req_t` | `line_addr` (`paddr[63:6]`) | `58` | `58` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512`, `1` | `513` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58`, `512`, `64` | `634` |
| `lsu_gmem_req_t` | `is_write`, `lane_mask`, `addr[7:0]` (`64b` ea), `size[7:0]` (`2b` ea), `wdata[7:0]` (`64b` ea) | `1`, `8`, `512`, `16`, `512` | `1,049` |
| `lsu_gmem_rsp_t` | `lane_mask`, `rdata[7:0]` (`64b` ea) | `8`, `512` | `520` |

<a id="write-policy"></a>

### `WT-WNA` policy, 1-cycle coalescer, write buffer, and hazards

1. **1-cycle 8-lane coalescing and ascending-lane (`0..7`) multi-line replay:**
   - `openbpu4_simt_core` guarantees all active lanes in `lsu_gmem_req` lie within `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes)` and satisfy natural alignment (`addr[i] & ((1 << size[i]) - 1) == 0`).
   - On each cycle, select the lowest active lane `i_min` (`0..7`) among remaining pending lanes (`rem_lanes_q` during replay, else `lsu_gmem_req.lane_mask`) and set `target_line = addr[i_min][63:6]`.
   - Build `grp_lanes[i] = active[i] && (addr[i][63:6] == target_line)` (`0..7`):
     - **Single-line / `64 B` contiguous coalescing:** When all active lanes fall within one `64 B` cache line (`grp_lanes == active`, including `8 × 8 B = 64 B` contiguous warp accesses and broadcast subword accesses), the entire warp request serves as **one** `64 B` L1D transaction in **1 cycle** (on load hit or store acceptance).
     - **Multi-line ascending replay:** When active lanes span `> 1` `64 B` line, service `grp_lanes` first and `rem_lanes_q <= active & ~grp_lanes` replays remaining lines on subsequent cycles in ascending lane order (`0..7`). For stores, `wdata` (`512` bits) and `wstrb` (`64` bits) merge all lanes in `grp_lanes` in ascending lane order (`0..7`, so higher lane `j > i` wins if two lanes write overlapping bytes of the same `64 B` line).
   - **Store steering.** Each lane decodes `addr[5:3]` to one of eight doublewords and `addr[2:0]` plus its own size to an 8-bit byte mask. Repeating the low store element across that doubleword places every enabled byte at its aligned position. Each of the 64 destination bytes independently selects the highest numbered matching lane in the current group. For example, lane 0 storing a doubleword at offset 56 and lane 7 storing a halfword at 62 leave bytes 56–61 from lane 0 and bytes 62–63 from lane 7. The same data and strobes feed the hit update and write buffer on the service edge.
   - **Load responses.** Return one `lsu_gmem_rsp` per serviced line group with `lane_mask = grp_lanes`. Reserve the single 520-bit reply slot before issuing a hit or allocating a miss. With no refill active, `rsp_space = !lsu_gmem_rsp.valid || lsu_gmem_rsp.ready` permits replacing a transferring hit reply. A pending refill owns the slot until its reply transfers. Without space, hold a new load off or retain the replay group unchanged. Advance `rem_lanes_q` only when the group secures service. Do not accept another LSU request while unissued groups remain.
   - Hold a stalled response and its mask stable. The [SIMT LSU](../top/openbpu4_cluster_top.md#core-boundary) collects the disjoint masks until all requested lanes return. For a hit on line A followed by a miss on B, stalling A prevents B from allocating a refill. No returning line can overwrite A.

2. **`WT-WNA` (Write-Through, Write-Update-on-Hit, No-Write-Allocate) & hazard interlocks:**
   - **RAW stall on load matching write-buffer entries (`wb_match`):**
     Compare `target_line` against every valid entry in `wb_q[0..3]`:
     `wb_match = |{ wb_q[k].valid && (wb_q[k].line_addr == target_line) | k ∈ 0..3 }`.
     While `wb_match == 1'b1` (or while `refill_valid_q == 1'b1`), a load stalls cleanly (`!load_can_issue`) until all matching write-buffer entries have transferred to Cluster L2 on `l2_wr_req.fire`. Once `wb_match == 1'b0`, Cluster L2's `wr_slot`-vs-read hazard gate ([openbpu4_l2_cache](openbpu4_l2_cache.md#axi-ordering)) guarantees any subsequent `l2_rd_req` observes the committed write data.
   - **Load hit (`!wb_match && !refill_valid_q && rsp_space && hit`):**
     Read the hit way and update PLRU. For a hit or refill, select the doubleword at `addr[i][5:3]`. Successive address bits `[2]`, `[1]` and `[0]` select a word, halfword and byte within it. Natural alignment lets each lane take its upper result bits directly from the wider selections. Return the addressed `8 << size[i]` bits in the low lane bits and zero-fill the rest. Present a hit reply one edge after service. SIMT applies the instruction's extension rule.
   - **Load miss (`!wb_match && !refill_valid_q && rsp_space && !hit`):**
     Record the target line and victim way (first invalid, else tree-PLRU) in the MSHR and issue `l2_rd_req` once. A valid victim retains its old tag until `l2_rd_rsp.fire`. On success install the tag, valid bit and full line together and enqueue the requested lanes in the reserved slot. Keep `refill_valid_q` set through the LSU response transfer and release on the next edge. L2 errors cause cluster abort and cancel the refill.
   - **Store interlocks and refill priority**
     - While `refill_match = refill_valid_q && (refill_line_addr_q == target_line)`, hold the store through refill installation and delivery of the load response.
     - Compare tags and valid bits in the pre-edge state. On `l2_rd_rsp.fire`, the refill reserves the victim way's write port. For a store, set `port_busy = l2_rd_rsp.fire && hit && (hit_way == victim_way)` even for a hit at another set. Other ways have independent write ports.
     - On either conflict, deassert `lsu_gmem_req_ready` for a new store or retain the current replay group. The group changes no SRAM bytes, write-buffer entries or lane masks. Repeat the lookup from the next cycle. If a refill for X replaced valid Y on that edge, the retried store to Y now misses and only enters the write buffer. All bytes of X come from the refill.
   - **Store admission (`!refill_match && !port_busy && can_accept_wb`)**
     - **Hit (`hit == 1'b1`):** Update the hit way's Data SRAM bytes selected by `grp_wstrb[63:0]` in-place on the same rising edge (Write-Update-on-Hit), preserving unstrobed bytes.
     - **Miss (`hit == 1'b0`):** **Do not allocate** a way in `valid_q`/Tag/Data SRAM and **do not issue an RFO** (No-Write-Allocate).
     - **Write-buffer tail coalescing (`4` entries):**
       - Let `tail` be the newest occupied entry in `wb_q`. If `(wb_count_q > 0) && wb_q[tail].valid && !wb_q[tail].sent && (wb_q[tail].line_addr == target_line)`, merge `grp_wdata` / `grp_wstrb` directly into `wb_q[tail]` (`wb_q[tail].wdata[8*b +: 8] = grp_wstrb[b] ? grp_wdata[8*b +: 8] : wb_q[tail].wdata[8*b +: 8]`, `wb_q[tail].wstrb |= grp_wstrb`) with zero new slot consumption (`can_accept_wb = 1'b1` even when `wb_count_q == 4` if `tail` matches and `!wb_q[tail].sent`).
       - Otherwise, require `wb_count_q < 4` (or `wb_count_q == 4 && l2_wr_req.fire`), allocating the next tail entry with `sent <= 1'b0`.
     - **Head presentation and `sent` stability lock:**
       - Whenever `wb_count_q > 0`, the head entry drives `l2_wr_req.valid = 1'b1` with `{wb_q[head].line_addr, wb_q[head].wdata, wb_q[head].wstrb}`. Tail merging is disallowed while an entry occupies `head` and drives `l2_wr_req.valid` (`(head != tail) || !l2_wr_req.valid`, with `wb_q[head].sent <= 1'b1` latched on presentation), guaranteeing `l2_wr_req` payload never mutates while `l2_wr_req.valid && !l2_wr_req.ready` while non-head entries in `wb_q` coalesce freely.

<a id="fence-gmem"></a>

### `FENCE.GMEM` drain and 1-cycle flash invalidation

When [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) accepts `FENCE.GMEM` (after prior warp `LSU` global stores have entered `lsu_gmem_req`), it triggers `fence_req` to execute the deterministic 4-phase fence sequence:

1. **`ST_RUN -> ST_DRAIN_LSU_WB` (`fence_req.fire`):** Deassert `lsu_gmem_req_ready = 1'b0` to hold off younger global accesses. Complete any in-progress multi-line `LSU` replay, any active refill MSHR, and drain all `0..4` entries of `wb_q` through `l2_wr_req.fire` until `wb_count_q == 3'd0 && !refill_valid_q && !lsu_replay_valid_q`.
2. **`ST_DRAIN_LSU_WB -> ST_WAIT_L2`:** Wait until **`l2_core_wr_drained_i == 1'b1`**, guaranteeing that every write issued by this core to Cluster L2 has completed both L2 SRAM update and its `AXI4 BVALID` response from `DDR[0]`.
3. **`ST_WAIT_L2 -> ST_FLASH_CLR`:** On entry to `ST_FLASH_CLR` (when `l2_core_wr_drained_i == 1'b1`), execute the `1`-cycle flash invalidation **`valid_q <= '0`** across all `64 × 4 = 256` cache lines; in `ST_FLASH_CLR`, pulse `fence_done_o = 1'b1` to unpark the issuing warp in `openbpu4_cmd_router` and return to `ST_RUN` on the next rising edge.

### Reset, drain, and SVA rules

- `!rst_n` synchronously clears `valid_q <= '0`, `wb_q[*].valid <= 1'b0`, `wb_count_q <= 3'd0`, `refill_valid_q <= 1'b0`, `lsu_replay_valid_q <= 1'b0`, `lsu_rsp_valid_q <= 1'b0`, `fence_state_q <= ST_RUN`, and `plru_q <= '0`, leaving Tag/Data SRAM payload unreset.
- On a [cluster abort](../top/openbpu4_cluster_top.md#u250-wrapper), local synchronous reset cancels outstanding LSU work and discards stores still in the L1D write buffer one edge after detection. L2 blocks new transfers immediately on detection and [drains previously accepted requests](openbpu4_l2_cache.md#run-control). Only a subset of the failed run’s stores may reach DDR.
- `l1d_drained_o` asserts when `fence_state_q == ST_RUN && !lsu_replay_valid_q && !refill_valid_q && (wb_count_q == 3'd0) && !lsu_rsp_valid_q && l2_core_wr_drained_i`.
- Simulation assertions check these properties during normal operation. Local reset cancels pending internal handshake obligations.
  1. At most one way matches (`$onehot0(hit_vec)`) for every tag lookup on valid lines.
  2. `l2_wr_req.valid && !l2_wr_req.ready |=> $stable(l2_wr_req_payload)` (tail merge never mutates a `sent` entry at head).
  3. No `l2_rd_req.valid` issues while any `wb_q[k]` matches `line_addr` (`!wb_match`); no store updates Data SRAM or enters `wb_q` while `refill_valid_q && (refill_line_addr_q == target_line)`.
  4. `fence_done_o |-> (wb_count_q == 3'd0) && l2_core_wr_drained_i && (valid_q == '0)` (and `fence_done_o |=> valid_q == '0`).
  5. `port_busy` blocks store admission and replay progress. A refill and a store never write the same way on one edge.
  6. `lsu_gmem_req.fire` addresses satisfy `paddr >= 64'h0000_0001_0000_0000` (checked pre-L1D in `openbpu4_simt_core`).

## Submodules

None. `openbpu4_l1d_cache` encapsulates its `64 × 4` tag/data RAM arrays, `256`-bit FF `valid_q`, `4`-entry write buffer, `1`-entry refill MSHR, and `FENCE.GMEM` FSM directly.
