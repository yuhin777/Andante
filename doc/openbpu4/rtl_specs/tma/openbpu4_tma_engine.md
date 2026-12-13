# openbpu4_tma_engine

## Description

The core-local Tensor Memory Accelerator (`TMA`) copies contiguous 1D regions from cluster L2 into banked shared memory (`SMEM`) asynchronously using 64-bit global addresses. It maintains `8` 108-bit descriptor slots (`tma_desc_valid_q[7:0]`, `tma_desc_q[7:0]`), an `8`-entry transfer snapshot [FIFO](../../../allegro/rtl_specs/base/blackwell_fifo.md) capturing resolved `TMA_ISSUE_1D` parameters, up to `8` outstanding `64 B` L2 read bursts (`burst_tag = 0..7`) backed by a tag-indexed `4 × 128 B` (`8 × 64 B`) out-of-order assembly buffer, aligned `128 B` SMEM line commits (`TC > TMA > LSU`), `tma_complete_tx` on the registered final write ACK, per-slot line reservations for admission and `BAR_INIT` exclusion, and `tma_drained` for `WAIT_TMA` and `cta_clear`.

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | 1 bit | Core clock / reset | Rising edge updates descriptors, FIFO, assembly control, transfer table and reservations. |
| `rst_n` | Input | 1 bit | Core clock / reset | Active-low synchronous reset clears descriptors, FIFO, burst slots, transfer table and reservations. |
| `cta_clear` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous teardown clears descriptors and reservations after drain. |
| `tma_desc_wr_valid` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Pulse updating `tma_desc_q[slot]` and `tma_desc_valid_q[slot]` on legal `TMA_DESC`. |
| `tma_desc_wr` | Input | [tma_desc_wr_t](#tma-types) (`111` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Sampled when `tma_desc_wr_valid` is high (`{slot:3, desc:108}`). |
| `tma_desc_valid_o` | Output | `8` bits | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Registered level (`tma_desc_valid_q[7:0]`). Checked on `TMA_ISSUE_1D` admission. |
| `tma_desc_o` | Output | `8 × 108` bits (`864` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Registered level (`tma_desc_q[7:0]`). Used by router to resolve `elem_coord` bounds and address. |
| `tma_issue_req` | Input | [tma_issue_req_t](#tma-types) (`88` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Transfer on `tma_issue_req.fire`. Enqueues resolved transfer snapshot into the `8`-entry FIFO. |
| `tma_l2_rd_req` | Output | [tma_l2_rd_req_t](#tma-types) (`61` bits) | [Cluster L2](../cache/openbpu4_l2_cache.md#l2-types) | Transfer on `tma_l2_rd_req.fire`. Issues `64 B` read bursts with `burst_tag = 0..7`. |
| `tma_l2_rd_rsp` | Input | [tma_l2_rd_rsp_t](#tma-types) (`516` bits) | [Cluster L2](../cache/openbpu4_l2_cache.md#l2-types) | Transfer on `tma_l2_rd_rsp.fire` (`ready = 1'b1`). Captures out-of-order `64 B` replies by `burst_tag`. |
| `tma_smem_wr_valid` | Output | 1 bit | [SMEM fabric](../smem/openbpu4_smem_fabric.md#arbitration) | Requests aligned `128 B` full-line write across all `32` SMEM banks (`TC > TMA > LSU`). |
| `tma_smem_wr_ready` | Input | 1 bit | [SMEM fabric](../smem/openbpu4_smem_fabric.md#arbitration) | Grants all `32` banks together (`tma_smem_wr.fire`). |
| `tma_smem_wr_row` | Output | `9` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#bank-mapping) | Aligned `128 B` SMEM row `0..511` (`smem_offset[15:7]`), held until `tma_smem_wr.fire`. |
| `tma_smem_wr_data` | Output | `1,024` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#smem-types) | Assembled `128 B` payload (`{hi_64B, lo_64B}`), held until `tma_smem_wr.fire`. |
| `tma_smem_wr_tag` | Output | `2` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#smem-types) | Transfer table index (`xfer_id = 0..3`), held until `tma_smem_wr.fire`. |
| `tma_smem_wr_ack_valid` | Input | 1 bit | [SMEM fabric](../smem/openbpu4_smem_fabric.md#arbitration) | Registered ACK on edge `g + 1` for the `128 B` write committed at `tma_smem_wr.fire` on edge `g`. |
| `tma_smem_wr_ack_tag` | Input | `2` bits | [SMEM fabric](../smem/openbpu4_smem_fabric.md#smem-types) | Returning `xfer_id` (`0..3`) matching the committed SMEM write. |
| `tma_complete_tx_valid` | Output | 1 bit | [Barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Pulses on the exact `tma_smem_wr_ack_valid` edge of a bound transfer's final line (`bar_en == 1`). |
| `tma_complete_tx` | Output | [tma_complete_tx_t](#tma-types) (`21` bits) | [Barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Driven alongside `tma_complete_tx_valid` (`{bar_slot:4, bytes:17}`). |
| `tma_pending_lines_o` | Output | `16 × 13` bits (unsigned per slot) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Pre-edge total of bound transfer lengths in `128 B` lines, including transfers completing on this edge. |
| `tma_bar_slot_busy_o` | Output | `16` bits | [Barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Bit `s` equals `pending_lines_q[s] != 0` for `BAR_INIT` exclusion. |
| `tma_drained_o` | Output | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control), CTA ctrl | Level asserted when FIFO, assembly slots, L2 bursts, and SMEM ACKs are all empty (`WAIT_TMA` / `cta_clear`). |

```mermaid
flowchart LR
    DESC["tma_desc_wr (111b)"] --> DTBL["8 descriptor slots (tma_desc_q)"]
    ISS["tma_issue_req (88b)"] --> FIFO["8-entry blackwell_fifo"]
    FIFO --> GEN["Line generator and 4-entry xfer_table"]
    GEN -->|"Alloc line_slot 0..3"| L2REQ["tma_l2_rd_req (burst_tag 0..7)"]
    L2RSP["tma_l2_rd_rsp (516b)"] -->|"Tag-indexed write"| BUF["4 x 128 B (8 x 64 B) assembly buffer"]
    BUF -->|"Both 64 B halves ready"| SMWR["tma_smem_wr (128 B across 32 banks)"]
    SMACK["tma_smem_wr_ack"] -->|"Final line ack"| CTX["tma_complete_tx (21b) to barrier"]
    ISS -->|"bound issue +L"| PEND["16 x 13b pending_lines_q"]
    CTX -->|"bound completion -L"| PEND
    PEND --> BUSY["pending lines to router and busy bits to barrier"]
    FIFO & GEN --> DRAIN["tma_drained_o"]
```

## Functionality

<a id="tma-types"></a>

### Descriptors, issue snapshots, and L2 bus types

All packed fields are ordered high-to-low. The [command router](../top/openbpu4_cmd_router.md#admission-order) validates operands, descriptor contents, global and SMEM bounds, and any barrier binding, including the [byte reservation](#complete-tx). Rejected instructions return `UINT32_MAX` and cause no descriptor write, FIFO push or reservation.

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `tma_desc_t` | `elem_log2`, `tile_lines`, `total_bursts`, `global_base` | `2`, `10`, `32`, `64` | `108` |
| `tma_desc_wr_t` | `slot`, `desc` | `3`, `108` | `111` |
| `tma_issue_req_t` | `global_addr`, `smem_row`, `tile_lines`, `bar_en`, `bar_slot` | `64`, `9`, `10`, `1`, `4` | `88` |
| `tma_complete_tx_t` | `bar_slot`, `bytes` (`128 * tile_lines`, range `128..65,536`) | `4`, `17` | `21` |
| `tma_l2_rd_req_t` | `line_addr` (`global_addr[63:6]`), `burst_tag` (`0..7`) | `58`, `3` | `61` |
| `tma_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3`, `512`, `1` | `516` |

- **Descriptor updates:** `tma_desc_wr_valid` updates `tma_desc_valid_q[tma_desc_wr.slot] <= 1'b1` and `tma_desc_q[tma_desc_wr.slot] <= tma_desc_wr.desc` synchronously on the rising edge, becoming readable on the next cycle.
- **Snapshot FIFO:** `blackwell_fifo #(.WIDTH(88), .DEPTH(8))` captures the already-resolved `tma_issue_req` on `tma_issue_req.fire`. Subsequent `TMA_DESC` updates to `desc_slot` cannot alter queued snapshots. `tma_issue_req.ready = (fifo_occupancy < 8) || pop.fire`. The generator can pop the pre-edge head only with a free pre-edge transfer entry and an available generator. A full FIFO may accept a replacement on a pop. Neither the incoming issue nor a final ACK provides a same-edge pop opportunity.
- **SMEM destination ownership.** From issue acceptance through the final write ACK, software must keep each transfer's destination `[smem_offset, smem_offset + 128*tile_lines)` disjoint from all other live TMA destinations across the core, including queued transfers. Before issuing an overlapping transfer, synchronize with `WAIT_TMA` or a `PHASE_WAIT` whose expected bytes and arrivals cover the prior bound transfer and cannot complete early. Ready lines may commit out of issue order. Hardware has no destination overlap CAM or write-order guarantee for conflicting transfers.

<a id="burst-assembly"></a>

### Tag-indexed `4 × 128 B` assembly buffer and out-of-order L2 bursts

To sustain up to `8` outstanding `64 B` Cluster L2 read bursts without head-of-line blocking or reorder CAMs, `openbpu4_tma_engine` pairs a `4`-entry line assembly buffer (`line_slot = 0..3`, `128 B` each = `8 × 64 B`) with a `4`-entry metadata-only active transfer table (`xfer_table[3:0]`):

1. **Line-slot-to-burst-tag binding (`burst_tag = {line_slot[1:0], half}`):**
   - Each `line_slot` (`0..3`) holds `{state, xfer_id[1:0], smem_row[8:0], gaddr_hi[57:0], half_sent[1:0], half_rcvd[1:0]}` plus `2 × 512`-bit payload halves `line_buf[slot][1:0]`.
   - When the active transfer generator pops a snapshot from `blackwell_fifo` into a free `xfer_table[xfer_id]` entry (`{valid=1, bar_en, bar_slot, tile_lines, rem_gen_lines=tile_lines, rem_ack_lines=tile_lines}`), it walks `line_idx = 0 .. tile_lines - 1`, allocating any `LINE_FREE` slot (`slot`) per `128 B` line (`smem_row + line_idx`, `gaddr_hi = global_addr[63:6] + 2*line_idx`).
   - Each allocation decrements `rem_gen_lines` once, clears both half masks and moves the line slot to `LINE_ALLOC`. The generator finishes a snapshot when its last line is allocated. The transfer table retains the original length and barrier binding until the final ACK.
   - Allocating `line_slot` pre-reserves **both** `burst_tag = {slot, 1'b0}` (`gaddr_hi`) and `burst_tag = {slot, 1'b1}` (`gaddr_hi + 1`). Therefore, at most `8` bursts (`burst_tag = 0..7`) can ever be outstanding concurrently, and every L2 response arrives into a dedicated pre-allocated `64 B` half-buffer.

2. **Out-of-order L2 issue and return capture:**
   - The L2 read issuer selects any `LINE_ALLOC` `(slot, half)` with `!half_sent[half]`, driving `tma_l2_rd_req = {gaddr_hi[slot] + 58'(half), {slot, half}}` and holding valid/payload stable until `tma_l2_rd_req.fire` (`64 B/cycle` peak request rate). Set the selected `half_sent` bit only on that transfer.
   - `tma_l2_rd_rsp_ready` is tied `1'b1`. Returning `64 B` bursts may arrive from Cluster L2 in arbitrary out-of-order sequence (hits overtaking misses); on `tma_l2_rd_rsp.fire`, `line_buf[tag[2:1]][tag[0]] <= rsp.data` and `half_rcvd[tag[2:1]][tag[0]] <= 1'b1`.

3. **Aligned `128 B` SMEM write commit (`TC > TMA > LSU`):**
   - Any `line_slot` with `half_rcvd == 2'b11` is eligible to arbitrate for `tma_smem_wr`, assembling `{line_buf[slot][1], line_buf[slot][0]}` (`1,024` bits) onto `tma_smem_wr_data` with `tma_smem_wr_row = slot_smem_row[slot]` and `tma_smem_wr_tag = slot_xfer_id[slot]`.
   - Ready lines commit out-of-order across `line_slot`s if an earlier slot is still awaiting an L2 miss, avoiding head-of-line stalls across the `4 × 128 B` buffer.
   - `openbpu4_smem_fabric` arbitrates all `32` SMEM banks in strict order `TC > TMA > LSU`. On `tma_smem_wr.fire`, `line_slot` returns immediately to `LINE_FREE` so its buffer and two `burst_tag`s can be reused on the next cycle while `xfer_table[xfer_id]` awaits `tma_smem_wr_ack`.

<a id="complete-tx"></a>

### Registered write ACK, bound line reservations, and drain

The SMEM fabric commits a line at `tma_smem_wr.fire` on edge `g` and returns its registered ACK and tag on `g + 1`. Only the ACK updates transfer completion. A final bound line therefore causes `COMPLETE_TX` at `g + 1`, even if another line commits then.

- **Final ACK.** Every `tma_smem_wr_ack_valid` pulse decrements `xfer_table[tma_smem_wr_ack_tag].rem_ack_lines` by `1` (tracking all `tile_lines` of the transfer regardless of line-commit order). On the exact rising edge where `tma_smem_wr_ack_valid` arrives with `rem_gen_lines == 0` and `rem_ack_lines_q == 10'd1`:
  - Clear `xfer_table[tag].valid`. The entry can be allocated again on the following edge.
  - For a bound entry, assert `tma_complete_tx_valid` with `tma_complete_tx = {bar_slot, {tile_lines, 7'd0}}` from the pre-edge entry. The [barrier unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) subtracts the full byte count and tests for phase completion on this ACK edge.
- **Line reservations.** For each slot `s`, `tma_pending_lines_o[s] = pending_lines_q[s]` holds the full lengths of all accepted bound transfers to `s` through their final ACKs. Eight queued and four active transfers of at most 512 lines give a structural bound of `12 × 512 = 6144` lines, requiring 13 unsigned bits per slot. Use a single update per slot on every edge.
  - `add` is the issued `tile_lines` on `tma_issue_req.fire && bar_en && bar_slot == s`, otherwise zero. `sub` is the completing transfer's original `tile_lines` on a bound final ACK for `s`, otherwise zero.
  - Zero-extend all terms to 14 unsigned bits and compute `next = pending_lines_q[s] + add - sub`. Require `sub <= pending_lines_q[s]` and `next <= 6144` before storing `next[12:0]`. Simultaneous issue and completion both contribute, even for one slot. FIFO pops, partial ACKs and unbound transfers contribute zero.
  - `tma_bar_slot_busy_o[s] = (pending_lines_q[s] != 0)` covers the full FIFO and active table without reading FIFO internals. A sole completion on edge `t` still excludes `BAR_INIT(s)` on `t`. The first possible reuse is `t + 1` if no reservation remains.
  - The [router](../top/openbpu4_cmd_router.md#admission-order) reserves signed balance for the proposed length before issue. The final ACK removes `L` lines and debits `128*L` bytes from the barrier together, preserving `tx_bytes - 128*pending_lines` for that completion.
- **`tma_drained_o`:** Asserted when `(fifo_occupancy == 4'd0)` and all `xfer_table[0..3].valid == 1'b0` (which implies all `line_slot`s are `LINE_FREE`, zero L2 bursts are outstanding, and all SMEM `wr_ack`s and `tma_complete_tx` notifications have retired). Descriptor validity has no effect. If the sole remaining transfer commits its last write on `g` and no new issue intervenes, the table is still busy at the ACK on `g + 1`. A parked `WAIT_TMA` first observes drain and wakes on `g + 2`.

### Reset, drain, and SVA rules

- `!rst_n` clears `tma_desc_valid_q`, `tma_desc_q`, `blackwell_fifo`, `line_slot` control state, `xfer_table`, and `pending_lines_q`, leaving `line_buf` payload unreset.
- `cta_clear` requires `tma_drained_o == 1'b1` and synchronously clears `tma_desc_valid_q`, `tma_desc_q`, and `pending_lines_q`.
- Check the following assertions in normal operation. A local reset cancels outstanding requests and their ACK obligations.
  1. `tma_desc_wr_valid` carries 64B-aligned `global_base`, `1 <= tile_lines <= 512`, `2 * tile_lines <= total_bursts`, and valid non-wrapping 64-bit DRAM bounds.
  2. `tma_issue_req.fire` carries `1 <= tile_lines <= 512` and `(smem_row + tile_lines) <= 512`.
  3. Every `tma_l2_rd_rsp.fire` targets a `LINE_ALLOC` slot whose `half_sent` is `1`, `half_rcvd` is `0`, and `err == 0` during error-free operation (AXI read errors surface via `l2_axi_err_valid_o`).
  4. Every `tma_smem_wr_ack_valid` targets a valid `xfer_table` entry with `rem_ack_lines >= 1`.
  5. Every write fire has exactly one matching ACK one edge later and every ACK has such a predecessor. `tma_complete_tx_valid` is asserted exactly on bound final ACKs, with the original slot and `bytes == 128 * tile_lines`.
  6. Per slot, the reserved count equals the sum of accepted, uncompleted bound lengths in a verification model, is at most 6144 and drives the corresponding busy bit. Check simultaneous issue and final ACK to both identical and different slots.
  7. `cta_clear |-> tma_drained_o` and `tma_drained_o |-> (tma_pending_lines_o == '0)`.

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | --- | --- |
| [blackwell_fifo](../../../allegro/rtl_specs/base/blackwell_fifo.md) | 1 | Parameterized as `WIDTH = 88` (`$bits(tma_issue_req_t)`), `DEPTH = 8`. Buffers resolved `TMA_ISSUE_1D` transfer snapshots and exposes occupancy for `tma_drained_o`. |
