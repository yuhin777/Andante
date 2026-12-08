# openbpu4_tc_commit_tracker

## Description

One commit tracker per OpenBPU4 core decouples `MMA_COMMIT(bar_slot)` synchronization from `MMA` issue using `8` commit records and per-warp `uncommitted_mask_q[7:0][3:0]` masks over the `4`-record queue in [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md). On admission edge `c`, `MMA_COMMIT` snapshots prior uncommitted `MMA` records of the issuing warp (`wid`), clears `wid`'s uncommitted mask, and returns `0` immediately. Unlike Allegro's serialized single-channel bridge (`blackwell_tc_completion_tracker` + `blackwell_tc_async_completion`), `openbpu4_tc_commit_tracker` has **no same-issuer serialization gate**: every entry whose `pending_q[r]` reaches `4'b0000` drives `commit_deliver_valid[r]` and `commit_deliver_slot[r]` in parallel to [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md) with **zero backpressure**, freeing its commit record on that exact delivery edge.

<a id="commit-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
|---|---|---|---|---|
| `clk` | Input | 1 bit | Core top | Rising edge samples synchronous state. |
| `rst_n` | Input | 1 bit | Core top | Synchronous active-low reset; clears `occupied_q`, `pending_q`, `slot_q`, and `uncommitted_mask_q`. |
| `cta_clear` | Input | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) | Synchronous CTA teardown pulse after drain; resets all commit and uncommitted masks to zero. |
| `commit_req` | Input | [commit_req_t](#commit-contract) (`7` bits) | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#router-types) | Transfer on `commit_req.fire` (`commit_admit_fire`) at edge `c`. Allocates a free record `r ∈ {0..7}` and returns `0` immediately (`commit_req_ready = (~occupied_q != 8'h00)`). |
| `mma_admit_fire` | Input | 1 bit | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | 1-cycle pulse on legal `MMA` admission; sets `uncommitted_mask_q[mma_admit_wid][mma_admit_rec]`. |
| `mma_admit_wid` | Input | 3 bits | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | Valid with `mma_admit_fire`; warp ID `0..7` of admitted `MMA`. |
| `mma_admit_rec` | Input | 2 bits | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | Valid with `mma_admit_fire`; allocated MMA queue record index `0..3`. |
| `engine_done_mask` | Input | 4 bits | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | One-cycle pulse per record on its last D ACK transfer (`e + 9` under unstalled service). Independent of `commit_req_ready`. |
| `commit_deliver_valid` | Output | 8 bits (`[7:0]`) | [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Level from registered state: `occupied_q[r] && (pending_q[r] == 4'b0000)`. Zero backpressure; delivers `ARRIVE(1)` and clears `occupied_q[r] <= 1'b0` on that rising edge. |
| `commit_deliver_slot` | Output | `32` bits (`[7:0][3:0]`) | [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Parallel target barrier slot `0..15` (`slot_q[r]`) for each active bit in `commit_deliver_valid`. |
| `commit_slot_count` | Output | `64` bits (`[15:0][3:0]`) | [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) | Pre-edge number of live records targeting each slot, including records delivering on this edge. The barrier checks initialization and arrival capacity. |
| `commit_any_live` | Output | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) | Level. Asserted when `occupied_q != 8'h00` or `uncommitted_mask_q != '0`. |

```mermaid
flowchart LR
    MA["mma_admit_fire, wid, rec"] --> UMASK["Per-warp uncommitted_mask_q[7:0][3:0]"]
    DONE["engine_done_mask[3:0] on e+9"] --> UMASK
    CREQ["commit_req (7b) on edge c"] -->|"Alloc r in 0..7 + snapshot"| CTBL["8-entry commit table (occupied_q, slot_q, pending_q)"]
    UMASK -->|"uncommitted_mask_q[wid] & ~engine_done_mask"| CTBL
    DONE -->|"pending_q[r] & ~engine_done_mask"| CTBL
    CTBL -->|"occupied_q[r] && pending_q[r]==0 (zero backpressure)"| DELIV["commit_deliver_valid[7:0] + slot[7:0]"]
    DELIV -->|"ARRIVE(1) on c+1 or e+10"| BAR["openbpu4_barrier_unit"]
    CTBL -->|"Count occupied records per slot"| BUSY["commit_slot_count[15:0][3:0]"]
```

## Functionality

Parameters: `NUM_WARPS = 8`, `NUM_ENGINE_RECS = 4`, `NUM_COMMIT_RECS = 8`, and `NUM_BAR_SLOTS = 16`. Clocking and synchronous reset follow [OpenBPU4 common protocol](../top/openbpu4_cluster_top.md#common-protocol).

<a id="commit-contract"></a>

### Commit channel contract (`commit_req_t`) and state storage

`openbpu4_pkg::commit_req_t` is **7 bits**, packed high to low:

| Field | Bits | Position | Definition |
|---|---:|---:|---|
| `wid` | 3 | `[6:4]` | Issuing warp ID `0..7`. |
| `bar_slot` | 4 | `[3:0]` | Initialized target barrier slot `0..15` with an unreserved arrival (`bar_can_arrive_i[bar_slot]` verified by [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#admission-order) before driving `commit_req_valid`). |

Total sequential state is **104 bits**:
- `uncommitted_mask_q[7:0][3:0]` (`32` bits): per-warp bitmask over the 4 MMA engine records.
- `occupied_q[7:0]` (`8` bits): commit record allocation flag.
- `slot_q[7:0][3:0]` (`32` bits): target barrier slot `0..15` per commit record.
- `pending_q[7:0][3:0]` (`32` bits): cutoff bitmask of unfinished covered MMA engine records per commit record.

<a id="cutoff-snapshot"></a>

### Per-warp uncommitted mask and admission cutoff snapshot

1. **Per-warp mask maintenance (`uncommitted_mask_q`):**
   On every rising edge, each warp `w ∈ {0..7}` clears finished engine records first (`uncommitted_mask_q[w] & ~engine_done_mask`). If `commit_req.fire` targets warp `w`, its prior uncommitted mask clears to `4'b0000`. If `mma_admit_fire` targets warp `w`, bit `mma_admit_rec` sets to `1'b1` (`next_uncomm[w][mma_admit_rec] = 1'b1`) so the newly admitted `MMA` belongs to warp `w`'s next `MMA_COMMIT`.
2. **Admission edge `c` (`commit_admit_fire = commit_req_valid && commit_req_ready`):**
   - `commit_req_ready = |(~occupied_q)`. When all 8 records are occupied (`occupied_q == 8'hFF`), `commit_req_ready` deasserts, stalling only new `MMA_COMMIT` admissions without blocking `engine_done_mask` or downstream deliveries.
   - A priority encoder selects the lowest free record `r ∈ {0..7}` (`~occupied_q[r]`) and registers:
     - `occupied_q[r] <= 1'b1`
     - `slot_q[r] <= commit_req_payload.bar_slot`
     - `pending_q[r] <= uncommitted_mask_q[commit_req_payload.wid] & ~engine_done_mask`
   - **Cutoff boundary:** Subtracting `engine_done_mask` excludes any covered `MMA` settling its final D ACK on edge `c`, and reading `uncommitted_mask_q` directly excludes any simultaneous `MMA` admitted on edge `c` (`mma_admit_fire`). Once admitted on `c`, `MMA_COMMIT` returns `0` immediately.
3. **Engine completion updates:**
   On every rising edge, every occupied record updates `pending_q[r] <= pending_q[r] & ~engine_done_mask`. Clear each indicated bit on that edge, independently of [in-order engine retirement](openbpu4_tc_mma_engine.md#edge-timeline). The engine retains the ID through retirement and can reuse it on the following edge at the earliest.

   A tracker-only test may inject a younger completion first to verify bit selection. For example, with `pending_q[r] = 4'b0011` covering older ID 0 and younger ID 1, injecting `engine_done_mask = 4'b0010` leaves `4'b0001` and delivery stays low. The integrated D path preserves completion order even under per-bank ACK stalls.

<a id="parallel-delivery"></a>

### Parallel zero-backpressure delivery, arrival reservations, and timing

- **Parallel delivery without serialization:** For every entry `r ∈ {0..7}` independently:
  - `commit_deliver_valid[r] = occupied_q[r] && (pending_q[r] == 4'b0000)`
  - `commit_deliver_slot[r] = slot_q[r]`
  All entries satisfying `pending_q[r] == 4'b0000` assert `commit_deliver_valid[r] = 1` simultaneously to [openbpu4_barrier_unit](../barrier/openbpu4_barrier_unit.md#same-edge-aggregation) with **zero backpressure**—including multiple entries from the same warp or multiple entries targeting the same barrier slot. On that exact delivery edge `t`, `openbpu4_barrier_unit` accumulates one `ARRIVE(1)` per asserted `commit_deliver_valid[r]`, and `openbpu4_tc_commit_tracker` clears `occupied_q[r] <= 1'b0` (plus `slot_q[r] <= 4'd0`, `pending_q[r] <= 4'd0`) so record `r` is free on **`t + 1`** (retiring entries do not bypass to `commit_req_ready` on `t`).
- **Delivery edges:**
  - **Empty snapshot** (admitted on `c` with `uncommitted_mask_q[wid] & ~engine_done_mask == 4'b0000`): `pending_q[r]` registers `4'b0000` on `c`, asserts `commit_deliver_valid[r] = 1` for delivery on **`c + 1`**, clears `occupied_q[r] <= 1'b0` on `c + 1`, and frees record `r` on `c + 2`.
  - **Non-empty snapshot** clears its final pending bit on the last covered completion pulse at `d`, delivers on `d + 1`, and can reuse the commit record at `d + 2`. With unstalled service these edges are `e + 9`, `e + 10`, and `e + 11`.
- **Arrival reservations.** For each slot `s`, sum `occupied_q[r] && (slot_q[r] == s)` over all eight records into the 4-bit `commit_slot_count[s]`. This combinational count requires no additional storage. It includes records delivering at `t`, so `BAR_INIT(s)` remains excluded through `t`. The barrier allows another commit or explicit arrival only if the pre-edge remaining arrivals exceed the count. A delivery consumes the reserved arrival and removes the record together. For example, with one arrival left and one pending commit, another commit or `ARRIVE_EXPECT_TX` rejects even before delivery.
- **Drain status (`commit_any_live`):** `commit_any_live = (|occupied_q) || (|uncommitted_mask_q)`. Combined with `mma_any_live` from [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) to gate `WAIT_MMA` completion and `END_WARP` `cta_clear` drain.

### Reset, drain, and SVA rules

- **Reset and `cta_clear`:** Synchronous `!rst_n` or `cta_clear` resets `occupied_q <= '0`, `slot_q <= '0`, `pending_q <= '0`, and `uncommitted_mask_q <= '0`.
- **SVA properties:** Assert `!(commit_req.fire && commit_deliver_valid[alloc_r])`, `!(mma_admit_fire && engine_done_mask[mma_admit_rec])`, `commit_deliver_valid[r] |-> occupied_q[r] && (pending_q[r] == 4'b0000)`, `occupied_q[r] && (pending_q[r] == 4'b0000) |=> !occupied_q[r]`, and `cta_clear |-> !commit_any_live`.

## Submodules

None. `openbpu4_tc_commit_tracker` is a self-contained leaf module.
