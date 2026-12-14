# openbpu4_barrier_unit

## Description

Owns the core-local `16`-slot byte/arrival barrier array (`slot = 0..15`) and per-warp `PHASE_WAIT` waiter table (`wid = 0..7`). Combines up to `8` parallel `commit_deliver_valid[7:0]` arrivals, single-cycle `bar_router_req` commands (`BAR_INIT`, `EXPECT_TX`, `ARRIVE_EXPECT_TX`, `PHASE_TEST`, `PHASE_WAIT`), and `tma_complete_tx` byte completions in a single-cycle combinational aggregator, reserving arrivals for live commits and checking transaction byte bounds, atomically flipping `parity` when `rem_arrivals == 0 && tx_bytes == 0`, and waking parked warps on the flip edge.

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | 1 bit | Core clock / reset | Rising edge commits aggregated barrier updates, phase flips, and waiter state. |
| `rst_n` | Input | 1 bit | Core clock / reset | Active-low synchronous reset; clears all `16` barrier slots and `8` warp waiter entries. |
| `cta_clear` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Active-high synchronous CTA teardown pulse; clears all `16` barrier slots and `8` waiter entries. |
| `bar_router_req_valid` | Input | 1 bit | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Combinational decision and one command update on the selection edge, independent of SIMT response readiness. |
| `bar_router_req` | Input | [bar_router_req_t](#barrier-types) (`34` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Valid when `bar_router_req_valid == 1'b1` (`{op:3, wid:3, slot:4, arg:24}`). |
| `bar_router_rsp` | Output | [bar_router_rsp_t](#barrier-types) (`34` bits) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Combinational single-cycle response (`{legal:1, park_warp:1, status:32}`). |
| `commit_deliver_valid` | Input | `8` bits (`[7:0]`) | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md#parallel-delivery) | Up to `8` parallel `ARRIVE(1)` pulses per rising edge from retiring `MMA_COMMIT` records. |
| `commit_deliver_slot` | Input | `8 × 4` bits (`[7:0][3:0]`) | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md#parallel-delivery) | Target barrier slot `0..15` for each active `commit_deliver_valid[r]` bit. |
| `commit_slot_count_i` | Input | `16 × 4` bits | [TC commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md#parallel-delivery) | Number of live records per slot (`0..8`), including all delivering on this edge. |
| `tma_complete_tx_valid` | Input | 1 bit | [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) | Pulse at `g + 1` on the registered final ACK for a bound TMA write committed at `g`. |
| `tma_complete_tx` | Input | [tma_complete_tx_t](#barrier-types) (`21` bits) | [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) | Sampled when `tma_complete_tx_valid == 1'b1` (`{bar_slot:4, bytes:17}`). |
| `tma_bar_slot_busy_i` | Input | `16` bits (`[15:0]`) | [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) | Nonzero pre-edge line reservations per slot, including transfers on their final ACK edge. |
| `bar_valid_o` | Output | `16` bits (`[15:0]`) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Registered `valid_q[15:0]` for bound `TMA_ISSUE_1D`. |
| `bar_can_arrive_o` | Output | `16` bits | [Command router](../top/openbpu4_cmd_router.md#admission-order) | One bit per slot, high when valid and at least one pre-edge arrival is unreserved for `MMA_COMMIT` admission. |
| `bar_tx_bytes_o` | Output | `16 × 25` bits (signed per slot) | [Command router](../top/openbpu4_cmd_router.md#admission-order) | Pre-edge `tx_bytes_q` used to bound outstanding TMA deductions. |
| `warp_waiting_o` | Output | `8` bits (`[7:0]`) | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Registered level (`warp_waiting_q[7:0]`) indicating warps parked in `PHASE_WAIT` (ORed with router drain waits toward `openbpu4_simt_core`). |
| `warp_woke_o` | Output | `8` bits (`[7:0]`) | [Command router](../top/openbpu4_cmd_router.md#drain-control) | One-cycle pulse on flip edge `e` for previously parked warps. SIMT retains it until the wait retires. |
| `bar_drained_o` | Output | 1 bit | [Command router](../top/openbpu4_cmd_router.md#drain-control), CTA ctrl | Level asserted when `warp_waiting_q == 8'h00` and no router/commit/TMA update or IDX lock is pending. |

```mermaid
flowchart LR
    CD["8x commit_deliver_valid (0..8 per slot)"] --> AGG["Single-cycle combinational aggregator"]
    REQ["bar_router_req (34b)"] --> GUARD["Pre-admission guards & BAR_INIT gate"]
    TMAB["tma_bar_slot_busy_i"] --> GUARD
    CTB["commit_slot_count_i"] --> GUARD
    GUARD -->|"bar_can_arrive_o"| ROUTER["Command router"]
    GUARD -->|"legal op"| AGG
    GUARD -->|"illegal op"| RSP["bar_router_rsp (UINT32_MAX, zero mutation)"]
    TMAC["tma_complete_tx (21b)"] --> AGG
    AGG -->|"valid && rem==0 && tx==0"| FLIP["Atomic parity toggle & rem reload"]
    FLIP --> SLOTS["16-slot FF barrier array (43b/slot)"]
    FLIP -->|"post-flip parity_d"| WAIT["8-warp PHASE_WAIT evaluator"]
    SLOTS -->|"pre-edge parity_q"| RSP
    SLOTS -->|"bar_tx_bytes_o"| ROUTER
    WAIT -->|"park_warp"| RSP
    WAIT -->|"warp_waiting_o / warp_woke_o"| ROUTER
```

## Functionality

<a id="barrier-types"></a>

### Barrier slot storage and interface types

Each of the `16` core-local barrier slots (`slot = 0..15`) is stored in flip-flops (`43` bits/slot = `688` FFs total) alongside `8` warp waiter entries with `40` state bits in total. Reset and CTA clear zero the following state.

| Slot field | Type / width | Legal range | Semantics |
| --- | --- | --- | --- |
| `valid_q[s]` | `1` bit | `0..1` | `1` after `BAR_INIT`; `0` before initialization or after `!rst_n` / `cta_clear`. |
| `parity_q[s]` | `1` bit | `0..1` | Current phase bit; initialized to `0` on `BAR_INIT` and toggled on phase completion. |
| `init_arrivals_q[s]` | `8` bits (unsigned) | `1..255` | Initial arrival count loaded by `BAR_INIT`; reloaded into `rem_arrivals` on flip. |
| `rem_arrivals_q[s]` | `8` bits (unsigned) | `0..255` | Remaining arrival count in the current phase (`1..255` at quiescent steady state). |
| `tx_bytes_q[s]` | `signed 25` bits | `[-16,777,216, +16,777,215]` | Two's-complement transaction byte balance (`[-2^24, +2^24 - 1]`). |

All packed interface types order fields high-to-low:

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `bar_router_req_t` | `op` (`0=BAR_INIT`, `1=EXPECT_TX`, `2=ARRIVE_EXPECT_TX`, `3=PHASE_TEST`, `4=PHASE_WAIT`, `5..7=rsv`), `wid`, `slot`, `arg` | `3`, `3`, `4`, `24` | `34` |
| `bar_router_rsp_t` | `legal`, `park_warp`, `status` | `1`, `1`, `32` | `34` |
| `tma_complete_tx_t` | `bar_slot`, `bytes` | `4`, `17` | `21` |

<a id="same-edge-aggregation"></a>

### Single-cycle multi-source aggregator and underflow/exclusion guards

On every rising edge `t`, `openbpu4_barrier_unit` evaluates pre-admission legality for `bar_router_req` and combines all concurrent update sources into next-state `(valid_d, parity_d, init_arrivals_d, rem_arrivals_d, tx_bytes_d)` within one combinational cycle.

With the [revision 1 producer](../../../andante-openbpu4/revision-1.md#ordering) the barrier also exposes `idx_claimable_o`, `bar_parity_o` and the one-hot-or-zero `idx_locked_o`. Claim requires a valid slot with initial and remaining arrivals both one, zero balance, no live commit, bound TMA, waiter or lock. The router rechecks parity at claim. Latch one lock on `idx_start_valid`. Reject ops 0..2, commit and bound TMA on that slot through the final ACK, even on that ACK edge. Only the last ID write ACK supplies `idx_arrive_valid`. It consumes one arrival, adds zero bytes and releases the lock for use next edge. A waiter alone blocks a claim but still allows native producers. When disabled all locks and IDX events are zero.

1. **Parallel commit arrival count (`commit_arr_cnt[s]`):**
   For each slot `s = 0..15`, count how many of the `8` parallel [commit tracker](../tensor_core/openbpu4_tc_commit_tracker.md#parallel-delivery) lanes target `s` on edge `t`:
   - `commit_arr_cnt[s] = sum_{r=0..7} (commit_deliver_valid[r] && (commit_deliver_slot[r] == 4'(s)))` (`0..8`, `4` bits).

   `commit_slot_count_i[s]` counts **all** pre-edge live records targeting `s`, including those still waiting for MMA completion. Of those records, only the `commit_arr_cnt[s]` deliveries decrement the counter on this edge. Define `bar_can_arrive_o[s] = valid_q[s] && !idx_locked_o[s] && ({1'b0, rem_arrivals_q[s]} >= ({5'd0, commit_slot_count_i[s]} + 9'd1))`. This pre-edge test reserves one arrival for each accepted commit until delivery. A new `MMA_COMMIT` and an `ARRIVE_EXPECT_TX` share the same test and are mutually exclusive because the router selects one command per edge.

2. **Pre-admission legality checks (`req_legal`):**
   `openbpu4_cmd_router` already verifies `SIMTMASK == 0xff`, uniform `rs1`/`rs2`, `rs1[63:4] == 0`, and upper `rs2` zero bits (`rs2[63:24] == 0`, `rs2[63:8] == 0` for `BAR_INIT`, `rs2[63:1] == 0` for `PHASE_TEST`/`PHASE_WAIT`), rejecting static violations before asserting `bar_router_req_valid`. `openbpu4_barrier_unit` enforces the stateful and range guards below on slot `s = bar_router_req.slot` and `arg = bar_router_req.arg`:

   | `op` | Pre-admission legality condition (`req_legal`) | `bar_router_rsp` when legal |
   | --- | --- | --- |
   | `0` (`BAR_INIT`) | `(arg[23:8] == 16'd0) && (arg[7:0] >= 8'd1) && !warp_waiting_on_slot[s] && !tma_bar_slot_busy_i[s] && (commit_slot_count_i[s] == 0)` | `legal=1, park_warp=0, status=32'd0` |
   | `1` (`EXPECT_TX`) | `valid_q[s] && (arg <= 24'd16777215) && (tx_sum_s26 <= 26'sd16777215)` | `legal=1, park_warp=0, status=32'd0` |
   | `2` (`ARRIVE_EXPECT_TX`) | `bar_can_arrive_o[s] && (tx_sum_s26 <= 26'sd16777215)` | `legal=1, park_warp=0, status={31'd0, parity_q[s]}` |
   | `3` (`PHASE_TEST`) | `valid_q[s] && (arg[23:1] == 23'd0)` | `legal=1, park_warp=0, status={31'd0, (parity_q[s] != arg[0])}` |
   | `4` (`PHASE_WAIT`) | `valid_q[s] && (arg[23:1] == 23'd0) && !warp_waiting_q[wid]` | `legal=1, park_warp=(parity_d[s] == arg[0]), status=32'd1` |

   - **`tx_sum_s26` overflow check:** Computed in `26`-bit signed arithmetic as `tx_sum_s26 = $signed({tx_bytes_q[s][24], tx_bytes_q[s]}) + $signed({2'b00, arg[23:0]})`.
   - **Arrival reservation.** With one remaining arrival and one live commit, both a second commit and `ARRIVE_EXPECT_TX(s, 0)` reject with `UINT32_MAX` even if the first commit is still waiting. Delivery consumes the reservation and decrements `rem_arrivals` together. If delivery flips the phase, the reloaded count is available from the next edge.
   - **`BAR_INIT` exclusion:** `warp_waiting_on_slot[s]` is asserted when any warp `w` (`0..7`) has `warp_waiting_q[w] && (wait_slot_q[w] == s)`. Rejecting whenever `warp_waiting_on_slot[s] || tma_bar_slot_busy_i[s] || (commit_slot_count_i[s] != 0)` guarantees no active waiter, queued/in-flight TMA, or pending `MMA_COMMIT` ever loses its slot binding.
   - Any rejected request (`req_legal == 1'b0` or reserved `op >= 5`) drives `bar_router_rsp = {legal: 1'b0, park_warp: 1'b0, status: 32'hffff_ffff}` and contributes zero updates. Independent commit deliveries and TMA completions still apply.

3. **Combined per-slot update and atomic phase flip:**
   - If `bar_router_req_valid && req_legal && (op == BAR_INIT) && (slot == s)`:
     `valid_d[s] = 1'b1`, `parity_d[s] = 1'b0`, `init_arrivals_d[s] = arg[7:0]`, `rem_arrivals_d[s] = arg[7:0]`, `tx_bytes_d[s] = 25'sd0`.
   - Otherwise, for each slot `s = 0..15`:
     - `router_arr_dec = (bar_router_req_valid && req_legal && (op == ARRIVE_EXPECT_TX) && (slot == s)) ? 8'd1 : 8'd0`
     - `idx_arr_dec = (idx_arrive_valid && idx_arrive_slot == s) ? 8'd1 : 8'd0`
     - `rem_arrivals_mid[s] = rem_arrivals_q[s] - {4'd0, commit_arr_cnt[s]} - router_arr_dec - idx_arr_dec`
     - `router_tx_add = (bar_router_req_valid && req_legal && (op inside {EXPECT_TX, ARRIVE_EXPECT_TX}) && (slot == s)) ? $signed({2'b00, arg[23:0]}) : 26'sd0`
     - `tma_tx_sub = (tma_complete_tx_valid && (tma_complete_tx.bar_slot == 4'(s))) ? $signed({9'd0, tma_complete_tx.bytes}) : 26'sd0`
     - `tx_bytes_next_s26 = $signed({tx_bytes_q[s][24], tx_bytes_q[s]}) + router_tx_add - tma_tx_sub`
     - `tx_bytes_d[s] = tx_bytes_next_s26[24:0]`
     - **Atomic phase completion test:**
       `phase_complete[s] = valid_q[s] && (rem_arrivals_mid[s] == 8'd0) && (tx_bytes_next_s26 == 26'sd0)`
       - When `phase_complete[s] == 1'b1`: `parity_d[s] = ~parity_q[s]` and `rem_arrivals_d[s] = init_arrivals_q[s]`.
       - Otherwise: `parity_d[s] = parity_q[s]` and `rem_arrivals_d[s] = rem_arrivals_mid[s]`.
   - **Byte bounds.** `bar_tx_bytes_o[s] = tx_bytes_q[s]`. Before a bound issue, the [router](../top/openbpu4_cmd_router.md#admission-order) checks that the signed balance after all reserved and proposed deductions is at least `-2^24`. The [TMA engine](../tma/openbpu4_tma_engine.md#complete-tx) releases the transfer's reservation on the same edge as its single debit here. Early completion can leave a negative balance. The aggregator tests the actual updated balance for phase completion and never subtracts pending lines again. Only store the low 25 bits after the signed 26-bit result is in range.

<a id="phase-wait"></a>

### Same-edge `PHASE_WAIT` vs `PHASE_TEST` and warp wakeup handshake

Because `bar_router_rsp` is evaluated on the same edge `t` as all barrier updates:

- **`PHASE_TEST(s, expected_phase)`** samples **pre-edge `parity_q[s]`**, returning `status = {31'd0, (parity_q[s] != arg[0])}` without modifying counts or parking. If `arg[0] == parity_q[s]` and the slot flips on edge `t`, `PHASE_TEST` on `t` returns `0` and observes `1` starting on `t + 1`.
- **`PHASE_WAIT(s, expected_phase)`** samples **post-flip `parity_d[s]`**:
  - **Same-edge completion (`parity_d[s] != arg[0]`):** Returns `legal = 1'b1, park_warp = 1'b0, status = 32'd1` immediately on edge `t` without parking the warp.
  - **Pending phase (`parity_d[s] == arg[0]`):** Returns `legal = 1'b1, park_warp = 1'b1, status = 32'd1`, sets `warp_waiting_d[wid] = 1'b1`, `wait_slot_d[wid] = s`, and stalls only warp `wid` while sibling warps continue issuing.
- **Parked warp wakeup (`warp_waiting_o` / `warp_woke_o`):**
  - On every rising edge `e`, for each previously parked warp `w = 0..7` (`warp_waiting_q[w] == 1'b1`), hardware checks the flip of the selected slot. A waiter starts with matching parity and prevents reinitialization. The first flip wakes it. A simulation-only register `wait_phase_q[w]` records the requested phase and checks equivalence to `parity_d[wait_slot_q[w]] != wait_phase_q[w]`.
  - When the comparison is true on flip edge `e`, `warp_woke_o[w]` pulses while `warp_waiting_o[w]` is still high. Clear the waiter on that edge, making `warp_waiting_o[w]` low at `e + 1`. This also releases the slot's waiter reference for `BAR_INIT`.
  - Parking and wakeup proceed independently of WBU readiness. The [router](../top/openbpu4_cmd_router.md#drain-control) holds the historical response stable, and SIMT saves the wake even if it precedes `rsp[w].fire` on edge `r`. The wait retires once with status `1`. Issue may resume at `max(e, r) + 1`, subject to register retirement.

### Reset, drain, and SVA rules

- `!rst_n` and `cta_clear` synchronously clear all `16` barrier slots (`valid_q`, `parity_q`, `init_arrivals_q`, `rem_arrivals_q`, `tx_bytes_q`) and all `8` warp waiter entries (`warp_waiting_q` and `wait_slot_q`) to `0`. The verification copy of the requested phase clears on the same edge.
- `bar_drained_o` asserts whenever `warp_waiting_q == 8'h00`, `idx_locked_o == 0` and no `commit_deliver_valid`, `tma_complete_tx_valid`, or `bar_router_req_valid` transaction is active. Initialized `valid_q` slots do not block `bar_drained_o`.
- Check these assertions outside reset. Sample the teardown preconditions on `cta_clear` itself.
  1. For every `s`, `commit_arr_cnt[s] <= commit_slot_count_i[s]`, `commit_slot_count_i[s] <= rem_arrivals_q[s]` and `commit_deliver_valid[r] |-> valid_q[commit_deliver_slot[r]]`.
  2. When `tma_complete_tx_valid`, `valid_q[tma_complete_tx.bar_slot] == 1'b1` and `tma_bar_slot_busy_i[tma_complete_tx.bar_slot]` must hold. Check `-26'sd16777216 <= tx_bytes_next_s26` and `tx_bytes_next_s26 <= 26'sd16777215` before narrowing on each update.
  3. For every `s` with `valid_q[s]`, `init_arrivals_q[s] >= 8'd1`, `tx_bytes_q[s]` stays in `[-16,777,216, +16,777,215]`, and `!(rem_arrivals_q[s] == 8'd0 && tx_bytes_q[s] == 25'sd0)`.
  4. `warp_waiting_q[w] |-> valid_q[wait_slot_q[w]] && (parity_q[wait_slot_q[w]] == wait_phase_q[w])`.
  5. `warp_woke_o[w] |-> warp_waiting_o[w]` and `warp_woke_o[w] |=> !warp_waiting_o[w]`.
  6. `cta_clear |-> (warp_waiting_q == 8'h00) && (commit_slot_count_i == '0) && (tma_bar_slot_busy_i == 16'h0000) && (idx_locked_o == 0) && !(ENABLE_IDX && (idx_start_valid || idx_arrive_valid))`.
  7. Require `$onehot0(idx_locked_o)`. A start needs no previous lock, a claimable slot and matching parity. A locked slot accepts no simultaneous commit delivery, TMA completion or legal mutating router operation.
  8. An IDX arrival requires the matching lock and a flip on that edge. The lock must be clear on the next edge.
