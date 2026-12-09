# openbpu4_idx_fetch

## Description

Owns the core-local Indexer operand ingress and staging memory inside each enabled core (`openbpu4_core_top #(HART_ID, DOT_P)`), parameterizing both **`OpenBPU4SimConfig` (`DOT_P = 4`)** and **`OpenBPU4FPGAConfig` (`DOT_P = 2`)** from one unified SystemVerilog hierarchy with **zero `#ifdef` forks** (`openbpu4_idx_fetch` storage and `64 B/cycle` L2 client geometry remain identical across both `DOT_P` profiles). Issues ordered `64 B` cache-line read requests across the Setup (`qval`, `qscale`, `weight`) and per-group Key (`kval`, `kscale`) planes to [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md) over a non-blocking **`4`-tag** read client (`burst_tag = 0..3`) with pre-reserved SRAM destinations, accepts arbitrary out-of-order returns into a **`106 × 512`-bit (`6,784 B`) synchronous `1R1W` Operand SRAM** (`7 RAMB36E2 + 1 RAMB18E2` U250 SDP mapping), and exposes double-buffered Key readiness (`slot_ready_o[1:0]`) and Q readiness (`setup_ready_o`) so `openbpu4_idx_issue` reads any ready word unconditionally without same-address read/write conflicts. See [architecture proposal](../proposal.md), [plane layout](../supported_instructions.md#planes), and [U250 BRAM planning](../verification.md#2-u250-implementation-prediction).

<a id="fetch-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples cursors, `4`-tag table, `req_valid_q`, ready/busy state, Operand SRAM, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset (also asserted by core local abort); clears all control, tags, ownership, and counters. |
| `cta_clear` | Input | `1` bit | `openbpu4_cmd_router` | `1`-cycle synchronous CTA teardown pulse (`fetch_drained_o == 1'b1`); clears setup/slot readiness, ownership and CTA counters after capture. SRAM payload is preserved. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on job admission; latches `job_cfg`, clears `setup_ready_o`/`slot_*`, and starts Setup cursor iff `job_cfg.live_keys_j > 0` (`0` L2 reads when `live_keys_j == 0`). |
| `job_cfg` | Input | [idx_job_cfg_t](openbpu4_idx_ctrl.md#ctrl-types) (`351` bits) | `openbpu4_idx_ctrl` | Sampled on `job_init_valid`; supplies `mode`, `rows`, `last_chunk`, `forced_block`, `total_groups`, `live_keys_j`, and `5 × 58`-bit DDR line bases. |
| `grp_fetch_req` | Input | [idx_grp_req_t](#fetch-types) (`22` bits) | `openbpu4_idx_ctrl` | Transfer on `grp_fetch_req.fire` (`{group:16, slot:1, live:5}`); `ready = !slot_busy_o[slot] && !job_init_valid && !cta_clear`. |
| `setup_ready_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered level; asserts at `e_rsp_last + 1` once all Setup lines have transferred and returned. |
| `slot_ready_o` | Output | `2` bits (`[1:0]`) | `openbpu4_idx_ctrl` | Registered levels per Key slot `0..1`; bit `s` asserts at `e_rsp_last + 1` once all lines of `slot s` have returned and clears on `slot_release_i[s]`. |
| `slot_busy_o` | Output | `2` bits (`[1:0]`) | `openbpu4_idx_ctrl` | Registered levels per Key slot `0..1`; bit `s` sets on `grp_fetch_req.fire` (`slot == s`) and clears on `slot_release_i[s]` (`e + 1` available). |
| `fetch_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Level asserted when Setup cursor, held L2 offer, all `4` L2 tags, and both Key slots are idle. |
| `slot_release_i` | Input | `2` bits (`[1:0]`) | `openbpu4_idx_reduce` | `1`-cycle pulse (`slot_release_i[s]`) on `grp_exec_done` (edge `e`), releasing `slot s` for re-allocation on `e + 1`. |
| `op_sram_rd_en_i` | Input | `1` bit | `openbpu4_idx_issue` | Unconditional `1R1W` read enable sampled on rising edge `a` (always granted; reader owns ready region only). |
| `op_sram_rd_addr_i` | Input | `7` bits (`0..105`) | `openbpu4_idx_issue` | Operand SRAM read word index sampled alongside `op_sram_rd_en_i` on edge `a`. |
| `op_sram_rd_data_o` | Output | `512` bits | `openbpu4_idx_issue` | Registered synchronous read output valid on rising edge **`a + 1`** for a read granted on edge `a`. |
| `idx_rd_req` | Output | [idx_l2_rd_req_t](#fetch-types) (`61` bits) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | Transfer on `idx_rd_req.fire`; drives `{line_addr:58, burst_tag:3}` from registered `req_valid_q` (`burst_tag = 0..3`). |
| `idx_rd_rsp` | Input | [idx_l2_rd_rsp_t](#fetch-types) (`516` bits) | [Cluster L2](../../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#l2-types) | Transfer on `idx_rd_rsp.fire` (`idx_rd_rsp.ready = rst_n`, i.e., `1'b1` during normal execution, `0` on reset/abort); writes `sram[tag_dest_word_q[tag]]`. |
| `idx_fetch_perf_o` | Output | [idx_fetch_perf_t](#fetch-types) (`320` bits) | `openbpu4_idx_top` | Five 64-bit CTA counters sampled before `cta_clear`. |
| `fetch_stall_mask_o` | Output | `2` bits | `openbpu4_idx_top` | Same-edge `{no_tag, l2_wait}` for demand-stall attribution. |
| `key_rsp_o` | Output | `1` bit | `openbpu4_idx_top` | Pulse on `idx_rd_rsp.fire` with a pre-edge tag owner of `SLOT0` or `SLOT1`. Excludes all Setup replies. |

```mermaid
flowchart LR
    INIT["job_init_valid + job_cfg (351b)"] --> SCUR["Setup Cursor (qval, qscale, weight)"]
    GREQ["grp_fetch_req (22b: group, slot, live)"] --> GCUR["Group Key Cursors (Slot 0 / Slot 1)"]
    SCUR & GCUR -->|"Priority: Setup then Slot"| ARB["Cursor Select and 4-Tag Allocator (~tag_busy_q, no bypass)"]
    ARB -->|"Pre-reserve tag and 7b dest_word"| REGO["Registered Offer (req_valid_q, line_addr, burst_tag 0..3)"]
    REGO -->|"idx_rd_req.fire advances cursor"| L2REQ["idx_rd_req (61b) to Cluster L2"]
    L2RSP["idx_rd_rsp (516b, ready=1)"] -->|"Tag-indexed write at e_rsp"| SRAM["106 x 512b 1R1W Operand SRAM (7 RAMB36E2 + 1 RAMB18E2)"]
    L2RSP -->|"Clear tag_busy_q[tag] at e_rsp, update rem_cnt"| STAT["setup_ready_o and slot_ready_o[1:0] at e_rsp_last+1"]
    REL["slot_release_i[1:0] on grp_exec_done (e)"] -->|"Clear slot_busy_o/ready_o for e+1"| GCUR
    RDPORT["op_sram_rd_en_i + op_sram_rd_addr_i[6:0] (edge a)"] --> SRAM
    SRAM -->|"op_sram_rd_data_o (edge a+1)"| ISSUE["openbpu4_idx_issue"]
```

## Functionality

Parameters: `DOT_P` (`4` on `OpenBPU4SimConfig`, `2` on `OpenBPU4FPGAConfig`, unified SystemVerilog hierarchy with zero `#ifdef` forks), `NUM_TAGS = 4`, `SRAM_WORDS = 106`, `WORD_BITS = 512`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="fetch-types"></a>

### Packed interface and configuration types

All packed interface structures order fields high-to-low (`MSB..LSB`):

| Type | Fields (high to low) | Bit counts | Total bits | Owner / peer |
| --- | --- | --- | ---: | --- |
| `idx_job_cfg_t` | `mode` (`0=MSA, 1=CSA, 2=E14`), `rows` (`1..32`), `last_chunk`, `forced_block`, `total_groups`, `live_keys_j`, `qval_line`, `qscale_line`, `weight_line`, `kval_line`, `kscale_line` | `2`, `6`, `5`, `12`, `16`, `20`, `58`, `58`, `58`, `58`, `58` | `351` | `openbpu4_idx_ctrl` -> `openbpu4_idx_fetch` |
| `idx_grp_req_t` | `group` (`0..65,535`), `slot` (`0..1`), `live` (`1..16`) | `16`, `1`, `5` | `22` | `openbpu4_idx_ctrl` -> `openbpu4_idx_fetch` |
| `idx_l2_rd_req_t` | `line_addr` (`paddr[63:6]`), `burst_tag` (`{1'b0, tag[1:0]}`, `0..3`) | `58`, `3` | `61` | `openbpu4_idx_fetch` -> `openbpu4_l2_cache` |
| `idx_l2_rd_rsp_t` | `burst_tag` (`0..3`), `data` (`64 B` line), `err` (`AXI` error flag) | `3`, `512`, `1` | `516` | `openbpu4_l2_cache` -> `openbpu4_idx_fetch` |
| `idx_fetch_perf_t` | `l2_rd_req_bytes`, `l2_rd_rsp_bytes`, `stall_tag_busy_cycles`, `stall_l2_req_cycles`, `stall_miss_wait_cycles` | `64`, `64`, `64`, `64`, `64` | `320` | `openbpu4_idx_fetch` -> `openbpu4_idx_top` |

On each uncancelled edge, add 64 to the respective byte counter for each request or response transfer. Increment the three raw stall counters for (1) a pending cursor with no staged offer and all four tags busy, (2) a staged request without a grant and (3) at least one transferred tag still awaiting reply with no reply transferring this edge. Exclude the tag held by an untransferred offer from (3). Send (1) as `no_tag` and the OR of (2) and (3) as `l2_wait`. [Top](openbpu4_idx_top.md#storage-and-counters) qualifies both bits with demand so hidden prefetch does not count as a job stall. Drive both low during reset or `cta_clear`.

- **Job configuration consistency (`idx_job_cfg_t`):** `openbpu4_idx_ctrl` pulses `job_init_valid` on every admission (`idx_start_valid`); `openbpu4_idx_fetch` registers `job_cfg` on `job_init_valid` and activates the Setup cursor **only** when `job_cfg.live_keys_j > 20'd0` (remaining idle and drained with zero L2 requests when `live_keys_j == 20'd0`). For a nonempty job derive the seven-bit vector count `U` from the mode and validated row count. MSA uses `U = rows`, CSA uses `U = 64` with `rows = 1`, and E14 uses `U = 1`. The table below gives the three cursor lengths.

<a id="plane-cursors"></a>

### Ordered setup and per-group plane cursors

#### 1. Ordered Setup sequence (`job_init_valid` when `live_keys_j > 0`)

On `job_init_valid`, `openbpu4_idx_fetch` clears `setup_ready_q <= 1'b0` (and `slot_*`), registers `job_cfg`, and activates the Setup cursor (`setup_req_active_q <= 1'b1`, phase `SETUP_QVAL`, offset `0`) with `setup_rsp_rem_q <= qval_lines + {4'd0, qscale_lines} + {4'd0, weight_lines}` (`8..72`) **only** when `job_cfg.live_keys_j > 20'd0`; when `job_cfg.live_keys_j == 20'd0`, `setup_req_active_q <= 1'b0` and `setup_rsp_rem_q <= 7'd0`, leaving `openbpu4_idx_fetch` idle and drained with zero L2 requests. When active, the Setup cursor steps monotonically through up to three consecutive phases in increasing `64 B` L2 line order:

| Order | Plane | Line count by mode (`MSA` / `CSA` / `E14`) | L2 `line_addr` (`k = 0 .. N-1`) | Operand SRAM destination word (`0..71`) | Physical layout formula ([planes](../supported_instructions.md#planes)) |
| ---: | --- | --- | --- | --- | --- |
| `1` | `qval` | `8 * ceil(U/8)` (`8..32` / `64` / `8`) | `qval_line + 58'(k)` | `k` (`0..63`) | `8*floor(v/8) + 4*z + floor((v mod 8)/2)` (`Q(v,z) / 64`) |
| `2` | `qscale` | `mode == 2 ? 0 : ceil(U/16)` (`1..2` / `4` / `0`) | `qscale_line + 58'(k)` | `64 + k` (`64..67`) | `64 + floor(v/16)` (`scale(v, 0..127) / 64`) |
| `3` | `weight` | `mode == 1 ? 4 : 0` (`0` / `4` / `0`) | `weight_line + 58'(k)` | `68 + k` (`68..71`) | `68 + floor(v/16)` (`weight(v) / 64`, `CSA` only) |

- **Phase transitions on `idx_rd_req.fire`:**
  - From `SETUP_QVAL`: when `k == qval_lines - 1` fires, advance to `SETUP_QSCALE` (`k <= 0`) if `mode != 2'd2` (`qscale_lines > 0`), else clear `setup_req_active_q <= 1'b0` (`E14` skips `qscale` and `weight`).
  - From `SETUP_QSCALE`: when `k == qscale_lines - 1` fires, advance to `SETUP_WEIGHT` (`k <= 0`) if `mode == 2'd1` (`weight_lines > 0`), else clear `setup_req_active_q <= 1'b0` (`MSA` skips `weight`).
  - From `SETUP_WEIGHT`: when `k == 3'd3` fires (`CSA` only), clear `setup_req_active_q <= 1'b0`.

#### 2. Per-group Key sequence (`grp_fetch_req.fire` for `{group:16, slot:1, live:5}`)

Each accepted `grp_fetch_req` (`grp_fetch_req.ready = !slot_busy_o[slot] && !job_init_valid && !cta_clear`) allocates Key slot `s = slot` (`0` or `1`), sets `slot_busy_q[s] <= 1'b1`, `slot_ready_q[s] <= 1'b0`, `slot_fetching_q[s] <= 1'b1`, latches `slot_group_q[s] <= group`, initializes `slot_req_idx_q[s] <= 5'd0`, and initializes `slot_rsp_rem_q[s] <= (mode_q == 2'd2) ? 5'd16 : 5'd17`.

The per-group cursor walks `line_idx = slot_req_idx_q[s]` in ascending order. Increment it only on a transfer from slot `s`. On transfer of the last line (index 16, or 15 in E14), clear `slot_fetching_q[s]` and leave the cursor at that index until reallocation. The slot remains busy until group retirement.

| `line_idx` | Plane & half | Mode applicability | L2 `line_addr` (`58` bits) | Slot-local word | Absolute Operand SRAM word |
| --- | --- | --- | --- | ---: | --- |
| `0..7` | `kval`, `z = 0`, `a = line_idx[2:0]` (`0..7`) | Modes `0, 1, 2` | `kval_line + {38'd0, group[15:1], 1'b0, group[0], a[2:0]}` | `a` (`0..7`) | `72 + 17*slot + a` (`72..79` / `89..96`) |
| `8..15` | `kval`, `z = 1`, `a = line_idx[2:0]` (`0..7`) | Modes `0, 1, 2` | `kval_line + {38'd0, group[15:1], 1'b1, group[0], a[2:0]}` | `8 + a` (`8..15`) | `72 + 17*slot + 8 + a` (`80..87` / `97..104`) |
| `16` | `kscale` | Modes `0, 1` only (omitted in `E14`) | `kscale_line + {42'd0, group}` | `16` | `72 + 17*slot + 16` (`88` / `105`) |

- **Derivation of the exact `58`-bit `kval` line offset:** From [planes](../supported_instructions.md#planes), `K(u, z) = 2048*floor(u/32) + 1024*z + 32*(u mod 32)` bytes. Substituting `u = 16*group` gives `floor(16*group/32) = group[15:1]` and `(16*group) mod 32 = 16*group[0]`:
  ```text
  byte_offset(group, z, a) = K(16*group, z) + 64*a
                           = 2048*group[15:1] + 1024*z + 512*group[0] + 64*a
  line_offset(group, z, a) = byte_offset(group, z, a) >> 6
                           = 32*group[15:1] + 16*z + 8*group[0] + a[2:0]
                           = {38'd0, group[15:1], z, group[0], a[2:0]}   (20b offset zero-extended to 58b)
  ```
- **Token 17 verification check:** Token `u = 17` is local Key `t = 1` of Group `1` (`group = 16'd1`, `group[15:1] = 15'd0`, `group[0] = 1'b1`). For its high half (`z = 1'b1`), `a = floor(1/2) = 3'd0`, yielding `line_offset = {38'd0, 15'd0, 1'b1, 1'b1, 3'd0} = 58'd24` (byte `1536`; `t = 1` occupies the upper `32 B`, bytes `1568..1599`, of line `24`). In Group `1` assigned to `slot = 1`, this lands at slot-local Key word `8` (`8*z + a = 8`), i.e., absolute Operand SRAM word `72 + 17*1 + 8 = 97`, with its `kscale` bytes `[63:32]` (`4..7`) in `kscale_line + 1` at absolute SRAM word `105`.
- **Short final groups (`live < 16`):** Even when `1 <= live <= 15`, `openbpu4_idx_fetch` issues all `17` lines (`16` lines in `E14` mode `2`) so aligned `64 B` transfers never split or require partial tracking; `openbpu4_idx_issue` masks inactive tail lanes using `live`.

#### 3. Strict cursor advance on `idx_rd_req.fire`

- **Cursor priority:** `Setup` holds strict priority over Key slots (`setup_req_active_q` first, then `slot_fetching_q[1:0]` using a 1-bit `slot_rr_q` / older-slot tie-breaker; normally at most one Key slot fetches at a time).
- **Fire-only advance and stall invariance:** The active source cursor (`setup_phase_q`/`setup_idx_q` or `slot_req_idx_q[s]`) points to the next un-transferred line and advances **exclusively on `idx_rd_req.fire`** (`req_valid_q && idx_rd_req_ready`). Whenever `req_valid_q && !idx_rd_req_ready`, no cursor advances, no new tag is allocated, and `idx_rd_req` holds `{line_addr, burst_tag}` stable until `idx_rd_req.fire` or local reset. Drive `idx_rd_req.valid = rst_n && req_valid_q` so a cluster abort cancels a held offer.

<a id="l2-tag-alloc"></a>

### Four-tag L2 read client and completion accounting

`openbpu4_idx_fetch` maintains a `4`-entry outstanding tag table (`tag = 0..3`):

| Tag table state (`t = 0..3`) | Width | Semantics |
| --- | ---: | --- |
| `tag_busy_q[3:0]` | `4 × 1` | `1` while tag `t` is reserved for a staged/held offer or awaiting `idx_rd_rsp.fire`. |
| `tag_dest_word_q[3:0]` | `4 × 7` | Pre-reserved Operand SRAM word address (`0..105`) written when tag `t` returns. |
| `tag_owner_q[3:0]` | `4 × 2` | Phase/slot owner `{2'd0: SETUP, 2'd1: SLOT0, 2'd2: SLOT1}` for remaining-response accounting. |

1. **Tag pre-reservation and `req_valid_q` staging (zero same-edge bypass):**
   - Select the lowest free tag `free_tag[1:0]` with `tag_busy_q[free_tag] == 1'b0` strictly from **pre-edge `~tag_busy_q`** (ignoring any `idx_rd_rsp.fire` clearing a tag on the current edge — **no same-edge tag bypass**).
   - **Pre-reserve before asserting `idx_rd_req.valid`:** When `req_valid_q == 1'b0`, a pending cursor candidate exists, and `~tag_busy_q != 4'b0000`, the rising edge reserves `free_tag` (`tag_busy_q[free_tag] <= 1'b1`, `tag_dest_word_q[free_tag] <= cand_dest_word`, `tag_owner_q[free_tag] <= cand_owner`) and simultaneously latches `req_valid_q <= 1'b1`, `req_line_addr_q <= cand_line_addr`, and `req_tag_q <= free_tag` (driving `idx_rd_req.burst_tag = {1'b0, req_tag_q}`).
   - **Held offers count as busy:** Because `tag_busy_q[req_tag_q]` is set before `req_valid_q` asserts, any held offer (`req_valid_q && !idx_rd_req_ready`) has `tag_busy_q[req_tag_q] == 1'b1` and cannot be re-allocated.
   - **Sustained `64 B/cycle` streaming on `idx_rd_req.fire`:** When `req_valid_q && idx_rd_req_ready` transfers the offered line, the active cursor advances on that rising edge; if the post-advance cursor still has a pending line and a free tag exists in pre-edge `~tag_busy_q` (necessarily distinct from `req_tag_q`, whose `tag_busy_q` bit is already `1`), `req_valid_q` immediately reloads the next line and pre-reserves that free tag on the same clock edge, sustaining `1` request/cycle across up to `4` outstanding tags. If no pending line remains or pre-edge `tag_busy_q == 4'b1111`, `req_valid_q <= 1'b0`.

2. **Out-of-order L2 return capture (`idx_rd_rsp.fire` at edge `e_rsp`):**
   - `idx_rd_rsp.ready` is tied `1'b1` throughout normal execution (`rst_n == 1'b1`) and cleared (`1'b0`) under `!rst_n` / cluster abort. Because destinations are pre-reserved in `tag_dest_word_q` and `openbpu4_idx_issue` never stalls returns, Cluster L2 replies may arrive in arbitrary out-of-order tag sequence.
   - On `idx_rd_rsp.fire` at rising edge `e_rsp` (with `rsp_tag = idx_rd_rsp.burst_tag[1:0]`):
     - Write `idx_rd_rsp.data` (`512` bits) into Operand SRAM at `tag_dest_word_q[rsp_tag]` (`l2_sram_wr_en = 1'b1`). (AXI read errors set `abort_i` inside `openbpu4_l2_cache` before response delivery, so normal-execution replies carry `err == 1'b0`.)
     - Decrement the owner's remaining-response counter (`setup_rsp_rem_q` if `OWNER_SETUP`, `slot_rsp_rem_q[0]` if `OWNER_SLOT0`, `slot_rsp_rem_q[1]` if `OWNER_SLOT1`).
     - Clear `tag_busy_q[rsp_tag] <= 1'b0`. Because pre-edge `tag_busy_q[rsp_tag]` remains `1` throughout `e_rsp`, `rsp_tag` is **first re-allocatable on `e_rsp + 1`** (staging on `e_rsp + 1` to assert `idx_rd_req.valid` on `e_rsp + 2`).

3. **Registered readiness and slot release (`e_rsp_last + 1` and `e + 1`):**
   - **`setup_ready_o`:** Asserts (`setup_ready_q <= 1'b1`) only after all Setup lines have **both** transferred (`!setup_req_active_q`, or `setup_req_active_q` has completed all `idx_rd_req.fire` beats) and returned (`setup_rsp_rem_q == 7'd1` on an `OWNER_SETUP` `idx_rd_rsp.fire` at `e_rsp_last`), becoming visible high to `openbpu4_idx_ctrl` on **`e_rsp_last + 1`**.
   - **`slot_ready_o[s]`:** Asserts (`slot_ready_q[s] <= 1'b1`) only after all `17` (or `16` in `E14`) lines of `slot s` have **both** transferred (`!slot_fetching_q[s]`) and returned (`slot_rsp_rem_q[s] == 5'd1` on an `OWNER_SLOT{s}` `idx_rd_rsp.fire` at `e_rsp_last`), becoming visible high on **`e_rsp_last + 1`**.
   - **`slot_release_i[s]`:** When `openbpu4_idx_reduce` pulses `slot_release_i[s]` on `grp_exec_done` at edge `e`, `openbpu4_idx_fetch` synchronously clears `slot_busy_q[s] <= 1'b0` and `slot_ready_q[s] <= 1'b0`, making `slot_busy_o[s] == 0` and opening `grp_fetch_req.ready` for `slot s` starting on **`e + 1`**.

<a id="operand-sram"></a>

### `106 × 512`-bit `1R1W` Operand SRAM, U250 BRAM mapping, and disjointness proof

#### 1. Operand SRAM word map and intra-word packing (`106 × 64 B = 6,784 B`)

| SRAM words | Count | Region | Payload & owner | Word index formula | Intra-word `512`-bit packing (little-endian) |
| --- | ---: | --- | --- | --- | --- |
| `0..63` | `64` | `QVAL` (`SETUP`) | Up to `64` Q vectors (`32` MSA rows or `64` CSA heads, `z = 0, 1`) | `8*floor(v/8) + 4*z + floor((v mod 8)/2)` | Even `v` (`v[0] == 0`) in `[255:0]`, odd `v` (`v[0] == 1`) in `[511:256]`; within each `256b` half, byte `b = 0..31` holds E2M1 pair `(2b, 2b+1)` (even feature in `[8*b +: 4]`, odd in `[8*b+4 +: 4]`). |
| `64..67` | `4` | `QSCALE` (`SETUP`) | Up to `64 × 4` `UE8M0` Q scales (`MSA` / `CSA`) | `64 + floor(v/16)` | Vector `r = v mod 16` (`0..15`) occupies `[32*r +: 32]` (`[32*r + 8*g +: 8]` for 32-feature block `g = 0..3`). |
| `68..71` | `4` | `WEIGHT` (`SETUP`) | `64` FP32 head weights (`CSA` mode `1` only) | `68 + floor(v/16)` | Head `r = v mod 16` (`0..15`) occupies `[32*r +: 32]` (IEEE binary32). |
| `72..88` | `17` | `SLOT0` (`SLOT0`) | Group Key slot `0` (`16` Keys `t = 0..15`, `z = 0, 1` + `16` scale words) | `kval`: `72 + 8*z + floor(t/2)` (`72..87`); `kscale`: `88` | `kval`: even `t` (`t[0] == 0`) in `[255:0]`, odd `t` (`t[0] == 1`) in `[511:256]`; `kscale` (`88`): Key `t` scales in `[32*t +: 32]`. |
| `89..105` | `17` | `SLOT1` (`SLOT1`) | Group Key slot `1` (`16` Keys `t = 0..15`, `z = 0, 1` + `16` scale words) | `kval`: `89 + 8*z + floor(t/2)` (`89..104`); `kscale`: `105` | `kval`: even `t` (`t[0] == 0`) in `[255:0]`, odd `t` (`t[0] == 1`) in `[511:256]`; `kscale` (`105`): Key `t` scales in `[32*t +: 32]`. |

- **Synchronous `1R1W` read/write timing:** A read sampled on rising edge `a` (`op_sram_rd_en_i`, `op_sram_rd_addr_i`) drives `op_sram_rd_data_o` on **`a + 1`** (feeding `openbpu4_idx_issue` latches at `a + 1` and dot offers at `a + 2`). An L2 return write (`l2_sram_wr_en` at `e_rsp`) commits to the array on `e_rsp` and is readable beginning on **`e_rsp + 1`**.

#### 2. U250 Simple Dual-Port (SDP) Block RAM mapping

Per [U250 BRAM planning](../verification.md#2-u250-implementation-prediction) (AMD UG573 SDP mode, ECC off), `106 × 512` bits fits within depth `512` using **`7 RAMB36E2` (`512 × 72`) + `1 RAMB18E2` (`512 × 36`)**:
- `7 × 72 + 1 × 36 = 540` SDP data bits (`>= 512` bits required; `28` spare bits tied `0` on write and ignored on read), equal to **`7.5` `RAMB36` equivalents** (`8` whole `RAMB36` sites if the `RAMB18E2` is unshared).
- Pairing that `1 × RAMB18E2` with `openbpu4_idx_select`'s `512 × 32` (`1 × RAMB18E2`) Rank SRAM into one shared `RAMB36` tile alongside Winner SRAM (`512 × 64` = `1 × RAMB36E2`) yields **`9.0` whole `RAMB36` sites/core** (`18` sites across `OpenBPU4FPGAConfig`), while retaining `9.5` equivalents as the conservative unshared bound.

#### 3. Strict `read_addr != write_addr` disjointness proof

Because SDP BRAM forbids simultaneous read and write to the same word address, `openbpu4_idx_fetch` and `openbpu4_idx_issue` enforce **strict structural region disjointness** across three mutually exclusive word intervals: `Q = [0:71]`, `S0 = [72:88]`, and `S1 = [89:105]`.

1. **Writer precondition (`l2_sram_wr_en` on rising edge `e_rsp`):**
   - `l2_sram_wr_addr in [0:71]` only if `tag_owner_q[rsp_tag] == OWNER_SETUP`, which can hold only while `setup_rsp_rem_q >= 1` after `job_init_valid` cleared `setup_ready_o <= 1'b0`. Since `setup_ready_o` rises no earlier than `e_rsp_last + 1`, every write to `[0:71]` satisfies **`!setup_ready_o`** on `e_rsp`.
   - `l2_sram_wr_addr in [72:88]` (`slot 0`) only if `tag_owner_q[rsp_tag] == OWNER_SLOT0`, which holds only while `slot_busy_o[0] == 1'b1` and `slot_rsp_rem_q[0] >= 1` prior to `e_rsp_last(0) + 1`, so every write to `[72:88]` satisfies **`slot_busy_o[0] && !slot_ready_o[0]`** on `e_rsp`.
   - Symmetrically, every write to `[89:105]` (`slot 1`) satisfies **`slot_busy_o[1] && !slot_ready_o[1]`** on `e_rsp`.
2. **Reader precondition (`op_sram_rd_en_i` on rising edge `a`):**
   - `openbpu4_idx_issue` reads `[0:71]` only when **`setup_ready_o == 1'b1`** (never while setup is in progress or between `job_init_valid` and `e_rsp_last + 1`).
   - `openbpu4_idx_issue` reads `[72:88]` only when **`slot_ready_o[0] == 1'b1`** (strictly before `slot_release_i[0]` clears `slot_ready_o[0]` and `slot_busy_o[0]`).
   - `openbpu4_idx_issue` reads `[89:105]` only when **`slot_ready_o[1] == 1'b1`** (strictly before `slot_release_i[1]`).
3. **Unconditional disjointness:** No edge `e` can satisfy both `setup_ready_o == 0` and `setup_ready_o == 1` (excluding `[0:71]` collisions), nor `slot_ready_o[s] == 0` and `slot_ready_o[s] == 1` (excluding `[72:88]` and `[89:105]` collisions). Meanwhile, simultaneous reads from `Q` (`0..71`) or ready `slot 0` (`72..88`) alongside L2 refill writes into `slot 1` (`89..105`) (and vice versa on alternating groups) hit statically disjoint address intervals. Furthermore, `slot_release_i[s]` on `e` frees `slot s` for re-allocation no earlier than `e + 1`, strictly after all `idx_issue` reads of `slot s` have ended. Therefore **`op_sram_rd_en_i && l2_sram_wr_en |-> (op_sram_rd_addr_i != l2_sram_wr_addr)`** holds unconditionally on every clock edge without read/write stall muxes.

### Reset, drain, and SVA rules

- **`fetch_drained_o` definition:** Purely registered level asserted when:
  ```text
  fetch_drained_o = !setup_req_active_q && !req_valid_q && (tag_busy_q == 4'b0000) && (slot_busy_q == 2'b00)
  ```
  (Which guarantees `slot_fetching_q == 2'b00`, `slot_ready_q == 2'b00`, `setup_rsp_rem_q == 7'd0`, and `slot_rsp_rem_q[1:0] == '{0, 0}` under normal operation.)
- **`!rst_n` vs `cta_clear`:**
  - **`!rst_n`** (including core local reset asserted on cluster abort) synchronously clears all cursor state (`setup_req_active_q`, `setup_phase_q`, `setup_idx_q`, `setup_rsp_rem_q`, `setup_ready_q`), both Key slots (`slot_busy_q`, `slot_ready_q`, `slot_fetching_q`, `slot_req_idx_q`, `slot_rsp_rem_q`, `slot_group_q`), `req_valid_q` / `req_*_q`, `tag_busy_q` / `tag_dest_word_q` / `tag_owner_q`, `job_cfg_q`, `slot_rr_q`, and all `idx_fetch_perf_o` counters (`0`), leaving the `106 × 512`-bit Operand SRAM payload unreset. Drives `idx_rd_rsp.ready = 1'b0` whenever `!rst_n`.
  - **`cta_clear`** requires `fetch_drained_o == 1'b1` and synchronously clears `setup_ready_q`, `slot_ready_q`, `slot_busy_q`, `slot_fetching_q`, `setup_req_active_q`, `req_valid_q`, `tag_busy_q`, and `job_cfg_q` (cleaning up any unconsumed job/setup state), and clears `idx_fetch_perf_o` after the cluster samples the CTA. The cluster retains cumulative totals. Operand SRAM payload stays unreset.
- **Simulation assertions (SVA, active when `rst_n == 1'b1`):**
  1. `idx_rd_req.valid |-> (idx_rd_req.burst_tag < 3'd4) && tag_busy_q[idx_rd_req.burst_tag[1:0]]`.
  2. `idx_rd_req.valid && !idx_rd_req.ready |=> idx_rd_req.valid && $stable({idx_rd_req_line_addr, idx_rd_req_burst_tag})` unless local reset cancels the offer. Each active cursor holds while its own request does not fire. Exclude cursor initialization on `job_init_valid` or `grp_fetch_req.fire` and teardown on `cta_clear`.
  3. `idx_rd_rsp.fire |-> (idx_rd_rsp.burst_tag < 3'd4) && tag_busy_q[idx_rd_rsp.burst_tag[1:0]] && (tag_dest_word_q[idx_rd_rsp.burst_tag[1:0]] < 7'd106) && !idx_rd_rsp.err`.
  4. **No tag bypass on `e_rsp`:** `idx_rd_rsp.fire |-> !(tag_alloc_en && (tag_alloc_id == idx_rd_rsp.burst_tag[1:0]))`, and `tag_busy_q[idx_rd_rsp.burst_tag[1:0]]` is first observable as `1'b0` on `e_rsp + 1`.
  5. **SRAM bounds & strict `1R1W` disjointness:** `op_sram_rd_en_i |-> (op_sram_rd_addr_i < 7'd106)`, `l2_sram_wr_en |-> (l2_sram_wr_addr < 7'd106)`, and `op_sram_rd_en_i && l2_sram_wr_en |-> (op_sram_rd_addr_i != l2_sram_wr_addr)`.
  6. **Region ownership:** `l2_sram_wr_en && (l2_sram_wr_addr <= 7'd71) |-> !setup_ready_o`; `l2_sram_wr_en && (l2_sram_wr_addr inside {[72:88]}) |-> (slot_busy_o[0] && !slot_ready_o[0])`; `l2_sram_wr_en && (l2_sram_wr_addr inside {[89:105]}) |-> (slot_busy_o[1] && !slot_ready_o[1])`; `op_sram_rd_en_i && (op_sram_rd_addr_i <= 7'd71) |-> setup_ready_o`; `op_sram_rd_en_i && (op_sram_rd_addr_i inside {[72:88]}) |-> slot_ready_o[0]`; `op_sram_rd_en_i && (op_sram_rd_addr_i inside {[89:105]}) |-> slot_ready_o[1]`.
  7. **Admission, release, and drain:** `job_init_valid |-> fetch_drained_o && (job_cfg.mode inside {2'd0, 2'd1, 2'd2})`; `grp_fetch_req.fire |-> !slot_busy_o[grp_fetch_req.slot] && (grp_fetch_req.live inside {[5'd1:5'd16]})`; `slot_release_i[s] |-> slot_busy_o[s] && slot_ready_o[s]` and `slot_release_i[s] |=> !slot_busy_o[s] && !slot_ready_o[s]`; `cta_clear |-> fetch_drained_o && !op_sram_rd_en_i`.

## Submodules

None. `openbpu4_idx_fetch` directly encapsulates its Setup and Key plane cursors, `4`-entry burst tag table, `106 × 512`-bit `1R1W` Operand SRAM (`7 RAMB36E2 + 1 RAMB18E2`), and performance counters.
