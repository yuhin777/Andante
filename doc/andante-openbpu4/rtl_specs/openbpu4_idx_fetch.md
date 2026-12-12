# openbpu4_idx_fetch

## Revision 2

Use the [two half-plane arrays](../../openbpu4/sparse-attention.md#prepared-index-data). Keep the existing four-tag L2 handshake, registered read return, slot ownership and disjoint 106 × 512-bit 1R1W store. The external five-plane cursors below are specific to revision 1. For `G=0` create no request. Otherwise issue one ascending sequence of 64 B lines per array with setup before key groups.

| Source line relative to base | Destination word |
| --- | --- |
| Q block `b < H/16`, `18b + 8z + a` for half z and pair a=0..7 | `16b + 8*(a//4) + 4*z + a%4` |
| Q scale, weight at `18b+16, 18b+17` | `64+b, 68+b` |
| K group g, `17g + j` for j=0..16 | `72 + 17*(g%2) + j` |

Keep the issue-side word order grouped by **eight** heads. For head 8 in block zero, source low line 4 goes to word 8 and high line 12 goes to word 12. At H=32 leave words 32..63, 66..67 and 70..71 unread. The last key group at V=524,288 is 32,767. Widen g before calculating its 17-line offset or use a 58-bit line cursor. Never truncate to a 16-bit product.

Reserve the exact word and owner for each offered tag, hold through request transfer, then permit only one matching reply write. Reuse a tag and read the word no sooner than the following edge. A stalled offer cannot advance the cursor. Count 36 or 72 setup writes, then 17 writes per group, including a short tail. A group slot cannot be overwritten until the last consumer releases it. Setup cannot overlap a live scan. Keep accepting returning lines during selector backpressure. Record no numeric faults until a live operand is consumed.

## Revision 1 implementation

The rest of this file describes the [existing CSA build](../revision-1.md). Its fixed fields, capacities, timing and assertions apply to revision 1. For revision 2 use the changes above and only the explicitly retained mechanisms below.

### Description

Each enabled core uses this four-tag read client and a 106 × 512-bit synchronous 1R1W Operand SRAM. Setup loads Q values, scales and head weights. During execution one Key slot serves [issue](openbpu4_idx_issue.md#issue-ports) while the other refills. The address and tag rules are identical for Sim (`DOT_P = 4`) and FPGA (`DOT_P = 2`). Both ports can move one 64 B word per edge. Sustained service depends on [Cluster L2](openbpu4_idx_top.md#enable-idx-delta) and the [tag lifetime](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#service).

<a id="fetch-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples cursors, `4`-tag table, `req_valid_q`, ready/busy state, Operand SRAM, and counters. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset (also asserted by core local abort); clears all control, tags, ownership, and counters. |
| `cta_active_i` | Input | 1 bit | [Top](openbpu4_idx_top.md#storage-and-counters) | Gate local CTA counting only. |
| `cta_clear` | Input | 1 bit | Router | Synchronous close pulse after drain. Clear ownership, readiness and CTA counters, preserving SRAM payloads. |
| `job_init_valid` | Input | `1` bit | `openbpu4_idx_ctrl` | `1`-cycle pulse on job admission; latches `job_cfg`, clears `setup_ready_o`/`slot_*`, and starts Setup cursor iff `job_cfg.live_keys_j > 0` (`0` L2 reads when `live_keys_j == 0`). |
| `job_cfg` | Input | [idx_job_cfg_t](openbpu4_idx_ctrl.md#ctrl-types) (`326` bits) | `openbpu4_idx_ctrl` | Sampled on `job_init_valid`; supplies `total_groups`, `live_keys_j`, and `5 × 58`-bit DDR line bases. |
| `grp_fetch_req` | Input payload and valid, output ready | [idx_grp_req_t](#fetch-types) (22 bits) | Controller | Sample on fire. Readiness requires a free target slot and completed setup on an enabled edge. |
| `setup_ready_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Registered level; asserts at `e_rsp_last + 1` once all Setup lines have transferred and returned. |
| `slot_ready_o` | Output | `2` bits (`[1:0]`) | `openbpu4_idx_ctrl` | Registered levels per Key slot `0..1`; bit `s` asserts at `e_rsp_last + 1` once all lines of `slot s` have returned and clears on `slot_release_i[s]`. |
| `slot_busy_o` | Output | `2` bits (`[1:0]`) | `openbpu4_idx_ctrl` | Registered levels per Key slot `0..1`; bit `s` sets on `grp_fetch_req.fire` (`slot == s`) and clears on `slot_release_i[s]` (`e + 1` available). |
| `fetch_drained_o` | Output | `1` bit | `openbpu4_idx_ctrl` | Level asserted when Setup cursor, held L2 offer, all `4` L2 tags, and both Key slots are idle. |
| `slot_release_i` | Input | `2` bits (`[1:0]`) | `openbpu4_idx_reduce` | `1`-cycle pulse (`slot_release_i[s]`) on `grp_exec_done` (edge `e`), releasing `slot s` for re-allocation on `e + 1`. |
| `op_sram_rd_en_i` | Input | `1` bit | `openbpu4_idx_issue` | Unconditional `1R1W` read enable sampled on rising edge `a` (always granted; reader owns ready region only). |
| `op_sram_rd_addr_i` | Input | `7` bits (`0..105`) | `openbpu4_idx_issue` | Operand SRAM read word index sampled alongside `op_sram_rd_en_i` on edge `a`. |
| `op_sram_rd_data_o` | Output | `512` bits | `openbpu4_idx_issue` | Registered synchronous read output valid on rising edge **`a + 1`** for a read granted on edge `a`. |
| `idx_rd_req` | Output payload and valid, input ready | [idx_l2_rd_req_t](#fetch-types) (61 bits) | [Cluster L2](openbpu4_idx_top.md#enable-idx-delta) | Transfer the registered line and reserved tag on fire. |
| `idx_rd_rsp` | Input payload and valid, output ready | [idx_l2_rd_rsp_t](#fetch-types) (516 bits) | [Cluster L2](openbpu4_idx_top.md#enable-idx-delta) | Always ready on enabled edges. Write the pre-reserved destination on fire. |
| `idx_fetch_perf_o` | Output | [idx_fetch_perf_t](#fetch-types) (`320` bits) | `openbpu4_idx_top` | Five 64-bit CTA counters sampled before `cta_clear`. |
| `fetch_stall_mask_o` | Output | `2` bits | `openbpu4_idx_top` | Same-edge `{no_tag, l2_wait}` for demand-stall attribution. |
| `key_rsp_o` | Output | `1` bit | `openbpu4_idx_top` | Pulse on `idx_rd_rsp.fire` with a pre-edge tag owner of `SLOT0` or `SLOT1`. Excludes all Setup replies. |

```mermaid
flowchart LR
    INIT["job_init_valid + job_cfg (326b)"] --> SCUR["Setup Cursor (qval, qscale, weight)"]
    GREQ["grp_fetch_req (22b)"] --> GCUR["Key cursor (slot 0 or 1)"]
    SCUR & GCUR -->|"One active cursor"| ARB["Lowest free tag from pre-edge state"]
    ARB -->|"Pre-reserve tag and 7b dest_word"| REGO["Registered Offer (req_valid_q, line_addr, burst_tag 0..3)"]
    REGO -->|"idx_rd_req.fire advances cursor"| L2REQ["idx_rd_req (61b) to Cluster L2"]
    L2RSP["idx_rd_rsp (516b, ready=1)"] -->|"Tag-indexed write at e_rsp"| SRAM["106 x 512b 1R1W Operand SRAM (7 RAMB36E2 + 1 RAMB18E2)"]
    L2RSP -->|"Clear tag_busy_q[tag] at e_rsp, update rem_cnt"| STAT["setup_ready_o and slot_ready_o[1:0] at e_rsp_last+1"]
    REL["slot_release_i[1:0] on grp_exec_done (e)"] -->|"Clear slot_busy_o/ready_o for e+1"| GCUR
    RDPORT["op_sram_rd_en_i + op_sram_rd_addr_i[6:0] (edge a)"] --> SRAM
    SRAM -->|"op_sram_rd_data_o (edge a+1)"| ISSUE["openbpu4_idx_issue"]
```

### Functionality

Pass `DOT_P` (4 for Sim and 2 for FPGA) from the parent. Use local constants `NUM_TAGS = 4`, `SRAM_WORDS = 106`, `WORD_BITS = 512`. Clocking, active-low synchronous reset `rst_n`, high-to-low struct packing, and `fire = valid && ready` handshakes follow [common protocol](../../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol).

<a id="fetch-types"></a>

### Packed interface and configuration types

All packed interface structures order fields high-to-low (`MSB..LSB`):

| Type | Fields (high to low) | Bit counts | Total bits | Owner / peer |
| --- | --- | --- | ---: | --- |
| `idx_job_cfg_t` | `total_groups`, `live_keys_j`, `qval_line`, `qscale_line`, `weight_line`, `kval_line`, `kscale_line` | `16`, `20`, `58`, `58`, `58`, `58`, `58` | `326` | `openbpu4_idx_ctrl` -> `openbpu4_idx_fetch` |
| `idx_grp_req_t` | `group` (0 through `total_groups - 1`, at most 8,191), `slot` (group parity), `live` (1 through 16) | 16, 1, 5 | 22 | Controller to fetch |
| `idx_l2_rd_req_t` | `line_addr` (`paddr[63:6]`), `burst_tag` (`{1'b0, tag[1:0]}`, `0..3`) | `58`, `3` | `61` | `openbpu4_idx_fetch` -> `openbpu4_l2_cache` |
| `idx_l2_rd_rsp_t` | `burst_tag` (`0..3`), `data` (`64 B` line), `err` (`AXI` error flag) | `3`, `512`, `1` | `516` | `openbpu4_l2_cache` -> `openbpu4_idx_fetch` |
| `idx_fetch_perf_t` | `l2_rd_req_bytes`, `l2_rd_rsp_bytes`, `stall_tag_busy_cycles`, `stall_l2_req_cycles`, `stall_miss_wait_cycles` | `64`, `64`, `64`, `64`, `64` | `320` | `openbpu4_idx_fetch` -> `openbpu4_idx_top` |

Let `run = rst_n && !cta_clear`. On each `run && cta_active_i` edge add 64 to the matching byte counter for each request or response fire, independently. Count raw stalls for a pending cursor with no staged offer and all four tags busy, a staged request without a grant, and at least one transferred tag awaiting reply with no reply transferring this edge, respectively. Use pre-edge owners. Exclude a staged offer from the transferred set. On every `run` edge, even between CTAs, expose the first stall condition as `no_tag` and the OR of the other two as `l2_wait`. [Top](openbpu4_idx_top.md#storage-and-counters) sees the transfers and `key_rsp_o` directly and qualifies stalls with demand. Reset and close suppress all events.

- **Job configuration consistency (`idx_job_cfg_t`):** `openbpu4_idx_ctrl` pulses `job_init_valid` on every admission (`idx_start_valid`); `openbpu4_idx_fetch` registers `job_cfg` on `job_init_valid` and activates the Setup cursor **only** when `job_cfg.live_keys_j > 20'd0` (remaining idle and drained with zero L2 requests when `live_keys_j == 20'd0`). For every nonempty CSA job (`U = 64` heads), the Setup cursor loads all `72` lines (`64` `qval` + `4` `qscale` + `4` `weight`) as listed below.

<a id="plane-cursors"></a>

### Ordered setup and per-group plane cursors

#### 1. Ordered Setup sequence (`job_init_valid` when `live_keys_j > 0`)

On `job_init_valid`, `openbpu4_idx_fetch` clears `setup_ready_q <= 1'b0` (and `slot_*`), registers `job_cfg`, and activates the Setup cursor (`phase_q <= QVAL`, `offset_q <= 7'd0`, `remaining_q <= 7'd72`) **only** when `job_cfg.live_keys_j > 20'd0`; when `job_cfg.live_keys_j == 20'd0`, `phase_q <= IDLE` and `remaining_q <= 7'd0`, leaving `openbpu4_idx_fetch` idle and drained with zero L2 requests. When active, the Setup cursor steps monotonically through three consecutive phases in increasing `64 B` L2 line order:

| Order | Plane | Line count | L2 `line_addr` (`k = 0 .. N-1`) | Operand SRAM destination word (`0..71`) | Physical layout formula ([planes](../revision-1.md#planes)) |
| ---: | --- | ---: | --- | --- | --- |
| `1` | `qval` | `64` | `qval_line + 58'(k)` | `k` (`0..63`) | `8*floor(v/8) + 4*z + floor((v mod 8)/2)` (`Q(v,z) / 64`) |
| `2` | `qscale` | `4` | `qscale_line + 58'(k)` | `64 + k` (`64..67`) | `64 + floor(v/16)` (`scale(v, 0..127) / 64`) |
| `3` | `weight` | `4` | `weight_line + 58'(k)` | `68 + k` (`68..71`) | `68 + floor(v/16)` (`weight(v) / 64`) |

- **Phase transitions on `idx_rd_req.fire`:**
  - From `QVAL`: when `offset_q == 7'd63` fires, advance to `QSCALE` (`offset_d <= 7'd0`).
  - From `QSCALE`: when `offset_q == 7'd3` fires, advance to `WEIGHT` (`offset_d <= 7'd0`).
  - From `WEIGHT`: when `offset_q == 7'd3` fires, return to `IDLE`.

#### 2. Per-group Key sequence (`grp_fetch_req.fire` for `{group:16, slot:1, live:5}`)

Drive `grp_fetch_req.ready = run && !job_init_valid && setup_ready_o && !slot_busy_o[grp_fetch_req.slot]`. Allocate slot `s` on fire. Set its busy and fetching bits, clear its ready bit, save `group`, set `offset_q` (`line_idx`) to zero and initialize `slot_rsp_rem_q[s]` to `17`. A release on this edge cannot make the slot ready for allocation. The [controller](openbpu4_idx_ctrl.md#job-fsm) supplies the slot and group from registered state and only requests group 0 after setup or the successor of a starting group.

The per-group cursor walks `line_idx` (`0..16`) in ascending order. Increment it only on a transfer from slot `s`. On transfer of line index `16`, transition `phase_d <= IDLE` and keep `offset_d = 7'd16` until reallocation. The slot remains busy until group retirement.

| `line_idx` | Plane & half | L2 `line_addr` (`58` bits) | Slot-local word | Absolute Operand SRAM word |
| --- | --- | --- | ---: | --- |
| `0..7` | `kval`, `z = 0`, `a = line_idx[2:0]` (`0..7`) | `kval_line + {38'd0, group[15:1], 1'b0, group[0], a[2:0]}` | `a` (`0..7`) | `72 + 17*slot + a` (`72..79` / `89..96`) |
| `8..15` | `kval`, `z = 1`, `a = line_idx[2:0]` (`0..7`) | `kval_line + {38'd0, group[15:1], 1'b1, group[0], a[2:0]}` | `8 + a` (`8..15`) | `72 + 17*slot + 8 + a` (`80..87` / `97..104`) |
| `16` | `kscale` | `kscale_line + {42'd0, group}` | `16` | `72 + 17*slot + 16` (`88` / `105`) |

- **Derivation of the exact `58`-bit `kval` line offset:** From [planes](../revision-1.md#planes), `K(u, z) = 2048*floor(u/32) + 1024*z + 32*(u mod 32)` bytes. Substituting `u = 16*group` gives `floor(16*group/32) = group[15:1]` and `(16*group) mod 32 = 16*group[0]`:
  ```text
  byte_offset(group, z, a) = K(16*group, z) + 64*a
                           = 2048*group[15:1] + 1024*z + 512*group[0] + 64*a
  line_offset(group, z, a) = byte_offset(group, z, a) >> 6
                           = 32*group[15:1] + 16*z + 8*group[0] + a[2:0]
                           = {38'd0, group[15:1], z, group[0], a[2:0]}   (20b offset zero-extended to 58b)
  ```
- **Token 17 verification check:** Token `u = 17` is local Key `t = 1` of Group `1` (`group = 16'd1`, `group[15:1] = 15'd0`, `group[0] = 1'b1`). For its high half (`z = 1'b1`), `a = floor(1/2) = 3'd0`, yielding `line_offset = {38'd0, 15'd0, 1'b1, 1'b1, 3'd0} = 58'd24` (byte `1536`; `t = 1` occupies the upper `32 B`, bytes `1568..1599`, of line `24`). In Group `1` assigned to `slot = 1`, this lands at slot-local Key word `8` (`8*z + a = 8`), i.e., absolute Operand SRAM word `72 + 17*1 + 8 = 97`, with its `kscale` bytes `[63:32]` (`4..7`) in `kscale_line + 1` at absolute SRAM word `105`.
- **Short final groups (`live < 16`):** Even when `1 <= live <= 15`, `openbpu4_idx_fetch` issues all `17` lines so aligned `64 B` transfers never split or require partial tracking; `openbpu4_idx_issue` masks inactive tail lanes using `live`.

#### 3. Strict cursor advance on `idx_rd_req.fire`

The controller waits for all Setup replies before requesting group 0. It requests another group only when the current slot is fully populated and the previous slot is free. Consequently at most one of `setup_req_active_q`, `slot_fetching_q[0]` and `slot_fetching_q[1]` is high. Their offsets can share a single cursor. The destination slot remains owned independently of the cursor.

The cursor points at the next untransferred line. Advance it only on `idx_rd_req.fire`. A stalled offer holds the cursor, tag, owner, destination and address stable. A reply for another tag can still transfer. On initialization at `i` (`job_init_valid` for a nonempty job or `grp_fetch_req.fire`), the new cursor becomes visible at `i + 1`. With a free tag stage the first offer then, so the earliest transfer is `i + 2`.

<a id="l2-tag-alloc"></a>

### Four-tag L2 read client and completion accounting

`openbpu4_idx_fetch` maintains a `4`-entry outstanding tag table (`tag = 0..3`):

| Tag table state (`t = 0..3`) | Width | Semantics |
| --- | ---: | --- |
| `tag_busy_q[3:0]` | `4 × 1` | `1` while tag `t` is reserved for a staged/held offer or awaiting `idx_rd_rsp.fire`. |
| `tag_dest_word_q[3:0]` | `4 × 7` | Pre-reserved Operand SRAM word address (`0..105`) written when tag `t` returns. |
| `tag_owner_q[3:0]` | `4 × 2` | Phase/slot owner `{2'd0: SETUP, 2'd1: SLOT0, 2'd2: SLOT1}` for remaining-response accounting. |

1. **Offer.** Drive `idx_rd_req.valid = run && req_valid_q`. When the register is empty, or its current request fires, select the next untransferred line. On fire use the advanced cursor, including a phase change. If a line remains and there is a pre-edge free tag, take the lowest numbered one. Set its busy bit, owner and destination and stage the line and zero-extended tag. Otherwise clear `req_valid_q`. Never reload a stalled offer. This permits consecutive transfers when space is available.

2. **Reply.** Drive `idx_rd_rsp.ready = run` independently of offers, issue and selector progress. A hit can return as early as the edge following its request. Miss and coalesced returns can arrive out of issue order. A transferred tag is busy and distinct from the pre-edge staged tag if there is one. Derive this set by masking out `req_tag_q` when `req_valid_q` is high. A busy bit by itself is insufficient to authorize a reply.

   On `idx_rd_rsp.fire` require `burst_tag[2] == 0`, a transferred tag and `err == 0`. Use the pre-edge mapping to write the whole word, decrement exactly its owner's remaining count and clear the busy bit. Pulse `key_rsp_o` only for Key owners. Apply a simultaneous allocation of another free tag in the same state update. A response on `e_rsp` frees its tag for staging at `e_rsp + 1` and another transfer at `e_rsp + 2` at the earliest. If all tags were busy on a request fire, a simultaneous reply cannot refill the request register on that edge.

   For example, four primary lookups spaced four edges apart at 0, 4, 8 and 12 with replies ten edges later allow tag 0 to be staged on 12 for a fifth lookup at 16. The [reference service trace](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#service) assumes this spacing. It gives no guarantee under arbitrary AXI stalls. An AXI error is reported by L2 to the cluster. Cluster abort cancels local traffic on the detection edge, including an unrelated due reply. Failed data never reaches Operand SRAM.

3. **Registered readiness and slot release (`e_rsp_last + 1` and `e + 1`):**
   - **`setup_ready_o`:** Asserts (`setup_ready_q <= 1'b1`) only after all `72` Setup lines have **both** transferred and returned (`remaining_q == 7'd1` on a `SETUP` `idx_rd_rsp.fire` at `e_rsp_last`), becoming visible high to `openbpu4_idx_ctrl` on **`e_rsp_last + 1`**.
   - **`slot_ready_o[s]`:** Asserts (`slot_ready_q[s] <= 1'b1`) only after all `17` lines of `slot s` have **both** transferred and returned (`remaining_q == 7'd1` on a `SLOT{s}` `idx_rd_rsp.fire` at `e_rsp_last`), becoming visible high on **`e_rsp_last + 1`**.
   - **`slot_release_i[s]`:** When `openbpu4_idx_reduce` pulses `slot_release_i[s]` on `grp_exec_done` at edge `e`, `openbpu4_idx_fetch` synchronously clears `slot_busy_q[s] <= 1'b0` and `slot_ready_q[s] <= 1'b0`, making `slot_busy_o[s] == 0` and opening `grp_fetch_req.ready` for `slot s` starting on **`e + 1`**.

<a id="operand-sram"></a>

### `106 × 512`-bit `1R1W` Operand SRAM, U250 BRAM mapping, and disjointness proof

#### 1. Operand SRAM word map and intra-word packing (`106 × 64 B = 6,784 B`)

| SRAM words | Count | Region | Payload & owner | Word index formula | Intra-word `512`-bit packing (little-endian) |
| --- | ---: | --- | --- | --- | --- |
| `0..63` | `64` | `QVAL` (`SETUP`) | `64` CSA heads (`v = 0..63`, `z = 0, 1`) | `8*floor(v/8) + 4*z + floor((v mod 8)/2)` | Even `v` (`v[0] == 0`) in `[255:0]`, odd `v` (`v[0] == 1`) in `[511:256]`; within each `256b` half, byte `b = 0..31` holds E2M1 pair `(2b, 2b+1)` (even feature in `[8*b +: 4]`, odd in `[8*b+4 +: 4]`). |
| `64..67` | `4` | `QSCALE` (`SETUP`) | `64 × 4` `UE8M0` Q scales | `64 + floor(v/16)` | Vector `r = v mod 16` (`0..15`) occupies `[32*r +: 32]` (`[32*r + 8*g +: 8]` for 32-feature block `g = 0..3`). |
| `68..71` | `4` | `WEIGHT` (`SETUP`) | `64` FP32 head weights | `68 + floor(v/16)` | Head `r = v mod 16` (`0..15`) occupies `[32*r +: 32]` (IEEE binary32). |
| `72..88` | `17` | `SLOT0` (`SLOT0`) | Group Key slot `0` (`16` Keys `t = 0..15`, `z = 0, 1` + `16` scale words) | `kval`: `72 + 8*z + floor(t/2)` (`72..87`); `kscale`: `88` | `kval`: even `t` (`t[0] == 0`) in `[255:0]`, odd `t` (`t[0] == 1`) in `[511:256]`; `kscale` (`88`): Key `t` scales in `[32*t +: 32]`. |
| `89..105` | `17` | `SLOT1` (`SLOT1`) | Group Key slot `1` (`16` Keys `t = 0..15`, `z = 0, 1` + `16` scale words) | `kval`: `89 + 8*z + floor(t/2)` (`89..104`); `kscale`: `105` | `kval`: even `t` (`t[0] == 0`) in `[255:0]`, odd `t` (`t[0] == 1`) in `[511:256]`; `kscale` (`105`): Key `t` scales in `[32*t +: 32]`. |

- **Read timing.** A read sampled at `a` returns at `a + 1` for capture into the reserved issue latch, even if dot issue stalls. Its value is usable at `a + 2`. A reply write at `e_rsp` makes that word readable from `e_rsp + 1`. Issue owns the pending read metadata and includes it in `issue_drained_o`.

#### 2. U250 Simple Dual-Port (SDP) Block RAM mapping

This [implementation prediction](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/verification.md#2-u250-implementation-prediction) uses ECC-off SDP slices at depth 512. Seven RAMB36E2 slices at 72 bits and one RAMB18E2 at 36 bits give 540 bits. Tie 28 spare bits low on write and ignore them on read. This is 7.5 RAMB36 equivalents for Operand SRAM. Including the [selector](openbpu4_idx_select.md#winner-rank-sram) adds one RAMB36E2 and one RAMB18E2. The total is 9 equivalents per core, occupying 9 physical sites if the two halves share a site, or 10 if placed separately. Inferring eight full RAMB36E2 slices for Operand SRAM instead gives 9.5 equivalents per core. Placement and timing remain unverified.

#### 3. Strict `read_addr != write_addr` disjointness proof

Because SDP BRAM forbids simultaneous read and write to the same word address, `openbpu4_idx_fetch` and `openbpu4_idx_issue` enforce **strict structural region disjointness** across three mutually exclusive word intervals: `Q = [0:71]`, `S0 = [72:88]`, and `S1 = [89:105]`.

1. **Writer precondition (`l2_sram_wr_en` on rising edge `e_rsp`):**
   - `l2_sram_wr_addr in [0:71]` only if `tag_owner_q[rsp_tag] == SETUP`, which can hold only while `remaining_q >= 1` after `job_init_valid` cleared `setup_ready_o <= 1'b0`. Since `setup_ready_o` rises no earlier than `e_rsp_last + 1`, every write to `[0:71]` satisfies **`!setup_ready_o`** on `e_rsp`.
   - `l2_sram_wr_addr in [72:88]` (`slot 0`) only if `tag_owner_q[rsp_tag] == SLOT0`, which holds only while `slot_busy_o[0] == 1'b1` and `remaining_q >= 1` prior to `e_rsp_last(0) + 1`, so every write to `[72:88]` satisfies **`slot_busy_o[0] && !slot_ready_o[0]`** on `e_rsp`.
   - Symmetrically, every write to `[89:105]` (`slot 1`) satisfies **`slot_busy_o[1] && !slot_ready_o[1]`** on `e_rsp`.
2. **Reader precondition (`op_sram_rd_en_i` on rising edge `a`):**
   - `openbpu4_idx_issue` reads `[0:71]` only when **`setup_ready_o == 1'b1`** (never while setup is in progress or between `job_init_valid` and `e_rsp_last + 1`).
   - `openbpu4_idx_issue` reads `[72:88]` only when **`slot_ready_o[0] == 1'b1`** (strictly before `slot_release_i[0]` clears `slot_ready_o[0]` and `slot_busy_o[0]`).
   - `openbpu4_idx_issue` reads `[89:105]` only when **`slot_ready_o[1] == 1'b1`** (strictly before `slot_release_i[1]`).
3. **Unconditional disjointness:** No edge `e` can satisfy both `setup_ready_o == 0` and `setup_ready_o == 1` (excluding `[0:71]` collisions), nor `slot_ready_o[s] == 0` and `slot_ready_o[s] == 1` (excluding `[72:88]` and `[89:105]` collisions). Meanwhile, simultaneous reads from `Q` (`0..71`) or ready `slot 0` (`72..88`) alongside L2 refill writes into `slot 1` (`89..105`) (and vice versa on alternating groups) hit statically disjoint address intervals. Furthermore, `slot_release_i[s]` on `e` frees `slot s` for re-allocation no earlier than `e + 1`, strictly after all `idx_issue` reads of `slot s` have ended. Therefore **`op_sram_rd_en_i && l2_sram_wr_en |-> (op_sram_rd_addr_i != l2_sram_wr_addr)`** holds unconditionally on every clock edge without read/write stall muxes.

### Reset, drain, and SVA rules

- **`fetch_drained_o` definition:** Purely registered level asserted when:
  ```text
  fetch_drained_o = (phase_q == IDLE) && !req_valid_q && (tag_busy_q == 4'b0000) && (slot_busy_o == 2'b00)
  ```
  (Which guarantees `slot_ready_o == 2'b00` and `remaining_q == 7'd0` under normal operation.)
- **Reset and close.** On `!rst_n`, including same-edge cluster abort, cancel the offer and any due reply, drop group ready, suppress both SRAM enables and clear cursor, counts, tag validity, slot ownership and readiness. Apply the same control reset on `cta_clear` after drain. Preserve bulk SRAM and ignore invalid payloads. A new job requires drain and initializes its cursors and readiness without clearing CTA counters.
- **Abort recovery.** L2 discards local waiter and reply state while draining outstanding bus traffic. No cancelled request can return in a later launch. The cluster requires drain before restart, so the local tag does not need an epoch field. Local fetch drain by itself cannot certify cluster drain.
- **Assertions.** Cancel normal progress and stability checks on reset or close. Check action suppression on the cancellation edge. On enabled edges require the following properties.
  1. `idx_rd_req.valid |-> (idx_rd_req.burst_tag < 3'd4) && tag_busy_q[idx_rd_req.burst_tag[1:0]]`.
  2. `idx_rd_req.valid && !idx_rd_req.ready |=> idx_rd_req.valid && $stable({idx_rd_req_line_addr, idx_rd_req_burst_tag})` unless local reset cancels the offer. Each active cursor holds while its own request does not fire. Exclude cursor initialization on `job_init_valid` or `grp_fetch_req.fire` and teardown on `cta_clear`.
  3. Every response must match a previously transferred, unanswered tag in 0..3 with a destination below 106 and zero error. Assert that the held offer is excluded, including on its own fire. Compare each remaining count with its untransferred plus unanswered lines.
  4. **No tag bypass on `e_rsp`:** `idx_rd_rsp.fire |-> !(tag_alloc_en && (tag_alloc_id == idx_rd_rsp.burst_tag[1:0]))`, and `tag_busy_q[idx_rd_rsp.burst_tag[1:0]]` is first observable as `1'b0` on `e_rsp + 1`.
  5. **SRAM bounds & strict `1R1W` disjointness:** `op_sram_rd_en_i |-> (op_sram_rd_addr_i < 7'd106)`, `l2_sram_wr_en |-> (l2_sram_wr_addr < 7'd106)`, and `op_sram_rd_en_i && l2_sram_wr_en |-> (op_sram_rd_addr_i != l2_sram_wr_addr)`.
  6. **Region ownership:** `l2_sram_wr_en && (l2_sram_wr_addr <= 7'd71) |-> !setup_ready_o`; `l2_sram_wr_en && (l2_sram_wr_addr inside {[72:88]}) |-> (slot_busy_o[0] && !slot_ready_o[0])`; `l2_sram_wr_en && (l2_sram_wr_addr inside {[89:105]}) |-> (slot_busy_o[1] && !slot_ready_o[1])`; `op_sram_rd_en_i && (op_sram_rd_addr_i <= 7'd71) |-> setup_ready_o`; `op_sram_rd_en_i && (op_sram_rd_addr_i inside {[72:88]}) |-> slot_ready_o[0]`; `op_sram_rd_en_i && (op_sram_rd_addr_i inside {[89:105]}) |-> slot_ready_o[1]`.
  7. Check `job_init_valid |-> fetch_drained_o`, mutual exclusion of the three active cursors and the registered ready transition after the last reply. Require `grp_fetch_req.fire` to target a free slot with `live` in 1..16. Require `slot_release_i[s]` to target a busy, ready slot and observe both bits clear on the next edge. On `cta_clear` require fetch drain and no operand read.

### Submodules

None. `openbpu4_idx_fetch` directly encapsulates its Setup and Key plane cursors, `4`-entry burst tag table, `106 × 512`-bit `1R1W` Operand SRAM (`7 RAMB36E2 + 1 RAMB18E2`), and performance counters.
