# openbpu4_smem_fabric

## Description

Owns the core-private `64 KiB` (`32 banks × 512 words × 32 bits`) unified Banked Shared Memory (`SMEM`) mapped to `[0x0000_0000_0800_0000, 0x0000_0000_0801_0000)`, backed by one `32`-bank `1R1W` [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md). Serves one `1024-bit` (`128 B`) aligned full-line Tensor Core operand read port (`tc_smem_rd`), one `1024-bit` (`128 B`) aligned full-line DXA write port (`dxa_smem_wr`), and one `8`-lane RV64 `LSU` port (`sb`/`sh`/`sw`/`sd`, up to `64 B/cycle`). Arbitrates bank contention in strict priority order **`TC > DXA > LSU`**, supports concurrent `1R + 1W` operation across distinct rows (`128 B/cyc` read + `128 B/cyc` write), enforces same-word write-priority/read-deferral between `DXA_WR` and `LSU_RD` (`read_addr != write_addr`), replays bank-conflicting `LSU` lanes in ascending lane order (`0..7`), and exports `smem_lsu_wr_drained_o` for `FENCE.ASYNC.SMEM`. See [OpenBPU4 microarchitecture](../../proposal.md#banked-smem-and-memory-spaces).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Core clock / reset | Rising edge samples `blackwell_banked_sram`, replay state, output registers, and ACK pulses. |
| `rst_n` | Input | `1` bit | Core clock / reset | Active-low synchronous reset; clears replay masks, read-response/ACK valid bits, without resetting SRAM payload. |
| `tc_smem_rd_req` | Input | [tc_smem_rd_req_t](#smem-types) (`14` bits) | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#operand-writeback-buffers) | Transfer on `tc_smem_rd_req.fire`. Highest-priority aligned `128 B` line read (`{line:9, tag:5}`). |
| `tc_smem_rd_rsp` | Output | [tc_smem_rd_rsp_t](#smem-types) (`1,029` bits) | [TC MMA engine](../tensor_core/openbpu4_tc_mma_engine.md#operand-writeback-buffers) | Transfer on `tc_smem_rd_rsp.fire` (`g + 1`, `ready` tied `1`). Returns `{data:1024, tag:5}`. |
| `dxa_smem_wr_valid` | Input | `1` bit | [DXA engine](../dxa/openbpu4_dxa_engine.md#burst-assembly) | Requests aligned `128 B` full-line write across all `32` banks (priority `1`: `TC > DXA > LSU`). |
| `dxa_smem_wr_ready` | Output | `1` bit | [DXA engine](../dxa/openbpu4_dxa_engine.md#burst-assembly) | Grants all `32` banks together (`dxa_smem_wr.fire = dxa_smem_wr_valid && dxa_smem_wr_ready`). |
| `dxa_smem_wr_row` | Input | `9` bits | [DXA engine](../dxa/openbpu4_dxa_engine.md#burst-assembly) | Aligned `128 B` SMEM row `0..511` (`smem_offset[15:7]`), sampled on `dxa_smem_wr.fire`. |
| `dxa_smem_wr_data` | Input | `1,024` bits | [DXA engine](../dxa/openbpu4_dxa_engine.md#burst-assembly) | Assembled `128 B` line `{hi_64B, lo_64B}`, sampled on `dxa_smem_wr.fire`. |
| `dxa_smem_wr_tag` | Input | `2` bits | [DXA engine](../dxa/openbpu4_dxa_engine.md#burst-assembly) | Transfer table index `xfer_id` (`0..3`), sampled on `dxa_smem_wr.fire`. |
| `dxa_smem_wr_ack_valid` | Output | `1` bit | [DXA engine](../dxa/openbpu4_dxa_engine.md#complete-tx) | Registered `1`-cycle commit pulse at `g + 1` after `dxa_smem_wr.fire` commits to SRAM at `g`. |
| `dxa_smem_wr_ack_tag` | Output | `2` bits | [DXA engine](../dxa/openbpu4_dxa_engine.md#complete-tx) | Originating `xfer_id` (`0..3`) valid alongside `dxa_smem_wr_ack_valid`. |
| `lsu_smem_req` | Input | [lsu_smem_req_t](#smem-types) (`665` bits) | `openbpu4_simt_core` LSU | Transfer on `lsu_smem_req.fire`. Accepts coalesced/8-lane `sb`/`sh`/`sw`/`sd` SMEM access. |
| `lsu_smem_rsp` | Output | [lsu_smem_rsp_t](#smem-types) (`520` bits) | `openbpu4_simt_core` LSU | Transfer on `lsu_smem_rsp.fire`. Delivers read lane words (`1` cycle on non-conflicting/broadcast loads). |
| `smem_lsu_wr_drained_o` | Output | `1` bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Level asserted when no `LSU` SMEM write or replay is in flight (`FENCE.ASYNC.SMEM` drain gate). |
| `smem_drained_o` | Output | `1` bit | [Command router](../top/openbpu4_cmd_router.md#drain-control) | Level asserted when `TC`, `DXA`, and `LSU` pipelines, replay state, and pending responses/ACKs are all empty. |

```mermaid
flowchart LR
    TC["tc_smem_rd_req (128 B line, Prio 0)"] --> ARB["Strict TC > DXA > LSU Bank Arbiter"]
    DXA["dxa_smem_wr (128 B line, Prio 1)"] --> ARB
    LSU["lsu_smem_req (8-lane RV64, Prio 2)"] --> EXP["Lane-to-bank expander & ascending 0..7 replay"]
    EXP --> ARB
    ARB -->|"1R+1W, read_addr != write_addr"| SRAM["blackwell_banked_sram (32 x 512 x 32b)"]
    SRAM -->|"g+1"| TCRSP["tc_smem_rd_rsp (1,029b)"]
    SRAM -->|"g+1"| LSURSP["lsu_smem_rsp (520b)"]
    ARB -->|"g+1"| DACK["dxa_smem_wr_ack (xfer_id)"]
    EXP --> DRAIN["smem_lsu_wr_drained_o"]
```

## Functionality

Clocking, active-low synchronous reset `rst_n`, and `fire = valid && ready` handshakes follow [common protocol](../top/openbpu4_cluster_top.md#common-protocol).

<a id="smem-types"></a>

### Packed SMEM transaction types

All packed interface types order fields high-to-low, with lane `i` (`0..7`) occupying low-to-high index order (`bits[w*i +: w]`):

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `tc_smem_rd_req_t` | `line` (`off[15:7]`), `tag` (`{rec_id:2, is_b:1, slot_idx:1, half:1}`) | `9`, `5` | `14` |
| `tc_smem_rd_rsp_t` | `data` (`128 B` line, bank `0` in `[31:0]`..bank `31` in `[1023:992]`), `tag` | `1,024`, `5` | `1,029` |
| `dxa_smem_wr_req_t` | `row` (`off[15:7]`), `tag` (`xfer_id`), `data` (`128 B` line) | `9`, `2`, `1,024` | `1,035` |
| `lsu_smem_req_t` | `is_write`, `lane_mask` (`[7:0]`), `addr` (`[7:0][15:0]`), `size` (`[7:0][1:0]`), `wdata` (`[7:0][63:0]`) | `1`, `8`, `128`, `16`, `512` | `665` |
| `lsu_smem_rsp_t` | `lane_mask` (`[7:0]`), `rdata` (`[7:0][63:0]`) | `8`, `512` | `520` |

- **`TC` `1024-bit` line multiplexing:** [openbpu4_tc_mma_engine](../tensor_core/openbpu4_tc_mma_engine.md#operand-writeback-buffers) fetches either `2 × 128 B` `SMEM A` lines (`a_addr[15:7] + 0` for rows `0..3` and `+ 1` for rows `4..7`, indexed by `tag.half = 0, 1`) or `1 × 128 B` `SMEM B` slice (`b_offset[15:7] + s`, `4` columns × `32 B`) through the single `1024-bit` (`128 B/cycle`) `tc_smem_rd_req`/`tc_smem_rd_rsp` channel.
- **`LSU` size encoding (`lsu_smem_req.size[i]`):** `2'd0 -> sb` (`1 B`), `2'd1 -> sh` (`2 B`), `2'd2 -> sw` (`4 B`), `2'd3 -> sd` (`8 B`). `openbpu4_simt_core` validates 64-bit aperture `[0x0800_0000, 0x0801_0000)` and natural alignment before presenting `lsu_smem_req`, passing SMEM-relative byte offsets `off[15:0] = lane_paddr[15:0]`.

<a id="bank-mapping"></a>

### `64 KiB` 32-bank address mapping and RV64 lane expansion

For any 16-bit SMEM byte offset `off[15:0]` (`0..65,535`):

| Physical SMEM field | Offset bits | Definition and range |
| --- | --- | --- |
| Word bank | `off[6:2]` | Selects one of `32` `32-bit` banks (`0..31`) |
| Line row | `off[15:7]` | Selects one of `512` `128 B` rows (`0..511`) |
| Bank group | `off[6:4]` | Selects one of `8` four-bank (`16 B`) groups (`0..7`) |
| Byte in word | `off[1:0]` | Selects starting byte within the `32-bit` bank word (`0..3`) |

- **Aligned `128 B` `TC` and `DXA` accesses (`off[6:0] == 7'd0`):** Map `32` consecutive `32-bit` words across banks `0..31` at identical `row = off[15:7]`, transferring all `128 B` (`1,024` bits) in a **single cycle**.
- **8-lane RV64 `LSU` (`sb`, `sh`, `sw`, `sd`) expansion:**
  - **`sb` (`size = 0`), `sh` (`size = 1`), `sw` (`size = 2`):** Each active lane `i` touches **1** bank `b0 = off[6:2]` at `row = off[15:7]` with 4-bit bank byte mask `((4'b0001 << (1 << size)) - 4'b0001) << off[1:0]` (`4'h1<<off[1:0]`, `4'h3<<off[1:0]`, or `4'hF`) and write data shifted into `[8*off[1:0] +: 8*(1<<size)]`.
  - **`sd` (`size = 3`, `off[2:0] == 3'b000`):** Each active lane `i` spans **2** adjacent `32-bit` banks at identical `row = off[15:7]`: even bank `b0 = off[6:2]` (`{off[6:3], 1'b0}`) holds `wdata[31:0]` (`mask = 4'hF`) and odd bank `b1 = b0 | 5'd1` holds `wdata[63:32]` (`mask = 4'hF`). Because `32` banks provide `16` even/odd doubleword pairs, an aligned `8 × 8 B = 64 B` coalesced warp `sd` hits `16` distinct banks at `row = off[15:7]` and completes in **1 cycle**.

<a id="arbitration"></a>

### Strict `TC > DXA > LSU` priority, same-word deferral, and replay

Because [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) provides `1R + 1W` ports per bank (`read_enable[31:0]`, `write_enable[31:0]`) and requires `read_addr[b] != write_addr[b]` whenever both `read_enable[b]` and `write_enable[b]` assert on the same rising edge, `openbpu4_smem_fabric` resolves all contenders combinationally at grant edge `g` before sampling `blackwell_banked_sram` on edge `g`:

1. **Strict priority and `1R + 1W` concurrency (`TC > DXA > LSU`):**
   - **Priority 0 (`TC_RD`):** Whenever `tc_smem_rd_req.valid` is asserted (and the `1`-cycle output register `tc_rsp_q` is ready, guaranteed since `tc_smem_rd_rsp_ready == 1'b1`), `TC_RD` unconditionally wins the read ports across all `32` banks at `tc_row = tc_smem_rd_req.line` (`tc_smem_rd_req_ready = 1'b1`).
   - **Priority 1 (`DXA_WR`):** Whenever `dxa_smem_wr_valid` is asserted, `DXA_WR` wins the write ports across all `32` banks at `dxa_row = dxa_smem_wr_row` **unless** `TC_RD` is simultaneously granting on the **exact same row** (`tc_rd_grant && (tc_row == dxa_row)`). When `tc_row != dxa_row` (normal `DXA(t+1) + MMA(t)` overlap), `TC_RD` (`1R`) and `DXA_WR` (`1W`) execute **concurrently in the same cycle** (`256 B/cycle` aggregate!).
   - **Optional [IDX full-line port](../../../andante-openbpu4/rtl_specs/openbpu4_idx_top.md#smem-lsu-replay-and-atomics):** With `ENABLE_IDX = 1`, one IDX read or write may use the port left free by TC and DXA, ahead of LSU. A DXA offer blocked by TC leaves the write port available to IDX on a different row. IDX returns read data or a write ACK at `g + 1`. The [revision 2 selector](../../../andante-openbpu4/rtl_specs/openbpu4_idx_select.md#revision-2) time-shares that same port for scratch, intermediate IDs and terminal publication. The fabric acknowledges every grant. Only IDX interprets the owner and final flag.
   - **LSU:** A granted full-line transfer excludes every LSU lane in the same direction. In the opposite direction it excludes only lanes on its row. An LSU request can be accepted even if no lane grants on that edge.

2. **Same-word `read_addr != write_addr` resolution matrix (per bank `b`):**

   | Concurrent contenders at `(bank b, row)` | Winner on edge `g` | Deferred contender |
   | --- | --- | --- |
   | `TC_RD` vs `DXA_WR` (same `row`) | **`TC_RD`** (`TC > DXA`) | `dxa_smem_wr_ready = 1'b0`; DXA retries on `g + 1`. |
   | `TC_RD` vs `LSU_WR` (same `row`) | **`TC_RD`** (`TC > LSU`) | Conflicting `LSU_WR` lane remains in `rem_lanes_q`. |
   | `DXA_WR` vs `LSU_RD` (same `row`) | **`DXA_WR`** (`DXA > LSU`, write-priority / read-deferral) | Conflicting `LSU_RD` lane defers (`read_enable[b] = 0`) in `rem_lanes_q`. |
   | `TC_RD` vs `DXA_WR` (`tc_row != dxa_row`) | **Both (`1R + 1W`)** | None (`256 B/cyc` sustained). |
   | `TC_RD` vs `LSU_WR` (`tc_row != lsu_row`, bank free of `DXA_WR`) | **Both (`1R + 1W`)** | None. |
   | `DXA_WR` vs `LSU_RD` (`dxa_row != lsu_row`, bank free of `TC_RD`) | **Both (`1R + 1W`)** | None. |

3. **1-cycle non-conflicting / broadcast `LSU` and ascending-lane (`0..7`) conflict replay:**
   - Accept a new request only with no replay and space for a response (`lsu_smem_req.ready = !lsu_replay_valid_q && rsp_space`, `rsp_space = !lsu_smem_rsp.valid || lsu_smem_rsp.ready`). Grant only whole lanes, including both banks for a doubleword. Save the original request and `rem_lanes = active_lanes & ~grant_lanes` whenever lanes remain. Replay only those lanes and remove each on grant. Pause read replay while `!rsp_space`. Store grants need no reply.
   - **Ascending-lane (`i = 0..7`) greedy grant selection:**
     - **Broadcast reads:** If multiple active `LSU_RD` lanes target the **same bank `b` and identical `row`** (and identical `8 B` doubleword for `sd`), they **coalesce onto one bank read** with **zero conflict** and receive the sampled `read_q` simultaneously in `1` cycle!
     - **Same-word disjoint-byte writes:** Active `LSU_WR` lanes targeting the same `(b, row)` with **disjoint** byte-mask bits combine their byte masks and payloads in `1` cycle; if two active lanes write **overlapping bytes** on `(b, row)`, the lower lane `i` grants first and higher lane `j > i` replays so higher lanes deterministically overwrite lower lanes in ascending `0..7` order.
     - **Distinct-row bank conflicts:** If lane `j > i` targets a bank `b` already claimed by lower lane `i` at a **different** `row`, lane `j` is excluded from `grant_lanes` on this cycle and remains set in `rem_lanes_q` for ascending replay on subsequent cycles.
     - **Deferred pair:** Suppose lanes 0, 1 and 2 store a word at offset 132, a doubleword at offset 0 and a byte at offset 0. Lane 0 claims bank 1 at row 1. Lane 1 must wait for both banks 0 and 1 at row 0. Its pending store also blocks lane 2. A fourth lane can still use bank 0 at row 2 on this first edge. With no further contenders, lanes 1 and 2 commit on the next two edges, in that order.
   - **Parallel bank selection:** Decode each lane's row, bank pair, word position and byte mask once. For each of the 28 ordered pairs of lanes, compute whether the lanes share a bank at different rows or overlap bytes at the same row. Only an already selected lower lane blocks a different row. Any active lower store blocks overlapping bytes, including when it must replay. The ascending dependency therefore passes only through eight selection bits. Each bank combines the selected rows, masks and masked data in parallel. All contributors agree on the row and at most one store supplies each byte. A full-line grant selects its own bank inputs. Neither arbitration nor merging adds a register before SRAM.
   - **Return and ACK timing (`1`-cycle SMEM latency):**
     - `blackwell_banked_sram` samples `read_enable`/`read_addr` and commits `write_enable`/`write_addr`/`write_data`/`write_byte_mask` on grant edge `g`.
     - On rising edge **`g + 1`**:
       - `tc_smem_rd_rsp.valid` drives `1'b1` with the `1,024`-bit `read_q` line (`bank 0` in `[31:0]`..`bank 31` in `[1023:992]`) and `tc_tag_q` (`1`-cycle read latency).
       - `dxa_smem_wr_ack_valid` pulses `1'b1` with `dxa_ack_tag_q` (`1`-cycle write ACK latency, aligned to [DXA `COMPLETE_TX`](../dxa/openbpu4_dxa_engine.md#complete-tx)).
       - For `LSU_RD`, present exactly one `lsu_smem_rsp` per nonempty grant group, with `lane_mask = grant_lanes_q`. For each granted lane, right-align the addressed `1 << size[i]` bytes in little-endian order and zero-fill unused high bits. If stalled, capture the full 520-bit reply before another SRAM read overwrites `read_q` and hold it through transfer. This never stalls a TC read. A transferring reply can be replaced by the next group's response on the following edge.
       - For example, two `lw` lanes at offsets `0` and `128` use bank zero at distinct rows. With no other traffic and a ready receiver, grants on `g` and `g + 1` produce masks `0x01` and `0x02` on `g + 1` and `g + 2`. The [SIMT LSU](../top/openbpu4_cluster_top.md#core-boundary) retires the load after both replies.

4. **`FENCE.ASYNC.SMEM` store-commit drain tracking (`smem_lsu_wr_drained_o`):**
   - `smem_lsu_wr_drained_o = !(lsu_replay_valid_q && lsu_replay_is_write_q) && !(lsu_smem_req.valid && lsu_smem_req.is_write)` (combined with `!lsu_smem_store_inflight_i` in [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control)). Because every granted `LSU_WR` commits to `blackwell_banked_sram` on its grant rising edge `g`, asserting `smem_lsu_wr_drained_o` on `g + 1` guarantees every prior warp `LSU` SMEM write is visible to all subsequent `TC` and `DXA` operations.

### Reset, drain, and SVA rules

- The cluster cancels this fabric locally on the fault edge. `!rst_n` blocks every SRAM write enable and synchronously clears `lsu_replay_valid_q`, `tc_rsp_valid_q`, `dxa_ack_valid_q`, and `lsu_rsp_valid_q` plus both IDX response and ACK valid bits without resetting `blackwell_banked_sram` data.
- `lsu_rsp_valid_q` covers a fresh or held response. `smem_drained_o` asserts when `!tc_rsp_valid_q && !dxa_ack_valid_q && !idx_smem_rd_rsp_valid && !idx_smem_wr_ack_valid && !lsu_replay_valid_q && !lsu_rsp_valid_q`.
- Simulation assertions verify on every rising edge:
  1. `read_enable[b] && write_enable[b] |-> (read_addr[b] != write_addr[b])` for every bank `b = 0..31`.
  2. `tc_smem_rd_req.fire |-> ##1 tc_smem_rd_rsp.valid` and `dxa_smem_wr.fire |-> ##1 dxa_smem_wr_ack_valid`.
  3. `tc_smem_rd_req.valid |-> tc_smem_rd_req.ready` when `tc_smem_rd_rsp.ready == 1'b1` (`TC` never stalled by `DXA` or `LSU`).
  4. `dxa_smem_wr_valid && !(tc_smem_rd_req.valid && (tc_smem_rd_req.line == dxa_smem_wr_row)) |-> dxa_smem_wr_ready` (`DXA` never stalled by `LSU`).
  5. When `lsu_smem_req.fire` has zero bank conflicts and no `TC`/`DXA`/`IDX` collision on its active banks, `lsu_smem_req` completes in `1` cycle (`rem_lanes_d == 8'h00`).

## Submodules

| Submodule | Instances | Connections and parent control |
| --- | ---: | --- |
| [blackwell_banked_sram](../../../allegro/rtl_specs/base/blackwell_banked_sram.md) | `1` | Parameterized as `BANKS = 32`, `DEPTH = 512`, `WORD_W = 32` (`64 KiB`; `32 × RAMB18E2` = `16 RAMB36` on U250). Parent drives `read_enable`/`read_addr` and `write_enable`/`write_addr`/`write_data`/`write_byte_mask` directly on grant edge `g`. |
