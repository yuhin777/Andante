# openbpu4_l2_cache

## Description

Native has three request positions per core. Folded adds a fourth position for index traffic. Both use the same banks, MSHRs and external service. In the two-core cluster, Native and Folded each use five physical tag probes. The general L2 interface retains independent probes by default.

A folded grant selects the entire line, data and byte strobes before both the hit update and write FIFO. Each live write slot records the winning core and one folded-source bit. Native fence counts include only native slots. On successful B, use the saved source and core at BID to send exactly one retirement pulse. During abort the tracker still drains but suppresses local retirements. A newly freed BID can be allocated on the next edge. A folded write grant also invalidates every core's LR reservation. A new consumer starts only after successful cluster publication.

Shared non-blocking Cluster L2 cache parameterized across both OpenBPU4 profiles (`L2_BYTES = 262144` / `1,024 sets × 4 ways` on 4-core `OpenBPU4SimConfig`; `L2_BYTES = 131072` / `512 sets × 4 ways` on 2-core `OpenBPU4FPGAConfig`) at `64 B/cycle` (`512`-bit datapath), `16` MSHRs (`NUM_MSHRS = 16`), `16` outstanding AXI4 write tracker slots (`NUM_WR_SLOTS = 16`), and one `512-bit` AXI4 master to `DDR[0]` supporting `16` read IDs (`ARID = 0..15`) and `16` write IDs (`AWID = 0..15`). Implements a simplified **`WT-WNA` (Write-Through, Write-Update-on-Hit, No-Write-Allocate)** policy with **`0` dirty bits**, zero RFO refills on partial-line `wstrb[63:0]` writes, zero eviction writebacks, multi-core MSHR secondary coalescing (`NUM_CORES` secondary waiter slots per MSHR), exact read-vs-write and WAW hazard interlocks, per-core `l2_core_wr_drained_o[NUM_CORES]` tracking, and synthesizable E14 hit/miss counters. See [OpenBPU4 microarchitecture](../../proposal.md#cluster-memory-hierarchy-and-u250-physical-planning) and [E14](../../../../experiments/level3-rtl/e14-fpga/README.md#kernel-wrapper-memory-map-and-cluster-l2).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Cluster clock / reset | Rising edge samples tag/data SRAMs, MSHRs, write tracker, AXI4 channels, and counters. |
| `rst_n` | Input | `1` bit | Cluster clock / reset | Active-low synchronous reset; clears `valid` bits, MSHRs, write tracker, and counters. |
| `launch_clear_i` | Input | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | One cycle on an accepted launch while drained, before I-RAM preload. Synchronously invalidate all ways and clear per-run state. |
| `abort_i` | Input | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | High from the first fault edge through quiescence. Cancel core traffic and [drain AXI4](#run-control). |
| `data_buffer_i` | Input | `64` bits | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Level (`64 B`-aligned DDR device base address for `axi_addr` translation). |
| `tma_rd_req[NUM_CORES]` | Input | [tma_l2_rd_req_t](#l2-types) (`61` bits) | [TMA engine](../tma/openbpu4_tma_engine.md#tma-types) (`0..NUM_CORES-1`) | Transfer on `tma_rd_req[c].fire`. Up to `8` outstanding `64 B` bursts per core (`burst_tag = 0..7`). |
| `tma_rd_rsp[NUM_CORES]` | Output | [tma_l2_rd_rsp_t](#l2-types) (`516` bits) | [TMA engine](../tma/openbpu4_tma_engine.md#tma-types) (`0..NUM_CORES-1`) | Transfer on `tma_rd_rsp[c].fire`. Out-of-order `64 B` return (`burst_tag`, `data`, `err`). |
| `idx_rd_req`, `idx_rd_rsp` per core | Input, output | Same 61 and 516 bits as TMA | Optional Indexer | Folded DMA reserves tag zero until its reply. |
| `fold_wr_req`, `fold_wr_valid`, `fold_wr_ready` | Request in, ready out | Same payload as L1D write | Folded writer | One 64 B line with full strobes on handshake. |
| `fold_wr_retire` | Output | One bit per core | Folded writer | Successful B for that core's active writer. |
| `l1d_rd_req[NUM_CORES]` | Input | [l1d_l2_rd_req_t](#l2-types) (`58` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_rd_req[c].fire`. `64 B` L1D read-miss refill request (`{line_addr:58}`). |
| `l1d_rd_rsp[NUM_CORES]` | Output | [l1d_l2_rd_rsp_t](#l2-types) (`513` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_rd_rsp[c].fire`. `64 B` L1D refill response (`{data:512, err:1}`). |
| `l1d_wr_req[NUM_CORES]` | Input | [l1d_l2_wr_req_t](#l2-types) (`634` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_wr_req[c].fire`. `64 B` masked write-through (`{line_addr:58, wdata:512, wstrb:64}`). |
| `l2_core_wr_drained_o` | Output | `NUM_CORES` bits | [L1D cache](openbpu4_l1d_cache.md#fence-gmem) (`0..NUM_CORES-1`) | Registered/level per core: `wr_pending_cnt_q[c] == 0` (`FENCE.GMEM` drain confirmation). |
| `l2_drained_o` | Output | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Level asserted when all `16` MSHRs, `16` write slots, return buffers, and AXI4 responses are idle. |
| `m_axi_ar*` | Output / Input | `ARID[3:0]`, `ARADDR[63:0]`, `ARLEN=0`, `ARSIZE=6`, `ARBURST=1` | External `512`-bit AXI4 `DDR[0]` | `ARID = mshr_id` (`0..15`), single `64 B` beat per read miss. |
| `m_axi_r*` | Input / Output | `RID[3:0]`, `RDATA[511:0]`, `RRESP[1:0]`, `RLAST`, `RVALID`/`RREADY` | External `512`-bit AXI4 `DDR[0]` | `m_axi_rready = 1'b1`; routes out-of-order `64 B` beat to `MSHR[RID]`. |
| `m_axi_aw*` | Output / Input | `AWID[3:0]`, `AWADDR[63:0]`, `AWLEN=0`, `AWSIZE=6`, `AWBURST=1` | External `512`-bit AXI4 `DDR[0]` | `AWID = wr_slot` (`0..15`), single `64 B` beat per write-through. |
| `m_axi_w*` | Output / Input | `WDATA[511:0]`, `WSTRB[63:0]`, `WLAST=1`, `WVALID`/`WREADY` | External `512`-bit AXI4 `DDR[0]` | One beat per write in `AW` order, with an independent handshake. |
| `m_axi_b*` | Input / Output | `BID[3:0]`, `BRESP[1:0]`, `BVALID`/`BREADY` | External `512`-bit AXI4 `DDR[0]` | `m_axi_bready = 1'b1`; retires `wr_slot[BID]` and decrements `wr_pending_cnt_q[core_id]`. |
| `l2_hit_cnt_o`, `l2_miss_cnt_o` | Output | `32` bits each | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Synthesizable E14 Cluster L2 hit and primary miss counters (`tma` / `l1d` disaggregated subcounters also exported). |
| `l2_axi_err_valid_o`, `l2_axi_err_is_wr_o`, `l2_axi_err_addr_o` | Output | `1` bit, `1` bit, `64` bits | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Report the aligned physical address on a failing handshake. Select `R` (`is_wr = 0`) before `B` (`is_wr = 1`) if both fail. |

```mermaid
flowchart LR
    TMA["tma_rd_req[NUM_CORES]"] --> ARB["Round-Robin Port Arbiter & Hazard Gates"]
    IDX["Optional idx_rd_req"] --> ARB
    L1R["l1d_rd_req[NUM_CORES]"] --> ARB
    L1W["l1d_wr_req[NUM_CORES]"] --> ARB
    ARB -->|"64 B/cycle"| SRAM["4-way L2 Tag & Data SRAM (0 dirty bits)"]
    SRAM -->|"Read hit"| RSPM["Per-Core Return Queues"]
    SRAM -->|"Read miss"| MSHR["16 MSHRs (NUM_CORES secondary waiters)"]
    MSHR -->|"ARID 0..15"| AXIR["AXI4 AR / R (512-bit)"]
    AXIR -->|"Fill SRAM + Fanout"| RSPM
    SRAM -->|"WT-WNA update on hit / bypass on miss"| WTRK["16-slot AXI4 Write Tracker (AWID 0..15)"]
    WTRK --> AXIW["AXI4 AW / W / B (512-bit)"]
    WTRK -->|"wr_pending_cnt[c] == 0"| DRAIN["l2_core_wr_drained_o[NUM_CORES]"]
```

## Functionality

Parameters: `NUM_CORES` (`4` on `OpenBPU4SimConfig`, `2` on `OpenBPU4FPGAConfig`), `L2_BYTES` (`262144` or `131072`), `NUM_MSHRS = 16`, `NUM_WR_SLOTS = 16`, `NUM_WAYS = 4`, `LINE_BYTES = 64`. Clocking, active-low synchronous reset `rst_n`, and `fire = valid && ready` handshakes follow [common protocol](../top/openbpu4_cluster_top.md#common-protocol).

<a id="l2-types"></a>

### Parameterized geometry, `WT-WNA` arrays, and bus types

| Profile | `NUM_CORES` | `L2_BYTES` | Sets (`NUM_SETS`) | Set index (`idx`) | Tag width (`TAG_W`) | Tag bits (`line_addr`) |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `OpenBPU4SimConfig` | `4` | `262,144` (`256 KiB`) | `1,024` | `line_addr[9:0]` | `48` | `line_addr[57:10]` |
| `OpenBPU4FPGAConfig` | `2` | `131,072` (`128 KiB`) | `512` | `line_addr[8:0]` | `49` | `line_addr[57:9]` |

- **Zero dirty bits (`WT-WNA`):** Tag storage holds `{valid:1, tag:TAG_W}` per way plus `3`-bit tree-PLRU per set (`0` dirty bits). Data SRAM provides `64`-bit byte-write enables (`wstrb[63:0]`) for in-place write updates on hit and full `512`-bit fills on read misses.
- **Physical-to-AXI address translation:** The [DDR aperture](../top/openbpu4_cluster_top.md#memory-map) starts and ends on `64 B` boundaries, so every accepted `line_addr = paddr[63:6]` names a full line inside it. The AXI4 bridge computes `axi_addr = data_buffer_i + ({line_addr, 6'd0} - 64'h0000_0001_0000_0000)` when issuing `ARADDR` and `AWADDR`.

All packed bus types order fields high-to-low:

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `tma_l2_rd_req_t` | `line_addr`, `burst_tag` (`0..7`) | `58`, `3` | `61` |
| `tma_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3`, `512`, `1` | `516` |
| `l1d_l2_rd_req_t` | `line_addr` | `58` | `58` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512`, `1` | `513` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58`, `512`, `64` | `634` |

### Shared tag probes in the two-core cluster

The cluster sets `SHARE_LOOKUPS` for two cores. Each request retains its round-robin position, its own line hazard checks and the original source and tag. Sharing the asynchronous tag array leaves the response queues and data SRAM ports unchanged.

- Per core, two probes look up the first two reads offered in TMA, L1D, IDX order. This order assigns probes only. When one core offers three reads and the other offers at most one, the third read uses the spare probe on the other core.
- The fifth probe serves writes and any IDX reads left over. Writes can qualify before checking for a hit because both write hits and write misses need the same free tracker slot and hazard checks. A write hit updates the data bank on the grant edge.
- A preliminary arbitration among the fifth probe's candidates uses the same rotation as the final arbitration. If an early read wins instead, discard that probe's result. Advance the cursor only after a real grant. The preliminary result never blocks an unrelated eligible request.

The four tag ways and the validity lookup share one set address per probe. Each way retains its own distributed tag memory and write enable. Only the installation edge writes a tag. The valid bits remain in the cache controller.

An idle probe holds its last set in a register. Reset initializes the saved set to zero. A live probe drives the current set combinationally and captures it on the same edge. This also applies to the first use after an idle interval, a probe borrowed by the other core and an eligible fifth-probe request that loses arbitration. The saved set has no effect on line hazards or the data SRAM address. The activity monitor samples the address at the tag read port.

Each core has eight TMA burst tags, one L1D refill and one outstanding Folded fetch. An offered read needs an unused credit. Each live MSHR still owns at least one outstanding credit, even for pending fanout. Five or more read offers therefore imply at most fifteen live misses across both cores. With sixteen live misses, every read offer has an early probe and a hit can still bypass a blocked miss.

An overflow read can qualify without its tag because responses are always accepted in this cluster. A returned live miss takes fill priority. On request edges a matching live miss has yet to install, so it cannot also hit. Check the per-core secondary slot in that case. With no match, either a hit can enqueue or a primary miss can allocate. All reads still check for pending writes. The fifth probe determines the actual hit, way and operation for the winning request.

Use independent probes for clients with arbitrary response backpressure or a higher read credit bound. Maintain the run and drain contract during reset and abort. The [differential bench](../../../../openbpu4/test/core/tb_l2_shared.sv) compares shared and independent arbitration at full occupancy and across fill and retirement edges.

<a id="mshr-coalescing"></a>

### Non-blocking `16`-MSHR engine and multi-core secondary coalescing

Each of the `16` Miss Status Holding Registers (`mshr_q[0..15]`) tracks one outstanding `64 B` DDR read miss:

| `mshr_q[m]` field | Width | Semantics |
| --- | ---: | --- |
| `valid` | `1` | Entry `m` (`ARID = 4'(m)`) is active. |
| `line_addr` | `58` | Target `64 B` physical line `paddr[63:6]`. |
| `ar_sent` | `1` | `m_axi_ar.fire` has completed for `ARID = m`. |
| `r_rcvd`, `r_err`, `r_data` | `1 + 1 + 512` | `m_axi_r.fire` captured DDR payload and error status (`RRESP != 2'b00`). |
| `victim_way` | `2` | Pre-selected invalid or tree-PLRU way in set `idx`. |
| `primary_core` | `clog2(NUM_CORES)` | Core index (`0..NUM_CORES-1`) that allocated `mshr_q[m]`. |
| `primary.src`, `primary.tag` | `2 + 3` | L1D=0, TMA=1, IDX=2, reserved=3. Retain each independent tag. |
| `installed`, `primary_pending` | `1 + 1` | A successful fill installs once. Track the primary reply independently of the secondary valid bits. |
| `sec_waiter[0..NUM_CORES-1]` | `NUM_CORES × 6` | Per-core secondary waiter slot `{valid:1, src:2, tag:3}` for multi-core coalescing. |

1. **Port arbitration (`64 B/cycle`):**
   A fair round-robin arbiter (`arb_rr_q`) grants at most one SRAM/pipeline operation per cycle across:
   - Returned MSHRs with either an uninstalled line or a pending reply that can advance (priority over new requests, round-robin among these entries),
   - Eligible `tma_rd_req[c]`, `l1d_rd_req[c]` and enabled `idx_rd_req[c]` requests, and
   - Eligible `l1d_wr_req[c]` requests.
   Ineligible/hazard-blocked ports never block other eligible ports in the arbiter.
2. **Read hit:**
   A hit needs space in the destination response register. Enqueue the line and requester tag where applicable (`err = 0`), update PLRU and increment `l2_hit_cnt_o` and the matching source counter. Each core has separate single-entry TMA, L1D and optional IDX response registers. Each accepts at most one enqueue per edge and can replace a reply transferring on that edge. Hold stalled replies stable.
3. **Read miss & multi-core secondary coalescing:**
   - **Primary miss:** When `line_addr` matches no L2 way and no active `mshr_q[0..15]`, allocate the lowest free `MSHR[m]` (`~mshr_q[m].valid`), record the primary requester and `victim_way`, set `primary_pending`, clear `installed`, all secondary valid bits, `ar_sent` and `r_rcvd`, and increment `l2_miss_cnt_o`. Select one unsent MSHR for `AR` at a time. Hold its ID and address stable through `m_axi_ar.fire`, then set its `ar_sent` bit. If all `16` MSHRs are full, stall new primary misses while hits, coalesced hits (if slot available), writes, and MSHR fills continue unimpeded.
   - **Secondary coalescing (`sec_waiter[c]`):** When `line_addr` misses in L2 SRAM and matches an active `mshr_q[m]` (`mshr_q[m].valid && !mshr_q[m].r_rcvd && (mshr_q[m].line_addr == line_addr)`):
     - If `sec_waiter[c]` is free, capture `{1'b1, src, tag}` on request transfer. This includes a secondary accepted on the same edge as `R`. Each such request shares the original `AR` and needs its own reply.
     - If the secondary slot is full, or the line is absent and an existing MSHR already has `r_rcvd` set, hold `ready` low. Retry against current tags and outstanding entries. A filled line can be evicted before this request wins arbitration, in which case it can miss again.
4. **MSHR fill and multi-waiter fanout (`mshr_q[m].r_rcvd == 1`):**
   - On the first grant after a successful return, install the tag and full line at `(set, victim_way)`, update PLRU and set `installed`. A failing `R` handshake triggers [abort](#run-control) before fill or fanout. Further grants for this MSHR only advance replies from `r_data`. They cannot reinstall the line, even after eviction.
   - Starting on the installation edge, enqueue at most one pending reply per destination register per grant. Distinct registers can accept in parallel. The primary wins a collision with a secondary for the same register. Select tags independently per destination. TMA tag 6 and IDX tag 1 on the same core can both receive one fill on the same edge. Clear `primary_pending` or a secondary valid bit only on that recipient's enqueue. Keep the MSHR and returned data until installation and all enqueues finish, then free the entry for the next edge.
   - For example, if two transfers to disjoint SMEM rows read the same source line on one core with tags `0` and `2` before `R`, return tag `0` and then tag `2` on separate TMA transfers. Each tag receives exactly one copy from a single `AR`.

<a id="axi-ordering"></a>

### `WT-WNA` write tracker, read/write hazards, and `AXI4` ordering

Cluster L2 maintains a `16`-slot `AXI4` write tracker (`wr_slot_q[0..15]`, `AWID = 4'(k)`) paired with per-core outstanding write counters `wr_pending_cnt_q[NUM_CORES]`:

| `wr_slot_q[k]` field | Width | Semantics |
| --- | ---: | --- |
| `valid` | `1` | Write slot `k` (`AWID = 4'(k)`) is active awaiting `AXI4 BVALID`. |
| `core_id` | `clog2(NUM_CORES)` | Originating core (`0..NUM_CORES-1`) for `wr_pending_cnt_q` accounting. |
| `line_addr` | `58` | Target `64 B` physical line `paddr[63:6]`. |
| `wdata`, `wstrb` | `512 + 64` | Write payload and byte-enable mask (`WSTRB[63:0]`). |
| `aw_sent`, `w_sent` | `1 + 1` | Independent `m_axi_aw.fire` and `m_axi_w.fire` tracking (`WLAST = 1'b1`). |

#### Exact read-vs-write and write-vs-write hazard interlocks

Before admitting a request on `l1d_wr_req[c]`, `l1d_rd_req[c]`, `tma_rd_req[c]` or enabled `idx_rd_req[c]`, the arbiter enforces three mandatory same-line hazard gates:

1. **MSHR-fill vs incoming write (`mshr_wr_hazard`):**
   An incoming `l1d_wr_req[c]` targeting `line_addr` is **blocked** (`wr_ready = 0`) whenever any active `MSHR[m]` satisfies `mshr_q[m].valid && (mshr_q[m].line_addr == line_addr)`. Holding the write until `MSHR[m]` finishes its `AXI4 R` fill into L2 SRAM prevents stale `AXI4 R` data from overwriting newer store bytes in L2 or reordering `AR` after `AW` in `DDR[0]`.
2. **Active `wr_slot` vs incoming read (`wr_rd_hazard`):**
   An incoming `tma_rd_req[c]`, `idx_rd_req[c]` or `l1d_rd_req[c]` targeting `line_addr` is **blocked** whenever any active `wr_slot_q[k]` satisfies `wr_slot_q[k].valid && (wr_slot_q[k].line_addr == line_addr)` (required for `WT-WNA` write-through serialization so an `AXI4 AR` never overtakes an unacknowledged `AXI4 AW`/`W` in `DDR[0]`, and preventing read allocation of pre-write DDR contents). After a successful `m_axi_b.fire`, the stalled read can compete for a grant starting on the next cycle.
3. **Active `wr_slot` vs incoming same-line write (`wr_waw_hazard`):**
   An incoming `l1d_wr_req[c]` targeting `line_addr` is **blocked** whenever any active `wr_slot_q[k]` satisfies `wr_slot_q[k].valid && (wr_slot_q[k].line_addr == line_addr)`. Blocking same-line WAW writes until `BVALID` guarantees strict per-line write serialization in `DDR[0]` across cores without relying on `AXI4` inter-ID write ordering (`AWID = 0..15` still pipeline concurrently across distinct cache lines!).

#### `WT-WNA` write admission and `l2_core_wr_drained_o`

- On `l1d_wr_req[c].fire`, update the strobed bytes on a hit and bypass the array on a miss. Allocate one free slot `k` with the core ID, address, data, strobes and both sent bits clear. Append `k` to a `16`-entry FIFO of `4`-bit IDs. The grant requires a free slot and both write hazards clear. Each queued ID owns a distinct live slot, so the FIFO always has room on admission.
- AXI4 carries no write ID on `W`. Drive both `AW` and `W` from the FIFO head, asserting each unsent channel independently of either `READY`. Hold each valid and payload through stalls and mark its sent bit only on its own handshake. Pop the ID when both halves have transferred, including simultaneous handshakes. The next pair can issue in the following cycle even while earlier writes await `B`.
- Retire the slot on `m_axi_b.fire` by `BID`, including error responses. It becomes available for allocation next cycle. For each core, update the `5`-bit count once per edge by adding admissions and subtracting retirements for that core. A concurrent admission and retirement for the same core leave the count unchanged.
- `l2_core_wr_drained_o[c] = (wr_pending_cnt_q[c] == 0)` confirms to [L1D](openbpu4_l1d_cache.md#fence-gmem) that all previously accepted writes from core `c` have received their `B` responses.

<a id="run-control"></a>

### Launch, abort and drain

- On `!rst_n` or `launch_clear_i`, synchronously clear all tag valid bits, PLRU, arbitration and issue state, MSHRs, write slots, pending counts, return queues and all E14 hit/miss counters. Keep tag and data SRAM payloads unreset. Only an accepted launch while drained pulses `launch_clear_i`. Block core transfers on this edge. Even a reused host buffer starts with an empty cache. Within a run, `cta_clear` preserves L2 contents and cumulative counters.
- Report `RRESP != 2'b00` or `BRESP != 2'b00` directly on the corresponding handshake, independently of `abort_i`. Use `{line_addr, 6'd0}` from `mshr_q[RID]` or `wr_slot_q[BID]` before retirement. If both fail, report the read and consume both responses.
- From the first edge with `abort_i`, drive all core request `ready` and response `valid` signals low. Discard buffered replies, pending fills and all waiter state without waiting for a core. Abort takes priority over normal lookup, fill and fanout. Release MSHRs with `r_rcvd` already set on this edge.
- Keep the AXI4 master live. Issue each remaining unsent `AR` once, preserve stalled `AR`, `AW` and `W` payloads and finish each queued write using its existing sent bits. Keep `data_buffer_i` stable and `RREADY = BREADY = 1`. Starting on the fault edge, discard returning data and free each remaining MSHR on `m_axi_r.fire`. Retire writes and update counts on `m_axi_b.fire` as usual, including failures.
- Assert `l2_drained_o` exactly when all MSHRs, slots, issue and return queues are empty, all pending counts are zero and no AXI4 request is held. Drain requires eventual external acceptance and responses. A timeout leaves this gate closed while AXI4 work remains.

### Simulation assertions

1. Each lookup has `$onehot0(tag_hit_vec)`. Each line has at most one live MSHR or write slot across both tables.
2. Every `m_axi_r.fire` targets a live MSHR with `ar_sent && !r_rcvd`. Every `m_axi_b.fire` targets a live slot with `aw_sent && w_sent`.
3. The `AW` and `W` transfers follow the same slot sequence. Stalled AXI4 requests remain valid with stable payloads across abort.
4. `wr_pending_cnt_q[c]` equals the number of live write slots owned by core `c`.
5. `abort_i` excludes all core transfers. `launch_clear_i` requires `l2_drained_o && !abort_i` and leaves no valid lines or nonzero counters on the next cycle.
6. In normal operation every accepted read produces exactly one reply. Exercise a primary and secondary sharing one output and a held retry after two consecutive fills replace the same way.

## Submodules

None. `openbpu4_l2_cache` encapsulates its parameterized `4`-way tag/data SRAM banks, `16`-MSHR table, `16`-slot AXI4 write tracker, `512`-bit AXI4 master interface, and E14 counters directly.
