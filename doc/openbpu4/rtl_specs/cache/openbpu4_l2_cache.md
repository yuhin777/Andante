# openbpu4_l2_cache

## Description

Shared non-blocking Cluster L2 cache parameterized across both OpenBPU4 profiles (`L2_BYTES = 262144` / `1,024 sets × 4 ways` on 4-core `OpenBPU4SimConfig`; `L2_BYTES = 131072` / `512 sets × 4 ways` on 2-core `OpenBPU4FPGAConfig`) at `64 B/cycle` (`512`-bit datapath), `16` MSHRs (`NUM_MSHRS = 16`), `16` outstanding AXI4 write tracker slots (`NUM_WR_SLOTS = 16`), and one `512-bit` AXI4 master to `DDR[0]` supporting `16` read IDs (`ARID = 0..15`) and `16` write IDs (`AWID = 0..15`). Implements a simplified **`WT-WNA` (Write-Through, Write-Update-on-Hit, No-Write-Allocate)** policy with **`0` dirty bits**, zero RFO refills on partial-line `wstrb[63:0]` writes, zero eviction writebacks, multi-core MSHR secondary coalescing (`NUM_CORES` secondary waiter slots per MSHR), exact read-vs-write and WAW hazard interlocks, per-core `l2_core_wr_drained_o[NUM_CORES]` tracking, and synthesizable E14 hit/miss counters. See [OpenBPU4 microarchitecture](../../proposal.md#cluster-memory-hierarchy-and-u250-physical-planning) and [E14](../../../../experiments/level3-rtl/e14-fpga/README.md#kernel-wrapper-memory-map-and-cluster-l2).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Cluster clock / reset | Rising edge samples tag/data SRAMs, MSHRs, write tracker, AXI4 channels, and counters. |
| `rst_n` | Input | `1` bit | Cluster clock / reset | Active-low synchronous reset; clears `valid` bits, MSHRs, write tracker, and counters. |
| `data_buffer_i` | Input | `64` bits | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Level (`64 B`-aligned DDR device base address for `axi_addr` translation). |
| `dxa_rd_req[NUM_CORES]` | Input | [dxa_l2_rd_req_t](#l2-types) (`61` bits) | [DXA engine](../dxa/openbpu4_dxa_engine.md#dxa-types) (`0..NUM_CORES-1`) | Transfer on `dxa_rd_req[c].fire`. Up to `8` outstanding `64 B` bursts per core (`burst_tag = 0..7`). |
| `dxa_rd_rsp[NUM_CORES]` | Output | [dxa_l2_rd_rsp_t](#l2-types) (`516` bits) | [DXA engine](../dxa/openbpu4_dxa_engine.md#dxa-types) (`0..NUM_CORES-1`) | Transfer on `dxa_rd_rsp[c].fire`. Out-of-order `64 B` return (`burst_tag`, `data`, `err`). |
| `l1d_rd_req[NUM_CORES]` | Input | [l1d_l2_rd_req_t](#l2-types) (`58` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_rd_req[c].fire`. `64 B` L1D read-miss refill request (`{line_addr:58}`). |
| `l1d_rd_rsp[NUM_CORES]` | Output | [l1d_l2_rd_rsp_t](#l2-types) (`513` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_rd_rsp[c].fire`. `64 B` L1D refill response (`{data:512, err:1}`). |
| `l1d_wr_req[NUM_CORES]` | Input | [l1d_l2_wr_req_t](#l2-types) (`634` bits) | [L1D cache](openbpu4_l1d_cache.md#l1d-types) (`0..NUM_CORES-1`) | Transfer on `l1d_wr_req[c].fire`. `64 B` masked write-through (`{line_addr:58, wdata:512, wstrb:64}`). |
| `l2_core_wr_drained_o` | Output | `NUM_CORES` bits | [L1D cache](openbpu4_l1d_cache.md#fence-gmem) (`0..NUM_CORES-1`) | Registered/level per core: `wr_pending_cnt_q[c] == 0` (`FENCE.GMEM` drain confirmation). |
| `l2_drained_o` | Output | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Level asserted when all `16` MSHRs, `16` write slots, return buffers, and AXI4 responses are idle. |
| `m_axi_ar*` | Output / Input | `ARID[3:0]`, `ARADDR[63:0]`, `ARLEN=0`, `ARSIZE=6`, `ARBURST=1` | External `512`-bit AXI4 `DDR[0]` | `ARID = mshr_id` (`0..15`), single `64 B` beat per read miss. |
| `m_axi_r*` | Input / Output | `RID[3:0]`, `RDATA[511:0]`, `RRESP[1:0]`, `RLAST`, `RVALID`/`RREADY` | External `512`-bit AXI4 `DDR[0]` | `m_axi_rready = 1'b1`; routes out-of-order `64 B` beat to `MSHR[RID]`. |
| `m_axi_aw*` | Output / Input | `AWID[3:0]`, `AWADDR[63:0]`, `AWLEN=0`, `AWSIZE=6`, `AWBURST=1` | External `512`-bit AXI4 `DDR[0]` | `AWID = wr_slot` (`0..15`), single `64 B` beat per write-through. |
| `m_axi_w*` | Output / Input | `WDATA[511:0]`, `WSTRB[63:0]`, `WLAST=1`, `WVALID`/`WREADY` | External `512`-bit AXI4 `DDR[0]` | Independent of `AW` handshake; sends `64 B` data and byte strobes (`WSTRB`). |
| `m_axi_b*` | Input / Output | `BID[3:0]`, `BRESP[1:0]`, `BVALID`/`BREADY` | External `512`-bit AXI4 `DDR[0]` | `m_axi_bready = 1'b1`; retires `wr_slot[BID]` and decrements `wr_pending_cnt_q[core_id]`. |
| `l2_hit_cnt_o`, `l2_miss_cnt_o` | Output | `32` bits each | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Synthesizable E14 Cluster L2 hit and primary miss counters (`dxa` / `l1d` disaggregated subcounters also exported). |
| `l2_axi_err_valid_o`, `l2_axi_err_is_wr_o`, `l2_axi_err_addr_o` | Output | `1` bit, `1` bit, `64` bits | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Pulses on non-OKAY `RRESP` (`is_wr = 0`) or `BRESP` (`is_wr = 1`) (`!= 2'b00`) with failing `64 B`-aligned physical address. |

```mermaid
flowchart LR
    DXA["dxa_rd_req[NUM_CORES]"] --> ARB["Round-Robin Port Arbiter & Hazard Gates"]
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
- **Physical-to-AXI address translation:** Every `line_addr[57:0]` represents `paddr[63:6]` inside `[0x1_0000_0000, 0x1_0000_0000 + ddr_bytes)`. The AXI4 bridge computes `axi_addr = data_buffer_i + ({line_addr, 6'd0} - 64'h0000_0001_0000_0000)` when issuing `ARADDR` and `AWADDR`.

All packed bus types order fields high-to-low:

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `dxa_l2_rd_req_t` | `line_addr`, `burst_tag` (`0..7`) | `58`, `3` | `61` |
| `dxa_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3`, `512`, `1` | `516` |
| `l1d_l2_rd_req_t` | `line_addr` | `58` | `58` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512`, `1` | `513` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58`, `512`, `64` | `634` |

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
| `primary_is_dxa`, `primary_tag` | `1 + 3` | Distinguishes `dxa_rd_rsp` (`is_dxa = 1`, `burst_tag`) vs `l1d_rd_rsp` (`is_dxa = 0`). |
| `sec_waiter[0..NUM_CORES-1]` | `NUM_CORES × 5` | Per-core secondary waiter slot `{valid:1, is_dxa:1, burst_tag:3}` for multi-core coalescing. |

1. **Port arbitration (`64 B/cycle`):**
   A fair round-robin arbiter (`arb_rr_q`) grants at most one SRAM/pipeline operation per cycle across:
   - Pending MSHR fills (`mshr_q[m].valid && mshr_q[m].r_rcvd`, highest fill-drain priority once data returns from DDR so MSHRs free promptly),
   - Eligible `dxa_rd_req[c]` and `l1d_rd_req[c]` requests, and
   - Eligible `l1d_wr_req[c]` requests.
   Ineligible/hazard-blocked ports never block other eligible ports in the arbiter.
2. **Read hit:**
   Returns `data` from the matching L2 way to the requesting core's `dxa_rd_rsp[c]` or `l1d_rd_rsp[c]` output queue (`err = 1'b0`), updates PLRU, and increments `l2_hit_cnt_o` (plus `l2_dxa_hit_cnt_o` / `l2_l1d_hit_cnt_o`).
3. **Read miss & multi-core secondary coalescing:**
   - **Primary miss:** When `line_addr` matches no L2 way and no active `mshr_q[0..15]`, allocate the lowest free `MSHR[m]` (`~mshr_q[m].valid`), record primary requester fields and `victim_way`, drive `AXI4 AR` (`ARID = m`), and increment `l2_miss_cnt_o`. If all `16` MSHRs are full, stall new primary misses while hits, coalesced hits (if slot available), writes, and MSHR fills continue unimpeded.
   - **Secondary coalescing (`sec_waiter[c]`):** When `line_addr` misses in L2 SRAM and matches an active `mshr_q[m]` (`mshr_q[m].valid && !mshr_q[m].r_rcvd && (mshr_q[m].line_addr == line_addr)`):
     - If core `c`'s secondary waiter slot `mshr_q[m].sec_waiter[c].valid == 1'b0`, attach `{1'b1, is_dxa, burst_tag}` into `sec_waiter[c]` and fire `*_rd_req.ready` without issuing a second `AXI4 AR`! (For example, when Cores `0..3` read the shared M3 `74,496 B` input pool concurrently, `1` primary `AXI4 AR` feeds all cores' `MSHR` waiters!).
     - If `mshr_q[m].sec_waiter[c].valid == 1'b1` already (such as a second `DXA` burst from the same core `c` targeting an already-pending line), hold that requester's `ready = 0` until `mshr_q[m]` fills L2 SRAM, after which the request proceeds as an L2 hit.
4. **MSHR fill and multi-waiter fanout (`mshr_q[m].r_rcvd == 1`):**
   - If `!mshr_q[m].r_err`, write `mshr_q[m].r_data` into L2 `(set, victim_way)` and set `valid <= 1'b1` (never allocate corrupted data on `RRESP != 2'b00`; pulse `l2_axi_err_valid_o` with `l2_axi_err_is_wr_o = 1'b0` on error, zero victim writebacks needed).
   - Deliver `{r_data, r_err}` to `primary_core`'s `dxa_rd_rsp` / `l1d_rd_rsp` queue AND simultaneously to every active `sec_waiter[c]` (`0..NUM_CORES-1`) whose response buffer has space (freeing `MSHR[m]` once all attached waiters have transferred to their per-core response queues).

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

Before admitting a request on `l1d_wr_req[c]`, `l1d_rd_req[c]`, or `dxa_rd_req[c]`, the arbiter enforces three mandatory same-line hazard gates:

1. **MSHR-fill vs incoming write (`mshr_wr_hazard`):**
   An incoming `l1d_wr_req[c]` targeting `line_addr` is **blocked** (`wr_ready = 0`) whenever any active `MSHR[m]` satisfies `mshr_q[m].valid && (mshr_q[m].line_addr == line_addr)`. Holding the write until `MSHR[m]` finishes its `AXI4 R` fill into L2 SRAM prevents stale `AXI4 R` data from overwriting newer store bytes in L2 or reordering `AR` after `AW` in `DDR[0]`.
2. **Active `wr_slot` vs incoming read (`wr_rd_hazard`):**
   An incoming `dxa_rd_req[c]` or `l1d_rd_req[c]` targeting `line_addr` is **blocked** whenever any active `wr_slot_q[k]` satisfies `wr_slot_q[k].valid && (wr_slot_q[k].line_addr == line_addr)` (required for `WT-WNA` write-through serialization so an `AXI4 AR` never overtakes an unacknowledged `AXI4 AW`/`W` in `DDR[0]`, and preventing read allocation of pre-write DDR contents). Note that once `wr_slot_q[k]` receives `m_axi_b.fire` (`BVALID`), `DDR[0]` has committed the write and the stalled read immediately proceeds.
3. **Active `wr_slot` vs incoming same-line write (`wr_waw_hazard`):**
   An incoming `l1d_wr_req[c]` targeting `line_addr` is **blocked** whenever any active `wr_slot_q[k]` satisfies `wr_slot_q[k].valid && (wr_slot_q[k].line_addr == line_addr)`. Blocking same-line WAW writes until `BVALID` guarantees strict per-line write serialization in `DDR[0]` across cores without relying on `AXI4` inter-ID write ordering (`AWID = 0..15` still pipeline concurrently across distinct cache lines!).

#### `WT-WNA` write admission and `l2_core_wr_drained_o`

- When `l1d_wr_req[c]` passes `!mshr_wr_hazard && !wr_waw_hazard` and a free `wr_slot_q[k]` exists (`|(~wr_slot_valid)`):
  - **Tag lookup:** If **hit** in L2 SRAM, update Data SRAM bytes selected by `wstrb[63:0]` in-place (`Write-Update-on-Hit`); if **miss**, **do not allocate** into L2 SRAM (`No-Write-Allocate`, zero RFO).
  - **Write slot & AXI4 issue:** Allocate `wr_slot_q[k]` (`valid <= 1'b1`, `core_id <= c`, `line_addr`, `wdata`, `wstrb`, `aw_sent <= 1'b0`, `w_sent <= 1'b0`) and increment `wr_pending_cnt_q[c]`. The AXI4 write engine dispatches `m_axi_aw` (`AWID = k`) and `m_axi_w` (`WLAST = 1`) independently (allowing `AW` before `W`, `W` before `AW`, or simultaneous handshake without slave-order deadlock).
  - **Completion (`m_axi_b.fire`):** Clear `wr_slot_q[BID].valid <= 1'b0`, decrement `wr_pending_cnt_q[wr_slot_q[BID].core_id]`, and pulse `l2_axi_err_valid_o` with `l2_axi_err_is_wr_o = 1'b1` if `BRESP != 2'b00`.
- **`l2_core_wr_drained_o[c]`:** Driven as `(wr_pending_cnt_q[c] == 0)` (combinational/registered equality on `wr_pending_cnt_q[c]`), confirming to core `c`'s [L1D cache](openbpu4_l1d_cache.md#fence-gmem) that all prior global stores from core `c` have settled both L2 SRAM and `DDR[0]` `BVALID`.

### Reset, drain, and SVA rules

- `!rst_n` synchronously clears all L2 tag `valid` bits, `plru_q`, `mshr_q[*].valid`, `wr_slot_q[*].valid`, `wr_pending_cnt_q[*]`, held response queues, and E14 hit/miss counters, without resetting Data SRAM payloads.
- `l2_drained_o` asserts when `(mshr_valid_vec == '0) && (wr_slot_valid_vec == '0) && (|wr_pending_cnt_q == 1'b0)` and all per-core `dxa_rd_rsp` / `l1d_rd_rsp` buffers are empty.
- Simulation assertions verify on every rising edge:
  1. `$onehot0(tag_hit_vec)` for every SRAM tag lookup (`0` dirty bits; zero eviction writebacks).
  2. No two active `MSHR`s share the same `line_addr`; no two active `wr_slot`s share the same `line_addr`; no active `MSHR` and active `wr_slot` share the same `line_addr`.
  3. Every `m_axi_r.fire` targets an active `mshr_q[RID]` with `ar_sent && !r_rcvd`; every `m_axi_b.fire` targets an active `wr_slot_q[BID]` with `aw_sent && w_sent`.
  4. `wr_pending_cnt_q[c]` equals the exact population count of active `wr_slot_q` entries owned by core `c`.
  5. `l2_drained_o |-> (m_axi_arvalid == 0 && m_axi_awvalid == 0 && m_axi_wvalid == 0)`.

## Submodules

None. `openbpu4_l2_cache` encapsulates its parameterized `4`-way tag/data SRAM banks, `16`-MSHR table, `16`-slot AXI4 write tracker, `512`-bit AXI4 master interface, and E14 counters directly.
