# openbpu4_l2_cache

## Description

Native and Folded share a four-way, write-through L2. One arbiter selects a single request before the synchronous Tag read. A registered slot keeps its line, core, source, operation and return tag. The slot can resolve a request and admit the next one on the same edge. It retains a blocked request until it can advance or the run aborts.

A 512-bit AXI4 master connects to DDR[0]. Each burst transfers one 64-byte line. There are 16 primary misses with per-core secondary waiters and 16 tracked writes. Store hits update selected bytes. A store miss bypasses the data array without a read for ownership. There are no dirty lines or eviction writes.

See the [RTL](../../../../openbpu4/rtl/core/openbpu4_l2_cache.sv), [cache test](../../../../openbpu4/test/core/tb_cache.sv) and [pipelined lookup test](../../../../openbpu4/test/core/tb_l2_shared.sv).

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
| --- | --- | --- | --- | --- |
| `clk` | Input | `1` bit | Cluster clock / reset | Rising edge samples tag/data SRAMs, MSHRs, write tracker, AXI4 channels, and counters. |
| `rst_n` | Input | `1` bit | Cluster clock / reset | An active-low synchronous reset clears `valid` bits, MSHRs, write tracker, and counters. |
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
| `l2_core_wr_drained_o` | Output | `NUM_CORES` bits | [L1D cache](openbpu4_l1d_cache.md#fence-gmem) (`0..NUM_CORES-1`) | High when no native write from this core awaits B or a local cache update. |
| `l2_drained_o` | Output | `1` bit | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | High when the request slot, response queues, misses and external write obligations have drained. |
| `m_axi_ar*` | Output / Input | `ARID[3:0]`, `ARADDR[63:0]`, `ARLEN=0`, `ARSIZE=6`, `ARBURST=1` | External `512`-bit AXI4 `DDR[0]` | `ARID = mshr_id` (`0..15`), single `64 B` beat per read miss. |
| `m_axi_r*` | Input / Output | `RID[3:0]`, `RDATA[511:0]`, `RRESP[1:0]`, `RLAST`, `RVALID`/`RREADY` | External `512`-bit AXI4 `DDR[0]` | `m_axi_rready = 1'b1` routes out-of-order `64 B` beat to `MSHR[RID]`. |
| `m_axi_aw*` | Output / Input | `AWID[3:0]`, `AWADDR[63:0]`, `AWLEN=0`, `AWSIZE=6`, `AWBURST=1` | External `512`-bit AXI4 `DDR[0]` | `AWID = wr_slot` (`0..15`), single `64 B` beat per write-through. |
| `m_axi_w*` | Output / Input | `WDATA[511:0]`, `WSTRB[63:0]`, `WLAST=1`, `WVALID`/`WREADY` | External `512`-bit AXI4 `DDR[0]` | One beat per write in `AW` order, with an independent handshake. |
| `m_axi_b*` | Input / Output | `BID[3:0]`, `BRESP[1:0]`, `BVALID`/`BREADY` | External `512`-bit AXI4 `DDR[0]` | Retire the slot indexed by BID. Only a native write decrements its core's pending count. |
| `l2_hit_cnt_o`, `l2_miss_cnt_o` | Output | `32` bits each | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Synthesizable E14 Cluster L2 hit and primary miss counters (`tma` / `l1d` disaggregated subcounters also exported). |
| `l2_axi_err_valid_o`, `l2_axi_err_is_wr_o`, `l2_axi_err_addr_o` | Output | `1` bit, `1` bit, `64` bits | [Cluster top](../top/openbpu4_cluster_top.md#u250-wrapper) | Report the aligned physical address on a failing handshake. Select `R` (`is_wr = 0`) before `B` (`is_wr = 1`) if both fail. |

```mermaid
flowchart LR
    TMA["TMA reads"] --> ARB["Read and write arbitration"]
    IDX["Indexer reads or Folded writes"] --> ARB
    L1R["L1D reads"] --> ARB
    L1W["L1D writes"] --> ARB
    ARB -->|"Admit one owner"| SLOT["Request slot"]
    ARB -->|"Read one set"| TAG["Synchronous Tag bank"]
    SLOT --> LOOKUP["Resolve four ways and hazards"]
    TAG --> LOOKUP
    LOOKUP -->|"Read hit or masked write hit"| DATA["Four data banks"]
    DATA --> RSP["Per-source response slots"]
    LOOKUP -->|"Allocate or join"| MSHR["16 MSHRs"]
    MSHR -->|"AR"| AXIR["AXI4 read"]
    AXIR -->|"R"| FILL["Install and return"]
    FILL --> DATA
    FILL --> RSP
    FILL -->|"Write now or defer one way"| TAG
    ARB -->|"Reserve on write admission"| WTRK["16 write slots"]
    WTRK --> AXIW["AXI4 write"]
    AXIW -->|"B"| WTRK
    WTRK --> DRAIN["Per-core write drain"]
    SLOT --> DRAIN
```

## Functionality

The implementation uses four ways, 64-byte lines, 16 MSHRs and 16 write slots. The table below gives the two supported core and capacity profiles. `ENABLE_FOLD` adds the Indexer and Folded write interfaces. Both settings of the compatibility parameter `SHARE_LOOKUPS` use one synchronous Tag address. Transfers follow the [common protocol](../top/openbpu4_cluster_top.md#common-protocol) with `fire = valid && ready` at the rising edge.

<a id="l2-types"></a>

### Parameterized geometry, `WT-WNA` arrays, and bus types

| Profile | `NUM_CORES` | `L2_BYTES` | Sets (`NUM_SETS`) | Set index (`idx`) | Tag width (`TAG_W`) | Tag bits (`line_addr`) |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `OpenBPU4SimConfig` | `4` | `262,144` (`256 KiB`) | `1,024` | `line_addr[9:0]` | `48` | `line_addr[57:10]` |
| `OpenBPU4FPGAConfig` | `2` | `131,072` (`128 KiB`) | `512` | `line_addr[8:0]` | `49` | `line_addr[57:9]` |

- Each Tag row contains four tags. The controller stores four resettable valid bits and three tree-PLRU bits per set separately. Each data bank has 64 byte enables for masked hit updates and full-line fills.
- **AXI address translation.** The [DDR aperture](../top/openbpu4_cluster_top.md#memory-map) starts and ends on `64 B` boundaries, so every accepted `line_addr = paddr[63:6]` names a full line inside it. The AXI4 bridge computes `axi_addr = data_buffer_i + ({line_addr, 6'd0} - 64'h0000_0001_0000_0000)` when issuing `ARADDR` and `AWADDR`.

The table lists fields from high to low.

| Type | Fields (high to low) | Bit counts | Total bits |
| --- | --- | --- | ---: |
| `tma_l2_rd_req_t` | `line_addr`, `burst_tag` (`0..7`) | `58`, `3` | `61` |
| `tma_l2_rd_rsp_t` | `burst_tag`, `data`, `err` | `3`, `512`, `1` | `516` |
| `l1d_l2_rd_req_t` | `line_addr` | `58` | `58` |
| `l1d_l2_rd_rsp_t` | `data`, `err` | `512`, `1` | `513` |
| `l1d_l2_wr_req_t` | `line_addr`, `wdata`, `wstrb` | `58`, `512`, `64` | `634` |

### Admission and synchronous lookup

Within each core, the request positions are TMA read, L1D read, L1D write and, when enabled, a shared Indexer position. The producer finishes its input phase before export. The two phases must never request that position simultaneously. Read and write cursors independently choose the first offered request in rotation. An admitted read gives the next turn to a writer and an admitted write gives it to a reader. Advance only the admitted class's cursor.

| Edge | Uncontended read hit |
| --- | --- |
| N | `issue` transfers ownership on the selected port's handshake and reads its set. |
| N + 1 | The four comparisons, valid bits and any newer installation determine the way. `accept` resolves the resident request, starts the synchronous data read and can coincide with the next `issue`. |
| N + 2 | The destination can consume the line and original burst tag. On the first stalled edge its response slot saves the data before the bank output changes. |

A source with enough credits can sustain one admission per clock on consecutive independent hits. A source that waits for its reply before submitting another request has a longer interval. A resident miss that cannot allocate or join, a matching live write or a full destination on a hit can block later requests, including unrelated hits. A producer can release its payload after `issue`. It must not resubmit an internally stalled request.

### Tag port and installation

The two-core bank has 512 rows of 196 bits and four write enables, each covering a 49-bit way. The four-core bank has 1,024 rows of 192 bits. An enabled read samples the selected set on the admission edge. **The whole output row must retain its last read value on every write and idle edge.** The [ASIC binding](../../../../openbpu4/asic/README.md) models the two-core geometry. A macro that changes its output on a disabled read needs adaptation.

- The single port reads or writes on an edge. When a fill installs into the data bank as an empty slot accepts a request, the read uses the Tag port. The controller saves the installed line and way for forwarding.
- On a subsequent edge without admission, write the deferred installation first. A simultaneous new install takes its place. Otherwise an install uses the port directly. At most one installation is deferred. The slot cannot be empty with an older deferred write during normal operation, so two installations cannot accumulate.
- For a stalled owner, a write to its set records the affected way's new comparison result. The latest deferred update for that way overrides both the saved comparison and the original output. The current valid bits qualify all comparisons. This also covers consecutive replacements of one way.
- Reset and launch clear the valid bits, outstanding owner and deferred state. The SRAM contents have no reset. A payload can be treated as a hit only with a valid way.

<a id="mshr-coalescing"></a>

### Non-blocking `16`-MSHR engine and multi-core secondary coalescing

Each live MSHR identifies one 64-byte line and one AXI4 read ID. The table groups the fields of `miss_q` and the associated state arrays by function.

| Per-entry field | Width | Semantics |
| --- | ---: | --- |
| `live_q` | `1` | Entry `m` (`ARID = 4'(m)`) is active. |
| `miss_q[m].line` | `58` | Target `64 B` physical line `paddr[63:6]`. |
| `ar_sent_q` | `1` | `m_axi_ar.fire` has completed for `ARID = m`. |
| `returned_q`, `returned_data` | `1 + 512` | Capture the response by RID. A response error goes directly to the cluster fault path. |
| `way` | `2` | Pre-selected invalid or tree-PLRU way in set `idx`. |
| `core` | `clog2(NUM_CORES)` | Core index (`0..NUM_CORES-1`) that allocated `MSHR m`. |
| `primary.src`, `primary.tag` | `2 + 3` | L1D=0, TMA=1, IDX=2, reserved=3. Retain each independent tag. |
| `installed_q`, `primary_q` | `1 + 1` | A successful fill installs once. Track the primary reply independently of the secondary valid bits. |
| `secondary_q`, `secondary` | `NUM_CORES × 6` | Per-core secondary waiter slot `{valid:1, src:2, tag:3}` for multi-core coalescing. |

A separate round-robin cursor gives a returned miss with work to do priority over the resident lookup. A fill can install once even with no available reply destination. Later fill grants require a pending reply that can advance. While a fill owns the data path, the resident slot stays occupied or an empty slot can accept a new lookup.

- **Hit.** A resident read with no write conflict and a free destination can consume the selected way. A reply transferring on the same edge frees its destination for reuse. Count the hit at resolution and update PLRU. TMA, L1D and optional Indexer replies have separate slots per core.
- **Primary miss.** If the line misses and no MSHR matches, allocate the lowest free entry, save the requester and victim, clear secondary state and increment the primary miss count. If all entries are live, the request waits in the slot. Choose unsent ARs in rotation and hold the ID and address through a stall.
- **Join.** A matching unreturned miss can take one secondary per core. Record the destination and tag at resolution. A join may coincide with R for that entry. If the secondary is occupied or the existing miss has already returned and the line is absent, keep checking the current Tag and table state. The original line may have been evicted.
- **Install and reply.** The first grant installs the full line in the saved way and updates PLRU. A later grant only forwards the saved return data. Different destination slots can accept in parallel. If primary and secondary need the same slot, the primary gets the first grant. Release the MSHR when it has enqueued every reply. Each requester gets exactly one reply in a successful run, including two TMA bursts with different tags that share one AR.

<a id="axi-ordering"></a>

### `WT-WNA` write tracker, read/write hazards, and `AXI4` ordering

Each admitted write reserves one of 16 tracker entries and appends its four-bit ID to the write FIFO. The tracker arrays and payload store carry the following state.

| Per-entry field | Width | Semantics |
| --- | ---: | --- |
| `wr_live_q` | `1` | Write slot `k` (`AWID = 4'(k)`) is active awaiting `AXI4 BVALID`. |
| `wr_core_q`, `wr_fold_q` | `clog2(NUM_CORES) + 1` | Originating core and Folded source flag for accounting and retirement. |
| `wr_line_q` | `58` | Target `64 B` physical line `paddr[63:6]`. |
| `wdata`, `wstrb` | `512 + 64` | Write payload and byte-enable mask (`WSTRB[63:0]`). |
| `aw_sent_q`, `w_sent_q` | `1 + 1` | Independent `m_axi_aw.fire` and `m_axi_w.fire` tracking (`WLAST = 1'b1`). |

#### Exact read-vs-write and write-vs-write hazard interlocks

1. A writer needs a free write ID and no matching live miss or write. A matching resident read might allocate on its resolution edge, so a selected writer to that line waits through that edge and checks the updated tables.
2. A read can enter the slot while a write to the same line is live. It must wait there until the write retires on B before it can resolve. Other readers can enter while the selected writer is blocked, except that a reader to the preferred writer's own line must wait. This prevents repeated reads from taking the writer's turn.
3. Reuse a retiring ID on the following edge. A stalled writer retains its place in write arbitration. Neither class skips over its selected request to try a later one on the same edge.

#### `WT-WNA` write admission and `l2_core_wr_drained_o`

- Reserve the slot on the external write request's `fire`. Save a separate payload and strobe copy for the resident cache update. A write hit changes only strobed bytes at resolution. A write miss leaves the array unchanged. The write's own tracker entry cannot block this update.
- AXI4 carries no write ID on `W`. Drive both `AW` and `W` from the FIFO head, asserting each unsent channel independently of either `READY`. Hold each valid and payload through stalls and mark its sent bit only on its own handshake. Pop the ID when both halves have transferred, including simultaneous handshakes. The next pair can issue in the following cycle even while earlier writes await `B`.
- A B response retires the entry indexed by BID, including on error. The slot becomes available on the next edge. Only a successful Folded response during an enabled run generates a `fold_wr_retire` pulse for the saved core.
- The native pending count adds native admissions and subtracts native retirements for that core on the same edge. `l2_core_wr_drained_o[c]` also requires that the resident slot have no native write for that core. This [L1D fence](openbpu4_l1d_cache.md#fence-gmem) condition covers a B response that precedes the local cache update.

<a id="run-control"></a>

### Launch, abort and drain

- On `!rst_n` or `launch_clear_i`, synchronously clear all tag valid bits, PLRU, arbitration and issue state, MSHRs, write slots, pending counts, return queues and all E14 hit/miss counters. Keep tag and data SRAM payloads unreset. Only an accepted launch while drained pulses `launch_clear_i`. Block core transfers on this edge. Even a reused host buffer starts with an empty cache. Within a run, `cta_clear` preserves L2 contents and cumulative counters.
- Report `RRESP != 2'b00` or `BRESP != 2'b00` directly on the corresponding handshake, independently of `abort_i`. Use `{line_addr, 6'd0}` from `miss_q[RID]` or `wr_line_q[BID]` before retirement. If both fail, report the read and consume both responses.
- From the first edge with `abort_i`, drive all core request `ready` and response `valid` signals low. Discard buffered replies, pending fills and all waiter state without waiting for a core. Abort takes priority over normal lookup, fill and fanout. Release MSHRs with `returned_q` already set on this edge.
- Keep the AXI4 master live. Issue each remaining unsent `AR` once, preserve stalled `AR`, `AW` and `W` payloads and finish each queued write using its existing sent bits. Keep `data_buffer_i` stable and `RREADY = BREADY = 1`. Starting on the fault edge, discard returning data and free each remaining MSHR on `m_axi_r.fire`. Retire writes and update counts on `m_axi_b.fire` as usual, including failures.
- `l2_drained_o` requires an empty owner slot, no live misses, no held AR, no live or queued writes, empty reply slots and all native write drains. A deferred Tag value is cache state and carries no bus obligation. Abort freezes it until launch clear. Drain requires eventual external acceptance and responses.

### Simulation assertions and test obligations

1. At resolution, check `$onehot0(hit)`. Each line has at most one live MSHR or write slot across both tables.
2. Every `m_axi_r.fire` targets a live MSHR with its `ar_sent_q` bit set and its `returned_q` bit clear. Every `m_axi_b.fire` targets a live slot with both `aw_sent_q` and `w_sent_q` set.
3. The `AW` and `W` transfers follow the same slot sequence. Stalled AXI4 requests remain valid with stable payloads across abort.
4. `wr_pending_q[c]` equals the number of live native write slots owned by core `c`.
5. `abort_i` excludes all core transfers. `launch_clear_i` requires `l2_drained_o && !abort_i` and leaves no valid lines or nonzero counters on the next cycle.
6. In normal operation every accepted read produces exactly one reply. Exercise a primary and secondary sharing one output and a held retry after two consecutive fills replace the same way.

## Submodules

None. `openbpu4_l2_cache` encapsulates its parameterized `4`-way tag/data SRAM banks, `16`-MSHR table, `16`-slot AXI4 write tracker, `512`-bit AXI4 master interface, and E14 counters directly.
