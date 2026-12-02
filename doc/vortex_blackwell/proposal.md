# Vortex Blackwell-style Tensor Core microarchitecture brief

The proposed Vortex v3.0 baseline serves one active CTA and accepts up to two asynchronous MMAs per core in submission order. Sparse attention prefill uses BF16 matrix products for projections and attention, and block-scaled MXFP4 matrix products for index scoring. Vortex executes selection, gather and other scalar work. One 32-lane Tensor Core executes BF16 M32N64K16 and block-scaled MXFP4 M32N64K64. The experiment measures whether its operand buffers and one 64 KiB TMEM partition sustain one 8×4 slice per cycle. The earlier four-MMA-core integration established the tile-buffer data path. Throughput and overlap for the single-array design require separate RTL measurements. See the [supported instructions](supported_instructions.md) for the kernel interface and operand layouts.

## 1. Top-level organization and resources

DXA stages panels in banked local memory (SMEM). Lane 0 submits an MMA descriptor to the scheduler. The scheduler feeds the dot array one 8×4 output slice at a time, and the array writes FP32 results to tensor memory (TMEM). The warp register file accesses TMEM through explicit window loads and stores. Solid arrows show commands and data. Dashed arrows show write acknowledgements and completion events.

```mermaid
flowchart LR
    GM["Global memory"] --> DXA["Vortex DXA"] --> SM["SMEM"]
    Issue["Warp issue"] --> Slot["Executing and pending MMA descriptors"]
    Slot --> Fetch["Operand fetch"]
    SM --> AB["Native A/B tile buffers"] --> Fetch
    TM["TMEM"] -->|"A if selected, MX scales, old C if accumulating"| Fetch
    Fetch --> Dot["Dot array"] --> WB["Masked writeback"]
    WB -->|"D"| TM
    RF["Warp register file"] <-->|"Window loads and stores"| TM
    TM -.->|"D write acknowledgements"| Done["Command completion"]
    Done -.-> Bar["CTA transaction barrier"]
    DXA -.->|"Copy completion"| Bar
```

### Execution resources and shared ports

The RV32 core reuses Vortex warp issue, WGATHER descriptor packing, commit, DXA and CTA transaction barriers. Acceptance releases the issuing instruction. Two command records hold descriptors and barrier addresses. One scheduler drives the single dot array. A command keeps its record through barrier delivery, including while its final results drain and its successor begins issue. Independent DXA transfers can progress during compute.

The 32 dot lanes share the native RV32, 32-thread, 32-bank dense FEDP2K operand geometry. Each lane produces one FP32 output from a full BF16 K16 or scaled MXFP4 K64 reduction and the accumulator input. The two formats use the existing [BF16 arithmetic](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) and [scaled FP4 arithmetic](../allegro/rtl_specs/dot/blackwell_fp4_dot.md).

| Storage per TC | Capacity | Use and release |
| --- | --- | --- |
| A ping-pong buffer | 2 × 256 B | Eight rows occupy one slot. Hold the current group for 16 column slices while the other slot fills. Release after the sixteenth consuming handshake. Selecting TMEM A generates zero SMEM A-buffer reads. |
| B tile buffer | 16 × 128 B | Each slot holds four columns from SMEM. The sixteen slots cover the 2 KiB panel. Release each slot after its fourth consuming handshake, in the last row group. |
| C read FIFO | 4 × 128 B | Assemble one old-C slice per entry and supply slices in issue order. Overwrite mode injects FP32 +0. |
| D writeback FIFO | 4 × 128 B | Hold a slice until all its masked write requests transfer. Retain separate accounting for outstanding acknowledgements. |

The four buffers hold 3.5 KiB of payload. Scale storage, tags, valid bits and acknowledgement state are additional. Rolling replacement applies to individual A and B slots. A stall preserves a slot through its last consumer. When both a pending descriptor and a conflict-free source are ready, its refill becomes eligible on the edge that consumes the old slot for the last time. The old dot samples the resident bytes on that edge. Retain any slot reservation needed for an older row-group refill. A replacement reservation identifies the new command and fragment, and becomes ready for issue only after all matching returns arrive. Port arbitration can delay the grant. Apply this rule independently to each slot, including B slot j at older issue 48+j. An outstanding fill and its returns belong to the reserving command.

### TMEM partition and bank mapping

The CTA sees 32 rows × 512 columns of 32-bit cells. Two groups of eight banks implement the 64 KiB partition. Each bank contains 256 words of 128 bits, accepts one read and one write per cycle (1R1W), and has a write enable for each 32-bit cell. The partition can grant up to 256 B of reads and 256 B of writes on the same edge when requests occupy distinct banks in each direction.

| Physical field | Logical address bits |
| --- | --- |
| Bank group | `col[2] XOR row[3]` |
| Bank within group | `row[2:0]` |
| Word address within bank | `{row[4:3], col[8:3]}` (concatenation) |
| Cell within word | `col[1:0]` |

A four-column-aligned 8×4 FP32 slice occupies one 16-byte word in each of the eight banks of one group. All eight requests can transfer on one grant edge. The SRAM latency and return handshakes determine when the complete slice is available. Successive aligned column slices alternate groups. Register windows, A prefetch, scales and C share bank read ports. Window stores and D share bank write ports.

## 2. Instruction scheduling

### 2.1 Command acceptance and slice order

Schedule four groups of eight output rows. For each row group, advance through all sixteen groups of four columns before changing rows. Each of the 64 accepted issue beats computes 32 distinct cells. A legal launch transfers into a free record after its barrier event is registered, captures the descriptor and returns zero. A second command can be accepted while the first is issuing or draining. Count both records until their own completion deliveries. A third valid launch stalls while both are occupied, and a retired record can accept a new descriptor on the following rising edge.

The first accepted dot beat marks execution start. Issue all slices of the older command before the first slice of the younger one. With ready operands and a ready pipeline, the younger command can issue on the edge following the older command's last accepted dot beat. Older results, write acknowledgements and barrier delivery can still be pending. Carry the owning record and slice index through the pipeline, operand returns, FIFO and write accounting.

### 2.2 Operand dependencies and prefetch

Mark a slice ready after all its required operands arrive. For TMEM A, an aligned eight-row fragment contains eight 32-bit cells per row. Fetch its two 128 B halves on edges when the corresponding bank group is free. While an aligned C stream occupies alternating groups, the current A slot serves 16 slices, giving the controller time to fetch the next A group before the row transition. Track grants and returns separately. An A-from-SMEM command uses the same 256 B fragment size. B always comes from SMEM.

Retain the two K32 scale factors for each MXFP4 A row and B column across their consumers. When D aliases an A or scale cell, capture the logically ordered input value before the first write by this command that could destroy it and keep it through the last use. Read old C before overwriting its cell. For a queued command, the input state includes older MMA writes in submission order. Compare the cell footprints against the older D range before prefetch or write grant. Use a conservative inter-command visibility rule: if a younger read of C, TMEM A or scales overlaps older D, or a younger D write overlaps older D, hold the conflicting request through the older command's last D acknowledgement. The first eligible grant is on the next rising edge. Disjoint prefetches can proceed in the meantime. Compare the full accessed cells, including partial words at unaligned bases, and preserve the SRAM's defined same-word read behavior.

For example, enqueue an accumulate against its predecessor's D before that predecessor issues its final slice. If the final older D acknowledgement transfers on edge 72, a conflicting C read can first transfer on edge 73. If its return is usable on edge 74 and all other operands and the dot input are ready, the younger first slice can issue on 74, even if its predecessor's barrier is still stalled. Early acceptance alone never authorizes capturing stale C.

### 2.3 Dot issue, writeback and backpressure

All transfers sample valid and ready on the rising edge. A stage may hand off a slice and accept its successor on the same edge. Carry the slice coordinates with the dot results. Use an elastic dot pipeline. Input issue consumes an available pipeline stage and reserves zero D FIFO entries. Enqueue exactly once on the dot output valid/ready handshake. A full FIFO may accept a result on the edge its head's last pending word is granted. Otherwise the output holds its valid, data, record and slice index stable. Backpressure propagates stage by stage as available pipeline storage fills. A delayed acknowledgement can coexist with younger independent slices while buffer and tracking capacity remain available.

For an unaligned D base, a row spans two bank words. Split its requests, apply the corresponding cell masks and preserve neighboring cells, including those shared with an adjacent slice. Hold each pending request stable until grant. Track the remaining word requests and their cell masks per head. Clear each request on its grant, so a partially serviced head retries only outstanding words. Count all grants and acknowledgements across banks on each edge against the originating record.

### 2.4 Traffic per accepted issue beat

The table divides command traffic by 64 issue beats. It assumes aligned, disjoint operands, no external contention, and one refill per source word. A complete command consumes 1 KiB of A and 2 KiB of B and writes 8 KiB of D. Accumulation also reads 8 KiB of old C. The array consumes 256 B of A and 128 B of B on every issue beat through reuse in the tile buffers.

| Accumulate mode | SMEM read | TMEM read | TMEM write |
| --- | ---: | ---: | ---: |
| BF16, SMEM A | 48 B/beat | 128 B/beat | 128 B/beat |
| BF16, TMEM A | 32 B/beat | 144 B/beat | 128 B/beat |
| MXFP4, TMEM A, word-aligned separate scale regions | 32 B/beat | 160 B/beat | 128 B/beat |

MXFP4 uses 192 scale bytes across 32 rows and 64 columns. In the specified layout each of the 32 TMEM rows holds one A-scale cell and two B-scale cells. When each scale region starts on a word boundary, the two B cells share one word per row. Reading each physical word once transfers 32 words for A scales and 32 for B scales, or 1 KiB per command. Overwrite removes the 128 B/beat C read. Elapsed-cycle throughput also depends on bank arbitration, SRAM latency, startup and drain.

### 2.5 Completion and visibility

For each record, wait for its final issue, all its dot outputs and write requests to transfer, and all its D acknowledgements to arrive. Deliver one completion event per command in acceptance order. Keep the oldest eligible event and its barrier address stable until transfer. That edge retires the record. Dot issue of an already accepted successor can proceed while the older event waits. CTA ownership extends through outstanding explicit transfers and pending notifications.

<a id="issue-traces"></a>

### 2.6 Edge-by-edge examples

**Prefetch across two commands.** X and Y are independent BF16 overwrites with disjoint D and producer-ready, 128-byte-aligned SMEM panels. X issues slice i on edge i (0–63). X's last A group and complete B panel are resident before the handoff. The SMEM path grants one 128 B refill per edge, and each return is usable for dot issue one edge after its grant. Assume no competing SMEM traffic, available refill and acknowledgement tracking, an accepting dot input and a D sink that grants all eight aligned word writes of each available head on one edge. No operand aliases require an older D acknowledgement in this example. Edges below are transfers.

| Edge | Dot issue | Descriptor or operand event |
| --- | --- | --- |
| 46 | X46 | Accept Y and retain its registered barrier. |
| 47 | X47 | X consumes A group 2 for the last time. Its slot is eligible for Y's first A group. |
| 48–49 | X48–X49 | Grant Y's two 128 B A halves. X also releases B slots 0 and 1 on these edges. Y's A group 0 is ready on 50. |
| 50–63 | X50–X63 | On edge 50+j grant Y's B[j], j = 0…13. X released that slot on 48+j. Y's B[0] is ready on 51. X63 is the final older issue. |
| 64 | Y0 | Y consumes its resident A group 0 and B[0]. Grant Y's B[14]. Older results may still be in flight. |
| 65 | Y1 | Grant Y's B[15]. Each later B slot is ready before its first consumer. |

This example covers the first-issue handoff. Delaying a needed return, withholding its SMEM grant or introducing an older-D dependency can delay Y. There is no requirement to refill all sixteen B slots before Y0.

**Elastic dot and stalled writeback.** Use five elastic stages with initiation interval one and earliest output transfer five edges after input. Supply a ready slice every edge. Start with empty stages and FIFO, use aligned slices, and allow simultaneous FIFO dequeue/enqueue. A serviced head can obtain all eight word grants together. With writeback always ready, slices 0–4 issue on edges 0–4, before the first FIFO enqueue on 5. From edge 6 the writer can drain a head each edge while the next result enters. For the stall case, withhold write grants through edge 10:

| Edge | Dot input / output | D FIFO after edge (oldest first) |
| --- | --- | --- |
| 0–4 | Issue 0–4 on consecutive edges. Slice 4 issues on 4. | Empty |
| 5–8 | Issue 5–8. Enqueue outputs 0–3 in order. | 0, 1, 2, 3 after edge 8 |
| 9–10 | Output 4 remains valid and stable. All five stages are occupied. | 0, 1, 2, 3 |
| 11 | Grant all writes of 0, enqueue 4 and accept input 9. | 1, 2, 3, 4 |
| 12 | Grant all writes of 1, enqueue 5 and accept input 10. | 2, 3, 4, 5 |

If only some words of slice 0 transfer on edge 11, retain its head entry and the unaccepted output 4 until the final outstanding word transfers. The acknowledgement of a granted word can come later. For each command, the sequence of enqueued slice tags must equal the sequence of accepted input tags after drain, and each required masked write must transfer exactly once.

## 3. RTL acceptance

Run the following tests on the RTX 5080 RTL host. Record the SRAM return latency, per-client bank grants, cycles without dot issue and elapsed command cycles from acceptance through barrier delivery. Classify issue gaps by missing operand, dot backpressure or unavailable writeback capacity.

1. **Exercise the row-group transition.** Use aligned BF16 TMEM A, accumulate, resident B, ready consumers and no external traffic. Trace C returns, both A-half returns, slot readiness and A prefetch grants in the group unused by C. Check whether slices 15 and 16 (zero-based) issue on consecutive edges as A changes slots. Report consecutive issue beats, bubbles and their causes across the full command.
2. **Check layout and arithmetic.** Cover both precisions and A sources, overwrite and accumulate, unequal K32 scales, last legal and first overflowing bases, unaligned legal columns and D overlapping A or scales. Compare every FP32 cell with independent arithmetic references. Check masked neighbors and that TMEM A generates zero SMEM A reads.
3. **Stress arbitration and storage.** Contend scale prefetch and explicit windows with MMA. Check at most one read and one write grant per bank per edge, correct returned data across warps, exact slice coverage and FIFO backpressure. Stall read returns, dot acceptance, writes and acknowledgements independently. Verify the A/B release handshakes and the four-entry FIFO limits.
4. **Check cross-command handoff.** Reproduce the two edge traces above under their stated service conditions. Compare tags and masked word grants after drain. Delay one pending B return past the first-issue edge. For a younger accumulate reading older D, delay the final older acknowledgement and check the earliest conflicting read and its returned bits. Exercise overlapping A, scales and D as well.
5. **Delay completion.** Hold the older barrier event while a disjoint accepted successor issues and a third launch waits. Verify stable barrier identities, in-order single delivery per record, next-edge record reuse and CTA retirement after explicit transfers drain.
