# Vortex Blackwell-style Tensor Core microarchitecture brief

This design belongs to the separate [Vortex integration check, archive E9](../../../experiments/level3-rtl/e09-integration/README.md). The [dual-core OpenBPU4 design](../README.md) defines the Native and Andante platforms used for paired sparse-attention runs.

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
    Fetch --> Dot["Dot array"] --> WB["D writeback"]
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
| A ping-pong buffer | 2 × 256 B, plus 2 × 16 B of MXFP4 A scales | Eight rows and their A scales occupy one slot. Hold the current group for 16 column slices while the other slot fills. Release on the sixteenth consuming issue. Selecting TMEM A generates zero SMEM A-buffer reads. |
| B tile buffer | 16 × 128 B, plus 16 × 8 B of MXFP4 B scales | Each slot holds four columns from SMEM and their B scales. The sixteen slots cover the 2 KiB panel. Release each slot on its fourth consuming issue, in the last row group. |
| C read FIFO | 4 × 128 B | Assemble one old-C slice per entry and supply slices in issue order. Overwrite mode injects FP32 +0. |
| D writeback FIFO | 8 × 128 B | Reserve an entry when its slice issues. Hold the slice until all its write requests transfer. Retain separate accounting for outstanding acknowledgements. |

The four buffers hold 4 KiB of payload. The MXFP4 scale fields attached to the A and B slots add 160 B. Tags, valid bits, credits and acknowledgement state are additional. Rolling replacement applies to individual A and B slots. A slot keeps its bytes until its last consumer issues, and the dot samples the resident bytes on that issue edge. The release is registered. A slot last consumed on edge `e` is free after `e`, and its replacement can first be granted on `e+1`. No combinational path runs from dot issue to the SMEM or TMEM arbiters. A refill also needs a pending descriptor and a conflict-free source, and port arbitration can delay its grant. Retain any slot reservation needed for an older row-group refill. A replacement reservation identifies the new command and fragment, and becomes ready for issue only after all matching operand and scale returns arrive. Apply this rule independently to each slot. B slot j is last consumed by older issue 48+j, so its earliest refill grant is on 49+j. An outstanding fill and its returns belong to the reserving command.

DXA writes, LSU accesses and TC refills share the SMEM port budget of one 128 B grant per edge assumed in the traces. While a pending command has released slots left to fill, TC refills have priority over DXA and LSU traffic.

### TMEM partition and bank mapping

The CTA sees 32 rows × 512 columns of 32-bit cells. Two groups of eight banks implement the 64 KiB partition. Each bank contains 256 words of 128 bits, accepts one read and one write per cycle (1R1W), and has a write enable for each 32-bit cell. The partition can grant up to 256 B of reads and 256 B of writes on the same edge when requests occupy distinct banks in each direction.

| Physical field | Logical address bits |
| --- | --- |
| Bank group | `col[2] XOR row[3]` |
| Bank within group | `row[2:0]` |
| Word address within bank | `{row[4:3], col[8:3]}` (concatenation) |
| Cell within word | `col[1:0]` |

An 8×4 FP32 block at a four-column-aligned base occupies one 16-byte word in each of the eight banks of one group. All eight requests can transfer on one grant edge. D and TMEM A bases are multiples of four columns, so every D slice, old-C slice and TMEM A half is such a block. Successive column slices alternate groups. Register windows, A prefetch, scales and C share bank read ports. Window stores and D share bank write ports.

Each bank grants at most one read and one write per edge. The arbiter never grants a read and a write to the same bank word on the same edge. A per-bank address compare defers the read. The write grant never depends on the read grant, so the arbiter has no combinational loop. Each bank commits writes in grant order.

The design depends on two latency parameters. To sustain one accumulating slice per edge with the four-entry C FIFO, a TMEM read return must be usable for dot issue at most three edges after its grant. A D write acknowledgement arrives a fixed `L_ack` edges after its grant. The supported range is 2 through 16 edges. The test-stall configuration reserves one of 16 per-bank ACK slots per write grant. An ACK transfer can release its slot to a new write on the same edge, sustaining one write per bank per edge at `L_ack` = 16 with ready sinks. The traces use `L_ack` = 3, so a write granted on edge `e` is acknowledged on `e+3`.

## 2. Instruction scheduling

### 2.1 Command acceptance and slice order

Schedule four groups of eight output rows. For each row group, advance through all sixteen groups of four columns before changing rows. Slice (g, j) covers rows 8g through 8g+7 and output columns 4j through 4j+3, and issues as beat 16g+j. Each of the 64 accepted issue beats computes 32 distinct cells. A launch transfers into a free record after its barrier event is registered. A legal launch captures the descriptor and returns zero. A malformed launch returns `UINT32_MAX` and performs no operand access, and its record settles its event in acceptance order. A second command can be accepted while the first is issuing or draining. Count both records until their own completion deliveries. A third launch, legal or malformed, stalls while both are occupied, and a retired record can accept a new descriptor on the following rising edge.

The first accepted dot beat marks execution start. Issue all slices of the older command before the first slice of the younger one. With ready operands and an available D credit, the younger command can issue on the edge following the older command's last dot issue. Older results, write acknowledgements and barrier delivery can still be pending. Carry the owning record and slice index through the pipeline, operand returns, FIFO and write accounting.

### 2.2 Operand dependencies and prefetch

Mark a slice ready after all its required operands arrive. For TMEM A, the fragment of row group g contains eight 32-bit cells per row at columns a through a+7. Its two 128 B halves occupy different bank groups. Fetch each half on an edge when its bank group is free. While the C stream occupies alternating groups, the current A slot serves 16 slices, giving the controller time to fetch the next A group before the row transition. Track grants and returns separately. An A-from-SMEM command uses the same 256 B fragment size. B always comes from SMEM.

MXFP4 scales attach to the rolling slots. Each A slot carries the A scales of its eight rows (8 × 2 B = 16 B), and each B slot carries the B scales of its four columns (4 × 2 B = 8 B). Fetch the scales from TMEM with the slot refill, and release them with the slot. An A-scale fetch reads one word in each of eight banks, and a B-scale fetch reads one word in each of four banks. The two A slots and sixteen B slots hold 2 × 16 + 16 × 8 = 160 B of scales. A full command uses 32 × 2 + 64 × 2 = 192 B, so only two row groups of A scales are resident at once.

Within one command, D must not overlap TMEM A or either scale region. Such a descriptor is malformed. Each slice reads its old C cells before its own D write, and no other slice of the command accesses those cells.

For a queued command, the input state includes the older command's D writes. Compare each younger TMEM read against the older D range before its grant. Let Δ = d_young − d_old, a multiple of four. Both commands issue in row-group-outer order, and each younger C slice or TMEM A half is an aligned 8×4 block in one row group. An aligned block at row group g and column c overlaps older slice (g, j') only when c = d_old + 4j', because aligned four-column ranges either coincide or are disjoint. Hence each block overlaps at most one older slice:

- The old-C read for younger slice (g, j) overlaps older slice k = 16g + j + Δ/4 when 0 ≤ j + Δ/4 ≤ 15.
- The TMEM A half h = 0 or 1 for younger row group g overlaps older slice k = 16g + j' with j' = (a_young + 4h − d_old)/4, when 0 ≤ j' ≤ 15.
- Otherwise the block overlaps no older D cell and needs no wait.

With fixed write latency and ready acknowledgement sinks, D acknowledgements arrive in slice order because only the FIFO head issues writes. The number of fully acknowledged slices therefore counts a prefix. A younger C or TMEM A read that overlaps older slice k becomes eligible once the count exceeds k. In the test configuration, independent bank stalls can reorder acknowledgements. The read then depends on the registered eight-row acknowledgement mask of slice k alone. In both configurations, if the last acknowledgement of slice k arrives on edge `e`, the earliest read grant is `e+1`.

A younger scale fetch that overlaps older D waits for all older D acknowledgements and can first be granted on the edge after the final one. Disjoint prefetches can proceed in the meantime. Once the older record retires, its dependencies clear.

The younger command needs no hold for its D writes. Only the D FIFO head issues write requests, and each bank commits writes in grant order. The older command's slices precede the younger command's slices in the FIFO, so every younger D write follows every older one to the same word. Cross-command write-after-read ordering also holds without a comparator. The older command performs all its C, A and scale reads before its final issue. The younger command's first issue follows that edge, and its first D write follows its first issue by at least the dot latency.

For example, let X and Y be BF16 accumulates on the same D (Δ = 0) under the handoff service conditions of [section 2.6](#issue-traces), with TMEM read returns usable three edges after grant and `L_ack` = 3. X slice s issues on s, enqueues on s+5, has all its writes granted on s+6 and is acknowledged on s+9. Younger slice s depends only on X slice s, so its C read becomes eligible on s+10. The C FIFO entries hold X's slices until X60 frees one on edge 60. Y's C read for slice s is granted on 61+s and usable on 64+s. Y0 issues on 64 and Y continues one slice per edge, even if X's barrier is still stalled. If Y were instead an MXFP4 command with D disjoint from X's D and its A scales in X's D, the full-drain rule applies. X63 enqueues on 68, its writes are granted on 69 and the final acknowledgement arrives on 72. Y's first A-scale fetch is granted on 73 and usable on 76, so Y0 issues on 76. Early acceptance alone never authorizes capturing stale C.

### 2.3 Dot issue, writeback and credits

All transfers sample valid and ready on the rising edge. The dot pipeline has five fixed stages with initiation interval one and never stalls. A slice issues only when its operands are ready and a D FIFO entry can be reserved for it. The available credits equal the free FIFO entries minus the slices in flight, and each issue consumes one. The output of a slice issued on edge `e` enqueues exactly once on `e+5`, into its reserved entry. Carry the slice coordinates, owning record and slice index with the dot results.

Only the FIFO head issues write requests. A head's eight requests address one word in each bank of one group, with all four cell enables set. Hold each pending request stable until grant. Clear each request on its grant, so a partially serviced head retries only outstanding words. The head dequeues on the edge its last pending word is granted. Its credit returns on the following edge, so a head completed on edge `e` can authorize an issue on `e+1`. Count all grants and acknowledgements across banks on each edge against the originating record. A delayed acknowledgement can coexist with younger independent slices while acknowledgement tracking capacity remains available.

### 2.4 Traffic per accepted issue beat

The table divides command traffic by 64 issue beats. It assumes disjoint operands, no external contention, and one refill per source word or scale fetch. A complete command consumes 1 KiB of A and 2 KiB of B and writes 8 KiB of D. Accumulation also reads 8 KiB of old C. The array consumes 256 B of A and 128 B of B on every issue beat through reuse in the tile buffers.

| Accumulate mode | SMEM read | TMEM read | TMEM write |
| --- | ---: | ---: | ---: |
| BF16, SMEM A | 48 B/beat | 128 B/beat | 128 B/beat |
| BF16, TMEM A | 32 B/beat | 144 B/beat | 128 B/beat |
| MXFP4, SMEM A | 48 B/beat | 152 B/beat | 128 B/beat |
| MXFP4, TMEM A | 32 B/beat | 168 B/beat | 128 B/beat |

MXFP4 uses 192 scale bytes across 32 rows and 64 columns. In the specified layout each of the 32 TMEM rows holds one A-scale cell and two B-scale cells. The slot refills read 8 words for each A row group and 4 words for each B slot, or 96 words (1.5 KiB) per command, at any scale base. Overwrite removes the 128 B/beat C read. Elapsed-cycle throughput also depends on bank arbitration, SRAM latency, startup and drain.

### 2.5 Completion and visibility

For each record, wait for its final issue, all its dot outputs and write requests to transfer, and all its D acknowledgements to arrive. A malformed record has no issue or writes. Deliver one completion event per command in acceptance order, so a malformed command never overtakes an older command. Keep the oldest eligible event and its barrier address stable until transfer. That edge retires the record. Dot issue of an already accepted successor can proceed while the older event waits. CTA ownership extends through outstanding explicit transfers and pending notifications.

<a id="issue-traces"></a>

### 2.6 Edge-by-edge examples

**Prefetch across two commands.** X and Y are independent BF16 overwrites with disjoint D and producer-ready, 128-byte-aligned SMEM panels. X issues slice i on edge i (0–63). X's last A group and complete B panel are resident before the handoff. The SMEM path grants one 128 B refill per edge, and each return is usable for dot issue one edge after its grant. Assume no competing SMEM traffic, available refill and acknowledgement tracking, available D credits and a D sink that grants all eight word writes of each head on the edge after it enqueues. No operand aliases require an older D acknowledgement in this example. Edges below are transfers.

| Edge | Dot issue | Descriptor or operand event |
| --- | --- | --- |
| 46 | X46 | Accept Y and retain its registered barrier. |
| 47 | X47 | X consumes A group 2 for the last time and releases its slot on this edge. The earliest refill grant is on 48. |
| 48–49 | X48–X49 | Grant Y's two 128 B A halves. X48 and X49 consume B slots 0 and 1 for the last time. Y's A group 0 is ready on 50. |
| 50–63 | X50–X63 | On edge 50+j grant Y's B[j], j = 0…13. X released that slot on 48+j, so its earliest grant was 49+j. The A halves hold the port on 48–49 and each earlier B refill holds one edge, so the grant falls on 50+j. Y's B[0] is ready on 51. X63 is the final older issue. |
| 64 | Y0 | Y consumes its resident A group 0 and B[0]. Grant Y's B[14]. Older results may still be in flight. |
| 65 | Y1 | Grant Y's B[15]. Each later B slot is ready before its first consumer. |

This example covers the first-issue handoff. X63 releases the other A slot on 63, and Y's A group 1 halves are granted on 66–67 and ready on 68, before Y16 issues on 80. Delaying a needed return, withholding its SMEM grant or introducing an older-D dependency can delay Y. There is no requirement to refill all sixteen B slots before Y0.

**Credit-based issue and stalled writeback.** Use the five-stage pipeline with initiation interval one, so a slice issued on edge `e` enqueues on `e+5`. Supply a ready slice every edge. Start with an empty pipeline and eight free credits. A serviced head can obtain all eight word grants together. With writeback always ready, slice s issues on s, enqueues on s+5, is granted on s+6 and returns its credit for issue on s+7. At most seven credits are reserved on any issue edge, so slices issue on every edge. For the stall case, withhold write grants through edge 10:

| Edge | Dot issue and output | D FIFO after edge (oldest first) | Credits for next edge |
| --- | --- | --- | ---: |
| 0–4 | Issue 0–4. | Empty | 3 |
| 5–7 | Issue 5–7. Enqueue 0–2. | 0, 1, 2 | 0 |
| 8–10 | No credit, so no issue. Enqueue 3–5. | 0–5 | 0 |
| 11 | Grant all writes of 0. Enqueue 6. No issue. | 1–6 | 1 |
| 12 | Issue 8 with slice 0's credit. Grant 1. Enqueue 7. | 2–7 | 1 |
| 13–16 | Issue 9–12. Grant 2–5. | 6, 7 | 1 |
| 17 | Issue 13. Grant 6. Enqueue 8. | 7, 8 | 1 |

From edge 12, one slice issues per edge. Slice s ≥ 8 issues on s+4, enqueues on s+9 and is granted on s+11, so two entries stay queued. If only some words of slice 0 transfer on edge 11, slice 0 remains the head and retries only its outstanding words. Its credit returns on the edge after its final word grant, and each extra grant edge delays slice 8 by one edge. The acknowledgement of a granted word can come later. For each command, the sequence of enqueued slice tags must equal the sequence of issued tags after drain, and each required write must transfer exactly once.

## 3. RTL acceptance

For each test, record the TMEM read return latency, `L_ack`, per-client bank grants, cycles without dot issue and elapsed command cycles from acceptance through barrier delivery. Classify issue gaps by missing operand, cross-command dependency or no D credit.

1. **Exercise the row-group transition.** Use BF16 TMEM A, accumulate, resident B, ready consumers and no external traffic. Trace C returns, both A-half returns, slot readiness and A prefetch grants in the group unused by C. Check whether slices 15 and 16 (zero-based) issue on consecutive edges as A changes slots. Report consecutive issue beats, bubbles and their causes across the full command.
2. **Check layout and arithmetic.** Cover both precisions and A sources, overwrite and accumulate, unequal K32 scales, D and TMEM A bases congruent to 0 and 4 modulo 8, and last legal and first overflowing bases. Compare every FP32 cell with independent arithmetic references. Check that cells outside D are unchanged and that TMEM A generates zero SMEM A reads. Check that a misaligned D or TMEM A base, and D overlapping TMEM A or a scale region, return `UINT32_MAX`, access no operand and settle their events.
3. **Stress arbitration and storage.** Contend scale prefetch and explicit windows with MMA, including unaligned windows from two warps that read and write different cells of one bank word. Check at most one read and one write grant per bank per edge, no read and write grant to the same word on one edge, correct returned data across warps and exact slice coverage. Stall read returns, writes and acknowledgements independently. Verify that each A slot, B slot and its scales refill no earlier than the edge after the last consuming issue. Verify the eight-entry FIFO limit and the credit accounting: a slice issues only while free entries minus slices in flight is at least one, and each credit returns on the edge after its head's last word grant.
4. **Check cross-command handoff.** Reproduce the edge traces above under their stated service conditions. Compare tags and word grants after drain. Delay one pending B return past the first-issue edge. Repeat the handoff with concurrent DXA writes into a disjoint SMEM buffer and report the Y0 delay. For accumulates on the same D (Δ = 0) and on offset D, delay older acknowledgements and check that each younger C or TMEM A read waits for exactly the overlapping older slice. Check the returned bits. Check the full-drain rule for scales in older D, and that younger D writes follow older ones in each bank.
5. **Delay completion.** Hold the older barrier event while a disjoint accepted successor issues and a third launch waits. Include a malformed launch between legal ones. Verify stable barrier identities, in-order single delivery per record, next-edge record reuse and CTA retirement after explicit transfers drain.
