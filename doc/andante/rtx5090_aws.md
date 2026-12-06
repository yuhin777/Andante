# Andante on RTX 5090 with warp specialization (A-WS)

Can the indexer and attention share four Tensor Cores per SM and still
beat whole-batch software by **more than 1.7×**? The test case is one
cached CSA prefill operator, batch 32, final context 524,288 tokens and
1,024 new queries per request. Count preparation through the last attention
output. Keep the original projection, packing and cache-update time.

The proposed SM scans **four adjacent queries per Key fetch**. Four index
warps feed the native tensor units while twelve main warps consume the
preceding tile. A 16-lane score epilogue and a selector with separate
collection and winner banks allow the scan to continue through a merge.
A fixed issue schedule charges both clients for service on the same units.
The [static check](#static-review) tests the target and reports the first
passing issue efficiency, including a short final wave. Start physical
evaluation with the [92.5 KiB option](#compact-storage). The following
146.9375 KiB reference keeps separate banks to isolate the cost of reuse.

This Level 2 proposal retains native K64. It adds operand delivery, result
routing, selection, gather and scheduling hardware. A stock RTX 5090 runs
the software control. The [dedicated cluster indexer](proposal.md), Vortex
instructions and [P1–P3 experiments](../../experiments/README.md) remain
separate comparisons.

## Machine and workload

| Boundary | Design point |
| --- | --- |
| Board | RTX 5090, GB202, compute capability 12.0, 170 active SMs, 96 MiB L2, 32 GB GDDR7, 512-bit interface at 28 Gbit/s per pin and 1,792 GB/s nominal peak |
| Level 2 | Publication [sparse-5090](../../model/rtx5090/README.md) runtime, 2,895 / 2,895 / 2,317 / 13,801 MHz core / interconnect / L2 / DRAM, one 5,500-cycle persistent launch after preparation |
| SM | Four scheduler partitions with one tensor unit each, 48 warps, 65,536 ordinary 32-bit registers, 101,376 B opt-in shared memory per CTA |
| Shared resources | Preserve the model's K64, K32 and K16 service rules. Use CTA-local storage without cross-CTA shared memory, TMEM, `wgmma` or `tcgen05`. |

See NVIDIA's [RTX Blackwell white paper, Table 1](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=14),
[CUDA device list](https://developer.nvidia.com/cuda/gpus) and
[Blackwell occupancy guidance](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).
Use the [staged release profile](../../model/rtx5090/stage.sh) for replay.
The historical integrated preset has different cache geometry and timing.

Both [workloads](../workloads.md) have 64 index heads, one Key head and
dimension 128. For absolute zero-based query position `q` and N prepared
index entries, only IDs in `[0,V)` are legal.

| Profile | Rows per scan | V | Key payload and scale | K | Meaning of an ID |
| --- | ---: | --- | --- | ---: | --- |
| DeepSeek-V4-Flash CSA | 1–4 | `min(N, floor((q+1)/4))` | 64 B E2M1 and four UE8M0 bytes | 512 | One compressed KV vector. Also consume a separate window of up to 128 original tokens. |
| DeepSeek-V3.2 DSA | 1 | `min(N, q+1)` | 128 B E4M3 and one positive FP32 scale | 2,048 | One token, modeled as a 576-element BF16 MLA row |

A CSA tile uses consecutive positions from one sequence, layer and immutable
cache epoch. For positions 0 through 3 the four visible counts are 0, 0, 0
and 1. Only the last row can select compressed ID 0. All four still have a
local window. Fetch the union of the visible Key ranges once and mask each
row separately before selection. Never fetch beyond prepared storage.

## Tile ownership and overlap

```mermaid
flowchart LR
    K["Shared prefix"] --> B["Three Key banks"]
    B --> T["Four shared Tensor Cores"]
    Q["Four index queries"] --> T
    T --> E["16-lane FP32 epilogue"]
    E --> C["Collection banks"]
    C --> R["Radix selection"]
    R --> W["Winner banks"]
    W --> R
    W --> I["Committed tile IDs"]
    I --> G["Paged gather"]
    G --> A["Main warps"]
    A --> T
    T --> O["Attention output"]
```

1. **Prime.** After the input epoch becomes visible, reserve one scan
   context and one entire ID bank for tile A. The first scan is exposed.
2. **Overlap.** Once A publishes, main warps gather A and run attention.
   Index warps scan B into the other ID bank. Tentative winners cannot
   start attention. A and B may have different cache views.
3. **Refill.** After B's last operand and weight reads, its selector can
   finish independently. If A has retired, reserve A's freed ID bank for C
   and stage C's Q and initial Keys during B's drain. C cannot issue until
   B has published and the selector has released its state.
4. **Drain.** The last tile still pays for all its attention outputs.
   A stalled reader holds its ID bank. If neither bank is free, defer the
   next refill without blocking the current selector or reader.

A ticket names a CTA-local ID bank and generation. A release sampled at
edge `e` makes the resource available at `e+1`. Keep separate descriptor
latches for the reader, finalizing scan and pending refill. The latter
two share one datapath. At most two tickets are live. No kernel inherits
a ticket from another CTA. Single-token decode has no independent successor
in the same request. Never count future tokens, projection or MoE as free
overlap.

### CTA admission

The [attention control](../../experiments/level2-sm120/e04-validation/rtx5090/sparse/attention.cu)
uses two CTAs per query. The proposed persistent CTA runs their two 32-head
slices **sequentially**, reusing the same 384-thread main body and panel
space. Charge two KV traversals per query. Preserve the main body's 384-way
barriers in a separate participation mask. The four index warps synchronize
among themselves and exchange tickets with the main body.

Budget 168 registers per main thread, or 64,512 registers. Uniformly
allocating 168 to all 512 threads would require 86,016. Give the four
control warps a separate 16-register-per-thread file and a restricted
instruction subset. Charge 8 KiB plus its ports and context selection.
Check allocation granularity, spills and the compiler's register controls
on the fused body. Use the existing 97,936 B main shared layout, leaving
3,440 B for barriers and metadata. Route gathered sectors into the existing
operand stages. Adding another pair of panels would exceed the CTA limit.

Two packed panels need `2 × 64 × 584 = 74,752` B. Holding 32 KiB of
attention Q alongside them would require 107,520 B. Stage Q in the second
panel's space during the opening, then move it to compute registers before
the next panel arrives. Across eight compute warps, one copy of Q and
one FP32 output accumulator per element consume 32 and 64 registers per
thread respectively. Keep those within the main-thread budget. Verify
fragment replication, any unpacking scratch and the last Q read before
enabling the alias. Missing this handoff stretches the next panel deadline.

## Shared tensor schedule

One group consists of eight Keys for one row. A round covers the same eight
Keys for every row in the tile. Partition `w` owns heads `16w..16w+15` of
each index row. Its index warp queues a bounded chunk command. A sequencer
issues the first half for two independent rows before returning to the
first row's dependent accumulation. Every tensor instruction still
needs a physical grant. This dispatch path and its operand buffers are new
hardware. Do not assume a stock warp can sustain the grant rate.

| Instruction | Per-unit dispatch interval | Result latency | Other restriction |
| --- | ---: | ---: | --- |
| Index MXFP4 m16n8k64 | 16 | 25 | Two dependent steps per CSA group |
| Dense E4M3 m16n8k32 | 16 | 32 | At least 32 cycles between K32 grants on that unit |
| Dense BF16 m16n8k16 | 32 | 32 | Consumes two 16-cycle slots |

Use the [model service rules](../../model/rtx5090/README.md#instruction-and-shared-memory-timing)
and [instruction forms](../../model/rtx5090/sass_primary_hints.rules).
The following times are proposed issue edges under ready operands. A missed
deadline stalls the affected schedule. Never issue two clients to one unit
on an edge or advance an unaccepted instruction.

### A four-row round

| Relative cycle per partition | Work |
| --- | --- |
| 0, 16, 32, 48 | A step 0, B step 0, A step 1, B step 1 |
| 64 | Optional main grant. Let d be 0, 16 or 32 cycles according to the grant. |
| 64+d, 80+d, 96+d, 112+d | C step 0, D step 0, C step 1, D step 1 |
| 128+d | Optional second main grant. Start the next round after its service interval. |

The index-only period is 128 cycles, or 32 cycles per eight-Key group.
The two steps for a row are 32 cycles apart. A four-entry accumulator
ring allows the next group to start before the previous result drains.
Allocate on step 0. Each 2 KiB entry has four 512 B warp fragments.
Forward partial results to step 1 and hold the final fragments until the
epilogue's last read. A write at cycle 57 can first be read at 58.
Without main grants, epilogue reads span `[58,90)`, `[90,122)`,
`[122,154)` and `[154,186)`. The next A starts at 128 and the next B
at 144. Two banks would already collide when C starts at 64.

Each warp gets a 64 B/cycle Q bank. Prefetch its 544 B half fragment
including scales in nine cycles into alternating latches. Broadcast the
same 272 B Key half to all four partitions from one staged eight-Key
group. A 64 B/cycle Key port stages both halves in nine cycles. Preserve
the current group through its final use while loading the next. Budget
the full-width accumulator feedback and forwarding path separately from
these operand ports.

### Main grants and readiness

The [CSA fixture](../../experiments/level1-rtx5090/shared-baseline/reference.py)
has 640 attention entries at the target shape. Each 32-head slice processes
ten 64-entry panels. The per-panel counts below divide the work evenly
among four units. Keep QK order, the tile-local softmax and sink, weight
rounding and the original XV reduction order.

| Work per panel per physical unit | Formula in warp MMAs | Grants |
| --- | --- | ---: |
| BF16 QK | `32 × 64 × 512 / (16 × 8 × 16 × 4)` | 128 K16 |
| FP8 XV | `32 × 64 × 448 / (16 × 8 × 32 × 4)` | 56 K32 |
| BF16 XV | `32 × 64 × 64 / (16 × 8 × 16 × 4)` | 16 K16 |

Each row consumes 11,520 K16 and 4,480 K32 grants across the SM. The
shared dispatch cost is **110,080 cycles per row** even with perfectly
ready main warps. Add this cost to the scan demand. Taking the larger of
the two isolated times would count shared slots twice.

Allocate 2,040 rounds per 32-head pass. Reserve 360 rounds at the start
for Q and the first panel. Then repeat the schedule below ten times.

| Rounds | Main work in those rounds |
| ---: | --- |
| 64 | Two QK grants per round per unit |
| 32 | No main grant. Allow softmax and weight conversion. |
| 36 | Two XV grants per round per unit, FP8 first and BF16 last |
| 20 or 180 | Allow the next panel to become ready after panels 0–8. After panel 9 allow 180 rounds for output writes. |

Thus one pass costs `360 + 9 × 152 + 132 + 180` rounds. Eight passes
serve four rows. Another 64 index-only rounds complete the 16,384-round
envelope. Suppress masked operations and all out-of-range reads, but
charge their reserved slots. With no previous tile omit all main grants.
The gaps allow independent work. They do not guarantee it fits. Ready
bits cover translations, panel data, scoreboard dependencies and scalar
work. A late client stretches the calendar. Reassign a missed slot only
if the pending work is rebooked and charged. Serve the oldest ready
client first on recovery, then resume the recorded step. A warp waiting
on a response cannot reserve a unit needed to produce that response.

### Other widths and the final wave

Full waves cover 170 SMs × 4 consecutive queries. After 48 such waves,
128 queries remain in the last request. Spread them across 128 SMs,
one query each. On these SMs grant K64 at offsets 0 and 32 in a 112-cycle
round. The previous tile's two main grants fit at 48 and 80, with the same
panel order. The remaining 42 SMs finish their previous four rows. Charge
all 170 consumers. Finish the 128 singleton rows with a separate attention
drain. Reserve the same two 2,040-round passes for this final consumer
at 112 cycles per round with no index traffic. Do not round 8,192
four-row tiles down to 48 waves.

For other CSA tile widths, mask unused rows in the four-row template.
Short contexts must pay for any main work still outstanding at the end
of the scan. The target calendar is specific to B32/512K. For DSA use
one row, four increasing K32 steps per warp, at least 32 cycles between
steps and an explicit wait for each result. Hold the accumulator until
all heads finish. Run main work serially if no legal overlap is available.
The CSA speedup test makes no DSA timing claim.

## Scoring and exact selection

### Preserve the score order

The CSA epilogue reads two Keys × eight adjacent heads per cycle. Rotate
through four Key pairs before revisiting a partial sum. Require a four-cycle
or faster FP32 recurrence or charge the stall. Follow
[ordered_head_scores and check_index](../../experiments/level1-rtx5090/shared-baseline/reference.py#L135-L187).
Apply ReLU before multiplying by signed weights. Round each odd product,
then combine the even product with it using a single final rounding.
Accumulate the eight tiles in order for each of four lanes. Finish with
`(0+1)+(2+3)`. A balanced 64-input sum can change the winners. Verify
the dots and scores as well as the output IDs.

For DSA fold query scaling into the FP32 head weights. Apply ReLU to each
dot, weight each result, sum with an adjacent-pair tree, then multiply by
the Key scale. Round each operation to FP32, nearest even. Require a
matched DSA software scorer before claiming equivalence.

### Bounded storage with continuous admission

Normalize signed zeros to +0. Complement all bits of a negative FP32
score or flip the sign bit of a nonnegative one. Larger unsigned ranks
win. Break ties by larger logical ID. A nonfinite score faults the tile
before successful publication.

Give each active row two K-tuple collection banks and two K-tuple winner
banks. A tuple contains a 32-bit rank and a 32-bit logical ID. The same
8,192 tuples serve four CSA rows or one DSA row. Each bank has four
single-port stripes, selected by tuple offset modulo four.

1. Collect consecutive **visible** scores in ID order, without a
   distribution-dependent gate. Close a block after K tuples or at the
   causal end. Copy the first block to winner bank 0. Empty rows need
   no block.
2. For block b greater than zero, read the previous winners followed by
   collection bank `b mod 2`. Read four tuples per beat. Four byte passes
   from most to least significant select the Kth rank. Each lane has a
   private 256-bin histogram with 16-bit counters and same-bin forwarding.
   Count only ranks matching the prefix selected so far. Combine the four
   lanes and walk bins from high to low, subtracting larger counts from
   the remaining rank.
3. In a fifth pass discard lower ranks and the **earliest** excess cutoff
   ties, including ties within a beat. Pack up to four survivors per cycle
   into winner bank `b mod 2` with a rotating stripe offset. The write
   bank is disjoint from both sources. The other collection bank can
   accept the next block. Flip the winner pointer and release the closed
   collection bank after the last write.

Each discarded tuple has at least K better tuples in the processed prefix.
The stable pass preserves ascending IDs. At completion publish `min(K,V)`
IDs in that order and pad to K with `-1`. For K=2, scores
`[3,1,1,1,4]` leave IDs 0 and 3 after the second block. The short final
block replaces ID 3 with ID 4. No early selection authorizes attention.

### Service budget and backpressure

One shared engine handles a full CSA merge in a proposed **1,536 cycles**.
Budget five scans of 1,024 tuples at four tuples per cycle, four 32-cycle
histogram walks at eight bins per cycle including clear, and 128 cycles
for resets, pipeline drain and handoff. Scan and clear all bins even if
the cutoff is known early. Charge the same bound for a copy or short
merge. A flat stream receives the same service as any other distribution.
DSA has up to 4,096 inputs per merge and needs a separate 5,376-cycle
budget under the same service assumptions.

The four CSA rows close once per 64 rounds. Even without foreground grants
that gives 8,192 cycles for four jobs consuming 6,144. The 16-tuple FIFO
accepts two scores per cycle for four cycles after a 16-cycle epilogue
pipeline allowance. Reserve space before draining an accumulator. If the
next collection bank is occupied, stall that row, then the epilogue and
new index grants. No merge waits on a future score or a consumer panel.

Budget 13,312 cycles after the last round. Two outstanding blocks per row
cost at most 12,288 cycles, four ID exports at four IDs per cycle cost
512 and 512 remain for residual pipeline work and publication. At most
two blocks per row are needed because a third block cannot begin until
the first collection bank is free. Check the last full block immediately
followed by a short one. A missed service target extends the drain.

## Programming and delivery

Use a contiguous array of one to four 64-byte, 64-byte-aligned little-endian
row descriptors. Pointers are device addresses. Keep the descriptor, inputs
and mapping epoch immutable through retirement.

| Offset in bytes | Fields |
| --- | --- |
| 0, 8, 16, 24 | Four u64 pointers to Q values, Key values, FP32 weights and a 64-byte view |
| 32, 36, 40, 44 | Four u32 values for absolute position, prepared count, sequence and epoch |
| 48, 50, 51 | u16 K, u8 profile (0 DSA, 1 CSA), u8 hint percentage (0 disables, otherwise 1–100) |
| 52, 54, 56 | u16 multicast group (0 private), u16 reserved zero, u64 row cookie |

The view holds eight u64 words for Q scales, Key scales, local and global
page tables, local and global pool bases, and the two pool sizes in bytes.
Layer, address space, shared offsets, table extents and attention Q/output
bindings come from the CTA launch. Validate all bounds with widened
address arithmetic. Match the [fixture's split value and scale planes](../../experiments/level1-rtx5090/shared-baseline/batch.py).
Do not silently repack the whole index cache.

| Proposed intrinsic | Acceptance and effect |
| --- | --- |
| `idx.cfg(desc, rows)` | An elected lane atomically reserves a free ID bank and input context for a compatible tile, or returns busy without changing ownership. The ticket covers all rows. |
| `idx.fill(ticket, first, count)` | Queue a contiguous Key chunk into a free bank. Advance the cursor on acceptance. Mark readable only after value and scale replies are visible. |
| `idx.mma(ticket, first, count)` | The four index warps enqueue matching chunk commands. The sequencer expands each eight-Key round into the ordered row and dimension steps above. One pending chunk per partition may look ahead. Every partition must agree before the first grant. |
| `idx.commit(ticket)` | Seal after the last required command is accepted. Wait for all groups, exactly V scores per row, final merges and ID writes. Release-publish counts and IDs once per tile. |

Require positive in-range counts, eight-aligned starts and counts divisible
by eight except at the end of the union. Bound fills by the segment and
bank size. An all-empty tile can commit directly. Match delayed replies
by ticket, chunk, row and step as applicable. Nonblocking fills must leave
room to issue the operation that frees the current bank. Retry busy requests
without replaying accepted work. No pending refill can overwrite live
accumulators or reuse the old selector state.

### Confirmed paged gather

Acquire the committed ticket before reading IDs. Walk the causal local
window first and the ascending compressed IDs second. For ID j, use
`p = table[j // 64]`, `s = j % 64`. DSA uses the global table only and
byte offset `(64p+s) × 1152`. For [packed CSA pages](../../experiments/level1-rtx5090/shared-baseline/reference.py#L280-L308)
use page base `base + 37376p`. Fetch 576 bytes at `576s` and eight footer
bytes at `36864 + 8s` relative to that base. A per-token stride of 584
would read the wrong payload at slot 1.

Reserve one of two existing stage destinations before fetching a panel.
The gather engine can track 96 outstanding 32-byte sectors plus separate
translation credits. Merge identical requests only when all destination
tags fit. Otherwise issue a separate request. Retire a sector after all
its writes, independently of completing the whole panel. A full table
must still accept replies. Preserve every occurrence and both head passes.

Signal readiness after the last write using the ticket, row, head slice,
panel ordinal, valid count and physical stage phase. Toggle phase on
every reuse including row boundaries. Main warps acquire the matching
phase and send one acknowledgement after all readers finish. A stalled
panel 0 permits panel 1 to fill but prevents panel 2 from overwriting it.
A zero global count does not skip the local window. Release the ID bank
after the final acknowledgement and output write of the last row.

On fault, wake waiters with error, suppress successful completion, drain
requests and retry affected work in software. Ignore stale replies for
publication. Drain before generation wrap, page reuse or CTA exit.
Optional prefetch is **off** in the static schedule. For P greater than
zero, the first nonfinal merge with `100 × scores_seen >= P × V` may
hint up to 16 surviving IDs to L2. Use 64-bit arithmetic. Drop hints under
pressure. They never target CTA storage or signal a panel. Recheck final
IDs even on a hit. Cancel queued hints on teardown and drain accepted
translations and reads with demand priority.

## Key reuse and memory deadlines

Use three 8.5 KiB Key banks. A full CSA chunk contains 128 Keys and
occupies 272 sectors of 32 B. Reserve destinations for all three chunks
at setup. While consuming one, fill the next two. The last operand read
releases the bank, with reuse on the following edge. A full chunk lasts
at least 2,048 cycles in a four-row wave and 1,792 in the singleton wave.
At the fastest cadence, two chunks of lead time give 4,096 or 3,584
cycles respectively between releasing a bank and needing its next chunk.
Subtract issue and staging time. At 272 sectors per full chunk, reserve three
272-bit receipt maps and track destination credits independently from
the gather table. Shorten DSA fills to 64 Keys per bank.

### Multicast and arbitration

Group adjacent SMs by address space, layer, request, epoch, Key and scale
bases, and format. Align groups to the request's tile ordinal. Four-way
delivery gives 43 source streams for a 170-SM wave and 32 for the final
128 singles. The four rows **within** an SM share their Key even if
cross-SM fanout falls to one. Charge every destination at the network
leaves. Each active SM needs up to 544 B per 128 cycles for four rows
or per 112 cycles for a singleton. This fabric extension is part of the
cost.

Keep at most four 4,096-entry segments per logical group. Snapshot a
consumer mask per segment, dropping rows past their causal end. Send a
line only to destinations with fill credit. Clear a bit on that member's
last required reply or explicit exit. Release a zero-mask record on the
next edge. If a member blocks the window for 4,096 cycles without progress,
detach it and resume privately without duplicating accepted reads. Directory
overflow also uses private reads. Late readers may miss. No attention
consumer waits at a chip-wide barrier.

For the publication model's 128 slices and 24 ways per set, start with
12 ways for confirmed KV and translations, ten ordinary ways and two
streaming ways. This is 48 / 40 / 8 MiB. A four-segment CSA window uses
1.0625 MiB per distinct prefix. Eight such prefixes already exceed the
streaming quota. Multicast must work on outstanding reads. No segment
mask pins cache data or guarantees a hit.

At each controller prefer foreground demand, then urgent fills, normal
fills and optional hints. Limit normal bursts to 4 KiB, reconsidering
demand at each transaction. Promote a fill on a main-row wait or after
256 controller ticks including source queue time. Reserve demand and
urgent credits. After 31 eligible losses to foreground traffic, grant
the oldest urgent request. Rotate within classes including page walks
and writes. Return traffic uses independent credits. Sample queue depth
every 64 controller ticks. Halve hint admission at 50%, drop hints and
halve normal admission at 75%, and admit only demand and urgent traffic
at 90%. Progress requires eventual memory service and fair consumers.

### Static bandwidth check

The test charges one useful 32 B sector per four DRAM ticks per controller,
or `16 × 32 × 13.801 / 4 = 1766.528` GB/s before a bandwidth multiplier.
Use the release profile's clocks and verify its atom accounting in replay.
Charge all sectors against GDDR7 except explicitly shared Key reads.
Do not award L2 hits for speculative or repeated KV.

For each 32-head pass, charge a total of 480 KiB per consumer. One entry
needs 18 payload sectors and up to one footer sector. A 64-entry panel
therefore needs up to 38 KiB plus 2 KiB for one page-table sector per
entry. The opening also needs 32 KiB of attention Q. Use the following
transfer deadlines, including padding for other metadata.

| Interval | Rounds | Foreground budget per active consumer |
| --- | ---: | ---: |
| Before the first QK | 360 | 74 KiB for Q, first panel and metadata |
| Each of nine panels with a successor | 152 | 41 KiB for the next panel |
| Final QK through XV | 132 | 4 KiB for residual traffic |
| After the final XV | 180 | 33 KiB for output and LSE |

For each interval add `544 × rounds × source streams` Key bytes. Take
the larger of its scheduled cycles and the rounded-up transfer time plus
a 1,024-cycle response allowance. Charge a continuous Key reservation even
for chunks staged at setup. At 80% bandwidth this allows about 488 B per
core cycle across the chip. An opening of only 64 index rounds would give
8,192 cycles to supply over 12 MiB of foreground data. It fails even
without Key traffic. The longer opening fixes that budget by moving
index-only work forward. The singleton wave can still stretch at later
panel deadlines.

This test checks byte budgets. It assumes the panel being processed can
overlap the next fill, responses make progress and the fabric can serve
all destinations. Check per-channel imbalance, burst alignment, late
translations, stage reuse, 96-sector occupancy and queueing separately.
For example, a run of misses with 1,024-cycle latency permits at most
`96 × 32 / 1024 = 3` B/cycle per SM through the gather table. Longer
latency or fewer independent slots can stall an otherwise legal calendar.

## Cost

| Added data per SM | Reference KiB | Compact KiB |
| --- | ---: | ---: |
| Four CSA Q vectors per head, scales and signed weights | 18 | 18 |
| Key banks | 25.5 | 17 |
| Incoming scores | 32 | 10 |
| Winners | 32 | 16 |
| Published IDs | 16 | 8 |
| **Q, Key, selection and ID arrays** | **123.5** | **69** |
| Four accumulator entries with parallel feedback | 8 | 8 |
| Q half-fragment and full Key group latches | 5.3125 | 5.3125 |
| Four histograms and 16-tuple input FIFO | 2.125 | 2.125 |
| Eight-tuple compaction buffer | 0 | 0.0625 |
| Index warp register file | 8 | 8 |
| **Data subtotal** | **146.9375** | **92.5** |

### RTX 5090 area estimate

Use the [GeForce RTX 5090 configuration in NVIDIA Table 3](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=46)
for timing and sizing. Model one extension for each of **170 enabled SMs**
and express incremental area relative to the original **750 mm²** TSMC
4N die. This assumes 170 physical copies of the extension. If every SM
site on a full GB202 receives the hardware before binning, scale the
replicated cost by `192 / 170`. Disabling an SM does not reclaim silicon.

| Capacity on the RTX 5090 | Reference | Compact |
| --- | ---: | ---: |
| All added data across 170 SMs | 24.39 MiB | 15.36 MiB |
| Q, Key, incoming, winner and ID arrays only | 20.50 MiB | 11.46 MiB |

The 37.05% reduction describes logical capacity. The existing CTA has
only 3,440 B left before metadata. Neither design borrows cache ways or
assumes spare RF ports.

For an optional same-die estimate, measure the two L2 regions on the
GB202 side of the [annotated die photograph](https://www.tomshardware.com/pc-components/gpus/gb202-die-shot-beautifully-showcases-blackwell-in-all-its-glory-gb202-is-24-percent-larger-than-ad102).
Exclude the memory controllers and central gap. Let f be their combined
fraction of the die. Both regions together contain 128 MiB of physical
L2, of which the 5090 enables 96 MiB. Divide the photographed area by
the physical capacity so each byte and its area cover the same silicon.

```text
array MiB = 170 × array KiB per SM / 1024
L2-equivalent array area in mm² = 750 × f × array MiB / 128
```

This estimates the five array groups at the gross L2 region density.
L2 has its own tags and control. Small SM-local banks have different
ports, utilization and timing. The estimate can err in either direction.
It excludes the RF, accumulator, latches, histogram, FIFOs and new logic.

For [physical comparison](../../experiments/level3-rtl/e13-ppa/README.md#implementation-cost-and-area-matching)
compile the actual depths, stripe widths and port counts. Price the RF,
feedback, latches, 16-lane score path and control separately. Add macro
rounding, descriptors, receipt maps, 96 gather entries, tags, destination
lists, arbitration, routing and multicast wiring. Compare throughput per
area at each achieved clock. Both designs retain the four tensor units.

## Compact storage

Keep the four-query scan, full 32-bit ranks and IDs, tensor calendar,
attention layout and externally visible results. The following changes
replace the reference bank and admission rules together.

### One spare collection slice

Use five 512-entry **rank-only** slices with four single-port stripes
each. Four slices collect and one is spare.
Each closed slice records its starting ID and length. Recover the ID as
start plus offset on every read. Only visible, consecutive scores enter
a slice. Start rows A, B, C and D with blocks of 128, 256, 384 and 512
scores respectively, then use 512 per block. A singleton starts with
512. Close a short last block at V. Append in order when the union fits
in K, otherwise run the same radix cutoff on the actual union.

On a nonfinal close, assign the spare to that row and retain the sealed
slice through its merge. It becomes the next spare one edge after the
last use. The stagger spaces regular closes by at least 1,952 cycles
in the target calendar. A final block needs no replacement. Drain any
preceding merge before serving the final blocks in row order. On a late
merge, stop admission before losing a score. Allow the closed job to
finish even while the collector is stalled.

### One winner slice per row

Store 512 rank-ID pairs in four single-port stripes per row. In pass
five, latch a four-tuple beat before reusing its locations. Keep at most
three survivors from the previous beat and append at most four. Pause
reads to flush each packed four-tuple beat to the front of the same
winner slice. The number written never exceeds the number already read.
After the old winners, the input comes from a disjoint rank slice. Drop
early cutoff ties in the same order across the boundary. The result
contains K tuples whenever compaction is needed.

Charge up to 128 extra write beats per CSA job, raising 1,536 cycles
to **1,664**. One unfinished regular job and four final jobs require at
most 8,320 cycles of selector service. Retain the 13,312-cycle drain,
including up to 512 export cycles and 512 cycles for pipeline work and
publication. Check final score arrival separately. For DSA concatenate
four rank slices and four winner slices, stall the next block until the
merge releases its input, and budget 5,888 cycles per job. Serialize DSA
tiles. The CSA timing test covers neither DSA throughput nor its stalls.

### One physical export bank

Keep two logical ticket records. In this variant `idx.cfg` reserves a
record and input context. The writer holds its final results in the
winner slices until it can claim the sole 2,048-ID bank. The reader
releases that bank only after both the last acknowledgement and the last
output write. If the later event arrives at edge e, the earliest takeover
is at e+1. A delayed reader stalls export and publication.
It can finish without the new tile. Publish only after writing all counts,
IDs and padding. The next scan cannot reuse winner slices before publication.
The next input refill may still overlap the drain once a ticket is free.
Extend the schedule on any late release.

### Smaller Key banks and separate bandwidth reservations

Use four banks of 64 CSA Keys (4,352 B and 136 receipt bits each), or 32
DSA Keys per bank. Stage four chunks at setup. Double the fill command
rate relative to the reference. A CSA chunk lasts at least 1,024 cycles
in a full wave or 896 in the singleton wave. After a bank's final read,
three such periods remain until its next use.

Round useful service down to whole 32-byte sectors per eight core cycles.
At 80% bandwidth, reserve 47 of 122 sectors for the Key streams and 75
for attention. Giving Keys 46 sectors would take 1,031 cycles for 43
streams including alignment, longer than the 1,024-cycle period. Keep
the reservation even if some Key slots go unused. For each foreground
deadline charge seven cycles for alignment, whole eight-cycle windows
for its bytes and the 1,024-cycle response allowance. Setup and final
attention can use the entire budget. For S Key sources, require one
transfer every period and check the following lead time in cycles.

```text
transfer = 7 + 8 × ceil(136 × S / 47)
ready    = 1 + transfer + 1024 + 9
transfer ≤ period
ready ≤ (banks − 1) × period
```

The allowances cover window alignment, next-edge reuse, response time
and staging. At 43 and 32 sources, four banks leave 1,031 and 903 cycles
respectively. Three banks would leave only seven in either case. These
bounds assume pipelined responses, per-stream progress and simultaneous
delivery to all reserved destinations. The controller must sustain the
split or charge stalls. Recompute it on a fanout change. The aggregate
bandwidth check for the reference alone cannot establish these deadlines.

## Static review

Run the [functional selector](../../experiments/level2-sm120/e07-design-space/check_aws.py)
and [issue and bandwidth checks](../../experiments/level2-sm120/e07-design-space/aws_schedule.py)
with standard Python 3 from the repository root.

```sh
E7=experiments/level2-sm120/e07-design-space
python3 "$E7/check_aws.py"
python3 "$E7/aws_schedule.py"
python3 "$E7/aws_schedule.py" --e3-data "$E3_DATA"
python3 "$E7/aws_storage.py" --e3-data "$E3_DATA"
```

The [compact storage check](../../experiments/level2-sm120/e07-design-space/aws_storage.py)
also runs without E3 inputs. It checks in-place selection, all consecutive
four-row starts in the target window, singleton tails and Key refill lead.
With E3 inputs it applies the split service above to the same timing test.
Pass `--l2-fraction F` to `aws_storage.py` for the optional
[RTX 5090 area estimate](#rtx-5090-area-estimate). Supply a fraction
between zero and one. Without it, the script reports capacities only
for the storage comparison.

Point `E3_DATA` at the local [E3](../../experiments/level1-rtx5090/README.md)
data directory containing `b32-h512k-q1024.json` and the corresponding
`-trace.csv`. Optional `--control DIR` checks one two-CTA attention capture
by joining its PTX line numbers to executed lane counts. These files stay
in the local experiment archive.

### Conditions for exceeding the target

Let F and T be the medians of 21 unsplit whole-batch full and tail times.
Let P be the median paired difference of full and tail times. In milliseconds
the allowed tail is `F / 1.7 - P`. Include the persistent launch. Compute
both `F / (P + predicted_tail)` and `T / predicted_tail`. Only the first
ratio tests the target. Use unrounded values for the strict comparison.

1. Bound the best possible shared service by summing
   `32 × ceil(V/8) + 110080` SM cycles for every row, dividing by 170 and
   adding the launch. This ignores uneven waves, all other work and stalls.
2. Charge each setup the larger of 12,288 cycles and transfer time plus
   the response allowance. Load 4,608 B of index inputs and 128 B of
   descriptor and view per row. Per stream, stage three 8,704 B chunks
   in the reference or four 4,352 B chunks in the compact design.
   Expose the first setup and final selector drain. Between scans charge
   `max(13312, 128 + next_setup)`. The 128 cycles cover the last operand
   reads and next-edge release. Wait for a free input context and ticket.
   A busy ID bank delays setup in the reference and export in the compact
   design. Charge any exposed delay.
3. Check the prime, 47 mixed full waves and singleton wave. In each use
   the maximum of the tensor calendar, deadline-adjusted service and the
   previous tile's attention allowance. The latter converts the separate
   whole-batch attention trace to average SM cycles per query and scales it
   for the number of preceding rows. Preserve the two-pass final attention
   drain even after indexing ends.
4. For each scan calendar of C cycles, add `ceil(C × (1/η - 1))` for
   residual losses beyond the explicit stalls. Here η measures how closely
   the implementation follows the reserved schedule, including its planned
   gaps. It is distinct from Tensor Core utilization. Sweep it, fanout,
   bandwidth, attention slowdown and setup overlap. A passing point
   establishes conditional feasibility. Sustained efficiency still needs
   measurement.

### Acceptance gates

- **E4–E6.** Check the compiled MMA mix, data layout, exact counts,
  ordered IDs, physical slots and outputs against matched oracles. Compare
  the fastest full-batch B1, a serial A-WS control and the identical
  hardware with overlap. Preserve the dedicated P1–P3 series and charge
  equal-area B2/B3 controls separately.
- **E7–E8.** Test the four-row calendar at the target and replay shorter
  contexts, smaller batches, causal tails, mixed traffic and single-token
  decode separately. Measure missed reservations and exposed waits by
  cause. Reject any gain that depends on a changed precision or lost
  output. Report decode p99 and the full-operator ratio even on a loss.
- **E10–E15.** If selected for RTL, test bank boundaries, stalls, faults,
  phase reuse and late replies on the RTX 5080 host. Synthesize the full
  path including SRAM and clock effects. Feed only validated sparse-path
  predictions into serving estimates and keep TTFT and TPOT separate.
