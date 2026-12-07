# A-WS v1 on RTX 5090

A-WS overlaps an exact Indexer scan with sparse Attention on previously
published rows. **V1 provisions eight row contexts and six Key slots per
SM, with 103.625 KiB of dedicated data.** Its default dispatch fills all
eight contexts, uses all six slots and double-buffers Attention. Each
SM reads Keys independently through L2. The paired readers exchange
progress only. A late read costs time and never changes the selection.

The [previous concurrent design](https://github.com/yuhin777/Andante/blob/c62fa4e6ca4ca6d4127c7a9ed5cfc23e67300fc2/doc/andante/rtx5090_aws.md)
kept 32 KiB of winners in CTA shared memory. Moving those winners to
the private bank raises dedicated capacity from 71.625 to 103.625 KiB
per SM. It frees enough CTA space for a second KV panel and removes
all Indexer data traffic from the CTA port during overlap. Both engines
still share L2 and memory service. The extensions are proposed hardware.
Native RTX 5090 controls exercise only parts of the proposed schedule.

## V1 configuration contract

### Hardware provisioned per SM

These are implementation choices. Changing them requires rebuilding or
revalidating the corresponding hardware. Only the active row count and
active ring depth have smaller selectable settings in the Indexer.

| Hardware parameter | Installed value | What it constrains |
| --- | --- | --- |
| Row contexts `R_max` | 8 | Resident Q records, causal bounds, active rank slices and winners |
| Key ring depth `D_phys` | 6 × 1,152 B | Six independently tagged groups with receipt masks and credits, plus two separate 1,088 B staging latches |
| Private storage and port | 94,976 B, one 128 B read or masked write per cycle | Fixed Q, Key, rank and winner regions, with no CTA spill path |
| Local data | 11,136 B | Accumulators, reduction, selection and transfer staging |
| Indexer tensor path | Four independent FP4 K64 units, 16-cycle issue interval, 25-cycle result latency | Full-rate SRAM-fed execution, two 512 B FP32 entries per partition |
| Attention tensor path | Four independent K32 FP4/FP6/FP8 or K16 FP16/BF16 paths | One SIMT-issued path per partition, separate from K64 |
| Score geometry and reduction | 16 Keys per group, 64 heads, width 128, 16 FP32 dots per cycle | Ordered reduction produces 16 ranks per row every 64 cycles |
| Selection | Top-512, nine 32-bit rank slices and eight 64-bit winner slices of 512 entries each | One spare rank slice, one selector line every four cycles, 1,664 cycles per merge |
| Progress control | Two readers per domain, 14-bit counts, report every 16 groups and at end | Hold above 192, resume at 128 or peer final. No data multicast |

For physical sizing with private winners, the data budget in KiB is
`12.875 + 10.5 × R_max + 1.125 × D_phys`. The constant covers the local
data and one spare rank slice. Each additional row needs 4.5 KiB of Q,
2 KiB of ranks and 4 KiB of winners. A deeper ring also needs more
credits and tags. The formula prices payload only. Changing the geometry
can invalidate the service schedule even if the bytes fit.

### Dispatch settings and software choices

At a drained dispatch boundary software selects a uniform row count
`R` and active depth `d`. Hardware validates both and snapshots them
with the descriptor. The supported set reserves at least 1,024 cycles
before the deposit frame, `(d−2) × F ≥ 1,024`, for a frame of `F = 64R`
cycles. This is a design allowance. A response can still miss its window.

| Rows per full tile `R` | Active Key slots `d` | Frame cycles `F` |
| ---: | --- | ---: |
| 4 | 6 | 256 |
| 5 | 6 | 320 |
| 6 | 5, 6 | 384 |
| 7 | 5, 6 | 448 |
| 8 | 4, 5, **6 (default)** | 512 |

- **Indexer settings.** `R` selects record wrap, weight parity, closure
  phases and cadence. `d` selects ring wrap, primer count, outstanding
  group limit and refill timing. Physical offsets stay fixed. Switching
  off rows or slots saves no installed storage. A tile with
  `0 ≤ valid_rows ≤ R` masks the tail and keeps the full frame period.
- **Software mapping.** The scheduler assigns rows and SMs to Key
  ranges. Multiple pairs can read the same request. Each pair bounds
  only its own progress. No register sets an L2 reuse factor or a
  chip-wide reader count. The modeled follower starts are 0, **32**
  and 128 local frames, added to the follower's own phase offset.
  These are launch policies.
- **Attention launch.** Select two KV panels by default or one for
  comparison. The kernel and CTA allocation must match. Winners remain
  private in both cases. Panel count changes no Indexer hardware.
- **Model inputs.** Source bandwidth, avoided Key bytes, mixed-service
  slowdown and exposed waits are assumptions for analysis. They do
  not program cache behavior or the progress controller.

## Work and service rates

Use a single cached DeepSeek-V4-Flash CSA layer. Each of 32 requests
appends 1,024 queries for a final length of 524,288 tokens. Select up to
512 compressed IDs per query. Attention also reads a separate window of
up to 128 original tokens. Preparation, mapping and attention keep the
[software operator's boundaries](../../experiments/level1-rtx5090/shared-baseline/batch.py).

For zero-based absolute position q, the valid compressed IDs are
`[0, min(prepared, floor((q+1)/4)))`. Each dot uses a 128-element
MXFP4 vector with 64 packed data bytes and four UE8M0 scale bytes.
There are 64 query heads, 64 signed FP32 head weights and one shared Key
head. The scan evaluates every visible pair once. It requires neither
threshold sampling nor a full score matrix in global memory.

Use the [RTX 5090 model](../../model/rtx5090/README.md) with 170 SMs.
Each has four tensor partitions. Assume one K64 grant per partition
every 16 cycles and a result at grant +25. One `m16n8k64` does 8,192
MACs. A score also costs 64 × 128 MACs, spread across many instructions.
The resulting index-only limit is **one score every four SM cycles**.
Every downstream service rate follows from that limit.

| Per SM at the limit | Required service |
| --- | ---: |
| K64 grants | 4 per 16 cycles |
| Complete FP32 head dots | 16 per cycle |
| Final dot payload | 64 B per cycle |
| New scores | 16 per 64 cycles |
| Fresh Keys with eight-row reuse | 1,088 B per 512 cycles |
| New Top-512 block, long-run average across rows | One per 2,048 cycles |

The precedent is the [SM100 asynchronous matrix data path](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma).
There A can come from shared memory or Tensor Memory, B from shared memory
and D resides in Tensor Memory. Here the autonomous scheduler, SRAM access,
feedback, FP32 epilogue and selector are proposed changes to SM120.
The design assumes no native `tcgen05` support on RTX 5090.

## Concurrent execution

Each of the four partitions has two independent paths.

| Path | Issue and operands | Result and lifetime |
| --- | --- | --- |
| Indexer | Full-rate FP4 K64 from the dedicated SRAM, one grant per 16 cycles per partition | Two local FP32 entries per partition, then ordered reduction and exact selection |
| Attention | SIMT-issued K32 FP4/FP6/FP8 or K16 FP16/BF16, using the CTA panel and ordinary registers | Separate accumulation, writeback and completion through the native consumer |

The active Attention kernel uses K32 FP8 and K16 BF16. Keep its
[SM120 issue and recovery assumptions](../../model/rtx5090/README.md#instruction-and-shared-memory-timing)
within the second path, including K32 recovery. Independent dispatch
requires separate operand delivery, execution and result capacity.
Merely splitting queues would leave a shared arithmetic bottleneck.
The model gives no extra throughput credit for unused precisions.

```mermaid
flowchart LR
    L2["Ordinary L2 reads"] --> A["SM A private loader"]
    L2 --> B["SM B private loader"]
    A -.->|Stage progress| B
    B -.->|Stage progress| A
    A --> K["Six local Key slots"]
    Q["Resident Q and scales"] --> T["Four FP4 K64 paths"]
    K --> L["Two local Key latches"]
    L --> T
    T --> C["Two accumulators per partition"]
    C -->|K64 feedback| T
    C --> R["Ordered reduction and nine rank slices"]
    R --> M["Eight private winner slices"]
    M --> I["Fenced global IDs for wave w"]
    J["Published IDs for wave w minus 1"] --> P["Map and alternate two KV panels"]
    P --> D["Four K32 or K16 paths"]
    D --> O["Attention output and LSE"]
```

The proposed scheduler holds one persistent 384-thread CTA per SM.
An elected lane of an existing IO warp submits the next scan before
starting the previous tile's consumer work. The autonomous sequencer
does not require a resident index warp or per-fragment SIMT issue.
The CTA keeps its shared allocation until all local reads, writes and
asynchronous operations retire. Native short-lived CTAs in the traffic
probes do not provide this lifetime. The combined consumer and
submission code must still fit 65,536 registers per SM at its actual
allocation granularity. Check spills and occupancy after compilation.

1. **Acquire.** Bind two disjoint adjacent tiles of one request, layer
   and immutable cache epoch to a pair generation. Check matching
   generation, cache, geometry and settings, then validate Q, scale,
   weight, packed Key and output addresses, first absolute position,
   stride, prepared length and valid rows with widened arithmetic.
   An absent peer supplies an empty final report. Reject an unsupported
   or inconsistent submission before issuing work. Busy retries leave
   ownership unchanged. Accept only after the previous generation has
   drained. Copy all fields into private control state before permitting
   CTA scratch reuse. Derive the previous wave's consumer views from
   its published tile identity, independent of this scratch.
2. **Stage.** Pack Q records once. Each SM starts at logical Key zero,
   requests its own union of visible Keys in ascending order and masks
   each row independently. Suppress invalid reads, zero-fill missing
   lanes locally and exclude them from ranking. Empty rows produce
   padding. The last partial group can complete with a local mask.
3. **Execute.** At the preceding staging boundary, check Key completeness
   and reserve all grants, results, reduction beats, rank writes and
   selector takeovers before starting any Q reads. A future takeover
   requires a prior release edge. An unready group slips a full frame.
   Older work, including grants at offsets 0 and 8 of the next frame,
   continues on physical time. The selector and response path can
   make progress even when new reads are gated.
4. **Publish.** Write ascending int32 IDs, padded with −1, to disjoint
   tile addresses in the original global buffer. Fence stores before
   releasing a generation-tagged completion. The consumer acquires its
   generation before counting, mapping or loading a single ID. The first
   wave has no preceding consumer. The last consumer runs after the last
   scan. No Attention work depends on a partially published list.
5. **Retire.** A wave boundary waits for all active scans to finish
   publication, all previous consumers to finish their stores and both
   progress streams to close. A failed pair stops new issues, drains or
   discards accepted replies and suppresses success. Poison the affected
   wave before admitting dependent work. An object released on edge e
   first becomes available on e+1.

### Natural L2 reuse and progress control

Store each group as 1,024 B of values and 64 B of scales. Align
the source base to 128 B. The compact 1,088 B stride keeps every
group 64 B aligned, with odd groups starting 64 B into a 128 B line.
Assemble the sectors into eight value lines and one half-valid scale
line in a 128 B aligned, 1,152 B private slot. The producer maintains
the compact layout across cache appends.
Converting a pre-existing split cache requires reading and writing
the packed footprint. Charge that conversion separately if needed.
A cache hit, outstanding-request merge or eviction is a property of the
memory system. Every SM has its own request, response credits, checks
and destination. There is no Key multicast, peer forwarding, shared
return acknowledgement or assumed two-for-one source bandwidth.

Pair readers for locality. Both start at Key zero and scan in order.
A 32-frame delayed follower is the nominal schedule. No minimum gap
is enforced. Circular offsets belong only to measurement controls
because wraparound would break the selector's ascending-ID invariant.
The upper threshold leaves margin below sustained backlog in the
reference controls. Recheck it for other cadences or competing traffic.

| Local state | Transition |
| --- | --- |
| I, issued count | Increment once on accepted request for a new logical group, including each primer. Retries of a beat retain the same tag. |
| S, staged count | Increment after the last local read of the oldest group into the Key latch. Receipt alone cannot release the ring slot. |
| P, observed peer S | Send S every 16 groups and on the final stage, including zero length. Accept a matching generation on the next edge or later. Keep the maximum count and latch the final flag. |
| Hold | Hold new requests when `I+1 > P+192`. Resume when `I ≤ P+128` or the peer reports final. Use widened comparisons because the peer may be ahead. |

While both readers are active, `0 ≤ I−S ≤ d` and
`I ≤ P+192 ≤ peer.S+192`. A delayed report can only tighten the
gate. Reserve independent reliable progress for reports, terminal
events and the oldest outstanding return. Continue draining and staging
under hold. Once the peer has staged every group, a longer tail can
finish alone. Ignore stale generations and never recycle an epoch while
an old message can alias it. A pair fault takes priority over issue.
A 14-bit count covers zero through 8,192 inclusive. The pair needs
control transport and tags but no shared Key SRAM.

## Tensor Core supply

Use 16 Keys as M and eight heads as N, matching the orientation of the
[original MXFP4 loop](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2148-L2223).
All R queries reuse the same staged Key group. One row takes 64
cycles. A row's 4,352 B of Q and scales are reread once per sixteen
Keys, halving the Q bandwidth of an eight-Key mapping.

For R rows, full-rate Key delivery is
`170 × clock_Hz × 68 / (4 × R)` bytes per second. Charge **both**
readers on the delivery side. At eight rows, a full wave requests up
to 170 × 8,192 × 1,088 B of Keys. Concurrent Attention adds two
32-head passes per query over 640 entries with retained RoPE. The
traffic budget per query is `2 × 640 × (576 + 32) + 131,328 + 13,440`
bytes for KV, Q/output/LSE and ID/mapping traffic. The combined
traffic motivates natural L2 reuse. At the reference clock the isolated
eight-row scan fits the assumed source bandwidth. Reducing R raises
the delivery requirement and can make even a solo scan source-bound.

| Interface | Payload per SM-cycle |
| --- | ---: |
| Dedicated SRAM to Q inputs | 68 B |
| Dedicated SRAM to weight staging | 4 B |
| Dedicated SRAM to fresh Key staging | 1,088 / F B (2.125 B at R = 8) |
| Four physical tensor inputs after broadcast and reuse | 204 B |

Each grant consumes 544 B of Key and 272 B of Q including scales. The
last row of the table counts the same Key half again at each destination.
Two different half-groups may be needed on an edge. Give both Key halves
independent local distribution paths, with two live 1,088 B groups across
a boundary. Each grant captures its full operand payload. If the tensor
input cannot do so, hold the stage longer and rerun the lifetime check.

### Separate 128-byte ports

Provide one aligned 128 B read or masked write per cycle on the
dedicated bank and an independently arbitrated port on CTA shared
memory. Each line has 32 four-byte words, with next-edge visibility.
The selector reserves phase 3 modulo 4 on the private port only.

For a 16-cycle slot starting at `u`, the following phases service the
grants at `u+16` and `u+24`. The stagger lets each unit overwrite its
single 272 B Q latch after the previous grant captured it.

| Phase within slot | Reserved line operation |
| --- | --- |
| 1, 2 | Two 128 B Q value reads for partition 0 |
| 4, 5 | Two Q reads for partition 2 |
| 9, 10 | Two Q reads for partition 1 |
| 12, 13 | Two Q reads for partition 3 |
| 14 | Four 16 B scale fragments and two eight-head FP32 weight groups |
| 3, 7, 11, 15 | One selector grant each for either ranks or winners |
| 6 | Stage the next Key group on slots 1 through 9 of the frame |
| 8 | Deposit a later Key group on slots 0 through 8 of the frame |
| 0 | Masked 64 B rank write at row start +144, otherwise idle |

At setup, gather the split input planes into 4R records of nine lines.
Record `m` holds the four Q fragments for logical phases `m,m,m−1,m−1`
in partition order, modulo 4R. Logical phase `4r+i` selects query row r
and local phase i. Its two weight groups are `2i` and `2i+1` of row r.
The 16-byte scale fields follow their own fragments. The eight value
lines use the same order as the table. This packing occurs once per tile
inside the SM. Key packing is independent of this Q transformation.

The weight buffer for row r of logical group g is `(gR+r) mod 2`.
For odd R the starting buffer flips at every group. A missed frame
does not advance record or weight identities. The first Q read for
a frame at t starts at t−15, after the prior staging decision.

Reserve 36R Q and metadata reads, nine Key reads, nine Key writes,
R rank writes and F/4 selector grants. Each selector grant chooses
one rank read or one winner access on the same bank. The worst case
uses **53R+18** private lines per frame, or **442 of 512** at R = 8.
All F cycles on the CTA side are free of Indexer data traffic during
the body. Native warp and asynchronous accesses may still conflict
with each other in CTA shared memory.

### Double-buffered Attention

Number the 64-entry KV tiles consecutively across the two cache
sections and both 32-head passes of a query. For P panels, tile i
uses slot `i mod P` and bulk-ready phase `floor(i/P) mod 2`. Keep
address readiness separate from bulk readiness. Match each event to
the current tile and pass.
Keep phase across passes, and drain the epilogue before starting the
next pass. Never recycle a generation with outstanding notifications.

1. IO may fill the alternate slot for i+1 while math consumes i. With
   one panel it waits for release before filling the next tile.
2. After all eight math warps retire their FP8 XV reads, reuse 8 KiB
   of the same panel for BF16 RoPE. Publish RoPE and weights together
   at the weight barrier before transposed BF16 XV reads.
3. Each warp releases only after its last transposed read. A slot's
   data, scales, addresses and barrier can next be acquired for i+P
   on the edge after the last of the eight releases. The epilogue
   can alias slot zero only after all slots drain. Preserve output
   and log-sum-exp across the handoff.

### Refill and release

Prime up to d private slots. Group g owns slot `g mod d` from
request through the final staging read. For a compute frame at t,
check the full receipt mask before the staging boundary at `t−F`.
Stage the nine lines at `t−F+22+16b`, b from 0 through 8. The prior
owner of the alternating latch has its last grant by `t−F+8`. The
final staging read is at `t−F+150`. Release the slot after that read.

Request g+d at t if permitted. Retry held issues on subsequent frame
boundaries even when no new compute frame starts. For actual issue
edge u reserve deposit windows at `u+(d−2)F+8+16b`. The unstalled
staging deadline is `u+(d−1)F`. At R = 8 and d = 6 the nine deposits
span u+2,056 through u+2,184, before u+2,560. Keep early beats upstream.
Each beat position serves the oldest group missing that beat. A late
beat retries one frame later. Record a deposit only on local acceptance
with matching generation, group, plane and beat. A missing or mismatched
reply cannot mark data ready.

Offset each SM's local frame by `(3 × wave ordinal) mod F` cycles.
Whole-frame stalls and the follower delay preserve these offsets.
Count four 32 B sectors per value beat and two per scale beat. With
170 readers at R = 8 the endpoint peak is 14 sectors in one cycle and
94 in any eight cycles. Recompute both for other R. The network must
also serve Attention. Source traffic depends on locality and assembly.

A beat arriving at +8 of the staging frame misses the whole-group
check even though the first staging read is at +22. Keep tags and
received beats through the retry. Never advance S on a bubble. The
two transfer lines require upstream backpressure and bounded local
handoff. Extra queues are a separate hardware cost if the fabric
cannot defer responses.

## Two local accumulator entries per partition

For frame start t, row r and partition p, let `s = t + 64r` and
`b = s + 8p`. Every unit executes the following sequence. The high
and low labels refer to head groups, independent of the K dimension.

| Grant | Keys | Heads | K range | Destination |
| --- | --- | --- | --- | --- |
| b | 0–15 | 8p through 8p+7 | 0–63 | Low partial |
| b+16 | 0–15 | 32+8p through 39+8p | 0–63 | High partial |
| b+32 | 0–15 | Same low heads | 64–127 | Low final |
| b+48 | 0–15 | Same high heads | 64–127 | High final |

Each local entry holds 16 × 8 FP32 values. It accepts a 512 B result
burst, feeds the next K64 directly and later supplies one 64 B slice per
reduction beat. The two entries have independent access. A low feedback
read can coincide with a high reduction read. The peak result width and
the two-half Key distribution network are physical design risks.

| Slot on one partition | First write | Feedback | Final write | Inclusive reduction reads | Next first write |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low, relative to b | 25 | 32 | 57 | 64–71 | 89 |
| High, relative to b | 41 | 48 | 73 | 96–103 | 105 |

Reserve future writes when admitting the frame. The physical slot changes
owner on the first write. This permits a new first grant before the prior
row's last read. The tightest gap is two cycles. Without the 8p skew the
high slot on partition 3 would be overwritten at s+105 while its reader
still needs it through s+127. One entry per unit also fails. The high
partial arrives before the low result has drained.

Keeping this feedback local avoids sending 128 B of writes and 128 B of
reads per cycle through the operand SRAM. The schedule assumes a fixed
25-cycle return. The checker exercises both ends of the fixed-latency
window, 24 through 31. At 23 cycles the high overwrite shares edge 103
with the previous read. At 32 the partial arrives on its feedback edge.
Variable return latencies require explicit arbitration and revalidation.

## Ordered reduction and exact selection

Start at s+64. For head group h from 0 to 7 read two consecutive Keys
per cycle for eight cycles. Beat j at `s+64+8h+j` consumes Keys 2j and
2j+1, heads 8h through 8h+7. Read from partition `h mod 4`, low entry
for h below four and high otherwise. This consumes 16 complete dots
per cycle. Hold the group's eight weights for all eight pairs.

Follow the [ordered FP32 reference](../../experiments/level1-rtx5090/shared-baseline/reference.py#L135-L178).
Apply ReLU before signed weighting. For each adjacent head pair, round
the odd product to FP32, then fuse the even product with it. Accumulate
eight such terms in order in each of four lanes per Key. Finish with
`(lane0 + lane1) + (lane2 + lane3)`. Each beat requires 16 clamps, eight
multiplies, eight FMAs and eight ordered adds. Provide a separate final
tree accepting two Keys per cycle during the last eight beats. Consecutive
updates to the same partial are eight cycles apart. Require feedback
ready by that revisit, or stall before reservation. The first group
initializes new sums without reading the previous row.

Allow 16 cycles from the final group read to a rank. Two scores per
cycle arrive at s+136 through s+143. Pack the 16 ranks and write at
s+144. A two-row weight buffer and one 16-rank pack suffice. Invalid
lanes consume their reserved time and never enter selection.

### Bank reuse and cutoff ties

Use R of the nine private rank slices for collection and one as a
spare. Each sealed slice records the first logical ID and length.
Each active row has a private winner slice for 512 pairs of full
32-bit rank and ID. Normalize signed zero, invert all bits of a negative
finite FP32 score and flip the sign bit of a nonnegative one.
A nonfinite valid score faults the command. Larger rank wins, then
larger ID. Winners stay in ascending ID order.

| R | First block lengths in row order, in scores | Minimum regular close gap in cycles |
| ---: | --- | ---: |
| 4 | 16, 144, 272, 400 | 1,856 |
| 5 | 16, 320, 112, 416, 208 | 2,048 |
| 6 | 16, 272, 96, 352, 176, 432 | 1,984 |
| 7 | 16, 160, 304, 448, 80, 224, 368 | 2,048 |
| 8 | 64, 512, 128, 448, 192, 384, 256, 320 | 1,920 |

Subsequent blocks contain 512 scores except for a short tail.
A regular close switches to the spare and seals the old slice.
Every regular gap exceeds the merge budget. A final close needs no
replacement. Finish the last regular job before draining valid finals.

Each merge reads the old winners before the new ranks. Four byte passes
find the cutoff from high to low using four 256-bin, 16-bit histograms.
Forward same-bin updates. Visit and clear eight bins per lane per cycle.
The fifth pass drops lower ranks and the earliest excess ties. IDs in
the incoming block increase from its starting ID. Older discarded
entries already have at least 512 better entries in their prefix.

At each reserved selector opportunity, read at most 16 tuples per line. Select
one half on a rank-only read. Latch on the next edge and process four
tuples per cycle on edges +2 through +5. Two read latches cover the
overlap. Prefer a complete packed output line on the next eligible
slot, then issue reads. Flush the last partial line after pending reads.
At most 15 earlier survivors and two groups of 16 can be live. Three
output lines suffice. A store can overwrite only previously consumed
winners. At most 64 reads per pass and 32 stores give 1,591 cycles
including phase alignment, clear and walk. Reserve **1,664 cycles** per
job for handoff and control. Charge R+1 jobs plus 128 cycles after
the last frame before exporting IDs. Missed deadlines extend execution.

## Storage and physical cost

| Region | First byte within its array | Bytes |
| --- | ---: | ---: |
| Dedicated Q, scales and weights | 0 | 36,864 |
| Six padded Key slots | 36,864 | 6,912 |
| Nine rank slices | 43,776 | 18,432 |
| Eight private winner slices | 62,208 | 32,768 |
| **Dedicated bank** | | **94,976** |
| CTA Attention with two KV panels and retained RoPE | 0 | 97,936 |
| CTA alignment | 97,936 | 112 |
| CTA submission descriptors and views | 98,048 | 1,024 |
| **CTA allocation** | | **99,072** |

Align descriptor scratch to 128 B and round the allocation to 256 B.
This leaves 2,304 B under the [99 KiB CTA limit](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy).
The proposed one-panel mode uses 67,208 B plus 120 B of alignment and
1,024 B of descriptors, totaling 68,352 B. Both layouts keep one CTA
per SM. Charge the command snapshot, generation tags and completion
queues outside the CTA scratch. The native two-panel probe excludes
that scratch and the persistent submission code. The archived one-panel
control includes its old winner reservation. Its ratio is a timing
proxy for the one-panel mode with private winners.

The 92.75 KiB private bank and 10.875 KiB of local data total
**106,112 B (103.625 KiB) per SM** for every supported setting.

| Additional local data per SM | Bytes |
| --- | ---: |
| Eight independent 512 B accumulator entries | 4,096 |
| Histogram counters | 2,048 |
| Two input and three packed selector lines | 640 |
| Four Q latches with scales | 1,088 |
| Two local Key groups with scales | 2,176 |
| Two rows of FP32 weights | 512 |
| Sixteen sets of four FP32 partial sums | 256 |
| Rank pack | 64 |
| Two transfer lines shared by fill and export | 256 |
| **Total** | **11,136** |

The two local arrays account for 6 KiB if implemented as SRAM. The
other 4.875 KiB is explicitly staged data. These are logical payload
counts. Price the sequencer, tag and receipt state, address generation,
arithmetic pipeline registers, extra muxes, clocking, port widths and
buffering for actual network jitter separately. Do not convert these
small, wide banks to die area using L2 density. Confirm macro dimensions,
timing, power and area against the 170-SM RTX 5090 configuration.

## Estimating B32 operator latency

Time one cached CSA operator from preparation to the last Attention
output. The comparison uses the uninstrumented whole-batch median on
RTX 5090. It excludes other layers and serving overhead. Keep native
measurements and generated projections in the local E07 archive.

### Wave ownership and elapsed time

Pair i takes request `i mod 32` and up to 2R rows beginning at
`2R × floor(i/32)` in its append. Schedule at most 85 pairs per wave.
Mask partial tiles, omit empty readers and count only live peers for
source savings. Give every active scan 8,192 opportunities to cover
the padded causal rectangle. Only visible scores count as useful work.
At R = 8 there are 2,048 pairs and 25 waves.

| Interval | Indexer | Concurrent consumer | Cost in the projection |
| --- | --- | --- | --- |
| First wave | 170 tiles | None | Maximum of K64, solo scan and Key source service |
| Waves 2–24 | 170 tiles each | All 170 preceding tiles | One mixed span per wave |
| Wave 25 | 16 tiles | All 170 tiles of wave 24 | Retain the full mixed span |
| Drain | None | Last 16 tiles | One full eight-row consumer span on the active SMs |

Use the [E1 operator](../../experiments/level1-rtx5090/README.md) and
the clock sampled after its unmarked replays. Derive fixed time from
the median of paired marked complete minus Indexer intervals, less
the marked median of count, mapping and Attention. To price the
standalone consumer, multiply that last median by the median within-round
ratio of retained double to original. Use the single-panel eight-row
reservation in the numerator for the one-panel control. Pair E3's own
operator median with its preparation and post-ID intervals. Also report
an E3 sensitivity retaining the unexplained time outside the traced
scan and consumer.

A full SM scan takes at least `8,192 × F` cycles. Convert each measured
joint sample to eight-row wave cycles using its own effective clock,
`ms × MHz × 1,000 × 170 × 8 / 32,768`, before taking the median.
Transfer both joint and continuous service in cycles per row, scaling
by R/8. Shorter frames and shallower rings have no measured stall
correction. Never infer an improvement in memory service from setting
a smaller depth.

Use the maximum of these concurrent costs for each mixed wave.

- **Indexer.** Take the K64 floor and the median of the slowest SM's
  continuous scan time in each competing wave.
- **Joint service.** The measured proxy combines mapping, single-panel
  Attention and paced independent Key deposits. It includes retries,
  repeated software priming and segment tails. Keep this term unchanged
  for the default two-panel estimate. Apply `--mixed-slowdown` only to
  this proxy before taking the maximum. There is no matching two-panel
  joint capture. Never add standalone Attention to the mixed span.
- **Consumer.** Scale standalone service to the previous wave's busiest
  SM. Per query, K16 and K32 occupy at least
  `(11,520 × 32 + 4,480 × 16) / 4` cycles. The K32 recovery floor of
  `4,480 × 32 / 4` is smaller. For CTA service, charge 256 KiB plus
  20 panels of 486 KiB per query, 25% expansion and one 128 B line
  per cycle. No selector grant is deducted from the CTA. A separate
  4/3 stretch stresses consumer service.
- **Source bandwidth.** Charge cold reads for all valid queries of the
  preceding wave. Each active reader receives every Key byte. At the
  source apply `--key-saving` only to the aggregate Key bytes of paired
  readers. The default 0.35 is a sensitivity assumption, with a range
  of zero through 0.5 for two readers. For full-wave Key and Attention
  bytes K and A, source bandwidth B and body time T, the required
  saving is `max(0, (K + A − B × T) / K)`. This fraction differs from
  an L2 hit rate. The disjoint control uses zero savings and the
  disjoint continuous scan in place of the unavailable joint capture.

Assume useful source service of 80% of 1,766.528 GB/s and charge 5,500
cycles once for launch. Give each active SM one 128 B visit per round.
A round takes the larger of 16 cycles and the active SM count divided by
whole lines per cycle, rounded up. Charge `37R+9d` visits for descriptors,
Q and priming and `16R+1` for ID stores and publication. Two private
winner reads feed each packed ID store within its round. At the default
setting this gives 350 and 129 visits respectively. Allow 1,024 response
cycles for each phase, F cycles for staging, up to F−1 for alignment and
`128+(R+1) × 1,664` for selection drain. Charge the follower delay
once per wave with a live pair. Add only exposed waits beyond the proxy.

The final consumer runs alone. Add fixed time to the sum of all cycle
costs divided by the reference clock. Divide the matching native median
by that total. The default assumes packed Keys, independent tensor paths
and no extra exposed gate waits. Compare aligned and delayed starts, the
worst service medians through the hold threshold, additional waits,
consumer stretch, cache conversion and disjoint reads. To compare
panels, hold mixed service constant first, then divide the time saved
by the number of mixed waves. That is the extra time per mixed wave
that would erase the gain. A faster standalone consumer may improve
only the final drain when the scan already dominates.

### Evidence and static checks

The [evidence reader](../../experiments/level2-sm120/e07-design-space/aws_evidence.py)
expects four local inputs plus optional checks.

| Argument | Required capture |
| --- | --- |
| `--e1` | Native B32 operator JSON with paired marked intervals and unmarked complete times |
| `--panel` | Paired panel replay JSON for `retained2`, `single_r8` and `original` |
| `--joint` | Paced unicast replay JSON with per-sample clocks, 512-group segments and real sparse Attention |
| `--ready` | Continuous six-slot CSV with solo, mixed and disjoint waves on 170 distinct SMs |
| `--fixed` | Optional space-separated fixed-clock CSVs for B32, rotated origins and separate pair streams |
| `--e3-data` | Optional E3 directory with `b32-h512k-q1024.json` and its `-trace.csv` |

Separate three observables. A first readiness miss can cost multiple
retry frames. A service fraction computed from retries and skipped
frames omits launch and final drain. A fixed-clock wave can catch up
after a late check. Use the last experiment to compare the within-wave
P99 delay of the first check against one frame across every repeat on
a common gap grid. Exclude the first and last 1,024 groups of each long
scan for that diagnostic. It does not certify stall-free delivery.
The continuous controls vary pair origins across each request.
The joint probes combine circular Key offsets with reference
selection IDs and real Attention. Neither reproduces every reader
starting at logical zero with closed-loop feedback. Both omit the
proposed K64 arithmetic, local rank traffic and exact beat deadlines.

Run from the repository root with Python 3.9 or newer and assertions
enabled. The first commands require no GPU or archived inputs.
The sweep reports installed capacity under `hardware_per_sm` separately
from the selected `rows`, `slots` and `panels`. A calibrated run also
compares both panel choices at equal mixed service and reports the
break-even cost of slower mixed waves.

```sh
E7=experiments/level2-sm120/e07-design-space
python3 -B "$E7/check_aws.py"
python3 -B "$E7/aws_storage.py"
python3 -B "$E7/aws_score.py"
python3 -B "$E7/aws_schedule.py"
python3 -B "$E7/aws_pair.py"
python3 -B "$E7/check_aws_overlap.py"
python3 -B "$E7/aws_sweep.py"
python3 -B "$E7/aws_sweep.py" --rows 8 --slots 6 --panels 2 \
    --key-saving 0.35 --mixed-slowdown 0 --e1 "$E1" --panel "$PANEL" \
    --joint "$JOINT" --ready "$READY" --fixed "$FIXED" "$ROTATED" "$PRIVATE" \
    --e3-data "$E3_DATA"
```

- [Score checks](../../experiments/level2-sm120/e07-design-space/aws_score.py)
  use bounded dyadic dots, signed weights, partial masks and a cutoff
  tie changed by reassociation. General hardware rounding needs replay.
- [Selection checks](../../experiments/level2-sm120/e07-design-space/aws_storage.py)
  compare in-place merges with the [banked oracle](../../experiments/level2-sm120/e07-design-space/check_aws.py)
  and full sorting. Timing covers CSA Top-512. K=2,048 has functional
  coverage only. Keep the software fallback for other dispatches.
- [Local schedule checks](../../experiments/level2-sm120/e07-design-space/aws_schedule.py)
  cover the nine legal settings, private port conflicts, accumulator
  timing, late replies, ring reuse, causal closes and drain at 128K,
  256K and 512K. [Pair checks](../../experiments/level2-sm120/e07-design-space/aws_pair.py)
  cover hysteresis, stale reports, stalls, unequal lengths and faults.
  The pair model counts logical frame opportunities. A report crossing
  different local phases may miss the next peer boundary.
- [Combined checks](../../experiments/level2-sm120/e07-design-space/check_aws_overlap.py)
  feed modeled gated issues into the tagged SRAM schedule, check panel
  release and stale events, and exercise [wave accounting](../../experiments/level2-sm120/e07-design-space/aws_sweep.py)
  with synthetic inputs. An integrated simulation must still verify
  measured memory service, forward progress, issue hazards and exact
  outputs before using this projection for system sizing.
