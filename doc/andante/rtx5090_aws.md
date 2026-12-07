# A-WS on RTX 5090 with independent Key reads

A-WS overlaps an exact eight-row Indexer scan with sparse Attention
for **previously published rows**. Each SM fills a private six-slot Key
ring. Two SMs work on adjacent rows of one request and read the same
Key addresses independently. The only information exchanged between
the readers is control state. A late read costs time and never changes
which Keys are scored.

The [earlier serial design](https://github.com/yuhin777/Andante/blob/571ff2875cae6511455ee9442e51d986a5ec2f26/doc/andante/rtx5090_aws.md)
used 96 KiB of CTA shared memory during indexing and 10.875 KiB of
dedicated data per SM. The concurrent design moves Q, Key and rank
storage into a separate bank and gives Attention a single KV panel.
This costs **71.625 KiB of dedicated data per SM** in total. The CTA
reserves 101,120 B including alignment. The two compute paths, the new
bank and the progress protocol are proposed hardware. The RTX 5090
measurements used to size them exercise native software controls.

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
    R --> M["Exact merge and eight winner slices"]
    M --> I["Fenced global IDs for wave w"]
    J["Published IDs for wave w minus 1"] --> P["Map and fetch one KV panel"]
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

1. **Acquire.** Bind an SM pair to two disjoint adjacent eight-row tiles
   of one request, layer and immutable cache epoch. Associate descriptors
   and progress with a pair generation. The descriptor carries the Q,
   scale, weight, packed Key and output addresses, first absolute position,
   row stride, prepared length and active rows. Check ranges with widened
   arithmetic before reading. Accept only after the prior generation has
   drained. Busy submissions leave ownership unchanged.
2. **Stage.** Pack Q records once. Each SM starts at logical Key zero,
   requests its own union of visible Keys in ascending order and masks
   each row independently. Suppress invalid reads, zero-fill missing
   lanes locally and exclude them from ranking. Empty rows produce
   padding. The last partial group can complete with a local mask.
3. **Execute.** Admit a frame only after its Key is complete and the
   scheduler has reserved all grants, results, reduction beats, rank
   writes and selector takeovers. A future takeover requires a prior
   release edge. An unready group slips a full frame. Older work,
   including grants at offsets 0 and 8 of the next frame, continues on
   physical time. The selector and response path can make progress even
   when new reads are gated.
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

Pair the readers for locality only. Use a 32-frame delayed follower
start as one scheduling candidate. Both readers scan in order. Circular
address offsets are confined to measurement controls because wraparound
would break the selector's ascending-ID invariant. Target a separation
of roughly 32 to 128 groups when useful. Do not delay a lagging reader
to maintain a minimum separation. Treat 192 as an engineering
margin below the observed onset of sustained backlog. Recheck it
when the layout, active pairs or competing traffic changes.

| Local state | Transition |
| --- | --- |
| I, issued count | Increment once on accepted request for a new logical group, including each primer. Retries of a beat retain the same tag. |
| S, staged count | Increment after the last local read of the oldest group into the Key latch. Receipt alone cannot release the ring slot. |
| P, observed peer S | Send S every 16 groups and on the final stage, including zero length. Accept a matching generation on the next edge or later. Keep the maximum count and latch the final flag. |
| Hold | If the next issue would make I+1−P exceed 192, withhold new requests. Resume when I−P is at most 128 or the peer reports final. |

While both readers are active, `0 ≤ I−S ≤ 6` and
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
All eight queries reuse the same staged Key group. One row takes 64
cycles. A row's 4,352 B of Q and scales are reread once per sixteen
Keys, halving the Q bandwidth of an eight-Key mapping.

For R rows, full-rate Key delivery is
`170 × clock_Hz × 68 / (4 × R)` bytes per second. Charge **both**
readers on the delivery side. At eight rows, a full wave requests up
to 170 × 8,192 × 1,088 B of Keys. Concurrent Attention adds two
32-head passes per query over 640 entries with retained RoPE. The
traffic budget per query is `2 × 640 × (576 + 32) + 131,328 + 13,440`
bytes for KV, Q/output/LSE and ID/mapping traffic. The combined
traffic is the reason to exploit cache locality even though the
isolated scan can fit the memory bandwidth.

| Interface | Payload per SM-cycle |
| --- | ---: |
| Dedicated SRAM to Q inputs | 68 B |
| Dedicated SRAM to weight staging | 4 B |
| Dedicated SRAM to fresh Key staging | 2.125 B |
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
The selector reserves phase 3 modulo 4 on either port.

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
| 3, 7, 11, 15 | One selector grant each, on the rank or winner port |
| 6 | Stage the next Key group on slots 1 through 9 of the frame |
| 8 | Deposit a later Key group on slots 0 through 8 of the frame |
| 0 | Masked 64 B rank write at row start +144, otherwise idle |

At setup, gather the split input planes into 32 records of nine lines.
Record `m` holds the four Q fragments for logical phases `m,m,m−1,m−1`
in partition order, modulo 32. Logical phase `4r+i` selects query row r
and local phase i. Its two weight groups are `2i` and `2i+1` of row r.
The 16-byte scale fields follow their own fragments. The eight value
lines use the same order as the table. This packing occurs once per tile
inside the SM. Key packing is independent of this Q transformation.

The dedicated bank reserves 288 Q and metadata reads, nine Key
reads, nine Key writes and eight rank writes. Up to 128 rank reads
bring the total to 442 of 512 cycles. In each selector slot the merge
chooses **one** rank read or one winner access. The other 384 CTA
cycles remain available to Attention even if every selector slot goes
to winners. Unused winner slots may be reclaimed after arbitration.
This service guarantee requires a CTA arbiter that can defer panel
transactions at a line boundary. Payload counts alone cannot prove
conflict-free native warp or asynchronous accesses.

Attention keeps a single KV panel and retains RoPE. Within a tile,
a math barrier retires the FP8 XV readers. The math warps then reuse
8 KiB of that panel for BF16 RoPE values and publish them with the
weights at the weight barrier. Each of the eight reader warps releases
the panel only after its last transposed BF16 XV read. The IO producer
may prefetch the next logical ID, but it must wait for all releases
before reusing panel data, scales, address records or the barrier for
the next tile. Phase tags alternate on successive uses, including the
epilogue handoff. Preserve both the output and log-sum-exp.

### Refill and release

Prime six private slots, each with eight value lines and a half-valid
scale line. For group g with compute frame t, check the full receipt
mask before the staging boundary at `t−512`. Stage the nine lines at
`t−512+22+16b`, b from 0 through 8. The prior owner of this alternating
latch has its last grant at `t−512+8`. The final staging read is at
`t−362`. Release the slot only after that read.

Request g+6 at t if permitted. If held, retry on subsequent frame
boundaries even when no new compute frame starts. At actual request
time u reserve deposit windows at `u+4×512+8+16b`. Keep early beats
upstream. Each beat position serves the oldest outstanding group
missing that beat. A late beat costs another frame and cannot block
older returns behind a younger group. Record a deposit only on local
acceptance with matching tile generation, logical group, plane and
beat. A missing or mismatched reply cannot mark data ready.

Offset each SM's local frame by three cycles times its wave ordinal.
Use local phase for both ports. Whole-frame stalls and the follower
delay preserve these offsets. Counting four 32 B sectors per value
beat and two per scale beat gives a chip-wide Key delivery peak of
14 sectors in one cycle and 94 in any eight cycles. These peaks
describe deposits at the SMs. The network must also serve Attention,
and source traffic depends on locality and sector assembly.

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

Use nine rank-only slices of 512 words. Eight collect and one is spare.
Each sealed slice records the first logical ID and length. One winner
slice per row holds 512 pairs of full 32-bit rank and ID. Normalize
signed zero, invert all bits of a negative finite FP32 score and flip
the sign bit of a nonnegative one. A nonfinite valid score faults the
command. Larger rank wins, then larger ID. Winners stay in ascending ID
order.

The first block lengths in row order are **64, 512, 128, 448, 192, 384,
256, 320**. Subsequent blocks contain 512 scores except for a short
tail. A regular close switches to the spare and seals the old slice.
Regular closes are at least 1,920 cycles apart. A final close needs no
replacement. Run the last regular job before draining the eight finals.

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
job for handoff and control. Charge nine jobs plus 128 cycles after the
last frame before exporting IDs. Missed deadlines extend execution.

## Storage and physical cost

| Region | First byte within its array | Bytes |
| --- | ---: | ---: |
| Dedicated Q, scales and weights | 0 | 36,864 |
| Six padded Key slots | 36,864 | 6,912 |
| Nine rank slices | 43,776 | 18,432 |
| **Dedicated bank** | | **62,208** |
| CTA Attention allocation with one KV panel | 0 | 67,208 |
| CTA alignment | 67,208 | 120 |
| Eight winner slices | 67,328 | 32,768 |
| Descriptors and views | 100,096 | 1,024 |
| **CTA allocation** | | **101,120** |

Align winners to 128 B and round the allocation to 256 B. Only 256 B
remain under the [99 KiB CTA limit](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy).
The native eight-row replay reserves 101,000 B. It tests single-panel
occupancy without the 120 B of alignment required by this layout.
The dedicated bank plus the following local data occupy 73,344 B per SM.
Include the independent K32/K16 execution path, selector arbitration,
progress channels and network queues in any physical area estimate.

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

Allocate 2,048 pairs of tiles round-robin across the 32 requests.
Pair i takes request `i mod 32` and the 16 rows beginning at
`16 × floor(i/32)`. Assign at most 85 pairs per wave. The result
is 24 full waves of 170 SMs and a final wave of 16. Charge 8,192
opportunities per scan for the padded causal rectangle. Only visible
scores contribute useful work.

| Interval | Indexer | Concurrent consumer | Cost in the projection |
| --- | --- | --- | --- |
| First wave | 170 tiles | None | Slower of K64 and solo scan service |
| Waves 2–24 | 170 tiles each | All 170 preceding tiles | One mixed span per wave |
| Wave 25 | 16 tiles | All 170 tiles of wave 24 | Retain the full mixed span |
| Drain | None | Last 16 tiles | One full eight-row consumer span on the active SMs |

Use the [E1 operator](../../experiments/level1-rtx5090/README.md) and
the clock sampled after its unmarked replays. Derive fixed time from
the median of paired marked complete minus Indexer intervals, less
the marked median of count, mapping and Attention. To price the
standalone single-panel consumer, multiply that last median by the
paired single-panel/original ratio from the panel experiment. E3 is a
separate cross-replay check. Pair its whole-batch median with its own
preparation and post-ID intervals. Report a second E3 estimate that
retains the unexplained interval outside the traced scan and consumer.

A full SM scan takes at least `8,192 × 512` cycles. Convert a full-batch
service sample to eight-row wave cycles using
`ms × MHz × 1,000 × 170 × 8 / 32,768`. Apply the conversion to each
joint sample using its own effective clock **before** taking the median.
This transfers cycles between runs and assumes comparable memory
service per cycle. Sweeping a different clock needs new calibration.

Use the maximum of the following concurrent costs for each mixed wave.

- Full K64 scan and the slowest SM's uninterrupted scan under competing
  reads, using the median of per-wave maxima.
- Measured whole-batch mapping, single-panel Attention and independent
  paced Key deposits converted to one wave. This already includes
  readiness retries, mapping, repeated software priming and segment
  tails. Never add those stalls or the consumer time to this span.
- Standalone consumer service, floored by Attention tensor work.
  K16 and K32 account for at least
  `(11,520 × 32 + 4,480 × 16) / 4` SM cycles per query.
  The K32 recovery floor of `4,480 × 32 / 4` is smaller. This
  arithmetic bound alone does not establish a realizable issue order.
- CTA traffic in the 384 available port cycles per frame. Charge
  256 KiB per query plus 20 panels of 486 KiB, 25% expansion and
  128 B per available cycle. Separately stress the case where
  losing one quarter of the slots stretches the whole standalone
  consumer by 4/3. Divide nominal mixed-wave cycles by standalone
  consumer cycles to find the largest consumer stretch that still fits.
  Actual selector interference needs joint replay.
- The source time of Attention assuming cold reads. The disjoint
  sensitivity charges every Key at the source as well. No joint
  disjoint replay exists. Use the uninterrupted disjoint scan, the
  standalone consumer and the cold source bound for that case.
  The normal case uses observed unicast service. For full-wave Key
  and Attention bytes K and A, source bandwidth B and steady body time T, the
  required fraction of Key traffic avoided at the source is
  `max(0, (K + A − B × T) / K)`. This is a requirement on locality.
  No hit rate or shared transaction is guaranteed.

Assume useful source bandwidth of 80% of 1,766.528 GB/s by default.
Charge launch once at 5,500 cycles. For each wave, give each active
SM one 128 B visit per round of at least 16 cycles. Round up the
active SM count divided by the whole lines per cycle at the assumed
source bandwidth. Use 350 visits for descriptors, Q records and the six
primer groups, 129 for ID output and publication, and 1,024 response
cycles per phase. Add one 512-cycle staging frame, up to 511 cycles of
phase alignment, the 15,104-cycle selector guard, and the specified
follower delay once per wave. These explicit hardware costs remain
outside the measured steady proxy, conservatively retaining its native
segment overhead. Extra gate stalls apply only to exposed time beyond
that proxy. The final consumer has neither new scans nor winner traffic.

Sum fixed time and the cycle total divided by the reference clock.
Divide the matching native median by this sum. The resulting speedup
is conditional on the independent paths, layout, memory arbitration
and clock transfer. The nominal case assumes the producer emits packed
Keys and no additional exposed gate pauses. Compare aligned starts,
a longer startup gap, the worst median of each service over the common
tested gaps through the limit, additional gate waits, port contention,
a full cache conversion and disjoint reads.

### Evidence and static checks

The [evidence reader](../../experiments/level2-sm120/e07-design-space/aws_evidence.py)
expects four local inputs plus optional checks.

| Argument | Required capture |
| --- | --- |
| `--e1` | Native B32 operator JSON with paired marked intervals and unmarked complete times |
| `--panel` | Panel replay JSON with single-panel eight-row reservation and original paired times |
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

```sh
E7=experiments/level2-sm120/e07-design-space
python3 -B "$E7/check_aws.py"
python3 -B "$E7/aws_storage.py"
python3 -B "$E7/aws_score.py"
python3 -B "$E7/aws_schedule.py"
python3 -B "$E7/aws_pair.py"
python3 -B "$E7/check_aws_overlap.py"
python3 -B "$E7/aws_sweep.py"
python3 -B "$E7/aws_sweep.py" --e1 "$E1" --panel "$PANEL" \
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
  cover partition timing, both ports, late beats, ring reuse, causal
  closes and drain. [Pair checks](../../experiments/level2-sm120/e07-design-space/aws_pair.py)
  cover hysteresis, stale reports, stalls, unequal lengths and faults.
- [Combined checks](../../experiments/level2-sm120/e07-design-space/check_aws_overlap.py)
  feed actual gated issue frames into the tagged SRAM schedule and
  exercise [wave accounting](../../experiments/level2-sm120/e07-design-space/aws_sweep.py)
  with synthetic inputs. An integrated simulation must still verify
  measured memory service, forward progress, issue hazards and exact
  outputs before using this projection for system sizing.
