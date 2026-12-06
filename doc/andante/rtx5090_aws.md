# A-WS on RTX 5090 with an SRAM-fed indexer

Can the four original Tensor Cores in a GB202 SM stay busy throughout
an exact CSA scan using the SRAM already on that SM? The proposed
execution unit takes a tile descriptor and returns ordered IDs. SIMT
submits and retires the command. Neither the operands nor the partial
results, head reductions or candidates travel through the SIMT register
file. No new matrix multiplier or programmable index warp file is needed.

The starting point uses **96 KiB of existing CTA shared memory** during
indexing and **10.875 KiB of dedicated data storage per SM**, including
4 KiB of local Tensor Core accumulators. The price of reusing the large
arrays is a phase boundary. Publish IDs to the original global buffer
before running the original attention kernel. A busy scan and a busy
attention kernel cannot both claim this SRAM or the same issue slots.

This is a Level 2 design and a set of static tests. The previous
[four-row overlap study](https://github.com/yuhin777/Andante/blob/14d236ae9a3de3e3b7f1c61826be9e9f3c1ccad7/doc/andante/rtx5090_aws.md)
kept the attention CTA live alongside a separate index store. Its 92.5 KiB
compact data budget, simultaneous issue calendar and timing estimates apply
only to that version. The [cluster indexer](proposal.md), Vortex ISA and
dedicated P1–P3 experiments are independent controls.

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
| Native K64 grants | 4 per 16 cycles |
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

## Ownership and data flow

```mermaid
flowchart LR
    W["Control warp"] -->|Submit| S["Tile sequencer"]
    S --> L["Key loader"]
    L --> K["Eight Key slots"]
    Q["Resident Q and scales"] --> T["Four original Tensor Cores"]
    K --> B["Two local Key groups"]
    B --> T
    T --> A["Two 512 B entries per partition"]
    A -->|K64 feedback| T
    A --> R["Ordered FP32 reduction"]
    H["Head weights"] --> R
    R --> C["Nine rank slices"]
    C --> M["Four-lane exact merge"]
    M --> V["Eight winner slices"]
    V --> M
    V --> I["Global ordered IDs"]
    I -->|Release| W
    I -->|After kernel completion| P["Count, map and attend"]
```

The warp-specialized software side uses one control warp per persistent
CTA. Its elected lane submits an eight-row descriptor and waits for its
generation. The warp has ordinary scalar control state only. The sequencer
expands the scan without a per-fragment instruction from the warp.
The stock attention warps run in the subsequent phase. Compare any
future same-SM overlap variant with its own physical storage, tensor
arbitration and complete output timing.

1. **Acquire.** The grid owns the SMEM arena through the scan. Accept a
   tile only when the prior publication and all outstanding replies have
   retired. A busy submission changes no state. Bind eight consecutive
   rows of one request, layer and immutable cache epoch. The descriptor
   supplies split Q, Key and scale pointers, weights, output base,
   first absolute position, prepared length, row stride and generation.
   Validate ranges with widened arithmetic before admitting reads.
2. **Stage.** Load Q, scales and weights once. Read the union of legal
   Keys for the tile and mask each row independently. A short final
   group zero-fills invalid lanes locally. Suppress out-of-range fetches
   and exclude invalid scores from ranking. An empty row produces all
   padding. Short tiles may mask inactive rows while reserving all eight
   positions. The timing study covers full eight-row tiles only.
3. **Execute.** Reserve a complete 512-cycle frame before its first Q
   prefetch. The reservation includes all late grants, result slots,
   reduction beats, rank writes and future slice takeovers. A future
   takeover needs a guaranteed release edge before the next write.
   The SMEM arbiter and local writeback must honor reservations. Missed refill
   deadlines insert empty frames before admission. Outstanding work
   continues on physical time, including the previous frame's grants at
   offsets 0 and 8 of the next frame. The selector and refill engine make
   progress independently. Do not freeze a reader while older results can
   still overwrite its source.
4. **Publish.** Finish all merges and write ascending logical IDs into
   the existing int32 output, padded with −1. Fence all ID stores before
   signaling success. A later consumer acquires at kernel completion.
   A reply must match the tile generation, logical group, plane and beat.
   Retire or discard late replies before reusing a tag. A fault drains
   accepted work and suppresses success. A resource released on edge e
   can first be used by its next owner on edge e+1.

## Tensor Core supply

Use 16 Keys as M and eight heads as N, matching the orientation of the
[original MXFP4 loop](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2148-L2223).
All eight queries reuse the same staged Key group. One row takes 64
cycles. A row's 4,352 B of Q and scales are reread once per sixteen
Keys, halving the Q bandwidth of an eight-Key mapping.

For R adjacent rows, the minimum steady Key traffic at full issue is
`170 × clock_Hz × 68 / (4 × R)` bytes per second without inter-SM reuse.
At 2,895 MHz, four rows require 2.092 TB/s and eight require 1.046 TB/s.
Four rows exceed even the raw memory interface. Eight is the smallest
power of two that fits the assumed useful service. More rows reduce Key
traffic but grow the resident Q and winner arrays. None of these averages
guarantee that the right Key arrives on its reserved cycle.

| Interface | Payload per SM-cycle |
| --- | ---: |
| SMEM to Q inputs | 68 B |
| SMEM to weight staging | 4 B |
| SMEM to fresh Key staging | 2.125 B |
| Four physical tensor inputs after broadcast and reuse | 204 B |

Each grant consumes 544 B of Key and 272 B of Q including scales. The
last row of the table counts the same Key half again at each destination.
Two different half-groups may be needed on an edge. Give both Key halves
independent local distribution paths, with two live 1,088 B groups across
a boundary. Each grant captures its full operand payload. If the tensor
input cannot do so, hold the stage longer and rerun the lifetime check.

### One shared-memory transaction per cycle

Assume a reserved service of one aligned 128 B line read **or** write per
SM cycle, with 32-bit write masks and next-edge visibility. Use 32 banks
of four bytes per line. This is a new arbitration and routing contract
against the existing array. Native vector load throughput alone cannot
validate a mixed read/write schedule.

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
| 3, 7, 11, 15 | One selector read or write each |
| 6 | Stage the next Key group on slots 1 through 9 of the frame |
| 8 | Deposit a later Key group on slots 0 through 8 of the frame |
| 0 | Masked 64 B rank write at row start +144, otherwise idle |

At setup, gather the split input planes into 32 records of nine lines.
Record `m` holds the four Q fragments for logical phases `m,m,m−1,m−1`
in partition order, modulo 32. Logical phase `4r+i` selects query row r
and local phase i. Its two weight groups are `2i` and `2i+1` of row r.
The 16-byte scale fields follow their own fragments. The eight value
lines use the same order as the table. This packing occurs once per tile
inside the SM. The external cache layout stays unchanged.

Each frame reserves 288 Q and metadata beats, nine Key reads, nine
Key writes, eight rank writes and 128 selector beats. **442 of 512**
cycles are allocated. One phase cannot borrow from another until the
original owner has explicitly surrendered it.

### Refill and release

One Key slot contains eight 128 B value lines and a half-valid scale line.
Prime eight slots. For group g starting at t, stage its nine lines at
`t−512+22+16b` for b from 0 through 8. The previous user of this local
latch has its last grant at `t−512+8`. The eight-entry SMEM ring can
release slot `g mod 8` by t. Request g+8 at t. In the no-stall example
its responses are deposited at `t+6×512+8+16b`, well before staging.
Inactive beats need no external read. Keep separate receipt bits and
accept responses independently of new issues.

This assumes pipelined requests and credit-controlled response service.
Keep early beats upstream. The two transfer lines cover a bounded local
handoff. A slot for beat b admits only the oldest outstanding group
missing b. If that source is late, leave the slot unused and retry one
frame later. A younger response cannot bypass it or block delivery of
the oldest beat. Require separate progress for the head of each stream.
The complete group must be visible at the start of the staging frame.
Otherwise keep the group and its tags live and move staging and its
dependent grants back by a frame. A late beat of group 8 therefore
delays the corresponding beat of group 9 as well. Never advance the
logical cursor on an empty frame. A fabric unable to defer responses
needs additional queue storage.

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

On the reserved selector port, read at most 16 tuples per line. Select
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

| Existing SMEM region | First byte | Bytes |
| --- | ---: | ---: |
| Q, scale and weight records | 0 | 36,864 |
| Eight padded Key slots | 36,864 | 9,216 |
| Nine rank slices | 46,080 | 18,432 |
| Eight winner slices | 64,512 | 32,768 |
| Descriptors and views | 97,280 | 1,024 |
| **Total** | | **98,304** |

This leaves 3 KiB below the [99 KiB opt-in CTA limit](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy).
The original attention CTA uses 97,936 B by itself. The two allocations
have disjoint lifetimes. Reserving both in the same SM would erase the
storage saving.

| Additional local data per SM | Bytes |
| --- | ---: |
| Eight independent 512 B accumulator entries | 4,096 |
| Histogram counters | 2,048 |
| Two input and three packed selector lines | 640 |
| Four Q latches with scales | 1,088 |
| Two broadcast Key groups with scales | 2,176 |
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

## Evaluating utilization

Use the same 32 requests throughout. The grid assigns 4,096 eight-row
tiles to 170 SMs in 24 full waves and a final wave of 16. The model pads
to 8,192 Key groups per tile. The numerator counts only valid query-Key
pairs, including causal tails. The denominator charges four tensor
partitions on every SM through launch, fill, dephasing, idle frames,
selection drain and ID export. With T total scan cycles the useful
fraction is `4 × visible_pairs / (170 × T)`. Report it separately from
the fraction of cycles reserved for MMA, from hardware performance
counters and from the elapsed time of the complete operator.

For a reproducible service point use 2,895 MHz and 80% of the staged
1,766.528 GB/s interface. Sweep the clock and service independently.
Offset each SM by three cycles times its wave ordinal. One Key response
needs eight four-sector beats and a two-sector scale beat. Across all
170 SMs the fixed return pattern requires at most 14 useful 32 B sectors
on one cycle and 94 in any eight consecutive cycles. There is no assumed
cross-SM multicast or cache discount. Average bandwidth alone cannot
guarantee these deadlines. Per-channel imbalance, translation and network
queues still need measurement.

Charge 5,500 cycles once for launch. In setup and export, visit at most
`floor(sectors_per_cycle/4)` SMs per cycle, one 128 B line each. The
visit period is the larger of 16 and the number of such batches of
active SMs. Allow 368 visits per SM for setup, including descriptors,
repacking and eight initial Key groups. Allow 129 for export, including
two winner reads per output line and a publication record. Add 1,024
cycles of response allowance per phase and a 512-cycle priming frame.
The transfer lines and masked writes support plane packing between
visits. These are explicit service assumptions. If the per-cycle sector
test fails, the checked calendar is unavailable.

### Reproduce the static tests

Run from the repository root with Python 3.9 or newer and assertions
enabled. Store all captures and outputs in the local experiment archive.

```sh
E7=experiments/level2-sm120/e07-design-space
python3 -B "$E7/check_aws.py"
python3 -B "$E7/aws_storage.py"
python3 -B "$E7/aws_score.py"
python3 -B "$E7/aws_schedule.py"
python3 -B "$E7/aws_sweep.py"
python3 -B "$E7/aws_sweep.py" --mhz 2715 --e3-data "$E3_DATA"
python3 -B "$E7/aws_sweep.py" --useful-gbs 1200
```

- [Score checks](../../experiments/level2-sm120/e07-design-space/aws_score.py)
  use bounded dyadic dots, signed weights, partial masks and a cutoff
  tie changed by reassociation. General hardware rounding needs replay.
- [Selection checks](../../experiments/level2-sm120/e07-design-space/aws_storage.py)
  compare in-place merges with the [banked oracle](../../experiments/level2-sm120/e07-design-space/check_aws.py)
  and a full sort. K=2,048 has functional coverage only. The DSA and
  short-query fallbacks keep their existing software dispatch.
- [Port and lifetime checks](../../experiments/level2-sm120/e07-design-space/aws_schedule.py)
  cover continuous issue, missing responses, causal block closes and final
  drain. [Service sweeps](../../experiments/level2-sm120/e07-design-space/aws_sweep.py)
  distinguish bandwidth, reduction width, selector and exposed delays.
- The optional [E3](../../experiments/level1-rtx5090/README.md) directory
  contains `b32-h512k-q1024.json` and its `-trace.csv`. Combine median
  paired preparation, predicted scan and the separate trace interval
  from ID readiness to final output. Report this cross-run proxy alongside
  the whole-batch median. It cannot establish end-to-end speedup.

Before claiming hardware utilization, replay the complete operator with
matched clocks, record issue and stall reasons per partition, and verify
all valid dots, scores, IDs, mapped slots and outputs. Compare the native
whole batch, a register-fed control, this SRAM schedule and any concurrent
variant at its own storage cost. Check conflicts, delayed replies, faults
and arbitration in simulation. Measure physical timing and area before
using the result for serving estimates.
