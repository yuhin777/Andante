# Two-row streaming Indexer

The default Andante image (`ENABLE_FOLD=1`) implements the [SM120 V10
shared heap](../../sm120/model/heap.md) from `f081b773` on the existing
OpenBPU4 interface. The [C2 architecture](folded/proposal.md) and
[batch schedules](batch.md) describe the earlier evaluation. Use
`d77c36ce` for the pre-change tree and each recorded revision for its
measurements. This implementation has no frequency, area or energy claim.

## Architecture choices

| Boundary | SM120 V10 | OpenBPU4 |
| --- | --- | --- |
| Tile | Up to eight query rows per SM | Two rows on each of two cores, one optional last row |
| Scoring | Broadcast K, resident D128 Q, 16 or 32 clocks per key | Two shared K64 lanes, two keys per Q read, one D128 issue per clock |
| Supply | 136 credits, 32-byte sectors, eight half groups | Four L2 read tags, 64-byte lines, two complete groups |
| Selection | Eight roots, 16-entry FIFO, one replace-min pipeline | Two roots, two FIFO entries, one iterative replace-min unit |
| Publication | Four stable digit passes over 20-bit IDs | Four passes over zero-extended 19-bit IDs, 16 words per L2 write |
| Visibility | Per-row service windows and a modeled final acknowledgement | All write responses retire before reuse, unified command completion |

The [controller](../../openbpu4/rtl/folded/openbpu4_fold_ctrl.sv) retains
the [descriptor and instruction contract](folded/supported_instructions.md).
Bounds are exclusive prefixes. The largest bound is 131,072 at K512
or 524,288 at K2048. The group count can reach 32,768, so the end
sentinel requires 16 bits. H8 and H16 use software padding through H32
with zero vectors, legal scales and zero weights. H64 uses all heads.

## Data supply and issue

[Fetch](../../openbpu4/rtl/streaming/openbpu4_stream_fetch.sv) starts
programming nonempty Q rows during heap clear. Each 16-head block uses
16 half-plane lines, one scale line and one weight line. One outstanding
query read feeds the existing 128-bit data and 32-bit metadata ports.
A response at edge `r` permits the next offer at `r+5` or `r+17`,
respectively. The first K offer also waits until the edge after clear.

Each 16-key group takes 17 lines. A granted read owns its tag and a
specific bank and line until the matching response. A stalled offer
keeps its tag even if a lower tag becomes free. L2 reserves tag bit 2,
leaving tags 0 through 3. The seventeenth response makes the bank
readable on the following edge regardless of return order. Replies
and bank releases never fund same-edge reuse. A read captures its bank
selection so the return survives a consumer advance.

[Scoring](../../openbpu4/rtl/folded/openbpu4_fold_score.sv) keeps the
FP4 query banks and the native two-lane datapath. A registered low K64
result feeds the high half. Each step truncates toward zero. The V10
scan clamps finite overflow to signed maximum finite FP32 before
feedback or ReLU. Native results and the C2 fault policy stay unchanged.
A live reserved scale, nonfinite weight or nonfinite epilogue raises
a fault. Masked slots consume issue time without offering a rank.

The reducer multiplies the odd head first, fuses the even head product
with it, accumulates consecutive pairs in four ordered lanes and adds
`(lane0 + lane1) + (lane2 + lane3)`. Each epilogue operation rounds
to nearest with ties to even. Both signed zeros map to rank `0x80000000`.

Let `G` be the accepted first scale read and `H` the physical head count.
Each phase `p` in 0 through 15 visits row `p mod 2` of key pair
`floor(p/2)`. Edges label the values consumed at a rising edge.

| Event | Edge |
| --- | --- |
| First and last D128 issue | `G+2` through `G+32H+1` |
| Capture the last high K return and release its bank | `G+28H+7` |
| Offer even and odd IDs of phase p if eligible | `G+(p+1)·2H+54` and the following edge |
| Read the next group's scales if ready | `G+32H` |
| Retire the last rank slot, including a masked one | `G+32H+55` |

[The engine](../../openbpu4/rtl/folded/openbpu4_fold_engine.sv) starts
a ready successor on the penultimate issue. The next low read shares
the last issue edge. Both groups retain separate ID contexts, selected
by a parity bit in every owner tag. The old reduction can still report a
fault or rank while the new group issues. A missed scale slot falls back
to a fresh start at or after `G+32H+56`. This keeps every weight and
adder dependency at its normal phase. Native FP4 can issue on a fresh
start edge and on the first edge after the last unchained retirement.
The engine holds FP4 throughout a chain. K16 and K32 have their own
datapaths. A stalled FP4 command can still block a shared issue queue.

## Exact selection and release

[The selector](../../openbpu4/rtl/streaming/openbpu4_stream_select.sv)
accepts two consecutive ranks from one row at most once per 64 clocks.
At physical H32, consecutive phases start 64 clocks apart even across a
chained group boundary. H64 doubles the interval. Masks and DMA gaps can
only remove offers or delay a group. The two-entry FIFO makes a first
rank available two clocks after arrival. A pop can promote the queued
rank for the next edge. No credit is needed on the pop edge itself.

[The shared heap](../../openbpu4/rtl/streaming/openbpu4_heap.sv) compares
unsigned `{rank, ID}` records. Larger IDs win ties. The zero record is
empty because every eligible rank is nonzero. Each row has a register
root and one synchronous 1RW bank of 1,024 × 102 bits. Each half has
its own write enable. Clear writes both banks in parallel for K/2 edges.
Slot 0 is reserved. Slot 1 is the root's only child. For a nonroot slot
`i`, slots `2i` and `2i+1` share word `i`.

A pop at `t` compares the candidate with the root. A rejection frees
the unit at `t+1`. An acceptance reads word zero at `t+1` and writes
the smaller of the candidate and slot 1 to the root at `t+2`. When the
candidate settles there, the next pop can compare against the new root
at `t+3`. Otherwise slot 1 becomes the hole. Each remaining level reads
both children on an odd step and fills the hole on the next even step.
Promote the smaller child only if it is strictly below the candidate.
Equal children choose the left slot, including during initial fill.

The heap is free one edge after the settling write. At internal depth
`d` (root depth zero), the next pop can occur at `t+2d+3`. A leaf
needs just a write after the last promotion. The following bounds
assume full descent for each candidate.

| K | Leaf write | Next pop | Last write for a pair offered at p and p+1 |
| --- | --- | --- | --- |
| 512 | `t+19` | `t+20` | `p+41` |
| 2048 | `t+23` | `t+24` | `p+49` |

The worst K2048 pops are at `p+2` and `p+26`. The unit and FIFO are
both free at `p+50`, before the next pair at `p+64`. This bound holds
for continuous full-depth replacements on one row. It depends on the
specified issue cadence and fixed one-cycle memory reads. A faster
producer would require a new service bound.

### Ordered publication

The first order command follows the latest of clear completion, scan
finish, final pop and final heap write by two clocks. If the final
pair settles at the root and the scan finishes at `p+1`, the pops
occur at `p+2` and `p+5`, and ordering starts at `p+9`. During row
zero's count scan, [the publisher](../../openbpu4/rtl/streaming/openbpu4_order.sv)
packs **both** banks before any scattering starts. The register root
substitutes for slot 0. Each pair of records becomes two 20-bit
`{valid, ID}` entries. Row zero occupies the low half of bank A and row
one the high half of bank B. Even an empty row zero packs its peer.

Four stable five-bit LSD passes move row zero between the low halves
of A and B, then row one between the high halves of B and A. Each
scatter reads the destination pair and updates one entry on the next
edge. The write preserves the peer half and the other ID in the pair.
The next source read overlaps this write in the opposite bank. Two
32-bin histograms alternate between current offsets and counts for the
next digit. The last digit uses a zero high bit. Live ID zero is valid.

For `m` live winners, a nonempty row needs `K+1` count clocks, four
32-clock prefixes and `2K+6m` scatter clocks. The first `READ_ID` slot
follows the command by `3K+6m+130` clocks or `K+2` for an empty row.
Each slot precedes its send by one edge. Padding disables the memory
read. A blocked word remains stable. The second row starts ordering
two edges after the first row's last transfer. An omitted row skips
ordering and stores. An empty requested row emits K padding words.

IDs leave in ascending order with trailing `0xffffffff` padding. The
writer holds each complete line until accepted. Its pending count covers
out-of-order responses and simultaneous grants and retirements. Tile
reuse waits until the edge after the last successful B response. Abort
invalidates local owners. The surrounding L2 and launch controller must
suppress stale replies and drain external transactions before restart.
The [streaming tests](../../openbpu4/test/streaming/README.md) describe
the independent cycle comparison and its limits.
