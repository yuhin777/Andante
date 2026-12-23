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
| Selection | Eight roots, 16-entry FIFO, one replace-min pipeline | Two roots, two FIFO entries, one replace-min pipeline |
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
It pops at even offsets from the first clear edge, at least two clocks
after push and two clocks after the previous pop. An accepted update
reserves the same row for four clocks. The second rank therefore pops
within seven clocks of burst start, including phase rounding. Two
entries suffice even when pop credits remain reserved on their edge.

[One shared heap pipeline](../../openbpu4/rtl/streaming/openbpu4_heap.sv)
compares unsigned `{rank, ID}` records. Larger IDs win ties. A zero
record is empty because every eligible rank is nonzero. A register
root, a unary child and binary descendants hold exactly K records per
row. Clear takes K/2 clocks across the two rows, with sibling halves
written together. An update at `t` reads each visited level `i` at
`t+2i−1`, starting at level one. A descent writes that level at
`t+2i+2` or `t+2i` at the leaf. A replacement can settle early. Drain
always reserves the full depth. The next same-row read follows the
preceding commit. Rejections cost one issue slot. Scanning proceeds
without candidate expansion or compaction.

The first order command follows the latest of clear completion, scan
finish, final pop and final accepted pop plus twice the tree depth by
two clocks. [Ordering](../../openbpu4/rtl/streaming/openbpu4_order.sv)
counts all digits in one scan. Four stable five-bit LSD passes alternate
between the drained row and one shared 2,048 × 19-bit scratch. Only the
first pass tests for empty records. ID zero remains legal. For `m` live
winners, the first `READ_ID` slot follows the command by `3K+6m+130`
clocks when nonempty or `K+2` otherwise. Each slot precedes its send by
one edge. Padding disables the memory read. The sender holds a blocked
word. The second row starts ordering two edges after the first row's
last transfer. An omitted row skips ordering and stores. An empty
requested row emits K padding words.

IDs leave in ascending order with trailing `0xffffffff` padding. The
writer holds each complete line until accepted. Its pending count covers
out-of-order responses and simultaneous grants and retirements. Tile
reuse waits until the edge after the last successful B response. Abort
invalidates local owners. The surrounding L2 and launch controller must
suppress stale replies and drain external transactions before restart.
The [streaming tests](../../openbpu4/test/streaming/README.md) describe
the independent cycle comparison and its limits.
