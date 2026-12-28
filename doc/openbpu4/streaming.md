# Two-row streaming Indexer

The Andante build (`ENABLE_FOLD=1`) uses the [SM120 shared
heap](../../sm120/model/heap.md) algorithm on the OpenBPU4 interface.
Native (`ENABLE_FOLD=0`) runs the software Indexer on the same two-core
profile. Use [the batch schedules](batch.md) for the comparison and
[the release archive](releases.md) for earlier designs. This description
makes no frequency, area or energy claim.

## Architecture choices

| Boundary | SM120 model | OpenBPU4 |
| --- | --- | --- |
| Tile | Up to eight query rows per SM | Two rows on each of two cores, one optional last row |
| Scoring | Broadcast K, resident D128 Q, 16 or 32 clocks per key | Two shared K64 lanes, two keys per Q read, one D128 issue per clock |
| Supply | 136 credits, 32-byte sectors, eight half groups | Four L2 read tags, 64-byte lines, two complete groups |
| Selection | Eight roots, 16-entry FIFO, one replace-min pipeline | Two roots, two FIFO entries, one iterative replace-min unit |
| Publication | Four stable digit passes over 20-bit IDs | Direct prefixes or two to four stable passes over 20-bit IDs, 16 words per L2 write |
| Visibility | Per-row service windows and a modeled final acknowledgement | All write responses retire before reuse, unified command completion |

## Context and descriptor limits

The [controller](../../openbpu4/rtl/folded/openbpu4_fold_ctrl.sv) keeps
the [descriptor layout and instructions](folded/supported_instructions.md).
It accepts up to 1,048,576 context tokens and 1,024 query rows. H8 and H16 use software padding through
H32 with zero vectors, legal scales and zero weights. H64 uses all heads.

For one causal request, length `L` includes the query suffix of length
`Q`. Row `r` sees `s = L − Q + r + 1` tokens. CSA and GLM index
`floor(s / 4)` candidates at K512. ERNIE excludes its trailing window
of 128 tokens. Mistral, AXK2, Kimi and dots3 index all `s` tokens.
These five profiles use K2048. The [Q1024 generator](../../experiments/level3-rtl/e6-verilator/stream/q1k/README.md)
shares K and the maps across all rows and preserves the layout across context lengths.

Check the original 32-bit exclusive bounds before narrowing. K512
allows up to 262,144 candidates and K2048 up to 1,048,576. The latter
uses 20-bit IDs, 21-bit bounds and 16-bit group indices. Counts and the
end sentinel need 17 bits to represent 65,536 groups. The K span needs
27 bits for up to `65,536 × 1,088 = 71,303,168` bytes (68 MiB).
The controller checks the pool size and the exclusive DDR end with
carry. On a numerical fault, U250 register `0x068` still reports tile
and row. Register `0x06c` reports the ID in bits 25 through 6 and the
head in bits 5 through 0.

## Private storage

Each enabled engine adds nine synchronous memories.

| Contents | Banks | Words per bank | Bits per word | Total bytes |
| --- | ---: | ---: | ---: | ---: |
| Query slices | 4 | 128 | 128 | 8,192 |
| Query scales and weights | 1 | 128 | 64 | 1,024 |
| Key slots | 2 | 17 | 512 | 2,176 |
| Heap and ordered IDs | 2 | 1,024 | 104 | 26,624 |

The 38,016 bytes per engine count logical array capacity. Register
roots, FIFO entries, digit counters, control, wire and peripheral costs
are separate. The [ASIC bindings](../../openbpu4/asic/README.md) describe
port shapes and the required memory catalog.

## Data supply and issue

[Fetch](../../openbpu4/rtl/streaming/openbpu4_stream_fetch.sv) starts
programming nonempty Q rows during heap clear. Each 16-head block uses
16 half-plane lines, one scale line and one weight line. One outstanding
query read feeds the existing 128-bit data and 32-bit metadata ports.
After accepting a response at edge `r`, fetch can offer the next Q
line at `r+1`. The current line occupies the unpack register through
`r+4` for data or `r+16` for metadata. L2 holds an early response until
the last slice writes. That same edge can refill the register. A grant
advances the address and a final slice advances the write coordinates.
K prefetch can start one edge after the last Q write, even during heap
clear. The first scale read waits for both a complete K group and the
end of clear. An empty tile issues no reads.

Each 16-key group takes 17 lines. A granted read owns its tag and a
specific bank and line until the matching response. A stalled offer
keeps its tag even if a lower tag becomes free. L2 reserves tag bit 2,
leaving tags 0 through 3. The seventeenth response makes the bank
readable on the following edge regardless of return order. Replies
and bank releases never fund same-edge reuse. A read captures its bank
selection so the return survives a consumer advance.

[Scoring](../../openbpu4/rtl/folded/openbpu4_fold_score.sv) keeps the
FP4 query banks and the native two-lane datapath. A registered low K64
result feeds the high half. Each step truncates toward zero. The scanner
clamps finite overflow to signed maximum finite FP32 before
feedback or ReLU. Native K64 retains its own overflow behavior.
A live reserved scale, nonfinite weight or nonfinite epilogue raises
a fault. Every live score runs these checks, including short rows whose
IDs are known before scoring.

The reducer multiplies the odd head first, fuses the even head product
with it, accumulates consecutive pairs in four ordered lanes and adds
`(lane0 + lane1) + (lane2 + lane3)`. Each epilogue operation rounds
to nearest with ties to even. Both signed zeros map to rank `0x80000000`.

Let `G` be the first scale read and `H` the physical head count. Visit
adjacent key pairs in order, row zero then row one. A row gets a phase
only if its even ID is below its exclusive bound. Each visited phase
keeps both slots per head, including a masked odd tail. This preserves
the eight-clock multiply-to-FMA distance and the order of live owners.
The first visited row captures each pair. The last visited row
prefetches the next pair.

Number the `m` visited phases from zero. Let `j` be the first phase
of the last pair and `S = G + 2Hm`. A full two-row group has `m = 16`
and `j = 14`. Edges label the values consumed at a rising edge.

| Event | Edge |
| --- | --- |
| First and last D128 issue | `G+2` through `S+1` |
| Capture the last high K return and release its bank | `G+2Hj+7` |
| Offer even and odd IDs of phase p if eligible | `G+(p+1)·2H+54` and the following edge |
| Read the next group's scales if ready | `S` |
| Retire the last rank slot, including a masked one | `S+55` |

[The engine](../../openbpu4/rtl/folded/openbpu4_fold_engine.sv) starts
a ready successor on the penultimate issue. The next low read shares
the last issue edge. Both groups retain separate ID contexts, selected
by a parity bit in every owner tag. The old reduction can still report a
fault or rank while the new group issues. Even a one-phase successor
may release its bank before the previous group retires. The engine
waits for the successor's own final rank slot before closing the scan.

If K misses `S`, the next scale read can use any even offset from
`S+10` through `S+54`. New lane additions at offsets 38 through 45
from their start would collide with the old totals at `S+46` and
`S+47` for slips of 1 through 9. The existing owner pipeline marks
the end of this hazard. Even slips preserve the weight shift phase.
After retirement, any edge from `S+56` can start a fresh group.
Native FP4 can issue on a fresh start edge and on the first edge
after the last unchained retirement.
The engine holds FP4 throughout a chain. K16 and K32 have their own
datapaths. A stalled FP4 command can still block a shared issue queue.

## Exact selection and release

[The selector](../../openbpu4/rtl/streaming/openbpu4_stream_select.sv)
receives at most two consecutive ranks from one row per 64 clocks.
At physical H32, consecutive phases start at least 64 clocks apart even
across a chained group boundary. H64 doubles the minimum. Masks and DMA
gaps can only remove offers or delay a group. The two-entry FIFO makes a first
rank available two clocks after arrival. A pop can promote the queued
rank for the next edge. The scoreboard counts a pop against occupancy
through that edge.

For a row with exclusive bound `V ≤ K`, every eligible ID wins. This
row skips heap clear, FIFO admission and sorting. Its live arithmetic
can still abort the entire tile. The remaining rows each have exactly
K valid records after drain, including during mixed direct/sorted tiles.

[The shared heap](../../openbpu4/rtl/streaming/openbpu4_heap.sv) compares
unsigned `{rank, ID}` records. Larger IDs win ties. The zero record is
empty because every eligible rank is nonzero. Each row has a register
root and one synchronous 1RW bank of 1,024 × 104 bits. Each 52-bit
half has its own write enable.
Comparisons and bucket updates run in logic
outside the SRAM. Clear writes enabled banks in parallel for K/2 edges.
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
occur at `p+2` and `p+5`, and ordering starts at `p+9`.

[The publisher](../../openbpu4/rtl/streaming/openbpu4_order.sv) offers
the first word of a direct row one clock after the row command. A
counter emits IDs from zero through `V−1`, then padding through K words.
It never reads or writes either bank. An omitted row skips publication
entirely. An empty requested row emits K padding words.

During the first sorted row's count scan, pack all required heaps
before any scatter. If row zero was direct, row one still has its raw
heap. The register root substitutes for slot 0. Two 20-bit IDs
fit in one 52-bit half, with ID zero treated as data. Row zero uses the
low halves of A and B starting in A. Row one uses the high halves
starting in B.

Only digits that can vary below the exclusive bound need a stable
five-bit LSD pass. For a sorted row, the pass count `d` is 2 through
`V = 1024`, 3 through `V = 32768` and 4 above that. The fourth digit
uses bits 19 through 15. Odd pass counts leave the
result in the opposite bank. The current pass uses one 32-bin offset
table while scatter counts the next digit in the other.

One synchronous source read supplies two consecutive IDs. Each ID
still needs a destination read and a half write to preserve its
neighbor and the other row. Scattering the second ID can read the next
pair from the source on the same edge as its destination write. After
`K+1` count clocks, `d` passes of `32+2K` clocks and one initial
output read, the first word is offered `(2d+1)K + 32d + 3` clocks
after the row command. Both paths then offer one word per clock.
Accepting the second ID of a pair prefetches the next pair, if any.
A blocked word retains its data and last flag. The second row starts ordering
two edges after the first row's last transfer.

IDs leave in ascending order with trailing `0xffffffff` padding. The
writer holds each complete line until accepted. Its pending count covers
out-of-order responses and simultaneous grants and retirements. Tile
reuse waits until the edge after the last successful B response. Abort
invalidates local owners. The surrounding L2 and launch controller must
suppress stale replies and drain external transactions before restart.
The [streaming tests](../../openbpu4/test/streaming/README.md) describe
the independent cycle comparison and its limits.
