# Andante-OpenBPU4 architecture

[Status](README.md#what-runs-today) · [Tile submission](supported_instructions.md) · [Service conditions](analysis.md) · [Verification](verification.md)

Give each [OpenBPU4 core](../openbpu4/proposal.md) one private digital SRAM-CIM indexer. A tile holds **two adjacent query rows** with signed weights and independent causal bounds. Read each 16-key block once per tile. Reuse the same 32-product slice, K64 pipeline, FP32 pipeline and selector across both rows. Software handles packing, page tables, windows, sinks and attention.

```mermaid
flowchart TB
    W["RV64 warp"] -->|"Fenced descriptor in SMEM"| C["One active tile"]
    C --> F["One outstanding line read"]
    L["Shared L2 and DDR"] -->|"64 B replies"| F
    F -->|"Program once"| Q["One 512 x 128 bit Q slice and metadata"]
    F --> R["Two alternating key slots"]
    R -->|"One held key for two rows"| Q
    Q -->|"Two partials per clock"| D["Shared K64 then FP32 pipelines"]
    D -->|"One ranked ID at a time"| S["Eight candidate banks"]
    S -->|"Check after 16 keys"| C
    S -->|"16 IDs per line"| O["ID writer"]
    O -->|"Write through L2"| L
    L -->|"All write responses"| T["Retire tile"]
    T --> J["One successful request join"]
    J --> A["Native mapping and attention"]
    L -->|"IDs and KV via TMA or LSU"| A
```

## What changes at the core boundary

Use the [two-core configuration](experiments.md#common-build) with two paired K16/K64 units per core. Keep eight-lane warps, SIMT FPU, TMEM, MMA commits, TMA and 16 local barriers. The indexer uses independent arithmetic, no D credits and no phase slot. Schedule native preparation or K16 attention alongside a scan. Keep native K64 work on that core outside the scan by software convention.

Extend the [router](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#router-types) for a nonblocking [two-row operation](supported_instructions.md#descriptor) through SMEM row 511. Use the optional indexer lookup at [L2](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering) for input reads and then ID stores. Inputs drain before export. Share the one SRAM port, 16 MSHRs, 16 write slots and DDR link with native traffic. The [revision 1](rtl_specs/openbpu4_idx_top.md#module-index) K64 mux, SMEM exporter and local phase lock remain exclusive to that image.

## Programming Q and streaming K

After [admission](supported_instructions.md#admission), program only rows with `V[r] > 0`. Use the [OpenBPU4 half planes](../openbpu4/sparse-attention.md#prepared-index-data). Each block of 16 vectors has 16 value lines and a scale line. Q adds one weight line. For row r and 16-head block b, split line `8z+j` into four consecutive 128-bit writes indexed by i.

```text
r = 0..1    z = 0..1    j = 0..7    i = 0..3
h = 16*b + 2*j + i//2
metadata address = 64*r + h
Q word address   = 4*(64*r + h) + 2*z + i%2
```

Word `4*(64*r+h)+s` holds dimensions `32s..32s+31`. H32 leaves the upper half of each row unused. Lines 16 and 17 each take 16 successive 32-bit writes to a single 128 × 64-bit metadata store. Update the four scale bytes and the FP32 weight independently. Capture each Q reply in a 64 B latch, start unpacking on the next edge and initialize every live location before scoring.

1. Allow **one outstanding 64 B read per core** from the indexer. Reserve the destination and hold the offer stable to grant. Keep tag zero and the line counter occupied through the final internal write, then reuse from the next edge. Require exactly one reply per accepted read during normal operation. On [abort](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#launch-abort-and-drain) discard local reservations and allow L2 to drain external work without a core reply. Drain before restart.
2. Fetch `G = ceil(max(V)/16)` blocks in order, each with 17 consecutive lines. Reserve slot `g mod 2` before the first read of group g. Each slot has a separate single-port 17 × 64 B memory. Commit a K line on receipt. A slot becomes readable the edge after line 16 commits. Fill one slot while the other serves the scorer. A pending fill may finish during selection.
3. For key t within a block, issue reads of `t//2`, `8+t//2` and 16 on three successive edges. Select half `t mod 2` of each value line and scale word t. Capture the last one-cycle response on the fourth edge. Hold these 68 bytes through the head sweep.
4. Release the slot once key 15's last slice takes its operands. Release at e permits a new reservation at e+1. A missing next block inserts a bubble. Prefetch never authorizes execution.

Mask every absent row and every `16g+t >= V[r]` **before** checking numerical values or generating candidates. Reserve their scheduled time even if their reads and arithmetic are gated. Every fetched byte still needs a legal mapping. An entirely empty tile skips Q and K and exports padding.

## Scoring

One key completes before the next starts. For each head pair `p = 0..H/2−1`, interleave four dots in the order odd row 0, odd row 1, even row 0, even row 1. In the table j indexes those four dots, `r = j mod 2` and `h = 2p + (j < 2)`. Edges count from the first Q issue of this key.

| Q issue edges | 32-value blocks of head h | K64 input C |
| --- | --- | --- |
| `16p+2j` and `16p+2j+1` | 0 then 1 | +0 |
| `16p+8+2j` and `16p+9+2j` | 2 then 3 | Low result for the same row and head |

Read one metadata word with the first slice of a dot and retain it through both halves. Issue the metadata read in time for scale use and carry the weight through its FP32 operation. Each Q word computes 32 signed E2M1 products locally and returns two signed 13-bit sums of 16 terms in quarter units. Carry the scale exponent and an activity bit set by **any nonzero product**, even on cancellation. Save the first block until the second arrives. Raw queries stay in the array.

One K64 alignment and packing pipeline accepts a half every two clocks. Follow the [SM120 numerical rule](../andante-sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) including the exponent for zero C, separate truncation of all four partials and conversion toward zero. The high operation consumes its own low result eight issue edges later. At A=8 feed the registered result directly back with its delayed owner and valid bits. For a shorter fixed latency insert 8−A delay stages. Reserve the entire key schedule before issuing and allow no mid-key stalls. Check both boundaries with the [arithmetic witnesses](verification.md#arithmetic).

Use one dedicated FP32 leaf for odd MUL, even FMA and lane ADD. For each row apply ReLU and signed weights in the [native order](../openbpu4/sparse-attention.md#bit-and-list-contract), with round-to-nearest-even and subnormals. Initialize four FP32 lanes per row to +0. Update lane `p mod 4` and finish with `(lane0+lane1)+(lane2+lane3)`. Normalize both zeros before ranking. Carry row, logical ID, weight, mask and faults to their last use. The [issue schedule](analysis.md#score-production) spaces dependent operations and serializes the two rank offers. Hold a stalled rank and any later result in separate output registers through acceptance. A masked rank slot completes locally with no valid offer. Finish both slots in row order before starting another key.

## Exact Top-k and group stops

Store a 32-bit unsigned rank and 19-bit ID per record. Each row has 2,176 locations and uses at most k+128. For record i in row r use bank `i mod 8` and address `272*r + i//8`. The bank mapping stays fixed for both budgets. Use one logical port across append, split, compaction and export.

1. Append the first k eligible candidates and save their minimum rank. Thereafter reject only strictly smaller ranks. Each reject already has k better predecessors. Larger IDs win ties, so later equal ranks must enter.
2. Drain both rows through the last scheduled slot of key 15, including masked slots. On the **next** edge check the updated counts. With more groups left, merge each row with `N > k+112` in row order. Leave the other row and its cutoff intact. At end, merge every row with `N > k` instead. Wait for all required merges before resuming. The [capacity proof](analysis.md#group-stops-and-merge-service) depends on this barrier.
3. Follow the [in-memory selection algorithm](../andante-sm120/sram-cim.md#append-and-stop) with eight lanes per split. For each bit from 31 to 0, read one group from all eight banks, count the high branch locally and accumulate four-bit popcounts into a 12-bit total. Reuse two 272 × 8-bit masks across rows. Seed bit 31 from the occupied prefix on every merge. Mask the tail and read the previously selected branch before overwriting both masks at that group address.
4. Start with `need=k` and `skip=N−k`. If `ones >= need`, choose high and set `skip=ones−need`. Otherwise choose low and subtract ones from need. After 32 decisions the chosen rank is the cutoff and skip counts the earliest equal ranks to discard. Read each record, then conditionally copy it in place on the next edge. Keep greater ranks and remaining equals. The destination never passes the source, so survivors stay in ascending ID order. Save the new cutoff and set N to k.

Export k signed words per **real** row, padding with −1. Never store an absent row. Hold an offered word through stalls. The [writer](supported_instructions.md#writer-retirement) owns the tile until all stores retire.

## Drain and failure

Sample ready and valid before each rising edge. A blocked operation retains its payload and ownership. An accepted operation advances once. Keep reply capture, score drain, selection and writeback runnable during a native pause. Include held submissions and outstanding writers in memory quiescence for AMOs. Invalidate global LR reservations on accepted indexer stores, including on the issuing core. Keep native waits scoped to their own engines.

The submitting warp may leave after its decision. Preserve the [final-warp drain](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) through all local work. A normal CTA clear cannot discard an outstanding tile. Launch progress survives CTA clear. On a [fault](supported_instructions.md#faults-and-restart), suppress new commitments, keep external obligations live through drain and discard partial results.
