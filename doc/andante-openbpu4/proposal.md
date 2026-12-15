# Andante-OpenBPU4 architecture

[Status](README.md#what-runs-today) · [Tile submission](supported_instructions.md) · [Service conditions](analysis.md) · [Verification](verification.md)

Give each [OpenBPU4 core](../openbpu4/proposal.md) one private digital SRAM-CIM indexer. A tile holds **two adjacent query rows** with signed weights and independent causal bounds. Read each 16-key block once per tile. Issue one D128 dot per compute clock across four parallel 32-term slices. Both rows share a pair of cascaded K64 stages, one MUL/FMA pipeline, one ADD pipeline and one selector. Software handles packing, page tables, windows, sinks and attention.

```mermaid
flowchart TB
    W["RV64 warp"] -->|"Fenced descriptor in SMEM"| C["One active tile"]
    C --> F["One outstanding line read"]
    L["Shared L2 and DDR"] -->|"64 B replies"| F
    F -->|"Program once"| Q["Four Q slices at a common row and head address"]
    F --> R["Two alternating key slots"]
    R -->|"One held key for two rows"| Q
    Q -->|"Four low partials"| D["Low K64"]
    Q -->|"Four delayed high partials"| H["High K64"]
    D -->|"Rounded FP32"| H
    H --> M["Odd MUL and even FMA"]
    M --> A1["Lane and tree ADD"]
    A1 -->|"One rank per live slot"| S["Eight candidate banks"]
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
slice s = 2*z + i%2
address = 64*r + h      for each Q slice and the metadata store
```

Each of the four 128 × 128-bit slices holds dimensions `32s..32s+31` of each resident head. Keep the narrow 128-bit programming path. Write one slice per edge, then activate all four at the same address for a dot. H32 leaves the upper half of each row unused. Lines 16 and 17 each take 16 successive 32-bit writes to a single 128 × 64-bit metadata store. Update the four scale bytes and the FP32 weight independently. Capture each Q reply in a 64 B latch, start unpacking on the next edge and initialize every live location before scoring. A synchronous clear can coincide with the current unpack write. It invalidates the programming and issue owners. On restart, reload all live addresses before any issue. No owner may rely on preserved contents.

1. Allow **one outstanding 64 B read per core** from the indexer. Reserve the destination and hold the offer stable to grant. Keep tag zero and the line counter occupied through the final internal write, then reuse from the next edge. Require exactly one reply per accepted read during normal operation. On [abort](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#launch-abort-and-drain) discard local reservations and allow L2 to drain external work without a core reply. Drain before restart.
2. Fetch `G = ceil(max(V)/16)` blocks in order, each with 17 consecutive lines. Reserve slot `g mod 2` before the first read of group g. Each slot has a separate single-port 17 × 64 B memory. Commit a K line on receipt. A slot becomes readable the edge after line 16 commits. Fill one slot while the other serves the scorer. A pending fill may finish during selection.
3. For key t within a block, issue reads of `t//2`, `8+t//2` and 16 on three successive edges. Select half `t mod 2` of each value line and scale word t. Capture the last one-cycle response on the fourth edge. Hold these 68 bytes through the head sweep.
4. Release the slot on the last scheduled Q issue of key 15, even if that row or key is masked. Retain one 128-bit K word per slice. Counting from the first load at step 0, slices 0 and 1 capture the low plane at step 1, slices 2 and 3 capture the high plane at step 2, and the scorer captures all four scale bytes at step 3. Each live issue samples the scales with its metadata. For a final issue at edge e, the arithmetic uses the retained K through e+1. The next low plane can arrive at e+2 at the earliest. Release at e permits a new reservation at e+1. A missing next block inserts a bubble. Prefetch never authorizes execution.

Mask every absent row and every `16g+t >= V[r]` **before** checking numerical values or generating candidates. Reserve their scheduled time even if their reads and arithmetic are gated. Every fetched byte still needs a legal mapping. An entirely empty tile skips Q and K and exports padding.

## Scoring

Launch a 16-key group only when its K slot is complete, the previous group has drained, and the selector can dedicate its port and 16 free records per row to this group. Each key takes four load edges and 2H dot issues. Start the next key immediately after the last issue. Arithmetic from the previous key keeps advancing during the loads. Carry the row, key ID, pair, live bit and faults with the data. Never infer the owner from the current issue counter.

### One D128 issue

Read the four Q slices and one metadata word together. Each [D32 slice](../../rtl/openbpu4/folded/openbpu4_fold_score.sv) uses a synchronous 128 × 128-bit single-port array with a held full-word response. ASIC and FPGA builds use the same inferred storage and arithmetic. The full Q word travels to digital logic local to that slice. No implementation depends on a custom bitcell or a target-specific arithmetic primitive.

| Edge | Action for one live issue |
| --- | --- |
| E | Sample the Q address. The registered response supplies all 32 E2M1 values. |
| E+1 | Multiply each pair of two-bit significands using 0, 1, 2 or 3 times the K significand. Apply the sign and combined exponent shift. Register eight signed 11-bit sums of four products. |
| E+2 | Combine disjoint groups of four sums into two independent signed 13-bit D16 partials. |
| E+3 | Register both partials and the slice activity alongside the existing owner and scale pipeline. |
| E+4 | Sample the low operands for K64 and delay the high operands for the same dot. |

In half units the largest absolute input is 12. The maximum product, four-product sum and D16 sum are 144, 576 and 2304 in quarter units. The signed 9-, 11- and 13-bit representations are exact. Both signs of zero are inactive. Any nonzero product sets the D32 activity bit before cancellation. The scorer forms the UE8M0 exponent for each slice separately. Its existing live tag qualifies both D16 values and activity, so clearing ownership also discards in-flight reductions.

Use two K64 alignment and packing stages, each able to accept a new operation every clock. The low stage consumes the four partials from slices 0 and 1 with C=+0. Delay the other four partials, scales, activity and owner through the low latency. Feed the low FP32 result to the high stage with those delayed operands. Follow the [SM120 arithmetic](../andante-sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) for the zero-C exponent, separate truncation of each partial and conversion toward zero. Check both boundaries, including the [cancellation and scale-zero witnesses](verification.md#arithmetic).

### Eight heads per row

Process eight consecutive heads of each row in a 16-edge batch. Issue the four odd heads across both rows, then the four matching even heads in the same order. For batch j, lane l and row r use the following offsets from the key's **first load**.

```text
j = 0..H/8−1      l = 0..3      r = 0..1
p = 4*j + l       x = 2*l + r
odd  head 2p+1    issue at 4 + 16*j + x
even head 2p      issue at 4 + 16*j + 8 + x
```

Apply ReLU after checking each live dot. Delay its signed weight to match. With the [eight-clock dependency spacing](analysis.md#one-key), the odd product is ready when the even dot reaches the same MUL/FMA pipeline. The separate ADD pipeline updates lane l while the next batch starts. Preserve binary32 round-to-nearest-even, subnormals and the [native per-lane order](../openbpu4/sparse-attention.md#bit-and-list-contract). Use +0 as the incoming sum on the first update of each lane for each key. Never clear the previous key's lanes at the next key load.

Compute `(lane0+lane1)+(lane2+lane3)` in the ADD pipeline's unused slots. Keep the two partial tree sums per row outside the running lanes. This lets the next key update its lanes while the old tree finishes. Normalize signed zeros before ranking. No mid-group stall is permitted. A masked slot completes locally without a candidate. The selector must accept each live rank on its scheduled edge, including both consecutive row slots. A fatal error cancels local valids and enters [failed drain](supported_instructions.md#faults-and-restart).

## Exact Top-k and group stops

Store a 32-bit unsigned rank and 19-bit ID per record. Each row has 2,560 locations and uses at most k+512. For record i in row r use bank `i mod 8` and address `320*r + i//8`. The bank mapping stays fixed for both budgets. Use one logical port across append, split, compaction and export. Once a group is admitted, only append can use that port through the last rank slot. Refill and output backpressure cannot interrupt the group.

1. Append the first k eligible candidates and save their minimum rank. Thereafter reject only strictly smaller ranks. Each reject already has k better predecessors. Larger IDs win ties, so later equal ranks must enter.
2. Drain both rows through the last scheduled slot of key 15, including masked slots. On the **next** edge check the updated counts. With more groups left, merge each row with `N > k+496` in row order. Leave the other row and its cutoff intact. At end, merge every row with `N > k` instead. Wait for all required merges before resuming. The [capacity proof](analysis.md#group-stops-and-merge-service) depends on this barrier.
3. Follow the [in-memory selection algorithm](../andante-sm120/sram-cim.md#append-and-stop) with eight lanes per split. For each bit from 31 to 0, read one group from all eight banks, count the high branch locally and accumulate four-bit popcounts into a 12-bit total. Reuse two 320 × 8-bit masks across rows. Seed bit 31 from the occupied prefix on every merge. Mask the tail and read the previously selected branch before overwriting both masks at that group address.
4. Start with `need=k` and `skip=N−k`. If `ones >= need`, choose high and set `skip=ones−need`. Otherwise choose low and subtract ones from need. After 32 decisions the chosen rank is the cutoff and skip counts the earliest equal ranks to discard. Read each record, then conditionally copy it in place on the next edge. Keep greater ranks and remaining equals. The destination never passes the source, so survivors stay in ascending ID order. Save the new cutoff and set N to k.

Export k signed words per **real** row, padding with −1. Never store an absent row. Hold an offered word through stalls. The [writer](supported_instructions.md#writer-retirement) owns the tile until all stores retire.

## Drain and failure

Sample ready and valid before each rising edge. A blocked operation retains its payload and ownership. An accepted operation advances once. During a native pause keep accepted tiles making progress through Q and K requests, replies, group launches, selection, export and write retirement. Blocking their remaining reads while waiting for memory quiescence would deadlock an AMO. Include held submissions and outstanding writers in memory quiescence for AMOs. Invalidate global LR reservations on accepted indexer stores, including on the issuing core. Keep native waits scoped to their own engines.

The submitting warp may leave after its decision. Preserve the [final-warp drain](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) through all local work. A normal CTA clear cannot discard an outstanding tile. Launch progress survives CTA clear. On a [fault](supported_instructions.md#faults-and-restart), suppress new commitments, keep external obligations live through drain and discard partial results.
