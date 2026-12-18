# Andante-OpenBPU4 architecture

[Status](README.md#what-runs-today) · [Tile submission](supported_instructions.md) · [Service conditions](analysis.md) · [Verification](verification.md)

Give each [OpenBPU4 core](../proposal.md) one private digital SRAM-CIM indexer. A tile holds **two adjacent query rows** with signed weights and independent causal bounds. Read each 16-key block once per tile. Issue one D128 dot per compute clock across four parallel 32-term slices. Both rows share a pair of cascaded K64 stages, one MUL/FMA pipeline, one ADD pipeline and one selector. Software handles packing, page tables, windows, sinks and attention.

```mermaid
flowchart TB
    W["RV64 warp"] -->|"Fenced descriptor in SMEM"| C["One active tile"]
    C --> F["One outstanding line read"]
    L["Shared L2 and DDR"] -->|"64 B replies"| F
    F -->|"Program once"| Q["Four Q slices with staggered pair reads"]
    F --> R["Two alternating key slots"]
    R -->|"One held key for two rows"| Q
    Q -->|"Low pair at E"| D["Low K64"]
    Q -->|"High pair at E+5"| H["High K64"]
    N["Native FP4 operands"] -->|"Row 0"| D
    N -->|"Row 1"| H
    D -->|"Scan feedback at E+6"| H
    H -->|"Native row 1"| O1["Native D assembly"]
    D -->|"Native row 0"| O1
    H -->|"Scan"| M["Odd MUL and even FMA"]
    M --> A1["Lane and tree ADD"]
    A1 -->|"One rank per live slot"| S["Eight rank and ID bank pairs"]
    S -->|"Check after 16 keys"| C
    S -->|"16 IDs per line"| O["ID writer"]
    O -->|"Write through L2"| L
    L -->|"All write responses"| T["Retire tile"]
    T --> J["One successful request join"]
    J --> A["Native mapping and attention"]
    L -->|"IDs and KV via TMA or LSU"| A
```

## What changes at the core boundary

Use the [two-core configuration](experiments.md#common-build) with two paired K16/K64 units per core. Keep eight-lane warps, SIMT FPU, TMEM, MMA commits, TMA and 16 local barriers. At `ENABLE_FOLD=1` and `DOT_P=2`, both native FP4 lanes use the [shared units](../../../openbpu4/rtl/folded/openbpu4_cim_k64.sv) inside the scorer. Other profiles retain the original native leaves. Native mode uses two independent rows of A, a common B, per-block scales and two C words. Keep the tag in the native dot array. A beat accepted at T returns both FP32 words at T+5.

On group launch G, a final native beat may issue. The selector reserves the inputs from G+1 through the last rank slot D. The first scan capture at G+5 coincides with the last possible native return. On D+1 a stalled native beat can issue even if that edge launches another group. Only native accepts allocate D credits and shift valid tags into the assembler. Scanning uses no phase slot. Native K16 and K32 traffic can overlap scoring. An older blocked native K64 command can delay later commands in the same issue queue.

Extend the [router](../rtl_specs/top/openbpu4_cmd_router.md#router-types) for a nonblocking [two-row operation](supported_instructions.md#descriptor) through SMEM row 511. Use the optional indexer lookup at [L2](../rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering) for input reads and then ID stores. Inputs drain before export. Share the one SRAM port, 16 MSHRs, 16 write slots and DDR link with native traffic. The indexer writes selected IDs through L2.

## Programming Q and streaming K

After [admission](supported_instructions.md#admission), program only rows with `V[r] > 0`. Use the [OpenBPU4 half planes](../sparse-attention.md#prepared-index-data). Each block of 16 vectors has 16 value lines and a scale line. Q adds one weight line. For row r and 16-head block b, split line `8z+j` into four consecutive 128-bit writes indexed by i.

```text
r = 0..1    z = 0..1    j = 0..7    i = 0..3
h = 16*b + 2*j + i//2
slice s = 2*z + i%2
address = 64*r + h      for each Q slice and the metadata store
```

Each of the four 128 × 128-bit slices holds dimensions `32s..32s+31` of each resident head. Keep the narrow 128-bit programming path. Write one slice per edge, then read both pairs at the same address five clocks apart for a dot. H32 leaves the upper half of each row unused. Lines 16 and 17 each take 16 successive 32-bit writes to a single 128 × 64-bit metadata store. Update the four scale bytes and the FP32 weight independently. Capture each Q reply in a 64 B latch, start unpacking on the next edge and initialize every live location before scoring. A synchronous clear can coincide with the current unpack write. It invalidates the programming and issue owners. On restart, reload all live addresses before any issue. No owner may rely on preserved contents.

1. Allow **one outstanding 64 B read per core** from the indexer. Reserve the destination and hold the offer stable to grant. Keep tag zero and the line counter occupied through the final internal write, then reuse from the next edge. Require exactly one reply per accepted read during normal operation. On [abort](../rtl_specs/cache/openbpu4_l2_cache.md#launch-abort-and-drain) discard local reservations and allow L2 to drain external work without a core reply. Drain before restart.
2. Fetch `G = ceil(max(V)/16)` blocks in order, each with 17 consecutive lines. Reserve slot `g mod 2` before the first read of group g. Each slot has a separate single-port 17 × 64 B memory. Commit a K line on receipt. A slot becomes readable the edge after line 16 commits. Fill one slot while the other serves the scorer. A pending fill may finish during selection.
3. For key t within a block, read the low plane `t//2`, scale line 16 and high plane `8+t//2` at steps 0, 2 and 5. Each response arrives one clock later. Select half `t mod 2` of each value line and scale word t. Hold one 128-bit K word per slice. Capture high scales again with the high plane to avoid overwriting the previous key's scales too early.
4. Release the slot on the last scheduled Q issue of key 15, even for a masked slot. The high Q reads still in flight use the retained K. At a key boundary the last issue at e consumes old K at e+1 and e+6. The next low and high halves load at e+2 and e+7. A released slot can be reserved at e+1. Prefetch never authorizes execution.

Mask every absent row and every `16g+t >= V[r]` **before** checking numerical values or generating candidates. Reserve their scheduled time even if their reads and arithmetic are gated. Every fetched byte still needs a legal mapping. An entirely empty tile skips Q and K and exports padding.

## Scoring

Launch a 16-key group only when its K slot is complete, the previous group has drained, and the selector can dedicate its port and 16 free records per row to this group. Each key takes four setup edges and 2H dot issues. Start the next key immediately after the last issue. Arithmetic from the previous key keeps advancing during the loads. Carry the row, key ID, pair, live bit and faults with the data. Never infer the owner from the current issue counter.

### One D128 issue

Each [D32 slice](../../../openbpu4/rtl/folded/openbpu4_cim_d32.sv) places digital arithmetic beside a synchronous 128 × 128-bit single-port Q array. It selects the retained Q and K or the native operands before the same 32 E2M1 multipliers. The array reads a full word and requires no custom bitcell.

| Sample edge | Action for one live issue |
| --- | --- |
| E | Read low Q and metadata. Delay the high address and scales by five clocks. |
| E+1 | Low S0 captures eight signed sums of four products per bank, block activity, scale sums and C=+0. |
| E+2 | S1 forms two D16 magnitudes and signs per bank. Select the largest active exponent in parallel. |
| E+3 to E+5 | S2 aligns the four terms and C, S3 reduces them to 48 bits and S4 registers packed FP32. Read high Q at E+5. |
| E+6 | High S0 uses the registered low FP32 word as C. |
| E+11 | High FP32 becomes available. Delay it nine clocks for the existing reducer. |
| E+12 and E+20 | Check the delayed low exception bit and then the high result. Launch the weighted operation at E+20. |

In half units the largest absolute input is 12. The maximum product, four-product sum and D16 sum are 144, 576 and 2304 in quarter units. The signed 9-, 11- and 13-bit representations are exact. Both signs of zero are inactive. Any nonzero product sets the D32 activity bit before cancellation. The scorer forms the UE8M0 exponent for each slice separately. Its existing live tag qualifies both D16 values and activity, so clearing ownership also discards in-flight reductions.

Both lanes accept one operation per clock. The delayed high read avoids buffering four wide partials and their alignment exponents. Follow the [SM120 arithmetic](../../sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) for the zero-C exponent, separate truncation of each partial and conversion toward zero. Check both boundaries, including the [cancellation and scale-zero witnesses](verification.md#arithmetic).

### Eight heads per row

Process eight consecutive heads of each row in a 16-edge batch. Issue the four odd heads across both rows, then the four matching even heads in the same order. For batch j, lane l and row r use the following offsets from the key's **first load**.

```text
j = 0..H/8−1      l = 0..3      r = 0..1
p = 4*j + l       x = 2*l + r
odd  head 2p+1    issue at 4 + 16*j + x
even head 2p      issue at 4 + 16*j + 8 + x
```

Apply ReLU after checking each live dot. Delay its signed weight to match. With the [eight-clock dependency spacing](analysis.md#one-key), the odd product is ready when the even dot reaches the same MUL/FMA pipeline. The separate ADD pipeline updates lane l while the next batch starts. Preserve binary32 round-to-nearest-even, subnormals and the [native per-lane order](../sparse-attention.md#bit-and-list-contract). Use +0 as the incoming sum on the first update of each lane for each key. Never clear the previous key's lanes at the next key load.

Compute `(lane0+lane1)+(lane2+lane3)` in the ADD pipeline's unused slots. Keep the four running lanes and two partial tree sums per row in registers, 48 bytes across both rows. Stream weights from the Q metadata array. This lets the next key update its lanes while the old tree finishes. Normalize signed zeros before ranking. No mid-group stall is permitted. A masked slot completes locally without a candidate. The selector must accept each live rank on its scheduled edge, including both consecutive row slots. A fatal error cancels local valids and enters [failed drain](supported_instructions.md#faults-and-restart).

## Exact Top-k and group stops

Store each 32-bit unsigned rank and its 19-bit ID at matching addresses in separate 1RW arrays. Append and copy writes update both arrays. Only ranks are read during split, only IDs during export and both during copy. Each bank selects one eligible rank bit locally. The mask array supports one read and one write per clock at different addresses. Each row has 2,560 locations and uses at most k+512. For record i in row r use bank `i mod 8` and address `320*r + i//8`. The bank mapping stays fixed for both budgets. Use one logical port across append, split, compaction and export. Once a group is admitted, only append can use that port through the last rank slot. Refill and output backpressure cannot interrupt the group.

1. Append the first k eligible candidates and save their minimum rank. Thereafter reject only strictly smaller ranks. Each reject already has k better predecessors. Larger IDs win ties, so later equal ranks must enter.
2. Drain both rows through the last scheduled slot of key 15, including masked slots. On the **next** edge check the updated counts. With more groups left, merge each row with `N > k+496` in row order. Leave the other row and its cutoff intact. At end, merge every row with `N > k` instead. Wait for all required merges before resuming. The [capacity proof](analysis.md#group-stops-and-merge-service) depends on this barrier.
3. Follow the [in-memory selection algorithm](../../sm120/sram-cim.md#append-and-stop) with eight lanes per split. For each bit from 31 to 0, read one group from all eight banks, count the high branch locally and accumulate four-bit popcounts into a 12-bit total. Reuse two 320 × 8-bit masks across rows. Seed bit 31 from the occupied prefix on every merge. Mask the tail and read the previously selected branch before overwriting both masks at that group address.
4. Start with `need=k` and `skip=N−k`. If `ones >= need`, choose high and set `skip=ones−need`. Otherwise choose low and subtract ones from need. After 32 decisions the chosen rank is the cutoff and skip counts the earliest equal ranks to discard. Read each record, then conditionally copy it in place on the next edge. Keep greater ranks and remaining equals. The destination never passes the source, so survivors stay in ascending ID order. Save the new cutoff and set N to k.

Export k signed words per **real** row, padding with −1. Never store an absent row. Hold an offered word through stalls. The [writer](supported_instructions.md#writer-retirement) owns the tile until all stores retire.

## Drain and failure

Sample ready and valid before each rising edge. A blocked operation retains its payload and ownership. An accepted operation advances once. During a native pause keep accepted tiles making progress through Q and K requests, replies, group launches, selection, export and write retirement. Blocking their remaining reads while waiting for memory quiescence would deadlock an AMO. Include held submissions and outstanding writers in memory quiescence for AMOs. Invalidate global LR reservations on accepted indexer stores, including on the issuing core. Keep native waits scoped to their own engines.

The submitting warp may leave after its decision. Preserve the [final-warp drain](../rtl_specs/top/openbpu4_cmd_router.md#drain-control) through all local work. A normal CTA clear cannot discard an outstanding tile. Launch progress survives CTA clear. On a [fault](supported_instructions.md#faults-and-restart), suppress new commitments, keep external obligations live through drain and discard partial results.
