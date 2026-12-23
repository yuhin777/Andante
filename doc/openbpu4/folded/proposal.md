# Andante-OpenBPU4 architecture

[Status](README.md#what-runs-today) · [Tile submission](supported_instructions.md) · [Service conditions](analysis.md) · [Verification](verification.md)

Each [OpenBPU4 core](../proposal.md) has a **Digital SRAM-CIM FP4 Scorer** and a **Digital SRAM-CIM Top-K Selector**. Here Digital SRAM-CIM includes bank-local digital near-memory computing. The SRAM arrays store and return complete words. Digital logic at each bank output computes partial sums or branch masks. Cross-bank reduction and control sit outside the banks. This boundary specifies logical ownership, with no arithmetic in bitcells or on bitlines and no assumption about final placement.

Two adjacent query rows share each 16-key block. They have signed weights, independent causal bounds and separate candidate lists. The FP32 reducer forwards a rank and logical ID for each live row and key. Software handles packing, page tables, windows, sinks and attention.

```mermaid
flowchart TB
    W["RV64 warp"] -->|"Fenced descriptor in SMEM"| C["One active tile"]
    C --> F["One outstanding line read"]
    L["Shared L2 · one synchronous Tag lookup per admission"] -->|"64 B replies"| F
    F --> R["Two alternating key slots"]
    subgraph SC["Digital SRAM-CIM FP4 Scorer"]
      Q["4 Scoring SRAM-CIM Banks · Q and local D32 products"]
      Q -->|"Low pair reads Q at E"| D["Shared low K64"]
      Q -->|"High pair reads Q at E+5"| H["Shared high K64"]
      D -->|"Scan feedback at E+6"| H
    end
    F -->|"Program Q"| Q
    R -->|"Retained K"| Q
    N["Native FP4 operands"] -->|"Native mode"| Q
    D -->|"Native row 0"| O1["Native D assembly"]
    H -->|"Native row 1"| O1
    H -->|"Scan"| M["Ordered FP32 MUL, FMA and ADD"]
    subgraph TK["Digital SRAM-CIM Top-K Selector"]
      B["8 Top-K SRAM-CIM Banks · records and local rank tests"]
      B -->|"High and low masks"| P["Shared popcount and cutoff"]
      P -->|"Branch choice and stable compaction"| B
    end
    M -->|"Rank and ID"| B
    P -->|"Group boundary"| C
    B -->|"Ordered IDs"| O["ID writer"]
    O -->|"16 IDs per line"| L
    L -->|"All write responses"| T["Retire tile"]
    T --> J["One successful request join"]
    J --> A["Native mapping and attention"]
    L -->|"IDs and KV via TMA or LSU"| A
```

## What changes at the core boundary

Use the [two-core configuration](experiments.md#common-build) with two paired K16/K64 units per core. Keep eight-lane warps, SIMT FPU, TMEM, MMA commits, TMA and 16 local barriers. At `ENABLE_FOLD=1` and `DOT_P=2`, both native FP4 lanes use the [shared units](../../../openbpu4/rtl/folded/openbpu4_cim_k64.sv) inside the scorer. Other profiles retain the original native leaves. Native mode uses two independent rows of A, a common B, per-block scales and two C words. Keep the tag in the native dot array. A beat accepted at T returns both FP32 words at T+5.

On group launch G, a final native beat may issue. The selector reserves the inputs from G+1 through the last rank slot D. The earliest live low S0 capture is at G+3. The native result at G+5 uses already registered operands. The first scan low result at G+8 supplies high S0 on that edge. Masked slots can delay the first live capture without changing the reservation. On D+1 a stalled native beat can issue even if that edge launches another group. Only native accepts allocate D credits and shift valid tags into the assembler. Scanning uses no phase slot. Native K16 and K32 traffic can overlap scoring. An older blocked native K64 command can delay later commands in the same issue queue.

Extend the [router](../rtl_specs/top/openbpu4_cmd_router.md#router-types) for a nonblocking [two-row operation](supported_instructions.md#descriptor) through SMEM row 511. Share one [L2 request position](../rtl_specs/cache/openbpu4_l2_cache.md#admission-and-synchronous-lookup) between input reads and ID stores per core. Inputs drain before export. TMA, L1D and Indexer traffic share one arbiter, the 512 × 196-bit synchronous Tag SRAM, four data ways, 16 MSHRs, 16 write IDs and the DDR link. The arbiter selects one request before the Tag read. The controller saves its identity and resolves it no earlier than the following edge. A stalled lookup can delay either engine.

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
3. For pair a, retain keys 2a and 2a+1 through two phases, one per row. Let B be its first Q issue for row zero. Request scale line 16 at B−2, low line a at B−1 and high line 8+a at B+4. Capture each response one clock later. The first pair has B=G+2. Later pairs fetch scales and low data during the final two issues of the previous row one. Keep the outgoing high scales until capturing high K at B+5.
4. The final old issue at B−1 still uses the old scales. Its low and high S0 edges at B and B+5 consume the old K registers on the same edges as replacement. The Q read at B uses an independent SRAM port. No K slot performs a read and a write on one edge. Release the slot when the last high K is captured, even if masked. Refill can begin the next edge. Both phases finish with retained data. Prefetch never authorizes execution.

Mask every absent row and every `16g+t >= V[r]` **before** checking numerical values or generating candidates. Reserve their scheduled time even if their reads and arithmetic are gated. Every fetched byte still needs a legal mapping. An entirely empty tile skips Q and K and exports padding.

## Digital SRAM-CIM FP4 Scorer

Each [Scoring SRAM-CIM Bank](../../../openbpu4/rtl/folded/openbpu4_cim_d32.sv) owns one Q array, two retained K words and its D32 product and reduction logic. Two banks feed each [K64 lane](../../../openbpu4/rtl/folded/openbpu4_cim_k64.sv). In scan mode the low and high lanes cascade to sustain one D128 dot per issue clock. In native mode the same banks use the incoming MMA operands and the two lanes return independent FP32 results.

Launch a 16-key group only when its K slot is complete, the previous group has drained, and the selector can dedicate its port and 16 free records per row to this group. After two setup edges, a group issues 16 consecutive phases. Phase 2a+r scores row r against pair a in 2H dot issues. Begin the next phase immediately after the last issue while older arithmetic continues. Carry the row, key ID, pair, live bit and faults with the data. Never infer the owner from the current issue counter.

### One D128 issue

Each [D32 slice](../../../openbpu4/rtl/folded/openbpu4_cim_d32.sv) places digital arithmetic beside a synchronous 128 × 128-bit single-port Q array. It selects the retained Q and K or the native operands before the same 32 E2M1 multipliers. A single read supplies two adjacent issues for the same head. Read on the first edge if either key is live. A causal prefix makes this equivalent to testing the even key, which can occupy the second slot. Each Q bank and the metadata bank therefore read `H × sum(ceil(V[r]/2))` words per tile. Each group reads 24 local K lines. L2 traffic is unchanged.

| Sample edge | Action for one live issue |
| --- | --- |
| E | On the first slot read low Q and metadata. On the second slot reuse them. Delay the high read enable and address by five clocks. |
| E+1 | Low S0 captures eight signed sums of four products per bank, block activity, scale sums and C=+0. |
| E+2 | S1 forms two D16 magnitudes and signs per bank. Select the largest active exponent in parallel. |
| E+3 to E+5 | S2 aligns the four terms and C, S3 reduces them to 48 bits and S4 registers packed FP32. Read high Q at E+5 only for the first slot. |
| E+6 | High S0 uses the registered low FP32 word as C. |
| E+11 | High FP32 becomes available. Delay it nine clocks for the existing reducer. |
| E+12 and E+20 | Check the delayed low exception bit and then the high result. Launch the weighted operation at E+20. |

In half units the largest absolute input is 12. The maximum product, four-product sum and D16 sum are 144, 576 and 2304 in quarter units. The signed 9-, 11- and 13-bit representations are exact. Both signs of zero are inactive. Any nonzero product sets the D32 activity bit before cancellation. The scorer forms the UE8M0 exponent for each slice separately. Its existing live tag qualifies both D16 values and activity, so clearing ownership also discards in-flight reductions.

Both lanes accept one operation per clock. The delayed high read avoids buffering four wide partials and their alignment exponents. Follow the [SM120 arithmetic](../../sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) for the zero-C exponent, separate truncation of each partial and conversion toward zero. Check both boundaries, including the [cancellation and scale-zero witnesses](verification.md#arithmetic).

### Eight heads per row

Process eight heads of one row against both keys in a 16-edge batch. Visit the four odd heads first, then the matching even heads in the same order. Alternate the key order on adjacent lanes to hold the selected K across head boundaries. For batch j, lane l and key parity p use these offsets from the phase start.

```text
j = 0..H/8−1      l = 0..3      p = 0..1
u = 4*j + l       x = 2*l + (p XOR (l mod 2))
odd  head 2u+1    issue at 16*j + x
even head 2u      issue at 16*j + 8 + x
```

Apply ReLU after checking each live dot. Shift the signed weight once per pair of issues, on offsets 1, 3, …, 19 from the first issue. The last register serves both operations at offsets 20 and 21. With the [eight-clock dependency spacing](analysis.md#one-phase), the odd product is ready when the even dot reaches the same MUL/FMA pipeline. The separate ADD pipeline updates lane l while the next batch starts. Preserve binary32 round-to-nearest-even, subnormals and the [native per-lane order](../sparse-attention.md#bit-and-list-contract). Use +0 as the incoming sum on the first update of each lane in each phase.

Compute `(lane0+lane1)+(lane2+lane3)` in unused ADD slots. Use the registered ADD output as the right sibling. Save both sums in retired lanes 0 and 2, keeping 32 bytes across both key parities. Read the old lane 0 on the edge that installs its replacement. The first lane update of a phase always takes +0. Return even then odd key for the same row, in ascending ID order within each row. Normalize signed zeros before ranking. No mid-group stall is permitted. A masked slot completes locally without a candidate. The selector accepts each live rank on its scheduled edge, including consecutive appends to one row. A fatal error cancels local valids and enters [failed drain](supported_instructions.md#faults-and-restart).

## Digital SRAM-CIM Top-K Selector

The [Top-K SRAM-CIM Bank](../../../openbpu4/rtl/folded/openbpu4_cim_topk_bank.sv) contains one synchronous 640 × 51-bit 1RW SRAM and digital logic that tests one rank bit and produces two branch bits. Each record packs the unsigned rank in bits 50–19 and the ID in bits 18–0. The [selector](../../../openbpu4/rtl/folded/openbpu4_fold_select.sv) instantiates eight banks per core. It owns the shared mask SRAM, popcount, cutoff, row scheduling, copy cursors and export handshake.

```mermaid
flowchart TB
    subgraph Lane["Top-K SRAM-CIM Bank · one of eight"]
      S["640 × 51-bit 1RW SRAM"] -->|"Synchronous read"| R["Held rank and ID"]
      R -->|"Rank"| B["Select bit 31 down to 0"]
      V["Occupied lane or previous branch mask"] --> G["Qualify high and low bits"]
      B --> G
    end
    subgraph Shared["Shared selector logic"]
      MS["320 × 16-bit mask SRAM · 1R1W"]
      PC["8-way popcount and 12-bit total"] --> D["Choose branch and update cutoff"]
      D -->|"Cutoff and tie count"| CP["Stable in-place compaction"]
    end
    A["Append or copy a full record"] --> S
    G -->|"Two bits per bank"| MS
    G -->|"Eight high bits"| PC
    MS -->|"Previous masks"| V
    D -->|"Selected branch"| V
    R -->|"Full record"| CP
    CP -->|"Kept record"| A
    R -->|"ID only on output"| W["Ordered ID writer"]
```

Record i in row r uses bank `i mod 8` and address `320*r + i//8`. Each row has 2,560 locations and uses at most k+512. Append and compaction write one complete record to one bank. A radix split reads all eight words, including unused lanes in the last group. Copy and live export read one complete word from the selected bank. The port is shared across these phases. During a scan group only append can use it.

### One radix split

| Edge | Bank-local work | Shared work |
| --- | --- | --- |
| e | Read one 51-bit record per bank. | Read both old masks at the same group index and register that index. |
| e+1 | Test the selected rank bit in the held word. On bit 31, qualify the lane by `8 × group + lane < N`. On later bits, use the saved mask for the chosen branch. Inactive lanes produce two zeros. | Store both eight-bit masks and register the high mask. The next group can read a different mask address on this edge. |
| e+2 | | Count the eight registered high bits into four bits. |
| e+3 | | Add that count to the 12-bit total. |
| Last issue +4 | | Decide the branch using the complete total. Start the next bit or copy on the following edge. |

Bank logic uses the existing SRAM output register. No extra pipeline stage or candidate copy is needed. The two query rows merge serially and reuse the same mask SRAM.

### Exact Top-k and group stops

1. Append the first k eligible candidates and save their minimum rank. Thereafter reject only strictly smaller ranks. Each reject already has k better predecessors. Larger IDs win ties, so later equal ranks must enter.
2. Drain both rows through the last scheduled slot of key 15, including masked slots. On the **next** edge check the updated counts. With more groups left, merge each row with `N > k+496` in row order. Leave the other row and its cutoff intact. At end, merge every row with `N > k` instead. Wait for all required merges before resuming. The [capacity proof](analysis.md#group-stops-and-merge-service) depends on this barrier.
3. For each bit from 31 down to 0, visit `ceil(N/8)` groups in order. The first bit ignores stale masks. For every later bit, read the selected old branch before replacing both masks. The eight banks share one popcount and make one decision per bit.
4. Start with `need=k` and `skip=N−k`. If `ones >= need`, choose high and set `skip=ones−need`. Otherwise choose low and subtract ones from need. After 32 decisions the chosen rank is the cutoff and skip counts the earliest equal ranks to discard. Read each record, then conditionally copy it in place on the next edge. Keep greater ranks and remaining equals. The destination never passes the source, so survivors stay in ascending ID order. Save the new cutoff and set N to k.

For example, with k=512 and equal ranks for IDs 0 through 512, the selector discards ID 0 and exports IDs 1 through 512 in ascending order.

Export k signed words per **real** row. Zero-extend live 19-bit IDs and pad with −1. Never store an absent row. A blocked output holds the selected bank’s read register and the word metadata. Padding and blocked cycles issue no candidate read. The [writer](supported_instructions.md#writer-retirement) owns the tile until all stores retire.

## Drain and failure

Sample ready and valid before each rising edge. A blocked operation retains its payload and ownership. An accepted operation advances once. During a native pause keep accepted tiles making progress through Q and K requests, replies, group launches, selection, export and write retirement. Blocking their remaining reads while waiting for memory quiescence would deadlock an AMO. Include held submissions and outstanding writers in memory quiescence for AMOs. Invalidate global LR reservations on accepted indexer stores, including on the issuing core. Keep native waits scoped to their own engines.

The submitting warp may leave after its decision. Preserve the [final-warp drain](../rtl_specs/top/openbpu4_cmd_router.md#drain-control) through all local work. A normal CTA clear cannot discard an outstanding tile. Launch progress survives CTA clear. On a [fault](supported_instructions.md#faults-and-restart), suppress new commitments, keep external obligations live through drain and discard partial results.
