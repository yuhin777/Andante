# SM120 MXFP4 streaming indexer

One asynchronous indexer per SM scores a tile of adjacent queries against a shared history. It keeps the best logical IDs on chip until the tile is complete. Native warps can run BF16 K16 or FP8 K32 attention on an earlier tile. Software owns cache preparation, causal bounds and the meaning of an ID. [Submission and completion](programming-model.md) · [Five cached-prefill workloads](../workloads.md#cached-prefill)

The design fixes **128 KiB of private SRAM per SM**, a dedicated array delivering up to 2,048 MACs per clock and a single ordered FP32 reduction. Every row uses the same sequence of 768-entry rank buffers after an initial stagger. This gives the selector a data-independent service schedule. The principal cost is reading and merging scores even when very few could improve the result.

```mermaid
flowchart TB
    MEM["Device memory and shared L2"] --> DMA["Tagged DMA with reply backpressure"]
    DMA --> IN["48 KiB input SRAM"]
    IN --> Q["Query pairs and metadata"]
    IN --> K["Two stationary 16-key groups"]
    Q --> DOT["16 columns of two dependent K64 operations"]
    K --> DOT
    DOT --> RED["Ordered FP32 weighted ReLU"]
    RED --> PACER["16 scores per row slot"]
    PACER --> SEL["80 KiB selector SRAM"]
    SEL <--> MERGE["Radix threshold and stable compaction"]
    SEL --> WR["Ascending IDs and atomic completion"]
    WR --> CTA["Native attention on any SM"]
```

## Hardware organization and storage

An SM owns one scan at a time. One frame scores one group of 16 keys for `R` rows of `H` heads each. The frame has `F = RH` SM clocks. A row slot lasts `H` clocks, including masked lanes and padded rows. The budget `k` determines `R`. The index dimension is always 128.

| Profile | H | k | R | F | Resident queries | Key slots d | Selector used | Key B/clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM | 32 | 512 | 8 | 256 | 18 KiB | 26 | 59 KiB | 4.25 |
| ERNIE | 64 | 2,048 | 4 | 256 | 18 KiB | 26 | 79 KiB | 4.25 |
| Kimi and Mistral | 32 | 2,048 | 4 | 128 | 9 KiB | 34 | 79 KiB | 8.50 |
| DeepSeek CSA | 64 | 512 | 8 | 512 | 36 KiB | 10 | 59 KiB | 2.125 |

Each SRAM has a single logical 128 B port across two power-of-two macros. Input uses 32 + 16 KiB with 32 B write enables. Selection uses 64 + 16 KiB with 64 B write enables. A port accepts one read or write per edge. A read issued at edge `e` returns at `e+1`. A write or release on `e` permits a dependent access or reuse on `e+1`. A consumer and an overwriting register write on the same edge sample the old value unless a bypass is specified. All timing below is a design target conditional on these ports, pipeline latencies and service rules.

## Input DMA, resident queries and key ring

The [device layout](programming-model.md#prepared-inputs) maps directly into the query region. Each 16-head block occupies nine lines, eight for values and one for scales and weights. Allocate `9F/16` lines, including unused rows. Use the remaining whole nine-line slots for a circular key ring. One slot reserves 1,152 B for 34 sectors of 32 B each. The unused 64 B are never consumed.

### Request and return ownership

1. Load the live queries, scales and weights once and finish their SRAM writes. For `G = ceil(max V / 16) = 0` skip all operand reads. Otherwise expand groups in increasing logical order. For mapped keys prefetch consecutive blocks of 16 map entries in two 64 B registers. A map register is reusable after its last address is captured. Keep only one base and a sector cursor while expanding a group.
2. Reserve slot `g mod d` before issuing any sector of group `g`. Clear its 34-bit receipt mask. Multiple groups can be in flight. Require a destination and backend credit for each accepted request. Tag replies by scan, destination, group and sector or equivalent unique live state. Hold an offered request stable until acceptance or an explicit abort withdrawal. An acceptance on the abort edge transfers ownership and must drain. A retry cannot advance the cursor twice.
3. A 128 B FIFO accepts four tagged 32 B data replies. Serve these writes on every unreserved edge when nonempty. Map replies use their reserved register halves. When the destination cannot accept a reply, the backend must retain it. Retire each credit exactly once at the matching reply handoff or terminal error. A stale or duplicate reply can neither return credit nor change a live slot. Track transactions buffered locally through their final write or discard.
4. A sector counts as received only on its masked SRAM write. Drain replies independently of new issue, map fetches and CTA polling. The memory system must provide fair service and permit outstanding responses to drain under backpressure. On error follow the [abort protocol](programming-model.md#faults-and-abort).

### Frame admission and reuse

Prime up to `min(d,G)` slots. For a prospective frame beginning on edge `B`, test the next group's complete mask at `B−32` using state through `B−33`. If incomplete, insert an idle frame and retry the same group at the next boundary, `F` cycles later. Keep draining DMA and all earlier reservations. Never compress missed row slots into a later frame.

For a 16-head block starting at dot issue `t`, read metadata at `t−3` and value pair `j = 0..7` at `t+2j−2`. Capture each response one edge later. The block takes nine of 16 port edges. Reserve its slots even for masked rows. Ring staging for an admitted frame uses the nine non-query offsets below, relative to `B−32`.

```text
1, 3, 5, 7, 9, 11, 15, 17, 19
```

The ninth read returns at `B−12`. After capture in key latch `g mod 2`, the ring slot is free for `g+d` on `B−11`. With five-cycle K64 stages the last high-half use by group `g−2` is at most `B−F+4`, before staging starts. Release a latch after its final high-half read. Advances of the group number, row tags, masks and rank destinations all follow admitted frames.

At full service the input port demand per frame is `9F/16 + 9 + 34`, or 115/128, 187/256 and 331/512. After the query reads and staging, the port has `7F/16 − 9` potential sector-write edges for 34 sectors. These totals bound average utilization. In 16 cycles with nine query reads, 16 offered sectors can leave nine unwritten, five beyond the FIFO. Upstream retention is essential.

Full rate requires every group to meet the mask deadline above, including any map lookup, translation, issue, return and write delay. For a mean issue-to-handoff latency of `L` cycles, at least `ceil(34L/F)` sector credits per SM are necessary at full rate. At `F=128` and `L=1,024` this is 272. A deep ring alone supplies no such credits. The useful key rate `1,088/F` excludes map traffic, setup, output and competition with attention.

## Tandem FP4 dot and ordered epilogue

Each of 16 stationary keys owns a low and a high K64 stage. Each stage handles two blocks of 32 products. The array accepts one broadcast query head per cycle, for `16 × 128 = 2,048` MXFP4 MACs. It has private issue, operands and results. Native FP4 K64 work must serialize on this SM. The native K16 and K32 paths retain their scheduler, register and shared-memory service. Both clients still share translation, L2, fabric, DRAM and power.

### Dot and weight timing

For each key and head, use one result element of two dependent native SM120 `mma.sync.aligned.m16n8k64` MXFP4 operations as the numerical reference. The dedicated array computes 16 such dots per clock using E2M1 values, UE8M0 block scales and FP32 accumulators. The low stage covers dimensions 0–63 with C = +0. Feed its FP32 result directly to the high stage for dimensions 64–127. **Match the native low and final bits** under the [K64 fragment and feedback contract](rtx5090.md#k64-grants-and-accumulation). Reassociating the dot or assuming a correctly rounded exact sum for each half can change a cutoff.

Test cancellation with unit query values at dimensions 0, 32, 64 and 96, unit query scales, key values `1, 1.5, −1, 0` there and key scales `1, 2⁻²⁴, 1, 1`. Set all other dimensions to zero. Give this head unit weight and set the other head weights to zero. Use the test key at ID 0. Add k zero-score keys at IDs 1 through k. Compare both stages and the resulting cutoff against native execution.

Each K64 stage has target latency five. Delay the high query half and its two scales by five cycles (170 B). Select low and high key-latch parity independently five clocks apart. A frame switch can have two groups live in the array. Each of the two key latches holds 1,088 B.

Keep one 128 B query pair and two alternating 128 B metadata registers. Each pair broadcasts the odd head and then the even head. The metadata register is ready before the first beat of its block. The last corresponding dot reaches the epilogue at `t+25`. Replacing that metadata bank at `t+30` leaves four intervening edges.

### Reduction and pacing

For one key let `z[x] = max(dot[x], 0)`. For `h = 0..H/8−1` and `l = 0..3` use `x = 8h+2l`. Start each lane at +0 and apply the [FlashInfer reduction order](https://github.com/flashinfer-ai/flashinfer/blob/785218e74a1e70f9a32014d720b5fbac735ee46f/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2990-L3015).

```text
odd     = mul_rn(z[x+1], w[x+1])
pair    = fma_rn(z[x], w[x], odd)
lane[l] = add_rn(lane[l], pair)
score   = add_rn(add_rn(lane[0], lane[1]), add_rn(lane[2], lane[3]))
```

The epilogue rounds each indicated operation to binary32, nearest with ties to even, preserving subnormals. It uses 16 ReLUs, eight multipliers, eight FMAs and eight adders. Target latency is four clocks for each arithmetic unit. At the odd dot result, multiply keys 0–7, then 8–15 one cycle later. Hold the upper eight odd dots for that cycle. Align the 16 even dots and their scalar weight with the two FMA issues four and five cycles after the odd result. Two alternating even-dot and weight entries suffice with read-old behavior. Lane updates recur every eight clocks.

On the first group of eight heads, initialize the lanes directly from each pair, normalizing a signed zero as `+0 + pair` would. Reuse the eight adders for the previous row. Let `v` be the edge of the first such initialization. The two offsets below correspond to low and high groups of eight keys.

| Edges relative to v | Previous row operation | Dependency |
| --- | --- | --- |
| 0, 1 | Issue `s01 = lane[0] + lane[1]` | Read old lanes before initialization |
| 2, 3 | Issue `s23 = lane[2] + lane[3]` | Forward the last lane 3 update |
| 6, 7 | Issue `s01 + s23` | Hold s01 and forward s23 |
| 10, 11 | Capture low and high scores | One 16-score pacer |

Supply the same finalization slots when the next row is padded, a frame stalls or the scan ends. On eligible lanes check for nonfinite dots **before** ReLU and nonfinite scores before ranking. Reserved scale `0xff` must propagate NaN even with a zero multiplier. Nonfinite weights and nonfinite arithmetic must propagate to a check. Mask numeric faults by row and logical ID throughout.

Starting at `v+11`, emit key positions 0 through 15 at intervals of `H/16` clocks. The last position leaves at `v+41` or `v+71`, before the next low scores arrive at `v+H+10`. Suppress invalid positions without advancing any later slot. Canonicalize either score zero to +0. For a finite FP32 bit pattern, flip the sign bit for nonnegative values and complement every bit for negative values. Larger unsigned ranks win.

## Exact Top-K with flat SRAM

### Layout and run ownership

The selector has 640 lines. Each winner row owns `k/32` rank lines and `k/32` ID lines. Place these tables first, followed by `R+1` runs of 24 rank lines each. The selector uses `8Rk + 4(R+1) × 768` bytes. The largest layout uses 632 lines. Each run has a logical base and a valid count. Its ID at offset `i` is `base+i`. Only the winner table stores explicit 32-bit IDs.

One 16-rank register collects a row slot. On the edge after position 15, write its 64 B half-line if it contains any valid ranks. Preserve the other half. The first `min(k,V[r])` candidates of each row go directly to winners in ascending ID order. Generate their ID half-line on the following edge from the saved base. No later slot overlaps this second write. Short, exact-budget and empty rows need no merge. Mask partial lines by valid count on every read.

Subsequent scores enter the row's current run in scan order. The first length after k is `768 − r × (768/R)`. All subsequent runs have capacity 768. A row never skips an eligible score.

| R | First lengths for rows 0 through R−1 | Full-run period | Minimum regular close gap |
| ---: | --- | ---: | ---: |
| 4 | 768, 576, 384, 192 | 192H | 47H |
| 8 | 768, 672, 576, 480, 384, 288, 192, 96 | 384H | 47H |

A **regular close** is the last rank write of a full run with more eligible IDs in that row. On this edge, seal its base and count and swap in the sole spare. The sealed run is readable on the next edge. A **final close** retains its run even if exactly full. At end of input, finish any regular merge and then merge nonempty finals in row order. A run retiring on `e` becomes reusable on `e+1`.

A regular close after `c` post-k candidates is in slot `(c/16−1)R+r` relative to the first post-k frame. Consecutive regular closes visit rows in descending order, 47 row slots apart, with `47+R` slots across the wrap. Truncating a prefix deletes regular closes. Bubbles only increase the separation. The earliest regular close follows the final possible seed rank slot by 48 row slots.

### Radix threshold and stable compaction

The scheduler grants the paced half-line write first. A merge advances one **active edge** on each other clock. A priority write freezes all merge stages, including counters, packing and the walk. Capture a pending synchronous read once in its response register even during a freeze. Consume it once on resume. The following indices count active edges starting at zero.

For a run with `b` valid ranks, set `N = (k/32) + ceil(b/32)`. Read old winners followed by the run. Find the kth largest rank in eight passes of four bits, most significant first. Initialize `need = k`. In each pass include only valid ranks matching the chosen higher digits.

- Issue one 32-rank line on each of the first N edges. Decode its selected digit into 16 bin counts. Pipeline the reduction and accept one line per active edge, including repeated hits on a single bin. The sixteen 12-bit histogram counters each cover all 2,816 possible candidates.
- Reserve eight edges after the last read for return, reduction and the last counter update to become visible. Walk bins 15 down to 0 in 16 edges, clearing every visited bin. While seeking, subtract each bin smaller than `need`. At the first bin covering `need`, latch its digit, residual need and count. Freeze the choice for the rest of the walk. The next pass sees the updated prefix and cleared counters.
- After the last walk the prefix is the exact threshold. Skip the first `last_count − need` ties and retain all subsequent ties and every strictly better rank. Ascending input IDs give larger IDs priority at the cutoff. Stable packing preserves ascending order. A candidate discarded in an earlier merge already had at least k better candidates in that prefix.

Use a six-edge period per 32-source line for the in-place pass. Read each rank line and either read the old ID line or generate the incoming IDs. On phase 2, forward the returning ID line directly to beat 0 while latching it for later beats. If a priority write delayed phase 2, beat 0 takes the saved response. Hold both lines through beat 3. Each beat carries its valid mask. Compute tie skips and output offsets in stream order, forwarding the remaining skip count and packed length between beats.

| Phase | Source and pipeline | Selector port |
| --- | --- | --- |
| 0, 1 | Fetch next rank and ID, or generate the ID | Read on 0 and, for old winners, 1 |
| 2, 3 | Issue beats 0 and 1 | Write a completed output rank line on 2 and its ID line on 3, if present |
| 4, 5 | Issue beats 2 and 3 | Idle |

Append survivors **eight active edges after issue**. The four appends land at phases 4, 5, 0, 1. At most 31 residual pairs plus 32 new pairs occupy a 64-pair register ring. Bank it by packed position modulo eight. Each beat writes at most once per bank. A completed line drains in phases 2 and 3 before the next append. Never write a destination until both fields of its old source line have been captured. Stability gives `output index ≤ source index`, and the pipeline delay enforces the edge ordering. After N periods issue no further reads. The last append is at `6N+7`, the last possible ID write at `6N+9`. Allow `6N+20` edges for compaction including drain and eight more per merge for dispatch, initialization and retirement. Exactly k pairs remain.

### Selector service bound

| k | Maximum N | Active edges A per merge | Finish after a close at H=32 / 64 | Post-ingress bound |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 88 | 1,452 | +1,498 / +1,475 | 7,260 |
| 512 | 40 | 780 | +805 / +792 | 7,020 |

Here `A = 8(N+24) + 6N + 20 + 8`. After a regular close on `e`, at most one rank write occurs every H clocks. No seed ID writes remain. Finishing A active edges takes at most `A + floor((A−1)/(H−1))` clocks after e. The tight case frees the spare at `e+1,499` before the earliest next close at `e+1,504`. Do not start a frame unless its future selector accesses are reserved. In particular, an implementation that needs extra active edges must throttle admission before it risks a second regular close without a spare. The bound requires the stated pipeline and port timing.

After the last ingress write, at most one regular merge and R finals remain. Allow `(R+1)A` clocks before export. The bound excludes the dot and pacer tail before that write, export stalls, memory visibility and completion. Stream only valid winner lines through the now free 128 B DMA buffer and generate padding locally as specified in [output publication](programming-model.md#output-and-completion).

### Why 768 entries

The run length must fit the memory budget and leave time for a serial bin walk and an eight-lane packer. With `R=4` and `k=2,048`, the four winner rows occupy 64 KiB, leaving 16 KiB for five runs. A 1,024-entry run would require 20 KiB. At 640 entries the minimum gap falls to 39 row slots, leaving `39 × 31 = 1,209` active edges at H=32 for a merge needing 1,396. The 768-entry run fits both budgets and keeps every regular boundary 32-aligned in both modes.

## Physical validation

The SRAM figure covers the four macros. The following local payloads add 4,490 B at the specified pipeline depths, before implementation overhead.

| Local payload | Bytes | Components |
| --- | ---: | --- |
| Keys | 2,176 | Two 1,088 B latches |
| Queries | 554 | 128 B pair, two 128 B metadata blocks, 170 B high-half delay |
| Epilogue | 552 | 32 B odd dots, 128 B even dots, 8 B even weights, 256 B lanes, 64 B s01, 64 B pacer |
| Selector | 856 | 64 B ingress, 24 B histogram, 256 B source pair, 512 B packed ring |
| DMA and command | 352 | Two 64 B map buffers, 128 B reply or export FIFO, 96 B descriptor |

Budget receipt masks (up to 34 × 34 bits), tags, credits, arithmetic and histogram pipelines, pending responses and control separately. The packed ring excludes all eight in-flight compaction stages. Check the 544-bit query distribution, key bank selection, FP32 bypasses, histogram updates, compaction feedback and SRAM write enables with the target macros. The [GB202 density reference](analysis.md#gb202-area-reference) is only a gross storage proxy.

Before claiming throughput, verify the service deadlines with concurrent native attention, including cold starts, map fetches, skew, late returns and aborts. Measure selector activity for low-survival streams. The [RTX 5090 CSA simulator](rtx5090.md) retains its own wave schedule and storage geometry.
