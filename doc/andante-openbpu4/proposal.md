# Andante-OpenBPU4 architecture

[Status](README.md#what-runs-today) · [Tile submission](supported_instructions.md) · [Service conditions](analysis.md) · [Verification](verification.md)

Add one private SRAM-CIM indexer beside each [Blackwell-style OpenBPU4 core](../openbpu4/proposal.md). Its input is an eight-row tile of prepared queries, signed weights and exclusive causal bounds. Its output is a slice of the request's ordered ID array. Software owns model-specific packing, page tables, windows, sinks and attention. All five workloads use the same submission command.

```mermaid
flowchart TB
    W["RV64 warp"] -->|"Fenced descriptor in SMEM"| C["Tile controller"]
    C --> F["Four read tags per core"]
    L["Shared L2 and DDR"] -->|"64 B replies"| F
    F -->|"Program once"| Q["Q SRAM-CIM and metadata"]
    F --> R["Four key slots"]
    R -->|"One key for eight rows"| Q
    Q -->|"Signed partials and activity"| D["Two K64 steps and ordered reduction"]
    D -->|"One ranked ID at a time"| S["Candidate SRAM-CIM"]
    S -->|"Stop after this group, then resume"| C
    S -->|"16 IDs per line"| O["ID writer"]
    O -->|"Write through L2"| L
    L -->|"All write responses"| T["Retire tile"]
    T --> J["One successful request join"]
    J --> A["Native mapping and attention"]
    L -->|"IDs and KV via DXA or LSU"| A
```

## What changes at the core boundary

| Boundary | OpenBPU4 integration |
| --- | --- |
| Native execution | Keep the eight-lane warps, P=4 or 2 paired K16/K64 units, SIMT FPU, TMEM windows, MMA commits, DXA and 16 local barriers. The indexer never issues a native dot, consumes a D credit or writes a phase. |
| Submission | Extend the [router](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#router-types) with a nonblocking tile admission decision. Read SMEM row 511 once. The scan uses private arrays for operands and selection, and DDR for results. |
| Scoring and selection | Use the [SM120 query array](../andante-sm120/datapath.md) and [candidate array](../andante-sm120/sram-cim.md) at their full logical width on both clusters. P sets native throughput only. |
| Memory | Retain four tagged reads per core, repack the SM120 sectors into 64 B lines and add a write client to the [shared L2](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering). All clients compete for the same SRAM port, 16 MSHRs, 16 write slots and DDR link. |
| Completion | A writer releases its engine after its own data retire. A [successful cluster launch](supported_instructions.md#request-completion) publishes all tiles together. CTA-local barriers have no cross-core visibility. |

The [revision 1 indexer](rtl_specs/openbpu4_idx_top.md#module-index) is a separate build. Its K64 mux, two key slots, scalar winner store, SMEM exporter and phase lock are outside this design. The target pays for independent arithmetic and private memory. Schedule native preparation or K16 attention alongside a scan. As in SM120, keep native K64 work off that core during the scan. This is a software schedule, with no mux between the two scorers.

## Programming Q and streaming K

After [admission](supported_instructions.md#admission), program only real rows with `V[r] > 0`. Use the [OpenBPU4 half planes](../openbpu4/sparse-attention.md#prepared-index-data) for both readers. A block has 16 value lines and a scale line. Q adds one weight line. For query row r and 16-head block b, line `8z+p` carries half z of two heads. Map lane i of that pair as follows.

```text
h = 16b + 2p + i       p = 0..7, i = 0..1, z = 0..1
column = 2r + i        address = 8b + p
slices = 2z, 2z+1      each holds 32 E2M1 nibbles
```

A programming edge writes two slices in each of two columns. Lines 16 and 17 carry four scale bytes and one binary32 weight per head. Use one metadata bank per column. Capture a metadata line on its reply handshake in a 64 B latch. Write one head pair per clock for eight clocks. Block further Q replies during unpacking and retain the tag until the last pair commits. Charge the exposed stalls. Finish all required writes before computing. H32 uses addresses 0..15 and H64 uses 0..31. Initialize every live location on reuse.

1. Scan `G = ceil(max(V)/16)` contiguous key blocks in increasing order. Reserve slot `g mod 4` for group g before its first request. Each slot is a separate single-port 17 × 64 B memory with a receipt mask. It may fill while another serves the scorer.
2. Reserve a free tag and a unique destination before offering each Q or K read. Keep a stalled offer stable. Use the returned tag to find the reserved tile, block and line. Mark the destination complete and release the tag only on the last internal write. Reuse it from the following edge. Keep accepting replies to reserved slots during selection. Assert one reply per accepted request and no free-tag or duplicate writes. A tag alone cannot distinguish a late duplicate after reuse. Correctness relies on [exactly-once L2 delivery](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#run-control) and drain before restart.
3. Launch a ready group no earlier than the edge after its last receipt. For key t within the block, read lines `floor(t/2)`, `8+floor(t/2)` and 16 on three successive edges. Select half `t mod 2` of each value line and scale word t. Capture the last one-cycle response on the fourth edge. Hold these 68 bytes throughout the head sweep.
4. Release the slot when key 15's last pair enters the array. A release at e permits a new reservation at e+1. An absent next group inserts a bubble. Pending arithmetic continues to drain. Prefetch never commits a group to execution.

For each issued key, mask every absent row and every `16g+t >= V[r]` before checking numeric inputs or generating candidates. Padded positions still occupy their scheduled time. All fetched bytes require a legal mapping. An entirely empty tile skips operand traffic and still writes padding.

## Scoring

On beat p, broadcast the held key to heads `2p` and `2p+1` of all eight rows for `p = 0..H/2−1`. The 64 resident slices form 2,048 signed products locally. Each slice returns two signed 13-bit sums of 16 terms in quarter units and one activity bit. A nonzero product sets activity even if the sum cancels. Raw Q vectors stay inside the array.

Follow the [SM120 alignment and feedback rules](../andante-sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue). Form both halves' partials together. Align the low four partials with +0, truncate each alignment separately and convert the sum to FP32 toward zero. Carry the upper partials, scales and activity to the high step and use the low FP32 result as C. Check both boundaries against the [arithmetic witnesses](verification.md#arithmetic).

Each row has an odd-head multiplier, an even-head FMA, an adder and four interleaved FP32 accumulators. Use the [same ordered reduction and rank transform](../openbpu4/sparse-attention.md#bit-and-list-contract) as native software. Serialize each vector in row order with its original 19-bit logical ID. Preserve row, key, masking and error metadata through every stage. The [latency assumptions](analysis.md#score-production) determine how many keys can still be in flight.

## Exact Top-k and group stops

The [candidate SRAM-CIM](../andante-sm120/sram-cim.md#append-and-stop) has 2,560 addresses per row. Each record holds a 32-bit unsigned rank and a 19-bit ID. Limit occupancy to k+512 for either budget. Append the first k eligible candidates and save their minimum rank. Thereafter reject only ranks strictly below the saved cutoff. Every rejected candidate already has k better predecessors. A later equal rank wins a tie by ID.

1. Appending record k+480 raises a registered stop. Sample it before the first load edge of every 16-key group, including after refill delays. A stop raised on that edge permits that group to finish. Never reserve a second launch ahead of the check.
2. Drain all issued scores without blocking any candidate. With more keys left, accept a pause and inspect all eight rows. Merge each row whose drained count N is at least k+480. Leave shorter rows and their cutoffs intact. Only resume after all required merges finish. After the final group, accept end directly and merge every row with N greater than k. A candidate takes priority over end, then pause.
3. Use one record port and merge one row at a time. For each rank bit from 31 to 0, partition groups of 32 live lanes in memory, count the high branch locally and sum the six-bit counts. Reuse two 80 × 32-bit masks across rows. Seed the first pass from the occupied prefix, mask the last group and read the selected old mask before overwriting both branches.
4. Start with `need=k` and `skip=N−k`. If `ones >= need`, choose high and set `skip=ones−need`. Otherwise choose low and subtract `ones` from need. The chosen prefix always contains `need + skip` candidates. After 32 decisions skip counts the earliest equal ranks to discard. Fetch each record, then conditionally copy it in place on the next edge. Keep greater ranks and the remaining equals. The destination never passes the source, so the k survivors stay in ascending ID order. Save the new cutoff.

The selector emits k signed words per real row, padding with −1. Consume padded rows internally. Hold an offered word through stalls. The final transfer releases the record port. The [writer](supported_instructions.md#writer-retirement) still owns the tile until all stores are visible.

## Drain and failure

Sample ready and valid before each rising edge. A blocked operation retains its payload and ownership. An accepted operation advances once. Keep reply capture, score drain, selection and writeback runnable across a native pause. Include held submissions and outstanding writers in memory quiescence for AMOs. Invalidate global LR reservations on accepted indexer stores, including on the issuing core. Keep native waits scoped to their existing engines.

The submitting warp may leave after its decision. Preserve the [OpenBPU4 final-warp drain](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control) through all local work. A normal CTA clear cannot discard an outstanding tile. Launch progress survives CTA clear. On a [fault](supported_instructions.md#faults-and-restart), suppress new commitments, keep external obligations live through drain and discard partial results.
