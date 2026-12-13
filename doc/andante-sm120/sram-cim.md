# Exact Top-k in the candidate SRAM

The [Q array](datapath.md) computes dot products. A second [digital SRAM-CIM macro](../../experiments/level2-sm120/e07-design-space/sram-cim/record_cim.sv) stores candidates and performs the prefix filtering and counting for Top-k. The [controller](../../experiments/level2-sm120/e07-design-space/sram-cim/shortlist.sv) sees one six-bit count per group and chooses one bit of the cutoff per pass. During compaction the candidate pair stays in a local latch. Only final IDs are exported.

## Append and stop

One record holds a 32-bit unsigned rank and a 19-bit logical ID. Query row r owns addresses `2560r .. 2560r+2559`. The active capacity is k+512 for either k=512 or k=2,048. Use a 15-bit scalar address, a 12-bit count and a 32-bit cutoff per row.

1. Seed the first k eligible candidates in increasing ID order, tracking their minimum rank. A short row keeps all its records.
2. Discard later ranks strictly below the saved cutoff. Append an equal rank because its ID is larger. Hold the cutoff until the next merge.
3. An append to position k+511 seals the row. Pause the scorer for all queries. The accepted position has advanced. Preserve the next position and all in-flight work until the selector is ready again.
4. Select and compact this row in place, update its cutoff and resume. After the final candidate, accept end and visit all eight rows. Merge each residual range longer than k and export the IDs. Suppress stores for padded rows.

A rejected record has at least k strictly better predecessors. A record removed during a merge already has k better records under the full rank and tie order. None can re-enter Top-k in a longer prefix. The saved cutoff can lag the true kth rank, so admission estimates must retain it until the next hardware merge.

## Array operations

Arrange each query's records as 80 groups of 32 lanes. A scalar access selects one lane. A compute command selects a group and one of its 32 rank bits. Each lane gates the selected rank bit and its complement with a local live bit. A local population counter reduces the high branch. Keep ID columns inactive during these passes. Split, append, scalar fetch, conditional copy and ID read are mutually exclusive on the record port.

Two local 80 × 32-bit masks store the low and high branches. All eight queries reuse this **640 B** workspace because only one row merges at a time. The mask state is separate from the record port. Read the chosen old mask before writing the two new masks at the same group index. The behavioral interface assumes a local read and update per issued group. A physical design must provide these paths and 32 parallel one-bit senses. A conventional scalar memory with an external comparator cannot deliver this operation in one access.

```text
for bit from 31 down to 0
    ones = 0
    for each group g in the occupied prefix
        live = valid_lanes(g) if bit == 31 else mask[previous_choice][g]
        high = live AND selected_rank_bits(g, bit)
        low  = live AND NOT selected_rank_bits(g, bit)
        mask[0][g], mask[1][g] = low, high
        ones += popcount(high)
    choose one branch for the entire row
```

The first pass reseeds every addressed group, including a partial last group. Write both masks even when all lanes are dead. Unused lanes, previous rows and an interrupted merge cannot contribute stale hits. A full group returns a count up to 32. The row sum fits in 12 bits.

## Choosing a branch and retaining ties

Start with `need = k` and `skip = N − k` for N records. A full append sets skip directly to 512 because its pre-edge count still excludes the accepted record. At each decision, need is the number still required from the selected prefix. The invariant is `skip = live_count − need`.

| Condition | Cutoff bit | New need | New skip |
| --- | ---: | --- | --- |
| ones ≥ need | 1 | need | ones − need |
| ones < need | 0 | need − ones | skip |

When the high branch contains exactly need records, select it. When taking the low branch all high ranks are already retained, so live count and need decrease equally. After 32 decisions the threshold is the exact kth rank. Skip is the number of earliest equal ranks to discard. For 513 equal scores with k=512 the result is IDs 1 through 512.

Read each source into the macro's 51-bit latch on one edge. On the next edge the macro exposes greater-than and equal flags. Copy the latch to the next destination if greater, or if equal and skip is zero. Decrement a positive skip on equality. The destination never passes the source. Stable copying preserves ascending IDs and grants larger IDs priority at the threshold. Exactly k records survive.

## Selector service bound

Issue one split per group. A split at e updates its masks and captures the high branch. At e+1 register its population count. Accumulate it at e+2. Drain both return edges after the last issue, choose the bit on the next edge and begin the next pass one edge later. The controller never consumes a count from an earlier pass. For a row with a post-seed append count a, including any unmerged suffix,

```text
L           = ceil(N / 32)
M(N)        = 32 × (L + 3) + 2N
full, tail  = divmod(a, 512)
scan stops  = full × M(k + 512)
final drain = M(k + tail) if tail > 0, otherwise 0
```

The 2N term reserves a read and a possible copy for each source. Sum both costs across rows. An append filling the active range on e blocks the next M clocks. Input or end can next transfer at e+M+1. A simultaneous candidate takes priority over end. A full last append incurs one complete merge and leaves no residual merge.

Start and end each cost one edge. End incurs eight row checks. The exporter emits eight rows of k words, with a read and send per word. Hold the ID throughout output stalls and synthesize −1 beyond the valid count. Each blocked send adds one clock. Local start becomes legal after the last transfer. The engine still owes [store visibility and publication](programming-model.md#output-and-completion). Reset inhibits array commands and invalidates all pending results. Restart reinitializes counts and cutoffs. Accepted external traffic must still drain.

The best case after seeding has a=0. Nondecreasing scores, including all ties, have a=max(0,V−k). [E7](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) checks both extremes, sampled scores, slower group issue and scalar timing at the same admission counts.
