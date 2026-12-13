# A single-port selector after SRAM-CIM scoring

The [query array](datapath.md) supplies scores in increasing key ID order. Every valid score meets a scalar cutoff test. The [selector](../../experiments/level2-sm120/e07-design-space/sram-cim/shortlist.sv) can stop the scorer, so one ordinary [single-port RAM](../../experiments/level2-sm120/e07-design-space/sram-cim/record_ram.sv) handles all eight rows. All in-memory products are upstream of this unit.

## Append and stop

A record is `{rank[31:0], logical_id[18:0]}`. Row r owns addresses `2560r .. 2560r+2559`. Use a 15-bit address, a 12-bit count and a 32-bit cutoff per row. Select k = 512 or 2,048 once per tile. The active capacity is k+512 in either mode. One accepted input consumes one edge.

1. Append the first k eligible records in order, tracking their minimum rank. A short row keeps all its records.
2. Drop any later rank strictly below the saved cutoff. Append an equal rank because its ID is larger. Keep the cutoff unchanged until a merge completes.
3. When an append reaches k+512, stop input for **all** rows. Select k from this row in place and update its cutoff. The accepted record is already in memory. The next score, its ID and row must stay stable until accepted.
4. After the last score, accept the end command. Visit all rows in order. Merge each remaining range longer than k and export the IDs. Discard padded rows at the store interface.

The saved minimum is a lower bound on the kth rank of every longer prefix. A rejected record has at least k strictly better predecessors. A record removed by a merge has k better predecessors under the full order including ID. None can enter a later Top-k. This argument holds for any number of stops. The threshold can lag behind the actual kth rank, so an oracle that updates it on every input would undercount work.

## Scalar merge

For N records, use the upper four rank bits first and descend to the least significant nibble. Initialize need to k. For each digit, scan the records one at a time. Increment one of 16 twelve-bit counters only if the more significant digits match the already selected prefix. Walk the bins from 15 down to zero. Subtract preceding counts from need. At the first covering bin, record that digit and keep the residual need. Shift through all 16 positions to clear the counters.

After eight passes the selected prefix is the exact kth rank. The count in the last covering bin minus the residual need gives the number of **earliest** equal ranks to skip. Read the source range once more in ascending ID order. Write every larger rank and every equal rank after the skip to consecutive destinations. A read at e captures the source before a conditional write at e+1. The destination never passes the source. Record order is stable across merges, including when the destination equals the source. Exactly k records survive.

For example, 513 equal scores with k=512 need one final merge. The first ID loses and IDs 1 through 512 remain. With 1,024 equal scores the last append itself triggers a full merge. There is no second merge at end.

## Selector service bound

The RAM returns each read on the next clock. A counting pass issues N reads, consumes the final response and walks 16 bins. The last scan always reserves two clocks per source, including discarded records. For a row with a post-seed append count a, including any unmerged suffix, the exact local service is

```text
M(N)        = 8 × (N + 1 + 16) + 2N = 10N + 136
full, tail  = divmod(a, 512)
scan stops  = full × M(k + 512)
final drain = M(k + tail) if tail > 0, otherwise 0
```

Sum both costs across all rows. A full append at e blocks the next M clocks. Input or end can next transfer at e+M+1. A simultaneous valid candidate takes priority over end. Start and end each cost one edge. End incurs eight row checks in addition to the final drains. The exporter emits eight rows of k words with a read and a send per word. It holds the returned word across backpressure and synthesizes −1 beyond the row count. Each blocked send adds one clock. The local selector is idle on the edge after its last transfer. The outer engine still owes [store visibility and release](programming-model.md#output-and-completion).

Synchronous reset suppresses all transfers and invalidates in-flight work. The next start reinitializes counts and cutoffs. Unwritten records are unreachable. Local reset cannot cancel an already accepted external transaction.

The best case after seeding has a=0. Nondecreasing scores, including all ties, have `a = max(0,V−k)`. The [replay](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) checks both extremes and the cost of real score streams generated from synthetic operands.
