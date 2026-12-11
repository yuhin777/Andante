# SM120 streaming indexer architecture

The SM exposes asynchronous memory, FP4 dot and exact Top-K operations. Software binds their inputs and outputs once per scan. A configurable read-side epilogue can reduce a dot fragment before it enters Top-K or return the reduced values to software. The full indexing route takes prepared Q/K to ranked logical IDs. Native attention consumes those IDs and its own main Q/KV. [Software interface and route binding](programming-model.md) · [Numerical and output profiles](../workloads.md)

```mermaid
flowchart TB
    M["Async Mem"] --> B["Resident Q, scales and weights / reusable K panels"]
    B --> D["Independent FP4 K64 Dot"]
    D -->|head fragments| E["SM read-side epilogue"]
    E -->|final scores| F["Threshold filter and compactor"]
    D -->|final scores on bypass| F
    S["SIMT or memory score source"] --> F
    E -->|reduced values| O["Software destination"]
    F --> Q["Per-row pending candidates"] --> T["Stateful Top-K"]
    T -. committed cutoff .-> F
    T --> W["Result writer"] --> R["Rank publication"]
    R --> A["Format or merge IDs, gather KV, run attention"]
```

## Physical resources and ownership

| Stage | Responsibility and state |
| --- | --- |
| Async Mem | The SM's indexer sequencer issues translated reads from the released descriptor, page table and prepared operands. Its DMA loads queries, weights, scales and key panels, tracks outstanding returns, and marks a buffer ready when its required data has arrived. A software producer prepares inputs and publishes readiness. |
| Async Dot | An independent issue, operand, FP4 K64 arithmetic, accumulation and result path executes index dots. Its dense peak per SM equals the stock Tensor Core's dense FP4 K64 peak at the same clock. Native tensor issue, including native K64, retains its own execution capacity and operand-ready latency. Index throughput counts only work done on the independent path. |
| Read-side epilogue | A configurable SM-level stage consumes dot output in its registered fragment order and emits a final stored score per eligible row and candidate. The indexing profile uses rectification and a signed weighted head reduction. A scalar-score route bypasses this stage. Read-side reductions such as max, absolute max or sum of squares may be exposed as additional capabilities. Exponentials remain on the native path. |
| Stateful Top-K | A wide input filter compares final scores with row cutoffs and compacts survivors into bounded queues. A shared updater rechecks each survivor and maintains exact row or shard state. A writer exports live results and their counts. |
| Native software | Warps can provide scores, consume materialized reductions, format or merge lists, gather selected main KV and execute sparse attention. Index DMA and native loads share translation, the interconnect, L2 and device memory. |

### Buffer ownership and flow control

The input store is randomly addressable. A query and its weights stay resident across panels. Async Mem fetches the union of eligible keys for ready rows sharing one immutable request, layer and cache epoch. Each row has its own causal frontier. A returned key and its scales may feed several rows and heads. Refill can overlap dot on another panel. A panel is reusable after every outstanding return to that version has retired and its last consumer has captured the operands. A stalled read keeps the panel live. Outstanding responses carry the descriptor generation and destination.

Intermediate results use typed streaming channels. The dot exit carries a wide fragment with its row, candidate and head coordinates. The epilogue consumes the complete prescribed head reduction before emitting a stored score and logical ID. Its selected exit feeds Top-K or a software destination, such as a requesting warp's registers or explicitly managed scratchpad. The filter can receive a wide score burst from a bypass source even when the updater accepts fewer candidates per cycle. Finite credits cover work already issued, including non-stallable dot returns. A blocked producer retains its pending payload and mask until transfer. Only accepted lanes advance, exactly once. A graph binding orders these transfers without a software barrier at every fragment. A cut visible to software uses the completion and scope of its selected endpoint.

## Exact Top-K selection with a banked heap

Each row or shard has one logical update owner. Compare the profile's stored score and deterministic global logical-ID tiebreak as a single rank. Masked candidates never enter selection. Fill up to the positive budget `k`, build a valid min-heap and publish its committed root as the cutoff. A short row exports all eligible tuples and a zero-budget or empty row exports zero. Enable threshold rejection only after a full heap exists. A cutoff belongs to one attempt, row, shard, budget and ordering. A filter holding an older cutoff for that same heap can admit extra tuples as the committed cutoff advances. Recheck survivors against the current root and invalidate the old cutoff before reassigning the state.

The selector keeps the upper heap levels near the updater. At deeper levels, single-port banks store sibling pairs in the same word. Banking by heap level lets the updater pipeline replacements and interleave ready rows. A same-address younger comparison must see both siblings after all older updates, and its write must preserve the untouched sibling. Implementations can forward the pending word or merge changed lanes with the read response when the schedule makes every intervening write identifiable. A node with one child uses only that child. Account for it when allocating every supported heap shape. Grant each bank at most one operation per edge, including initialization, updates and export. Drain all in-flight changes for a row before exporting its live winners. The formatter supplies consumer order when heap order differs. [Result ownership and visibility](programming-model.md#submission-and-lifetime)

## Service and sizing

Let `P` be useful MACs per SM clock, `D` the key dimension, `H` the number of index heads, `b` the packed bytes per key including scales, and `R` the mean number of eligible rows served per delivered key. At full dot service the panel needs `P × b / (D × H × R)` useful bytes per SM clock. Count a delivered key once before reuse. Measure L2 and DRAM traffic separately. At panel bandwidth `B` and loaded return latency `L`, `B × L` useful bytes in flight is a lower bound for hiding that latency. Reserve return and output credits before issue. Give native demand KV priority under memory pressure while reserving progress for accepted scans on which a consumer depends.

Size filter input, compaction, cutoff rechecks and committed replacements separately. Every surviving candidate consumes admission and recheck service, including stale survivors. A stream of improving ranks can make every candidate commit. A finite FIFO absorbs a burst only until it fills. Use completed original query rows per second at steady state to evaluate the layer, through the dependent sparse attention output. Report effective K64 work, exposed stalls, panel bytes and physical memory traffic over the same interval. [Workload comparison boundary](../workloads.md#cached-prefill)

| Implementation parameters to determine | Evidence for choosing them |
| --- | --- |
| Query and panel storage, live rows, winning tuples and allocation granularity | Legal row budgets and heap shapes, measured same-request key reuse and occupancy with attention active |
| Panel width, issue shape, DMA bandwidth, outstanding credits and arbitration | Operand delivery, useful bytes and physical traffic under concurrent native demand |
| Fragment width, filter and compactor width, channel and FIFO depths | Score bursts, cutoff ties, stale survivors and exposed dot stalls |
| Heap register levels, bank count, word width, forwarding, initiation interval and clock | Exact replay under hazards and continuous replacements, followed by timing and area with actual single-port SRAM macros |

The fixed [RTX 5090 CSA simulation profile](rtx5090.md) supplies a concrete workload mapping, timing model and persistent-wave controls. Its geometry and cycle counts belong to that profile.
