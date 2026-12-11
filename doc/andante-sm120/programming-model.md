# Scheduling and publishing an asynchronous index job

Software chooses which ready rows share a key scan, where to split a long history, and when a consumer can run. Hardware walks the selected ranges and computes every score from packed operands. The submission granularity is a query tile or a query-tile shard. The rank result crosses the hardware/software boundary once per row and shard. [Datapath and capacities](datapath.md)

## Submission and lifetime

The proposed `aidx.try_submit(descriptor)` returns `ACCEPTED(ticket)`, `BUSY` or `UNSUPPORTED`. It is a design operation outside NVIDIA PTX. The stock graph has its own entry point with no indexer instructions. The descriptor uses device addresses and comprises the following fields.

| Fields | Meaning |
| --- | --- |
| Identity and inputs | Address space, request, layer, cache epoch, unique attempt generation, tile and shard. Point to immutable packed index Q/K, weights, scales and the cache page table, with lengths, strides, layout and arithmetic profile. |
| Selection | One to four rows sharing the same K/scale/page stream. Supply absolute row positions, prepared key extent, disjoint logical candidate range, per-row visible and forced/excluded ranges, ordinary budget, score order and ID tiebreak. A budget of zero can be formatted in software. |
| Outputs | Distinct device buffers, valid lengths and capacities for every row/shard, result format, and completion addresses tagged with the generation. A split row returns score/ID pairs. A whole row may return IDs alone. |

The caller release-publishes the descriptor, cache pages, metadata and prepared operands. Acceptance makes them visible to the engine by a device-scope acquire on the same dependency. Validate layout, row/storage bounds and output capacity before acceptance. Use widened address arithmetic and retain the address-space and cache-epoch references until retirement. `BUSY` and `UNSUPPORTED` consume no ownership and issue no memory work. On acceptance the command owns a descriptor slot, its distinct output region and a retirement credit. Its private row state is allocated at activation. The pending descriptor must fit by itself and cannot reserve pages needed by the active one.

| Event | Ownership transition |
| --- | --- |
| Scan complete | Each row's last eligible candidate and all its pending heap updates have committed. Counts may be zero. Export only that row's live results and its declared padding, if any. |
| `RANK_READY` | The writer has received visibility acknowledgement for all count and payload writes for that row/shard, then release-publishes its ticket. A reader acquires this generation before interpreting the data. |
| `IDS_READY` | A native formatter/merger has acquired every required partial, applied ordering, forced IDs, expansion and padding as needed, and release-published the consumer list. A direct whole-row result can signal this event itself when its layout already matches. Only then can a reader gather selected KV. |
| Reclamation | After all exports and completion writes of the active command retire, the next descriptor may acquire private state on the following SM edge. The device result buffer remains owned by its readers. Reuse it only after the last dependent reader releases that generation. |

A submitting warp can leave after acceptance. Associate the work with the launch and address space until quiescence. A stream event that represents rank completion must explicitly join the engine ticket or follow an ordered join kernel. Merely returning from the submit kernel does not order the engine's DMA. Any downstream CTA or SM can acquire a device result. In a multi-warp formatter join all writing lanes before its signaling thread releases the flag, and order all reading lanes after the acquire. Use per-tile events or bounded batches where available and charge event, launch and scheduling latency.

If admission fails, schedule another ready job, retry later, or choose native for an unstarted shard with identical arithmetic. Only one producer owns an accepted shard. If a fault, cancellation or context switch cannot preserve live state, stop/cancel that attempt, drain its outstanding DMA and completion writes, invalidate any affected descendants, and relaunch into fresh generation-tagged buffers. Publish an error to waiters. Keep old buffers and translations alive until stale writes and readers are quiescent. A device runtime without these facilities chooses native at graph construction.

## From ready rows to native attention

1. Mark a row ready after its index Q, weights, eligible K appends and page-table epoch have all been published. The main query and main KV have their own readiness edges. Take a ready tile with the earliest consumption deadline. Group adjacent rows only if their immutable key stream matches and their Q and winner allocations fit. Apply causal masks per row even when a key load is shared.
2. In cached prefill, overlap scan of tile `j+1` with mapping, gather and attention of tile `j`. Start with two device result slots for this ring. Measure the slot's last use and increase depth only if it covers latency on the actual graph. For long-lived lists, such as CSA2's six-layer reuse, reserve the necessary durable storage outside the two-slot ring or backpressure admission.
3. When a row's full list is usable, schedule its consumer on any available SM. Yield on unavailable dependencies. Use a graph of producer, merge and consumer kernels or a resident scheduler that always gives ready producers and mergers an execution slot. A grid of polling consumer CTAs can fill all SMs and prevent a not-yet-launched formatter from running. A launch with guaranteed cooperative residency is another valid schedule when it fits.
4. For decode, mark a request's next token ready only after sampling the preceding token and producing the new layer state. Batch independent requests where possible. A single request still benefits from a faster producer or a legal same-token branch. Intentional lookahead across layers requires the model's own dependency edge. [Model-specific schedules](workloads.md)

Known local or forced KV can sometimes be attended **within the same row** while its remote winners are pending. ERNIE's disjoint local window is one example. A matching native kernel must be able to combine partial softmax states. For disjoint sets with local maxima `m₁,m₂`, denominator sums `l₁,l₂` and unnormalized weighted value sums `u₁,u₂`, use `m = max(m₁,m₂)`, rescale each `lᵢ,uᵢ` by `exp(mᵢ−m)`, sum and normalize once. Treat an empty set as zero mass, count any sink once and preserve the reference output/LSE contract. Include partial storage and merging. Enable this variant on both designs only when it passes that contract. Selected entries must still wait for exact IDs.

## When to shard a row

Prefer independent whole rows while enough are ready. For a long row with idle SMs, partition the eligible candidate range into disjoint shards. Every shard computes **all heads and centers** of each owned candidate. Let `k` be the ordinary budget after forced IDs are reserved. Retain the best `min(k, eligible_in_shard)` pairs using the same total order. Every tuple omitted by one shard has at least `k` better tuples in that shard alone. It cannot be a global winner. This proves that selecting the best `k` across the union is exact, including cutoff ties.

Reserve, deduplicate and exclude forced candidates first. Merge by signed score and global logical ID, then format the final list in consumer order. For materialized shards, account for `8 × Σ min(k, eligible_in_shard)` payload bytes written and the same number read if the merger reads every pair, plus counts, merge passes, sorting, final IDs and flags. Use a native merger when its full cost fits the critical path. Sharding advances the first result only when multiple scans plus merge beat one whole-row scan after shared service. Software can choose different splits for single-request decode and many-row prefill. [Exactness and timing tests](evaluation.md)
