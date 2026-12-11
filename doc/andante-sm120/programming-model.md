# SM120 indexer software interface and scheduling

The runtime prepares operands, binds asynchronous primitives for a ready tile and schedules its consumers. The ISA-level operations are Async Mem, Async Dot and stateful Top-K. Dot has a configurable read-side epilogue. Their names describe issue and completion semantics in the proposed SM extension. Instruction encodings, descriptor layout and queue organization are implementation choices. [Hardware ownership](datapath.md#physical-resources-and-ownership) · [Workload contracts](../workloads.md)

## Route binding

At graph construction the runtime chooses a supported route and numerical profile. A descriptor binds typed producers and consumers for the lifetime of a scan. It can submit a primitive on its own using supported addressable endpoints, or chain primitives through private streams. Capabilities specify accepted layouts, epilogue functions, score formats, destinations and resource limits.

| Route | Binding and visible result |
| --- | --- |
| Multi-head index | Async Mem feeds Dot, the epilogue reduces the head fragments for each candidate, and Top-K returns ranked IDs or shard tuples. ERNIE and Kimi use this route with their respective profiles. |
| Single-score selection | Dot feeds final per-candidate scores directly to the Top-K filter. The bypass requires the producer to supply the complete rankable score for each eligible candidate. |
| Reduction readout | The epilogue sends a reduced value with its coordinates to a software destination. Its completion makes those values available to a dependent operation. |
| Supplied-score selection | A SIMT producer or Async Mem supplies stored scores, global logical IDs and eligibility to Top-K. An addressed score buffer uses release/acquire at the graph cut. A streaming adapter uses the same acceptance and end-of-row rules as the dot source. |

Bind an acyclic payload route, its row and shard identities, and its destinations before issue. Each stream transfer belongs to that attempt. A source closes its row or shard after all eligible payloads have been accepted, including the empty case. The sink drains every accepted payload before completing that output. Head reduction order, stored-score rounding and tie policy follow the profile on every route. A different key traversal is legal only if it visits the same eligible IDs once and preserves those semantics and the specified final output order.

## Submission and lifetime

The proposed `aidx.try_submit(descriptor)` returns `ACCEPTED(ticket)`, `BUSY` or `UNSUPPORTED`. This logical submission is a design operation outside NVIDIA PTX. The stock graph retains its native entry point. The descriptor uses device addresses and comprises the following fields as applicable to its route.

| Fields | Meaning |
| --- | --- |
| Identity and inputs | Address space, request, layer, cache epoch, unique attempt generation, tile and shard. Point to immutable packed index Q/K, weights, scales and the cache page table, with lengths, strides, layout and arithmetic profile. |
| Route and endpoints | Select the enabled primitives, epilogue or bypass, input and output types, stream bindings and materialized cuts. Identify the ticket or release that supplies each external input. |
| Scan and scoring | Ready rows may share an immutable index-key, scale and page stream within capacity. Supply candidate ranges and strides, pooling or compression geometry, absolute row positions, prepared lengths and per-row eligibility. The profile specifies head count, dimension, scale layout, head weights, reduction order and rounding points. |
| Selection | Supply each row's logical budget `k`, score order and global logical-ID tiebreak. A row with zero eligible candidates or a zero budget has an empty rank result. Reserve storage for the admitted row or shard before it becomes active. |
| Outputs | Select the destination, scope and completion. Ranked outputs require distinct device buffers, valid lengths, capacities and generation-tagged notifications for every row/shard. Counts and logical IDs are 32-bit fields. A split row returns score/ID pairs. A whole row may return IDs alone. |

Index Dot uses its own FP4 K64 issue and arithmetic. Native tensor work on an independent ready row can issue concurrently, including a native K64 operation with operands ready. Shared translation, memory and power limits can still affect elapsed time. `UNSUPPORTED` covers a route, arithmetic profile, layout or resource requirement outside the implementation's capabilities. `BUSY` covers a temporary shortage of slots, storage or credits. The runtime can choose native execution for an unsupported profile.

The caller release-publishes the descriptor, cache pages, metadata and prepared operands. Acceptance acquires the same device-scope dependency. Validate the route, input bounds, storage requirements and output capacity before acceptance. Use widened address arithmetic and retain the address space and cache epoch until retirement. `BUSY` and `UNSUPPORTED` transfer no ownership and issue no memory work. On acceptance the command owns a ticket, its separate output region and a retirement credit. Allocate private row state at activation. A pending descriptor must fit by itself and leave the active command's resources available.

| Event | Ownership transition |
| --- | --- |
| Materialized output ready | Standalone Mem writes the declared operand range, Dot writes raw dot fragments, and a reduction produces values with their coordinates. After end-of-input and visibility of all declared output writes, the producer signals its destination. A requesting warp waits for register readout. An addressed reader acquires readiness at the buffer's scope and releases the buffer after its final read. Cross-CTA users require a device-visible result. Empty work completes with the specified empty result. |
| Selection drain | A row/shard has accepted end-of-input and drained its filter, queues and all pending heap writes. Its count may be zero. Export its live results and its declared padding, if any. |
| `RANK_READY` | After visibility acknowledgement for all of a row/shard's count and payload writes, the writer release-publishes that row/shard result. A reader acquires that result before interpreting its data. |
| `IDS_READY` | A native formatter or merger acquires every required partial, puts the IDs in consumer order, expands pooled groups and appends tail positions or padding where required, then release-publishes the list. A whole-row result can signal this event directly if its layout already matches. The reader can then gather selected KV. |
| Reclamation | After all exports and completion writes that use a private allocation retire, the next owner may acquire that allocation on the following SM edge. A device result buffer remains owned by its readers until the last dependent reader releases that generation. |

A readiness notification identifies the attempt ticket and destination, including row, shard and result kind where applicable. A distinct generation-tagged location can carry the same meaning. A whole-command completion joins all its declared outputs. A submitting warp may leave after acceptance when input is already published or another runnable producer owns the remaining stream, and every destination can complete in its absence. A warp that owns a live input must deliver its remaining items and end marker, transfer that duty to a runnable producer, or abort the attempt.

Associate the work with its launch and address space until quiescence. A stream event promising rank completion must join the corresponding tickets or follow an ordered join kernel. Returning from the submit kernel alone leaves the engine DMA outstanding. Any downstream CTA or SM can acquire the device result. In a multi-warp formatter join all writing lanes before its signaling thread releases the flag, and order all reading lanes after the acquire.

If admission fails, schedule another ready job, retry later, or choose native for an unstarted shard with identical arithmetic. Only one producer owns an accepted shard. If a fault, cancellation or context switch cannot preserve live state, stop/cancel that attempt, drain its outstanding DMA and completion writes, invalidate any affected descendants, and relaunch into fresh generation-tagged buffers. Publish an error to waiters. Keep old buffers and translations alive until stale writes and readers are quiescent. A device runtime without these facilities chooses native at graph construction.

The runtime derives per-row eligibility and the consumer's ID mapping from the [shared workload table](../workloads.md#cached-prefill). For example, GLM expands each selected ID to four original tokens. DeepSeek-V4-Flash uses the same Top-512 budget, but each ID addresses one compressed KV entry. The descriptor and formatter must reproduce the profile's stored scores, cutoff ties and final attention outputs.

## From ready rows to native attention

1. For a layer that produces IDs, mark a row ready after its index Q, weights, eligible K appends and page-table epoch have all been published. The main query and main KV have their own readiness edges. Take a ready tile with the earliest consumption deadline. Group adjacent rows only if their immutable key stream matches and their Q and winner allocations fit. Apply causal masks per row even when a key load is shared.
2. In cached prefill, queue the scan of tile `j+1` while a native consumer maps, gathers and attends to tile `j`. A two-slot device result ring supports alternating tiles when each slot's last reader releases it in time. When the next slot is still owned, use another free slot or backpressure admission.
3. Collect rows with `IDS_READY` and the required main Q/KV into batches suitable for the native attention kernel. A consumer can run on any SM. The RTX 5090 V4 CSA consumer gathers FP8 main KV using separate page tables for compressed entries and the local window. Yield on unavailable dependencies. A launch graph or resident scheduler must keep execution capacity available for producers and formatters so a grid of waiting consumers cannot block the dependency it needs.
4. For decode, submit successive tokens of one request only after sampling and the required layer state have completed. Other independent requests can supply ready tiles.

ERNIE can attend to its known local window while remote winners are pending. The two token sets are disjoint. A consumer can combine their partial softmax states. For local maxima `m₁,m₂`, denominator sums `l₁,l₂` and unnormalized weighted value sums `u₁,u₂`, use `m = max(m₁,m₂)`, rescale each nonempty `lᵢ,uᵢ` by `exp(mᵢ−m)`, sum and normalize once. An empty set has zero mass. Count any sink once and preserve the profile's output and LSE. The selected remote gather still waits for `IDS_READY`.

## When to shard a row

Prefer independent whole rows while enough are ready. For a long row with idle SMs, partition the eligible candidate range into disjoint shards. Every shard computes **all index heads** of each owned candidate. Let `k` be the row's selection budget. Retain the best `min(k, eligible_in_shard)` pairs using the same total order. Every tuple omitted by one shard has at least `k` better tuples in that shard alone. It cannot be a global winner. This proves that selecting the best `k` across the union is exact, including cutoff ties.

The native merger acquires each partial, merges by signed score and global logical ID, and publishes the final list in consumer order. A materialized partial stores one eight-byte tuple per retained candidate plus a count. The runtime reserves each shard's output capacity before submission and releases its storage after the merger's final read. Whole rows avoid these intermediate tuples.
