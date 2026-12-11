# SM120 indexer software interface and scheduling

The runtime prepares packed operands, submits ready query tiles and schedules the attention consumers. At graph construction it selects a named numerical profile, a permitted K64 ownership interval and a row grouping. It can use native execution, a serialized FP4 offload phase, or overlapped offload where the hardware protects native tensor service. FP8 index profiles retain their native graph. [Hardware ownership](datapath.md#physical-resources-and-ownership) · [Shared workload contracts](../workloads.md)

## Submission and lifetime

The proposed `aidx.try_submit(descriptor)` returns `ACCEPTED(ticket)`, `BUSY` or `UNSUPPORTED`. It is a design operation outside NVIDIA PTX. The stock graph has its own entry point with no indexer instructions. The descriptor uses device addresses and comprises the following fields.

| Fields | Meaning |
| --- | --- |
| Identity and inputs | Address space, request, layer, cache epoch, unique attempt generation, tile and shard. Point to immutable packed index Q/K, weights, scales and the cache page table, with lengths, strides, layout and arithmetic profile. |
| Scan and scoring | One to four rows share an index-key, scale and page stream. Supply candidate ranges and strides, pooling or compression geometry, absolute row positions, prepared lengths and per-row eligibility. The profile specifies the number of D128 heads, scale layout, head weights, reduction order and rounding points. |
| Selection | Supply each row's budget of up to 2,048 ranked IDs, score order and logical-ID tiebreak. A row with zero eligible candidates has an empty rank result. |
| Outputs | Distinct device buffers, valid lengths and capacities for every row/shard, result format, and completion addresses tagged with the generation. Counts and logical IDs are 32-bit fields. A split row returns score/ID pairs. A whole row may return IDs alone. |

The launch scope and runtime check the planned native tensor work before submitting an overlapping job. A K64 interval is eligible only when all co-resident work is known to be compatible, or hardware provides an equivalent isolation guarantee. The indexer cannot make a newly ready native tensor operation wait for an already admitted K64 operation. A scope with unrestricted concurrent native K64 demand must use native execution or a separately scheduled phase on the reuse design. `UNSUPPORTED` covers an incompatible arithmetic profile or concurrency contract. `BUSY` covers temporary lack of slots, storage, credits or a protected interval.

The caller release-publishes the descriptor, cache pages, metadata and prepared operands. Acceptance acquires the same device-scope dependency. Validate layout, input/store bounds, K64 availability for the agreed scope and output capacity before acceptance. Use widened address arithmetic and retain the address-space and cache-epoch references until retirement. `BUSY` and `UNSUPPORTED` transfer no ownership and issue no memory work. On acceptance the command owns a descriptor slot, its separate output region and a retirement credit. Allocate private row state at activation. A pending descriptor must fit by itself and leave the active command's resources available.

| Event | Ownership transition |
| --- | --- |
| Scan complete | Each row's last eligible candidate and all its pending heap updates have committed. Counts may be zero. Export only that row's live results and its declared padding, if any. |
| `RANK_READY` | The writer has received visibility acknowledgement for all count and payload writes for that row/shard, then release-publishes its ticket. A reader acquires this generation before interpreting the data. |
| `IDS_READY` | A native formatter or merger acquires every required partial, puts the IDs in consumer order, expands pooled groups and appends tail positions or padding where required, then release-publishes the list. A whole-row result can signal this event directly if its layout already matches. The reader can then gather selected KV. |
| Reclamation | After all exports and completion writes of the active command retire, the next descriptor may acquire private state on the following SM edge. The device result buffer remains owned by its readers. Reuse it only after the last dependent reader releases that generation. |

A submitting warp can leave after acceptance. Associate the work with its launch and address space until quiescence. A stream event promising rank completion must join the engine ticket or follow an ordered join kernel. Returning from the submit kernel alone leaves the engine DMA outstanding. Any downstream CTA or SM can acquire the device result. In a multi-warp formatter join all writing lanes before its signaling thread releases the flag, and order all reading lanes after the acquire.

If admission fails, schedule another ready job, retry later, or choose native for an unstarted shard with identical arithmetic. Only one producer owns an accepted shard. If a fault, cancellation or context switch cannot preserve live state, stop/cancel that attempt, drain its outstanding DMA and completion writes, invalidate any affected descendants, and relaunch into fresh generation-tagged buffers. Publish an error to waiters. Keep old buffers and translations alive until stale writes and readers are quiescent. A device runtime without these facilities chooses native at graph construction.

The runtime derives per-row eligibility and the consumer's ID mapping from the [shared workload table](../workloads.md#cached-prefill). For example, GLM expands each selected ID to four original tokens. DeepSeek-V4-Flash uses the same Top-512 budget, but each ID addresses one compressed KV entry. The descriptor and formatter must reproduce the profile's stored scores, cutoff ties and final attention outputs.

## From ready rows to native attention

1. For a layer that produces IDs, mark a row ready after its index Q, weights, eligible K appends and page-table epoch have all been published. The main query and main KV have their own readiness edges. Take a ready tile with the earliest consumption deadline. Group adjacent rows only if their immutable key stream matches and their Q and winner allocations fit. Apply causal masks per row even when a key load is shared.
2. In cached prefill, queue the scan of tile `j+1` while a native consumer maps, gathers and attends to tile `j`. A two-slot device result ring supports alternating tiles when each slot's last reader releases it in time. When the next slot is still owned, use another free slot or backpressure admission.
3. Collect rows with `IDS_READY` and the required main Q/KV into batches suitable for the native attention kernel. A consumer can run on any SM. The RTX 5090 V4 CSA consumer gathers FP8 main KV using separate page tables for compressed entries and the local window. Yield on unavailable dependencies. A launch graph or resident scheduler must keep execution capacity available for producers and formatters so a grid of waiting consumers cannot block the dependency it needs.
4. For decode, submit successive tokens of one request only after sampling and the required layer state have completed. Other independent requests can supply ready tiles.

A Mistral layer that reuses IDs acquires the producing layer's `IDS_READY` generation for the same request, cache epoch and rows. It waits for its own main Q and configured KV source, then gathers using that list. Keep the published IDs or an owned copy until the last dependent gather has read them. If readers launch only after all producer tiles finish, write to persistent output or publish a copy before recycling the tile's ring slot. This lets the producer finish even when it has more tiles than ring slots.

ERNIE can attend to its known local window while remote winners are pending. The two token sets are disjoint. A consumer can combine their partial softmax states. For local maxima `m₁,m₂`, denominator sums `l₁,l₂` and unnormalized weighted value sums `u₁,u₂`, use `m = max(m₁,m₂)`, rescale each nonempty `lᵢ,uᵢ` by `exp(mᵢ−m)`, sum and normalize once. An empty set has zero mass. Count any sink once and preserve the profile's output and LSE. The selected remote gather still waits for `IDS_READY`.

## When to shard a row

Prefer independent whole rows while enough are ready. For a long row with idle SMs, partition the eligible candidate range into disjoint shards. Every shard computes **all index heads** of each owned candidate. Let `k` be the row's selection budget. Retain the best `min(k, eligible_in_shard)` pairs using the same total order. Every tuple omitted by one shard has at least `k` better tuples in that shard alone. It cannot be a global winner. This proves that selecting the best `k` across the union is exact, including cutoff ties.

The native merger acquires each partial, merges by signed score and global logical ID, and publishes the final list in consumer order. A materialized partial stores one eight-byte tuple per retained candidate plus a count. The runtime reserves each shard's output capacity before submission and releases its storage after the merger's final read. Whole rows avoid these intermediate tuples.
