# Evaluating the programmable SM120 indexer

The architectural question is how much time the segmented head reduction and exact Top-K selection save after software has already tiled the scorer and overlapped independent work. Both designs issue the same native Tensor Core MMA operations from warps for a matched workload. Any benefit must survive contention with attention, the transfer of MMA results to the sidecar, and delivery of a usable list to the consumer. The following comparisons are planned. [Architecture](README.md) · [Programming model](programming-model.md) · [Datapath](datapath.md)

## Work and timing boundaries

For cached prefill, use one request and its last 1,024 queries at each final sequence length of 128 Ki, 256 Ki, 512 Ki and 1 Mi tokens (Ki = 1,024 and Mi = 1,048,576). Query position `q` sees at most `q+1` tokens, further restricted by the model's pool, window and forced-block rules. Pair the same query positions, inputs, cache epoch, page layout, head counts, formats, scales, reduction semantics and output contract in every comparison. A different scorer precision or a routed subset of heads gets its own pair. [Workload mappings](workloads.md)

| Case | Timed unit and workload-specific costs |
| --- | --- |
| GLM-5.3-Flash and Qwen4-35B-A3B | Time each model separately. Retain GLM's 32-head and Qwen's four-head scorer. Include expansion of selected four-token groups, the query's own tail, and each model's KV path. |
| ERNIE-5.5-Flash-Preview and Kimi K3.1 Pro | Produce exact token Top-2048 at 64 and 32 index heads respectively. Include ERNIE's separate local window. Compare Kimi's MXFP4 arms to each other and its FP8 arms to each other. |
| DeepSeek-V4.1-Flash CSA2 | Time encoder layers 2–7 together. Layer 2 produces one list for all six layers. Include its production and each layer's own local-window KV, query and attention output. Also report layer 2 alone. |
| MiniMax-M4 MSA2 | Use the matched NVFP4 path and the maximum across heads and compressed positions. Start when the pre-MoE source two layers earlier becomes available. Allow native lookahead and KV prefetch from that point. Charge the intervening concurrent work, forced blocks and final attention through the target layer. |
| DeepSeek-V4-Flash CSA reference | Include the scan of fourfold-compressed keys, compressed and local page maps, both KV pools and all attention heads. |

Start the complete operator when its common input state is ready, before either arm prepares new operands. Stop when all requested outputs are available to the next consumer, including any required log-sum-exp. Charge projections, cache updates, quantization, scale and operand packing, software tile staging, spills, reduction, local and cross-shard selection, list conversion/publication, mapping, KV gathers and attention wherever they occur. If a replay starts with prepared operands, label its narrower interval. For a persistent cache layout, identify who creates it and charge append or conversion at its actual boundary. A prebuilt private layout must have its preparation cost reported separately.

Measure single-request decode separately, one dependent token step at a time with one new query and its existing cache. Report latency at the stated operator boundaries. A second planned test keeps four independent requests ready and reports completed request-token steps per elapsed second, including fill and drain. Gate each request's next query on its own previous output. Record model layers covered so operator throughput can be distinguished from full-model generation throughput.

## Comparison arms

| Arm | Execution |
| --- | --- |
| B, stock | Fastest verified stock RTX 5090 software among tested legal schedules. Tune row tiles, candidate shards, native software reduction/selection, fusion, overlap and prefetch. Retain the intact native implementation as a reference. |
| S, serialized | Run the sidecar with the next independent index job held until the current attention job finishes. Use the same tiling, sidecar mode, tuple handoff and consumer as X for the schedule comparison. Preserve within-job parallelism. |
| X, overlapped | Start ready index work while another job consumes published IDs. Publish each list as soon as all its required partial lists have merged and consumer ordering is satisfied. Record readiness per list. No global wave completion is required. |

Report **B/X** for complete elapsed time and **S/X** for the contribution of lookahead at matched sidecar settings. For producer attribution, also run a serialized stock schedule with the same job order and boundaries as S and divide its time by S. If a layer dependency or independent-work supply precludes overlap, show the resulting idle interval.

For V4 CSA, also compare the earlier autonomous producer with the programmable producer on shapes the two models both support. Use the same stock comparator, outputs, time interval, clock and memory service. This separate comparison exposes the cost of returning dot products to native warp issue and the benefit, if any, of publishing lists individually. Record unsupported legacy shapes explicitly. [Autonomous CSA profile](rtx5090.md)

At fixed native MMA tiling and precision, start with stock software reduction and selection. Next, keep the software reduction and feed its final FP32 scores through `pidx.score16`. Finally, exercise `pidx.fold8` and sidecar selection for a compatible reduction. Test weighted and maximum modes on their respective workloads. Account for register rearrangement, native reduction steps outside the primitive, handoff, partial-list export and software merge in each arm. A frozen-ID consumer run isolates mapping/gather/attention. A native scorer with a checksum sink diagnoses scorer service, but changes the consumer of each score. Neither control supplies a complete operator time.

## Service and evidence

For each list, timestamp producer eligibility, first and last accepted fragment, local tuple availability, globally usable IDs, first gather and last attention output. Record time to first output, output intervals and total elapsed time including final drain. Compare ID wait against the change in attention duration under concurrent indexing. A shorter ID wait can coincide with a slower consumer.

Measure native scoring alone, attention alone and both together with the same placement. Model a joint schedule with finite warp issue slots, Tensor Core service, registers, shared-memory ports and capacity, sidecar ingress and winner-page access, cache and memory service. Count traffic at each level separately, including candidate tuple exports, merge traffic, mapped IDs and physical KV transactions. Trace busy cycles, blocked issue, backpressure, register/shared-memory occupancy, resident warps/CTAs, live contexts/pages and fallback work. For a hardware prediction report issue and bank-port assumptions, queue depths, attainable selector service for the tested score distributions, and sensitivity to reduced service and clock. For the same work at the same isolated service rates, the larger of the index and attention times gives an optimistic floor for perfect overlap. Elapsed time from a joint trace already includes its stalls.

Alongside performance, report the installed winner storage, reduction arithmetic, comparators, arbitration, pipeline registers and wiring. Distinguish the 32 KiB/SM tuple payload from the full placed area and the operating frequency reachable with those ports. Vary page availability, selector acceptance rate and memory service independently to show where the full path loses its advantage over score-only ingress or stock execution.

Use the same board state, cache warmup, clock policy, graph boundaries and input digests across paired native runs. Alternate run order and report sample count, median, dispersion and paired differences. Freeze service assumptions before testing held-out lengths or shapes. Report board measurements, modeled sidecar times and resource bounds separately. The existing hybrid CSA model covers a fixed earlier schedule and batch. Its measurements or fitted services need fresh validation before transfer to these cases. [Hybrid model scope](../../model/hybrid/README.md)

## Directed acceptance cases

Use a precision-matched native reference for dot products and reduction order, then exhaustively rank valid candidates by the declared score/ID total order. Compare tuple bits and winner membership before comparing the consumer's ordered list, outputs and any log-sum-exp at its declared tolerance. Capture the query, logical ID, score and first differing stage on failure.

| Failure exposed | Directed case and expected observation |
| --- | --- |
| Shard truncation or output-order dependence | Put all 2,048 global winners in one shard containing more than 2,048 candidates. Fill another shard with losers and tie candidates across shards at the cutoff in a second run. Each shard retains up to the full K. Shuffle the unordered (score, logical ID) readout before software merge. The final winners and consumer order must equal the exhaustive reference. |
| Cross-query mixing at 32 heads | Pack two independent 32-head queries using distinct weights, scales and inputs that make different IDs win. Change one query only. The other query's per-ID scores and list must remain identical. Count issued MMA and useful head lanes to expose padding or lost reuse. |
| Reduction or rank errors | Use negative final weighted scores, cancellation near the cutoff, equal scores at distinct IDs, and maximum-mode inputs whose greatest value is negative. Check the signed rank, tie direction, transform and rounding prescribed for each path. Feed the same final scores via score-only ingress and compare membership. |
| Invalid tails and model-specific coverage | Test an empty row, a partial 16-candidate tile with masked lanes scoring above all valid lanes, and adjacent rows with different causal limits. At 2,051 and 2,052 visible tokens the four-token models transition from 512 complete groups plus three tail tokens to 513 competing groups and no tail. At 128 and 129 visible tokens ERNIE has zero and one remote candidate respectively. Check counts, expansion, forced inclusions and absence of future IDs. |
| Capacity, backpressure and release | Eight contexts and eight pooled pages of 512 eight-byte tuples give 32 KiB of winner payload per SM. Fill eight one-page lists or two four-page K=2,048 lists. Show what happens to the next request while an old result still needs readout. Stall ingress and readout, then offer work on the release edge and the following edge. Check the specified acceptance and reuse edges, exactly-once consumption, absence of partial publication, and eventual completion. Exercise the native software fallback from the same input and charge its work. |
| Eviction or stale publication | Evict an owner after its first accepted fold. Exercise the runtime's launch revocation and fresh-generation replay. Delay an old shard write or notification and verify that a consumer only acquires a complete list from its own generation. |

Report results per workload, precision, length and execution mode. A performance claim requires matched numerical outputs and complete elapsed intervals, including any contention, fallback and exposed list delivery. State which layouts, arithmetic paths or service assumptions remain unverified.
