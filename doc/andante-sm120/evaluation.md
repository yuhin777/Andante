# Bounding and measuring the speedup

Compare the fastest validated native SM120 schedule (`B`), serialized offload (`S`) and overlapping offload (`X`). The primary metric is completed query tokens per second in large-batch cached prefill. For finite batches also report elapsed time from common input release through the last required output. Hardware can shorten indexing, free native resources for other work and hide the remaining index time behind independently ready attention. Only the last effect has the two-stage overlap limit.

## Large-batch steady-state prefill

Use the same final context, 1,024-row suffix per request, precision, board operating point and memory budget within each comparison. Keep `b` independent requests active and replenish from a ready queue as requests finish. Replay the same request sequence and page-placement policy across arms. Each replacement has a fresh logical history at the same context. Allow native fusion, scheduling across requests and all model-legal prefetch. Record L2 and DRAM traffic as the working set grows. [Per-model inputs and output boundaries](workloads.md)

Sweep the same concurrency series, for example `b = 1, 2, 4, 8, …`, and publish the rate and its uncertainty at each feasible point. At each primary context choose a common batch on the measured throughput plateaus of all compared workloads and arms. Use one batch across contexts if their plateaus intersect, otherwise label the batch at each length. Declare the plateau criterion before the sweep. One test is that rates at `2b` and `4b` both lie within 5% of the rate at `b`, with paired uncertainty small enough to resolve that tolerance. Check higher sampled batches for a later rise or fall. If the resident KV and workspace budget precludes a common verified plateau at a given length, report its matched-batch curves and identify capacity-limited or unsaturated cases.

Warm the pipeline and maintain admission through the end of the timed window. Let `F_m(t)` count original query rows for arm `m` whose required outputs completed before `t`. Count each row once across heads, shards and layers. For CSA2 count after layer 7, and for M4 count at the target attention output with the intervening work and legal two-layer lookahead active. In an interior window `[t₀,t₁)` the rate and speedups are

$$
R_m=\frac{F_m(t_1)-F_m(t_0)}{t_1-t_0},\qquad G_{\rm total}=\frac{R_X}{R_B},\qquad G_{\rm overlap}=\frac{R_X}{R_S}.
$$

Sample multiple windows spanning complete scheduling cycles. Check that arrivals and completions balance, in-flight work has no sustained drift, and the rate is stable when the window grows. Include recurring dispatch, stalls, publication and any barriers between groups. Record one-time startup and final drain separately. The archived one-request timings and estimates describe finite latency. A large-batch speedup requires measurements or a validated model at the matched operating point.

## The finite pipeline

Suppose one producer and one consumer process `N ≥ 1` identical, already-ready tiles in order. Each tile costs `I` from available operands to a usable ID list and `A` from that list to the final attention output. Two result slots suffice when each consumer releases its slot at completion. With independent, constant service, and all overhead included in its stage or zero, the serialized and earliest pipelined totals are

$$
S=N(I+A),\qquad X_{\rm ideal}=I+A+(N-1)\max(I,A).
$$

The first tile pays both stages. Each additional output is one bottleneck interval later. Thus `S/Xideal ≤ 2N/(N+1)`, attaining the bound for `I=A` when `N>1`. At `N=1` this ratio is one. For four tiles with `I=4` and `A=6`, serialization takes 40 time units and overlap takes 28. Speedup relative to the stock `B` can exceed two when the producer itself becomes faster, or approach one if native software already overlaps the work.

In steady state the ideal speedup from overlap alone approaches `(I+A)/max(I,A)`. Evaluate the two service times per tile at the chosen batch. Measure concurrent service as well as isolated service to expose contention for shared bandwidth.

For variable service and a cyclic output ring of `q` slots, job `j` reserves its slot at activation. Let `r_j` be its index input release, `h_j` the last reader's release of that slot, `f_j` the first instant the producer can activate another job, `p_j` the publication of usable IDs, `a_j` the release of main Q/KV and `c_j` the attention completion. With one producer, one in-order consumer and earliest starts, the edges are

$$
u_j=\max(r_j,f_{j-1},h_{j-q}),\qquad
s_j=\max(p_j,a_j,c_{j-1}),\qquad c_j=s_j+A_j .
$$

Missing predecessors have time zero. The ideal two-stage case sets `f_j=p_j=u_j+I_j` and `h_j=c_j`. In the proposed hardware, derive `f_j` from export retirement and the next activation edge. Derive `p_j` from rank publication and any required native merge/formatting. A delayed formatter can postpone attention while the producer starts the next tile. For CSA2, the last of six readers can release much later. Use a durable buffer or include that edge in the full schedule. Multiple consumer CTAs, sharded scans, known-window work and M4's layer lookahead require their actual dependency graph. Sum wall-clock intervals on the critical chain. Simultaneous per-CTA wait counters cannot be added to obtain elapsed time.

## Sizing to a target interval

For a specified mapping and interval, let `CP` be a lower bound on completion time along its longest dependency path, including release times and compulsory stage latencies. For each resource `r`, let `D_r` be compulsory work or traffic in that interval and `C_r` an upper bound on the attainable rate in matching units. Use per-SM work with per-SM service and chip totals with chip service. Then

$$
L=\max\!\left(CP,\max_r D_r/C_r\right),\qquad X\ge L,\qquad B/X\le B/L .
$$

Separate dot MACs by format, weighted or maximum reductions, selector grants, Q/K ports, native issue and attention, translation, fabric, L2 and DRAM traffic. Include preparation, publication, forced IDs, sharding, actual cross-row reuse and competing work at the relevant level. A trace's transfers can bound that specific trace. A bound across alternative schedules needs compulsory demand under all those alternatives. Use independently established capacity limits for the bound and measured service for predictions. For the best of several mappings, use the **minimum** of their valid lower bounds or derive one bound valid for all. Attaining equality requires a legal schedule that sustains the assumed rates while meeting every dependency.

To hide a producer behind a ready consumer with sustainable interval `τ`, require at least `D_dot/τ` MACs/time, `D_head/τ` reduction operations/time and `D_sel/τ` selector grants/time for the chosen tile. At each shared interface the total required traffic from both paths must fit `C_r τ`. Issue enough independent transactions to cover the service latency without exhausting native demand credits. Additional buffering can absorb bursts. It cannot fix an average service deficit. Select the smallest width, row grouping, sharding and queue depth that meet a realizable deadline. Report the achieved fraction of the ceiling `(B/X)/(B/L)=L/X` for the same mapping, together with the stall preventing further improvement.

For scale, the 1 Mi-token Kimi prefill has `32 × 128 × Σ n_j` MACs over its last 1,024 rows. At an *assumed* 170 active SMs, 2.4 GHz and 2,048 useful FP4 MACs per SM clock, this scan alone has a compute floor of about 5.26 ms. This arithmetic excludes selection, preparation, memory stalls, tail utilization and attention. It is a sizing example for this hardware width. Even infinite dot throughput leaves an exposed selection, KV service or dependency deadline intact. [Datapath example](datapath.md#one-implementable-sizing-point) · [Workload definition](workloads.md)

## Dispatch and the non-regression claim

Let the stock feasible schedules be a subset of those on the augmented design. If every such schedule has the same elapsed cost, then minimizing over the larger set gives `T*aug ≤ T*stock`. This requires the same native operating point and availability, including clocks, power budget, occupancy, cache policy and bandwidth, and a native entry with no extra dispatch on its timed path. It only guarantees that the best achievable choice is as good. For example, on an ideal shared link serving one sector per cycle, a native schedule completing in 128 cycles while transferring 128 sectors is already bandwidth limited. If enabling lookahead evicts data and the new schedule transfers 144 sectors, it needs at least 144 cycles even with free scoring.

At graph construction select among the original native graph, serialized offload and ready-tile overlap. Profile by model and arithmetic profile, context, batch, row tile, layout and board operating point. Require a verified numerical path, enough ready work and spare shared service to predict a net gain after dispatch and list delivery. Keep short/all-selected, unsupported, memory-saturated and inconclusive buckets native. A conservative policy compares paired elapsed times with uncertainty and checks held-out shapes before enabling a bucket. Recheck when conditions change. An oracle that picks the best measured arm per input is an evaluation ceiling for dispatch. Report actual policy performance separately, including mispredictions, lookup or retry costs. An enabled policy or a board at a lower clock requires its own non-regression test.

## Comparisons and timing boundaries

| Arm | Execution and interpretation |
| --- | --- |
| **B** | Fastest correct stock graph found at the matched precision. Tune fusion, row tiling, native Top-K, streams, prefetch and all model-legal lookahead. Keep the intact best native path even if its job order differs from S. |
| **S** | Alternate full producer and native consumer phases across the entire request pool. Process ready tiles in parallel within each phase, in groups that fit X's result buffers. Match X's row grouping, tile order, precision, consumer and service policy, and preserve unrelated concurrency and model dependencies. |
| **X** | Allow producer and consumer to overlap across ready tiles and requests with finite queues and shared memory service. Use the steady-state rate ratios above. For equal finite work report elapsed-time ratios `S/X` and `B/X`. Use a separately serialized native arm with S's job order for producer attribution. |
| Controls | Native bypass on the augmented design, compute-only/selector-only ablations, the previous warp-fed reducer, whole rows versus candidate shards, and frozen IDs with the same native consumer. The fixed V4 simulator is a comparison on its supported shapes. A zero-cost index or infinite-bandwidth model is an ideal limit. |

On stock SM120 run the native indexer alone, attention alone and both concurrently on independent ready tiles. Hold geometry and inputs fixed and include a same-format tensor control alongside the workload's actual mixed formats. Record joint wall time, tensor issue, resident CTAs, registers, shared memory and cache/DRAM service. This determines how much native concurrency already exists and which service the extra engine frees. Compare the measured joint schedule when selecting B. For a deployment comparison across acceptable precisions, disclose the accuracy criterion, validate the resulting outputs and use the fastest qualifying stock path as an additional denominator.

Cache updates, projections, quantization, packing, list conversion, global merge, publication, KV gathers, dequantization and the final output (including LSE or gating when required) belong inside the comparison wherever either schedule incurs them. A prepared-input replay measures a narrower interval. For CSA2 time one production and six actual dependent consumers. For M4 begin at the pre-MoE source two layers earlier and include the intervening work and native prefetch. Run the cached prefill sweep, single-request decode latency and throughput with multiple independent requests. For a full-model claim time the complete model under the same workload, or report the operator share and label the projection.

Use SM120 hardware for **native** measurements. Record board, active SMs, clocks, power cap, cache state, input hashes, kernel versions and actual executed precision. The RTX 5080 is the default experiment board. RTX 5090 comparisons use their own calibrated native baseline. Alternate paired runs and report median, dispersion, confidence bounds and sample count. A modified-SM speedup requires a validated model or hardware implementation. Keep board measurements, modeled predictions and mathematical limits identifiable.

## What to validate

| Test | Observable result |
| --- | --- |
| Scores and exact winners | Use precision-matched oracles, signed non-dyadic weights, near-cutoff cancellation, all-negative max inputs, equal stored scores, masked high values and ragged rows. Compare scores, exact strict winners, legal ties, output order, padding, final attention and LSE. |
| Partitioning | Put every Top-2048 winner in one shard, put cutoff ties across shards and include empty shards. The merge must match exhaustive ranking. Exercise both ID tiebreak directions and multiple independent rows sharing keys. |
| Workload boundaries | Test pooled lengths 2,051/2,052, ERNIE 128/129, Kimi's current token, CSA2 odd/even compression and a reader delayed through layer 7. For M4 test overlapping forced ranges, a partial frontier with the worst ordinary score and a winning head/center away from the first. |
| Progress | Fill both descriptor slots, winner pages and the result ring. Pause an SM, delay the final payload store, a formatter and the last consumer. Check backpressure, `BUSY`, generation-safe release/acquire, no partial ID visibility and safe reclamation on the specified edge. |
| End-to-end attribution | Trace each row's true release, submit, first/last score, rank-ready, IDs-ready, gather, final output and slot release. Record first output, steady interval, total drain, useful MACs, selector grants, actual bytes by interface and attention service alone versus concurrent. |
| Operating point | Run fixed-clock and equal-board-power comparisons, with the unit idle and active. Track native issue/occupancy, frequency and native-only workloads including HCA. Price extra storage, ports, logic and wiring by synthesis and timing closure. Report the gap to the bound and any regression by shape. |

The checked-in hybrid CSA model targets an earlier machine. Calibration, held-out predictions, RTL checks and synthesis for this design are evaluation work. [Existing model scope](../../model/hybrid/workloads/csa/README.md) · [Experiment levels](../../experiments/README.md)
