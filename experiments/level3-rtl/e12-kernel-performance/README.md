# E12. RTL kernel performance

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md) and use the same event definitions as [E5](../../level2-sm120/e05-operator/README.md).

For baseline and Andante, record the three timestamps, both elapsed cycle counts, and each design’s clock when converting to time. Identify the sparse-path ratio and its tested scale for any E15 comparison.

## OpenBPU4 scalar execution

Use the [SIMT microbenchmarks](simt-fpu/) for matched instruction streams and tag sensitivity on the eight-lane core. The [analytical model](openbpu4_cycles.py) estimates prepared-input operator costs under the [documented schedules](../../../doc/andante-openbpu4/analysis.md). Neither exercise supplies complete-operator timing.

## OpenBPU4 CSA

Use the [executable native and IDX replays](csa/) to measure prepared-input CSA, including exact 64-head selection and the shared BF16 consumer. The [calibration procedure](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model) separates the observed launch, sparse interval and two-wave extrapolation. The earlier analytical CSA schedule remains available for comparison.

### Trimmed RTL simulation plan

For fast-turnaround `ENABLE_IDX=0` vs. `ENABLE_IDX=1` Verilator sweeps across both `2-core, DOT_P=2, 128 KiB L2` and `4-core, DOT_P=4, 256 KiB L2` clusters, follow the [OpenBPU4 trimmed RTL simulation plan](openbpu4-rtl-sim-plan.md) and its companion [E11 subsystem timing](../e11-subsystem-timing/README.md) campaign. The plan combines `2`-wave-per-core trimming (`Q = 2 * NUM_CORES`, plus `Q = 1` decode and `1c Q = 3` holdouts) with ratio-preserving scan/attention co-scaling above hardware selector cutoffs: **`CSA-Fast`** (`H = 32 Ki`, `J = 8,192`, `1` attention batch of `16` heads at full `D = 512`, `L = 640`, preserving the exact `1.600` `IDX/Attention` beat ratio at `64×–128×` fewer cycles than `128`-query `128 Ki`) and **`MSA-Fast`** (`R = 8`, `b = 128` historical blocks at `H = 16,512`, `H_attn = 8`, `K_sel = 4` with all `16` exported IDs oracle-checked, matching the `128 Ki` `0.4995` dot ratio at `0.500` with `32×` smaller per-job work). Keep trimmed `2`-wave cycles, calibrated `128`-query forecasts, and unscaled full-attention anchors strictly separate.

## Paired operator replays

At final context lengths of 32 and 128 Ki original tokens, run the following cases on the fastest legal two-native-core schedule and on Andante. Use the same sequence positions and causal bounds for both. A prefill case uses the last 128 consecutive queries of one sequence. A decode case starts with a populated cache and computes only the final query. Report completed query positions over all required heads. Keep independent-sequence throughput as a separate measurement.

| Workload | Cached prefill | Single-query decode |
| --- | --- | --- |
| MiniMax M3 MSA | Score up to 32 rows together within each of four KV heads. Run all 16 attention heads per KV head. Measure actual selected-block sharing and charge any inversion into block-to-query lists. | One row per KV head, with four independent Key streams. Include every head and the causal prefix of the forced local block. |
| DeepSeek V4 Flash CSA | Score up to four rows together with 64 index heads per row. Attend to each row's selected compressed entries and separate local window. | One row with all 64 index heads. Measure the latency through the final attention output with no later query available for overlap. |

Pin the source tensors or generator and seed, cache layouts, page tables and tie rule. Record the QK/softmax/PV accumulation order, rounding, output precision and independent reference used for the final attention comparison. Both implementations score and select from their own computed results. Check scores against the native lower-then-upper K64 contract and the specified block maximum or weighted FP32 reduction. Check exact selected counts, IDs, translated addresses and final BF16 outputs against the same precision oracle. Where the source backend rounds differently, record its ID agreement and output error separately. A reduced [MSA acceptance fixture](../../../integration/vortex/msa/README.md) exercises one head, three blocks and two selected IDs. The full replay uses up to 15 historical winners plus the forced local block.

Start complete-operator timing at preparation for the new queries and cache updates. Include any projection, compression, scale repacking, operand layout conversion and descriptor setup needed by that implementation, through the final output store. Identify the pre-existing cache state. For prepared-input fixtures, time the sparse path from the first Indexer QK start and report complete-operator timing as pending until preparation is included. Report cold fill, intervals between completed prefill groups and final drain separately. Enable cross-group overlap only when independent work and the requisite storage are available. For the [worked 128 Ki schedules](../../../doc/andante-vortex/proposal.md#native-prefill-and-single-row-decode), match the stated service or record deviations. Trace first and last Key return, first and last dot issue, FIFO reservations, selector-tile close and merge completion, ID-slot fill and the per-target final grant and event. In single-row CSA compare the measured tile interval with the 512-issue input and 516-edge merge budget.

## Andante v1 winner-to-panel timing

For the gather-only control, replay the same recorded DeepSeek CSA Top-512 lists, page tables, KV layout and local windows through the kernel and the existing DXA. Program descriptor slots for the source layouts before the timed gather. Check every accepted copy against the reference physical slot, source element coordinate, destination panel and byte count. The compressed global pool and the contiguous logical local window use their respective page tables. Split a window at physical discontinuities. For MiniMax, check 128-token block expansion, the forced local block and the causal tail.

One reproducible input is the archived capture `csa-sm120-20261129T082233Z`, using the last 128 query rows of `h128k.jsonl` with its `h128k.inputs` manifest and page maps. In the recorded winner order the 65,536 global IDs form 64,507 physically consecutive runs when counted separately per row. A run continues if the next physical slot is exactly the previous slot plus one. These are slot-locality counts. Descriptor extent, data and scale layout, and the destination panel determine which copies the kernel can combine.

For the [area and reuse comparison](../e13-ppa/README.md), record how many ready queries share the same physical index Key stream, L2-to-indexer bytes versus DRAM bytes, and the first and last publication and consumption times. Count distinct copies within a group, including scales. For MSA also record the number of queries consuming each *selected attention* panel, useful BF16 M rows per issued MMA, and actual MMA count. Queries can share the candidate scan and still select disjoint KV blocks. For CSA, trace the final input tile, last retained merge, ID reorder, slot fill, target SMEM grants, local barrier and first panel readiness. Attribute stalls on a full FIFO, both occupied result slots and an unavailable merge engine separately.

Use the return from the local winner-barrier wait as the time origin for each core and group. Record the final read of the winner IDs for result-buffer reuse. Trace each required K or V panel through these events.

| Event | Edge to record |
| --- | --- |
| Packed data and scale arrival | Record the last SMEM write making the packed values visible and, when scales are copied separately, the last write making the scales visible. The later edge is the packed panel arrival. For a panel with no separate scales, use the values edge alone. |
| Copy wait return | For each warp reading copied bytes, record the return from its wait for each contributing phase. A panel can arrive before another copy in its batch finishes. [DXA copy barrier batches](../../../doc/andante-vortex/supported_instructions.md#dxa-copy-barrier-batches) |
| BF16 panel ready | The first edge on which the consuming warp may use the panel in the required BF16 layout. For converted panels, include unpacking, scaling or reordering, visibility of all BF16 stores, and any required producer-to-consumer synchronization. For prepacked BF16 in the required layout, conversion takes zero cycles. Readiness still includes the copy wait and any required handoff. |
| Consumption | Record the first accepted MMA that uses the panel and the last operand read from its SMEM slot. Wait for every MMA using the slot to complete before overwriting it. |

Report elapsed cycles to the first and last packed arrivals and to the first and last BF16-ready panels. Identify the panel at each endpoint. Collect the following counts per core using identical input order, SMEM space, descriptor shapes and memory service.

| Counter | Sampling condition |
| --- | --- |
| Issue starvation | A further copy is needed, its destination and barrier resources are available, DXA can accept it, and the warp presents no request. Break down warp time spent on page lookup, coordinate calculation and issue scheduling. |
| Outstanding memory wait | An accepted read is outstanding and the next panel the consumer needs is waiting for its data. Record outstanding depth, response latency and physical transactions. |
| Backpressure and local write delay | Sample warp issue, front-end queue acceptance and worker start separately. Record setup/worker occupancy, line-tag exhaustion, waits for destination reuse, and returned data waiting for an SMEM grant. |
| Panel preparation | Record copy-phase waits, unpack/scale/reorder work, BF16 stores waiting to become visible, and producer-to-consumer synchronization. Identify the phases and any other panels that delay the required wait. |
| Consumer stall | The BF16 consumer could otherwise advance but its next panel is unavailable. Trace the blocking dependency back to copy issue, memory service, local writes, panel preparation or synchronization. Record any further delay from BF16 readiness to MMA acceptance separately. |

Issue, memory service, conversion and waits can overlap across fragments and panels. Report stage activity and intersections separately. Count each exposed consumer-stall cycle once, following the dependency that gates progress. If blockers tie, record the cycle once as a tie. Also report group output intervals and full-operator cycles to capture overlap across groups.

To quantify the opportunity for an optional indexed-gather DXA entry point, compare the software issuer against a timing-model replay that presents its next pretranslated copy as soon as all original dependencies permit. Preserve page-table lookup traffic and its service on the shared memory system, copy order, bounded barrier batches and waits, conversion work and its SMEM traffic, buffer lifetimes, DXA outstanding limits and downstream arbitration. If the model also removes page-table traffic, report that result as a combined translation-and-issue upper bound. Report changes in packed arrival, BF16 readiness, consumer stalls and final output time. Compute coalescing opportunities only after page translation, checking physical contiguity, descriptor extent and destination layout. A reduction in issue stalls that shortens the critical path supports evaluating batch issue. Persistent memory waits call for examining outstanding depth and locality.
