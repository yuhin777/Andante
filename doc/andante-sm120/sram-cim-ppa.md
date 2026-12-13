# Throughput, area and timing checks

The [E7 experiment](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) joins an archived operator reference with an asynchronous indexer using SRAM-CIM in both scoring and selection. Only the native path runs on stock GPU hardware. The stage model charges every stop and uses an explicit local clock. The asynchronous speedup includes overlap and dedicated hardware. The comparison gives no timing credit for the location of a multiplier.

## Throughput ceiling

The nominal projection assumes the indexer shares the RTX 5090 SM clock. [E7](../../experiments/level2-sm120/e07-design-space/README.md#scheduling-and-traffic-assumptions) uses one representative frequency from the native confirmation runs and keeps the calibrated memory delays in real time. Sustaining that frequency with both SRAM-CIM arrays active requires separate timing and power checks.

One request appends 1,024 original rows. Let T be the native steady interval, P the native preparation plus recurring conversion service, A the native mapping and attention service, and f the assumed indexer clock in cycles per microsecond. Use the exact visible prefixes V of the matched profile. The compute ideal allows every SM to issue 16 D128 dots each clock. It keeps native preparation and attention mutually exclusive, allows perfect overlap of independent requests and omits selector, refill and dispatch costs.

```text
W          = H × sum(V[r]) / 16             useful compute beats
D          = W / (170 f)                    peak scoring interval
I          = max(D, P + A)                  ideal interval
speedup*   = T / I
speedup    = T / E                          E is predicted complete service
attainment = I / E
```

Let M be the larger of the total L2 and external bytes divided by their respective service rates. Include preparation, queries, keys, ID traffic, any control-case status lines, main I/O and every consumer head pass. A second ceiling is `T / max(I,M)`. Both bounds depend on the assumed clock and services. Always report absolute speedup and frequency alongside attainment. A slower clock can lower the ideal itself.

## Charging the implemented schedule

Per tile, pay for submission, Q programming and one selector start. Use the [four-slot recurrence](datapath.md#key-delivery) for fixed-latency contiguous reads. Include all four load clocks per key and every padded position. Charge each [nonfinal stop](sram-cim.md#selector-service-bound) once, including all merges in that stop. Pay the final tail, end command, row checks, residual selection, two clocks per ID and one store visibility delay L. The SM is available after its own writes retire. For a request, charge one completion event of L+1 clocks after the last writer releases its engine. This event uses reserved launch service. Its latency is an assumption. Give no speedup credit for the smaller descriptor.

Use the [scheduler](../../model/sm120/runtime/prefill.hpp) to overlap native and indexing stages. It amortizes producer bytes over scan service, including stops. Retirement and join use wall time. The model does not resolve burst phase, cache sets or inter-SM skew. Let R be total tile residency in clocks through writer retirement before cross-client contention. The [driver](../../experiments/level2-sm120/e07-design-space/sram-cim/ceiling.py) takes the maximum of the finite-window interval, `R / (170 f)`, P+A and M before adding dispatch cost. This avoids borrowing unfinished work from the next request.

The sampled selector trace repeats eight synthetic queries per profile at each tile's exact causal limits. Use no post-seed writes and all post-seed writes as score-order sensitivity cases. Hold native service fixed. Retain points below parity. Check locality and joint service on a real implementation before assuming the favorable regime.

## Group stops and request completion

Compare three schedules at the same clock, score file, causal limits and native input offsets.

1. `previous` reproduces the [full-row freeze and per-tile release](https://github.com/yuhin777/Andante/blob/0f5c6577b4da86de5f9c7dba948d63d2b246acff/doc/andante-sm120/programming-model.md). Each tile holds its SM for 2L+1 clocks after export. Charge one status sector each way.
2. `group_only` replays the 16-key stop rule. Recompute thresholds and admissions from binary32 scores because a different merge can change the next cutoff. Retain the previous tile protocol.
3. `nominal` uses the same group trace and [request join](programming-model.md#output-and-completion). Remove both per-tile status sectors. Preserve the data acknowledgement latency and charge the completion event once. Check the first eligible reuse edge, no cross-request mixing and overlap with preparation and the next request.

## Top-k controls

Compare the nominal model with two cases at identical scores, post-seed writes, resident queries, key service and clocks. The scalar control uses the [previous word-at-a-time implementation](https://github.com/yuhin777/Andante/blob/26732f32434a527db024cbd0c2cf8d814f82c298/doc/andante-sm120/sram-cim.md) with eight nibble histograms in succession. Its merge cost is 10N+136. The second control keeps the new binary search and spaces group issues two clocks apart. For spacing q and L groups, each pass takes (L−1)q+4 clocks, including both returns and the decision. All cases keep the same 2N compaction allowance.

Compare paired predicted service intervals before aggregating input offsets. A shorter selection stop can increase interference with a native grid. Report any regression. A faster group search depends on parallel lane sensing and local reduction. It cannot by itself establish a benefit over a conventional banked implementation providing the same group rate. Compare equivalent external masking and counting at matched throughput, including the cost of transporting the sensed bits.

## Physical checks

- Compare the 64 resident slices with ordinary local SRAM feeding equivalent E2M1 logic at the same precision, issue rate and input activity. Hold the selector, K delivery and native schedule fixed. Price Q programming, read isolation, product gates, group trees, the 16-way key distribution, both alignment stages, feedback, metadata and stalls. A behavioral array or an ordinary read followed by external gates does not characterize in-memory computation.
- Characterize the single record port for 640 groups of 32 lanes, each holding 51 bits. Include scalar lane selects, bit sensing, split gates, 640 B of local mask storage with old-data reads, population count, locally latched copy, comparison and ID export. Check split-to-split and scalar-to-split timing. A mask read plus overwrite on each split is an explicit requirement. If the masks need a second access, rerun at the achieved group interval.
- The logic screen maps only the external selector controller with one black-box candidate SRAM-CIM under an ideal 2 ns register clock in Nangate45 typical. The macro includes logic that used to sit outside the memory. Comparing controller areas cannot establish total savings. The faster engine clocks in the traffic study are scenario inputs. Include both custom arrays, four key banks, metadata, FP32 epilogues, registers, interconnect and all physical SM sites in a full implementation.
- Confirm computation with full RTL including scale faults, inactive rows, stalled responses, group launch, in-flight drain, DMA and request completion. Check exact K64 results, scores, selected IDs and native attention outputs. Replay mixed requests with measured conversion, issue, clock, thermal and memory behavior. Verify a common saturation plateau before reporting peak throughput.
