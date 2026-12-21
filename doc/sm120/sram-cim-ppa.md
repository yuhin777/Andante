# Throughput, area and timing checks

The [E5 projection](../../experiments/level2-sm120/e5-projection/README.md) pairs direct [E4 Native measurements](../../experiments/level2-sm120/e4-operator/README.md) with an asynchronous indexer using SRAM-CIM in both scoring and selection. Only the native path runs on stock GPU hardware. The stage model charges every stop and uses an explicit local clock. The asynchronous speedup includes overlap and dedicated hardware. The comparison gives no timing credit for the location of a multiplier.

## Throughput ceiling

The nominal projection assumes the indexer shares the RTX 5090 SM clock. [E5](../../experiments/level2-sm120/e07-design-space/README.md#scheduling-and-traffic-assumptions) uses one representative frequency from the native confirmation runs and keeps the calibrated memory delays in real time. Sustaining that frequency with both SRAM-CIM arrays active requires separate timing and power checks.

### Prepared sparse batch

The [primary replay](../../experiments/level2-sm120/e07-design-space/sram-cim/prepared_batch.py)
starts with every request's Main and Indexer inputs ready, including the
published KV cache. End after the final consumer has produced every head
and required LSE and all readers have retired. Exclude input projections,
normalization, RoPE, compression, quantization, Main KV preparation and
appends, and output projection. Include launches, synchronization, handoff,
contention, pipeline fill and drain.

The measured [layout adapter](../../experiments/level2-sm120/e05-operator/prefill/native/convert.py)
copies packed query bytes, scales and FP32 weights into query blocks and
reorders the already quantized index-key suffix. The contiguous index
history must already be in canonical order. The five byte copies neither
requantize inputs nor write the Main KV cache. They execute before any scan.
Each request reads and writes its query and index suffix once. The recorded
copy duration includes both transfers. Do not add a second bandwidth
delay for those bytes. The separate no-copy diagnostic assumes the input
producer can supply the canonical layout directly.

Run the finite scheduler with zero preparation time and bytes. Charge Q
programming, key delivery, scoring and Top-k, one write and one consumer
read of each ID, writer retirement and the request join. The native service
covers mapping, KV gather and sparse attention. Its measured isolated time
already includes memory service. As combined scan and consumer offers exceed
the L2 or DRAM budget, the scheduler slows their shared service clock.
The per-client losses overlap and cannot be added to the resulting time.

```text
B = number of requests
C = recurring layout conversion per request
D = submission and synchronization allowance per request
T = time from first scan through final drain in the finite scheduler

Andante time = B × (C + D) + T
```

Serial drains every request before indexing the next. Async fills idle
indexers and overlaps them with one native consumer grid. At B=1 the arms
coincide. Report Serial / Async for identical inputs. Use only directly
measured Native batches with the same prepared boundary, work, batch and
offset to compute Native / Serial and Native / Async. Preserve model input
provenance separately from the Native measurement. A marked interval
beginning after only the first preparation can include the other requests'
preparation. Neither that interval nor a steady throughput supplies the
finite prepared Native time.

### Calibration and scope

Calibrate mapping plus attention and the adapter from independent B=1
probes on the same GPU as the finite Native measurement. The core Native
arm runs each request through indexing, mapping and attention on one
stream. The dedicated Serial arm follows the same order. Their ratio
includes differences in kernel implementation, layout and list handoff.
Serial / Async holds the Andante configuration and workload fixed. It
captures producer refill, overlap, resource contention and synchronization.
For a separate competitiveness check take the lowest directly measured
median over Native Serial, Pipeline, Barrier and Batched at each offset.
The retired two-policy rule selected between Serial and Pipeline only.

The model repeats a representative tile trace and consumer time across
the batch. Five profiles through 512 Ki use the same eight-row score
template for each offset of a shape. A.X, dots3 and all 1 Mi shapes use
the archived continuous request-zero traces for each offset. Match the
prepared operands and winners before reuse. The acquisition's legacy
stop counters provide a regression check only. Equal winners alone do
not imply equal stop timing. Request-specific stalls can differ.

The 2,730 MHz assumption, 136 sector credits and 32 µs per request for
submission and synchronization stay fixed across projections. Main
service includes internal copies and mapping. The shared bandwidth model
uses logical traffic and does not independently replay every map,
scratch or copy transaction. Treat the all-external case as a sensitivity
test. Stock hardware measures only Native and the calibration probes.

### Historical complete operator

Compare the [complete operator](../../experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py)
from preparation through the final output. Use the faster of the two
21-sample median Native graph durations per input offset. Native can order
its work independently. Its serial graph runs each request through all
stages. Its pipeline overlaps preparation and indexing with earlier native
consumers. Both timings include fill, synchronization on the device and
drain. Neither measures the Andante preparation barrier. Keep the separate
Native estimate from isolated stage times as a sensitivity check.

Both Andante arms start with all requests present. Finish the entire batch
of preparations and layout conversions. Then use [continuous issue](datapath.md#continuous-issue-model)
and one join per request for the same private ID arrays. Serial waits for
each mapping and attention grid to finish before the next scan. Async can
fill idle indexers from another request and run its scans alongside a
native grid. All times below use microseconds.

```text
B = number of requests
P = preparation plus conversion per request
D = submission and synchronization allowance per request
R = total tile residency through writer retirement in local clocks
f = local cycles per microsecond
A = total native mapping and attention time without contention
M = max(sparse L2 bytes / L2 rate, sparse external bytes / DRAM rate)

batch time = B × (P + D) + simulated sparse time through final drain
lower bound = B × (P + D) + max(R / (170 f), A, M)
```

Compute residency, native work and sparse traffic over the full batch.
The lower bound omits dependency gaps, fill, joins and terminal imbalance.
The simulator checks this bound. It includes contention, writer visibility
and the last consumer wave once. The per-request allowance is added outside
the core timestamps. It includes the assumed control cost of entering and
leaving the batch. There is no extra timestamp for host delivery.

Divide Native time by Serial time for the dedicated indexer comparison,
Serial by Async for the scheduling effect and Native by Async for the
complete result. Compute ratios before taking medians across offsets.
Scheduling includes recovery of idle indexers as well as overlap with
native consumers. Native's own internal ordering can affect the first
comparison. Keep each unaggregated ratio and every slowdown.

Within one modeled batch all requests repeat one tile trace and the same
isolated native service costs. Per-offset traces represent request zero.
Shapes using shared scores repeat that score set at each exact causal
frontier. The replay tests bandwidth competition and scheduling under these
conditions. It does not capture the distribution of per-request selector
costs, mixed lengths or real cache residency.

### Historical replenished window

One request appends 1,024 original rows. Let T be the native steady interval, P the native preparation plus recurring conversion service, A the native mapping and attention service, and f the assumed indexer clock in cycles per microsecond. Use the exact visible prefixes V of the matched profile. The compute ideal allows every SM to issue 16 D128 dots each clock. It keeps native preparation and attention mutually exclusive, allows perfect overlap of independent requests and omits selector, refill and dispatch costs.

```text
W          = H × sum(V[r]) / 16             useful compute beats
D          = W / (170 f)                    peak scoring interval
I          = max(D, P + A)                  ideal interval
speedup*   = T / I
speedup    = T / E                          E is predicted complete service
attainment = I / E
```

Let M be the larger of the total L2 and external bytes divided by their respective service rates. Include preparation, queries, keys, ID traffic, main I/O and every consumer head pass. A second ceiling is `T / max(I,M)`. Both bounds depend on the assumed clock and services. Always report absolute speedup and frequency alongside attainment. A slower clock can lower the ideal itself.

## Charging the historical schedule

Per tile, pay for submission, Q programming and one selector start. Use the [four-slot recurrence](datapath.md#key-delivery) for fixed-latency contiguous reads. Include all four load clocks per key and every padded position. Charge each [nonfinal stop](sram-cim.md#selector-service-bound) once, including all merges in that stop. Pay the final tail, end command, row checks, residual selection, two clocks per ID and one store visibility delay L. The SM is available after its own writes retire. For a request, charge one completion event of L+1 clocks after the last writer releases its engine. This event uses reserved launch service. Its latency is an assumption. Give no speedup credit for the smaller descriptor.

Use the [scheduler](../../sm120/model/runtime/prefill.hpp) to overlap native and indexing stages. It amortizes producer bytes over scan service, including stops. Retirement and join use wall time. The model does not resolve burst phase, cache sets or inter-SM skew. Let R be total tile residency in clocks through writer retirement before cross-client contention. The [driver](../../experiments/level2-sm120/e07-design-space/sram-cim/ceiling.py) takes the maximum of the finite-window interval, `R / (170 f)`, P+A and M before adding dispatch cost. This avoids borrowing unfinished work from the next request.

The original five-profile trace repeats eight synthetic queries per profile at each tile's exact causal limits. The [expanded replay](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md) also accepts per-offset traces from E5. Keep each input's own selector trace and causal limits. A shorter score file cannot supply an extended prefix. Use no post-seed writes and all post-seed writes as score-order sensitivity cases. Hold native service fixed. Retain points below parity. Check locality and joint service on a real implementation before assuming the favorable regime.

## Group stops and request completion

Every case uses 16-key group stops and the [request join](programming-model.md#output-and-completion). Replay thresholds and admissions from binary32 scores. Preserve the data acknowledgement latency and charge the completion event once. Check the first eligible reuse edge, request isolation and overlap with the next request. Only the historical throughput control permits preparation during an earlier scan.

## Top-k controls

Compare the nominal model with two cases at identical scores, post-seed writes, resident queries, key service and clocks. The scalar timing control charges 10N+136 cycles per merge for eight successive nibble histograms. The second control keeps the binary search and spaces group issues two clocks apart. For spacing q and L groups, each pass takes (L−1)q+4 clocks, including both returns and the decision. All cases keep the same 2N compaction allowance.

Compare paired predicted service intervals before aggregating input offsets. A shorter selection stop can increase interference with a native grid. Report any regression. A faster group search depends on parallel lane sensing and local reduction. It cannot by itself establish a benefit over a conventional banked implementation providing the same group rate. Compare equivalent external masking and counting at matched throughput, including the cost of transporting the sensed bits.

## Physical checks

- Compare the 64 resident slices with ordinary local SRAM feeding equivalent E2M1 logic at the same precision, issue rate and input activity. Hold the selector, K delivery and native schedule fixed. Price Q programming, read isolation, product gates, group trees, the 16-way key distribution, both alignment stages, feedback, metadata and stalls. A behavioral array or an ordinary read followed by external gates does not characterize in-memory computation.
- Characterize the single record port for 640 groups of 32 lanes, each holding 52 bits. Include scalar lane selects, bit sensing, split gates, 640 B of local mask storage with old-data reads, population count, locally latched copy, comparison and ID export. Check split-to-split and scalar-to-split timing. A mask read plus overwrite on each split is an explicit requirement. If the masks need a second access, rerun at the achieved group interval.
- The logic screen maps only the external selector controller with one black-box candidate SRAM-CIM under an ideal 2 ns register clock in Nangate45 typical. The macro includes logic that used to sit outside the memory. Comparing controller areas cannot establish total savings. The faster engine clocks in the traffic study are scenario inputs. Include both custom arrays, four key banks, metadata, FP32 epilogues, registers, interconnect and all physical SM sites in a full implementation.
- Confirm computation with full RTL including scale faults, inactive rows, stalled responses, group launch, in-flight drain, DMA and request completion. Check exact K64 results, scores, selected IDs and native attention outputs. Replay mixed requests with measured conversion, issue, clock, thermal and memory behavior. Verify a common saturation plateau before reporting peak throughput.
