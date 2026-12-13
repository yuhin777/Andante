# Throughput, area and timing checks

The [E7 experiment](../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) joins an archived operator reference with a proposed asynchronous SRAM-CIM scorer. Only the native path runs on stock GPU hardware. The stage model charges every stop and uses an explicit local clock. The asynchronous speedup includes overlap and dedicated hardware. The comparison gives no timing credit for the location of a multiplier.

## Throughput ceiling

One request appends 1,024 original rows. Let T be the native steady interval, P the native preparation plus recurring conversion service, A the native mapping and attention service, and f the assumed indexer clock in cycles per microsecond. Use the exact visible prefixes V of the matched profile. The compute ideal allows every SM to issue 16 D128 dots each clock. It keeps native preparation and attention mutually exclusive, allows perfect overlap of independent requests and omits selector, refill and dispatch costs.

```text
W          = H × sum(V[r]) / 16             useful compute beats
D          = W / (170 f)                    peak scoring interval
I          = max(D, P + A)                  ideal interval
speedup*   = T / I
speedup    = T / E                          E is predicted complete service
attainment = I / E
```

Let M be the larger of the total L2 and external bytes divided by their respective service rates. Include preparation, queries, keys, ID and status traffic, main I/O and every consumer head pass. A second ceiling is `T / max(I,M)`. Both bounds depend on the assumed clock and services. Always report absolute speedup and frequency alongside attainment. A slower clock can lower the ideal itself.

## Charging the implemented schedule

Per tile, pay for submission, Q programming and one selector start. Use the [four-slot recurrence](datapath.md#key-delivery) for fixed-latency contiguous reads. Include all four load clocks per key and every padded position. Add [all full merge stops](sram-cim.md#selector-service-bound). After scoring, reserve the arithmetic tail, end command, eight row checks, remaining merges, two clocks per ID and visibility of both data and release. Keep the producer occupied through publication.

Use the [scheduler](../../model/sm120/runtime/prefill.hpp) to model overlapping native and indexing stages with aggregate traffic. It amortizes producer bytes over scan service, including stops. Publication uses a reserved time budget. The model does not resolve burst phase, cache sets or inter-SM skew. Let R be total local tile residency in clocks before cross-client contention, including publication. The [driver](../../experiments/level2-sm120/e07-design-space/sram-cim/ceiling.py) takes the maximum of the finite-window interval, `R / (170 f)`, P+A and M before adding dispatch cost. This avoids borrowing unfinished work from the next request.

The sampled selector trace repeats eight synthetic queries per profile at each tile's exact causal limits. The lower and upper work controls hold the native reference fixed and vary only the number of admitted candidates. They test sensitivity to score order. They are not measured executions of the two input extremes. Retain points below parity. Check locality and joint service on a real implementation before assuming the favorable regime.

## Physical checks

- Compare the 64 resident slices with ordinary local SRAM feeding equivalent E2M1 logic at the same precision, issue rate and input activity. Hold the selector, K delivery and native schedule fixed. Price Q programming, read isolation, product gates, group trees, the 16-way key distribution, both alignment stages, feedback, metadata and stalls. A behavioral array or an ordinary read followed by external gates does not characterize in-memory computation.
- Compile the 20,480 × 51-bit single-port record store at actual available widths and depths. At 64 bits per word it alone occupies 160 KiB of raw bit capacity. Include four key banks, metadata, the scalar datapath, eight FP32 reduction lanes, registers, interconnect and all physical SM sites. Logical byte savings do not imply a proportional die-area saving.
- The logic screen maps only the scalar selector with one black-box record RAM under an ideal 2 ns register clock in Nangate45 typical. It excludes SRAM arcs, wires and all scoring logic. The faster engine clocks in the traffic study are scenario inputs. Characterize the product macros and place and route a whole engine before claiming timing, energy or density.
- Confirm computation with full RTL including scale faults, inactive rows, stalled responses, held pipeline tokens, DMA and publication. Check exact K64 results, scores, selected IDs and native attention outputs. Replay mixed requests with measured conversion, issue, clock, thermal and memory behavior. Verify a common saturation plateau before reporting peak throughput.
