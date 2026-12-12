# Throughput, area and timing checks

Use the [E7 drivers](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) to test the [chosen design](README.md). The timing model predicts a complete synthetic layer. The RTL experiment checks threshold selection. Neither establishes physical SRAM-BCAM performance.

## Throughput ceiling

Use the same active request count, suffix, precision, layer inputs, outputs and LSE on both arms. Count an original row once. For one 1,024-row request let T be the native steady interval, P the native preparation plus recurring conversion service, A the native mapping and attention service, and f the assumed engine frequency. Each eligible candidate needs H D128 dots. At peak, 16 columns produce 16 dots per clock.

```text
W          = H × sum(V[r]) / 16                   useful engine clocks
D          = W / (170 f)                          ideal with all 170 engines active
D_X        = W / (X f)                            X permitted producers
I          = max(D, P + A)                        ideal interval
speedup*   = T / I
speedup    = T / E                                E is estimated complete service
attainment = I / E
```

The ideal allows perfect overlap across requests, no contention, no exposed selection, submission or publication, and no wasted lanes. It keeps the native preparation and attention services mutually exclusive. The reference always uses all 170 engines, independent of the software issue limit. The ceiling is conditional on those services and on exhaustive scoring. A different native kernel, concurrent preparation and attention, or an approximation requires new bounds.

For a second bound let M be the larger of L2 bytes divided by L2 service and external bytes divided by DRAM service per request. Include preparation, queries, keys, results, status, main I/O and all KV head passes. Then `T / max(I, M)` is a traffic-constrained ceiling. Keep I/E as the primary comparison even when memory service is limiting. The [driver](../../experiments/level2-sm120/e07-design-space/sram-cim/ceiling.py) applies `max(D_X, P+A, M)` as a steady-state floor before exposed dispatch cost J. It charges every L2 visit. External traffic ranges from explicit locality scenarios to a fully external stress test. The fractions are inputs to the model. Only observed counters on the target could establish the actual shares.

A 90% diagnostic target requires `E ≤ I/0.90`. Two necessary conditions are

```text
X ≥ ceil(W / (f × (I/0.90 − J)))
M ≤ I/0.90 − J
```

The available interval must be positive. These checks omit transient contention and wasted cycles. Report shortfalls at the same reference and include points slower than native.

## Why these sizes

- **Producers.** Equip every SM. For 1,024 causal rows, `sum(V) = 256 × (L − 513)` for fully prepared pooled or compressed histories. For token scans use `1,024 × (L − 511.5 − w)` where w is 128 for ERNIE and zero for Kimi and Mistral at the study lengths. Long token scans can need more concurrent engines than one request's 128 tiles. Dispatch from the next prepared request without a device-wide scan barrier.
- **Rows and issue.** Eight rows amortize one index-key read across eight queries. E7 also simulates four rows with enough refill slots and credits to isolate the extra traffic. It keeps the 16 dot columns fixed. Eight columns or a single time-shared K64 stage per column would double D_X.
- **Selector.** A uniformly staggered run must be a multiple of 128 entries for eight rows on 16-rank slots. The most demanding combination is H32 and k=2,048. A 1,152-entry run needs `21×100+236 = 2,336` active edges but supplies only `71×31 = 2,201`. Each extra 128 entries costs 84 more active edges and supplies 248. At 1,280 the required 2,420 fit in 2,449. A further cycle per source line in every pass would miss the deadline. The [five-phase compactor](sram-cim.md#stable-compaction) uses separate rank and ID ports together.
- **Bank shape.** Price 872-row rank planes, the 96-bit high ID slice and the 104-row working bank at actual compiler depths. A single port avoids response arbitration but requires consecutive search/write turnaround. If turnaround fails, a diagnostic two-bank control can select bank j[1], use row {j[6:2],j[0]} and move writeback to +4. Simultaneous search of j and write of j−2 would use opposite banks. Recheck the complete calendar and wiring before any change.

## Isolating in-memory comparison

Use the same rank planes, 19-bit IDs, validity rules, clock, accesses, tie skip, pauses and input sequence for both RTL builds. Ordinary SRAM returns 160 record bits to an external comparator. The SRAM-BCAM returns 32 matches. Neither gets an early-exit speedup. Only this matched pair isolates the location of equality.

Let N count source lines per merge, G = ceil(N/4), and Lp count lines with any candidate matching the first p chosen digits. L0 = N. One write on pass p seeds one search on pass p+1 even if the search finds no hits.

```text
D = L0 + ... + L7       digit reads
C = L0 + ... + L6       searches and also writes
F = energy of one 128 B flat read
M = energy of a packed mask read plus write
U = energy of a 160-bit ordinary read plus write
B = energy of a 32-lane search plus 160-bit write

Flat              8 N F
Planes            15 N + 6 G M
Gated planes      2 D − N + 6 G M
Ordinary SRAM     D + C U
SRAM-CIM          D + C B
```

Use one 16 B plane read as the energy unit. The planes control reads one digit on pass zero and two on each later pass. Six generations of 32-bit masks each need G packed writes and G reads. The gated control also maintains one 16-bin presence bitmap per line. Skip the next pair of reads on a miss and invalidate stale state. Charge the bitmap and gating separately. Accumulate G before summing across merges. For an abort, count actual searches and writes independently.

For a control of array cost Y, the break-even pair cost is `B = (Y − D + Δ)/C`. Δ is the control's remaining energy less that of the proposed design. Include the external comparators, histogram, gating, wires, clocks and leakage. The script sets Δ to zero to expose the array budget. Compaction also reads 128N rank bytes, writes 4k rank bytes and both reads and writes 19k/8 ID bytes per merge. Count real bank widths, ingress, export and stalls. Byte counts cannot establish joules.

## Physical acceptance

1. Compare the [threshold pipeline](sram-cim.md#threshold-pipeline) with a full numerical sort for ties, partial lines, repeated bins, stale matches, reset, stalls and immediate restart. Integrate the packer, run allocator and DMA before asserting full RTL equivalence. Check old-pair capture, first legal reuse, stalled responses, exactly one terminal release, eligible faults and same-edge abort.
2. Characterize both 104 × 160-bit memories in the same process and PVT corners. Include row gating, precharge, search drivers, write bitlines, isolation, static outputs and direction changes. Check all hits, single far-end mismatch, zero hits, retention, half-selected rows and stalled outputs in extracted simulation. Provide Liberty, LEF and event energy for each.
3. The E7 logic screen uses an ideal 1 ns register clock and the Nangate45 typical library. It excludes both bank implementations, macro arcs and routing. It cannot validate the frequency used by the service model. Compare placed and routed full engines at equal constraints, report setup and hold, area including all replicas, activity and energy per completed row. Recompute service at the achieved initiation interval and frequency.
4. Replay mixed requests with actual placement, issue cost, mapping, finite credits and joint memory service. Preserve selected scores, IDs, mapped lists, every output head and required LSE. Sweep to a common throughput plateau or state the capacity limit. Compare against the strongest verified native schedule and against serialized offload. Separate one-time history preparation. Keep measured numbers and reports in the local run archive.
