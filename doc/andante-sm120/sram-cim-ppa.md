# Throughput, area and timing checks

Use the [E7 drivers](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) to test the [chosen design](README.md). The timing model predicts a complete synthetic layer. The RTL experiment checks threshold selection. Neither establishes physical SRAM-BCAM performance.

## Throughput ceiling

Use the same active request count, suffix, precision, layer inputs, outputs and LSE on both arms. Count an original row once. For one 1,024-row request let T be the native steady interval, P the native preparation plus recurring conversion service, A the native mapping and attention service, and f the assumed engine frequency. Each eligible candidate needs H D128 dots. At peak, 16 columns produce 16 dots per clock.

```text
W          = H × sum(V[r]) / 16                   useful engine clocks
D          = W / (170 f)                          ideal with every SM equipped
D_X        = W / (X f)                            X permitted producers
I          = max(D, P + A)                        ideal interval
speedup*   = T / I
speedup    = T / E                                E is estimated complete service
attainment = I / E
```

The ideal allows perfect overlap across requests, no contention, no exposed selection, submission or publication, and no wasted lanes. It keeps the native preparation and attention services mutually exclusive. It uses all 170 SMs even when the hardware has fewer indexers. The ceiling is conditional on those services and on exhaustive scoring. A different native kernel, concurrent preparation and attention, or an approximation requires new bounds.

A 90% design target requires `E ≤ I/0.90`. If M is total external bytes per request divided by available external bandwidth, even perfect scheduling needs `max(D_X, P+A, M)` before exposed overhead. The model charges every index key and every KV visit externally. It charges both links during preparation and models submission and bookkeeping separately. A nonnegative margin to the target is necessary for predicted attainment. For exposed cost J in the same time units as I, the producer count must satisfy

```text
X ≥ ceil(W / (f × (I/0.90 − J)))
```

This test requires a positive denominator. It omits stalls and contention, so it can reject undersized designs but cannot prove sufficiency. Validate all assumptions under load before reporting a physical improvement.

## Why these sizes

- **Producers.** For a complete suffix with all groups prepared, `sum(V) = 256 × (L − 513)`. At the longest CSA context the work is 536,345,600 engine clocks per request. The [launch limits](README.md#scheduling-for-throughput) distribute it over 128 sites. Compare half that many producers and unrestricted issue at a common reference ceiling. Also check whether native attention retains its service when all the enabled producers are busy. A software limit reduces contention. Only omitting hardware reduces installed area.
- **Rows and issue.** Four-row tiles would roughly double key traffic. Eight dot columns or one time-shared K64 stage per column would double D_X. Use those penalties independently in the necessary condition. Eight rows also let one complete request fit exactly 128 tiles.
- **Selector.** A run must be a multiple of 128 entries to stagger eight rows on 16-rank writes. With the single-bank initiation interval of two, a 384-entry run requires `21×28+236 = 824` active edges. GLM supplies only `23×31 = 713`. At 512 entries the budget is 908 of 961 edges. A further cycle per source line in every pass exceeds that budget. The [five-phase compactor](sram-cim.md#stable-compaction) uses separate rank and ID ports together.
- **Bank shape.** Price the actual 272-row rank planes including a possible 256+16 split and the narrow high ID slice. A small bank's periphery can outweigh the saved bit cells. A single matching bank avoids response arbitration but requires consecutive search/write turnaround. If turnaround fails, a diagnostic two-bank control can select bank j[1], use row {j[4:2],j[0]} and move writeback to +4. The simultaneous search of j and write of j−2 then use opposite banks. Odd active edges allow recovery. Recheck the complete calendar and wiring before making any change.

## Isolating in-memory comparison

Use the same rank planes, 17-bit IDs, validity rules, clock, accesses, tie skip, pauses and input sequence for both RTL builds. Ordinary SRAM returns 160 record bits to an external comparator. The SRAM-BCAM returns 32 matches. Neither gets an early-exit speedup. Only this matched pair isolates the location of equality.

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

For a control of array cost Y, the break-even pair cost is `B = (Y − D + Δ)/C`. Δ is the control's remaining energy less that of the proposed design. Include the external comparators, histogram, gating, wires, clocks and leakage. The script sets Δ to zero to expose the array budget. Compaction also reads 128N rank bytes, writes 2,048 rank bytes and reads and writes 1,088 ID bytes each per merge. Count real bank widths, ingress, export and stalls. Byte counts cannot establish joules.

## Physical acceptance

1. Compare the [threshold pipeline](sram-cim.md#threshold-pipeline) with a full numerical sort for ties, partial lines, repeated bins, stale matches, reset, stalls and immediate restart. Integrate the packer, run allocator and DMA before asserting full RTL equivalence. Check old-pair capture, first legal reuse, stalled responses, exactly one terminal release, eligible faults and same-edge abort.
2. Characterize both 32 × 160-bit memories in the same process and PVT corners. Include row gating, precharge, search drivers, write bitlines, isolation, static outputs and direction changes. Check all hits, single far-end mismatch, zero hits, retention, half-selected rows and stalled outputs in extracted simulation. Provide Liberty, LEF and event energy for each.
3. The E7 logic screen uses an ideal 1 ns register clock and the Nangate45 typical library. It excludes both bank implementations, macro arcs and routing. It cannot validate the frequency used by the service model. Compare placed and routed full engines at equal constraints, report setup and hold, area including all replicas, activity and energy per completed row. Recompute service at the achieved initiation interval and frequency.
4. Replay mixed requests with actual placement, issue cost, mapping, finite credits and joint memory service. Preserve selected scores, IDs, mapped lists, every output head and required LSE. Sweep to a common throughput plateau or state the capacity limit. Compare against the strongest verified native schedule and against serialized offload. Separate one-time history preparation. Keep measured numbers and reports in the local run archive.
