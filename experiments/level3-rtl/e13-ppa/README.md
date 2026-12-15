# E13. Power, performance, and area

**Current scope.** Use only the [full E12 evaluation](../../../doc/andante-openbpu4/experiments.md#full-architecture-evaluation) and [physical accounting](../../../doc/andante-openbpu4/experiments.md#physical-evidence) for the four matched clusters. Derive activity from the same finite pair, including both pipeline edges, with matched external service. Report ASAP7 logic and Modified NeuroSim storage separately. Keep partial-head diagnostics out of E13 activity. Retain earlier traces and synthesis as calibration evidence only.

## Revision 1 reference

Compare the [OpenBPU4 baseline and Andante configurations](../../../integration/openbpu4/baseline/README.md#andante-option) from the [E12 kernel replay](../e12-kernel-performance/README.md). Measure the cost of enabling the per-core indexer at a fixed core count and dot width. Serial and overlapped IDX use the same hardware, so report one area for both schedules. The existing [synthesis check](../../../test/synth/check.sh) covers elaboration and selected blocks. A full-cluster implementation is required for the area and frequency comparison.

## Workloads and measurements

For revision 1 only, use the same [E12 cached-prefill and single-query cases](../e12-kernel-performance/README.md#paired-operator-replays) at 32 and 128 Ki original tokens. Keep input order, precision, visibility, rank and tie rules, selected IDs and final attention outputs identical within each pair. Apply the same memory-service limits and arbitration. Record the physical request stream and allow cache hits under the same initial state and policy.

Record accepted K64 and BF16 issues, active lanes, selector intake and backpressure, published IDs, group/barrier timestamps, and cycles with scoring and attention simultaneously issuing. At each measured boundary count Key/scale, score/ID and KV payload bytes, line transactions, returned bytes, port stalls and TMA consumer stalls. Report per-core and cluster totals for replicated transfers. Correlate counters with E12's full-operator and sparse-path intervals and final-output cadence.

## Implementation cost and area matching

For synthesis and implementation, use the same process/library, SRAM compiler and port assumptions, timing corners, constraints, physical flow and switching-activity workload. Report total cluster area and its signed difference from the native cluster, achieved Fmax and critical path, dynamic/leakage power, kernel energy, queries/s/mm² and queries/J. Convert each design's measured cycles to elapsed time at its own achieved frequency. State whether external service is fixed in bytes/s or bytes/edge, and charge the same absolute bandwidth and latency for the frequency-adjusted comparison. Identify macro estimates and their source, including any CIM area, delay and energy assumptions.

Report the area of each cluster and the contributions of the indexer, its storage and control logic. Count shared arithmetic and memory once.

1. For **equal dot-unit count**, compare the native and IDX builds at the same core count and dot width.
2. For **iso-area**, implement a general-purpose native alternative, for example extra shared-use TC capacity or operand bandwidth. State the target total cluster area and matching tolerance before implementation. Report the actual signed area difference and achieved timing for the closest points. Label a pair iso-area only when it meets that tolerance.
3. For **a fixed area budget**, state the cap (e.g. baseline cluster area), list feasible implementations and compare the fastest measured point under it for each workload. Show over-budget points and the excess separately. If no native or specialized point matches the target, report the unmatched areas and measured performance. Treat any interpolation as a prediction.
