# Folded selector and tile regressions

Run from the repository root with Verilator, C++17, Python and the [pinned Vortex source](../../../integration/openbpu4/baseline/README.md).

```sh
test/openbpu4_andante/engine/run.sh all
```

- `select` tests the candidate banks with up to 32 consecutive rank slots per group. It compares every ID against a full sort. A second check uses sorted prefix survivors to predict each merge pause. Cases include both budgets, maximum IDs, partial groups, asymmetric thresholds, rejected records, stalls and reset during split, copy and export.
- `engine` runs actual Q programming, K fills, D128 scoring, selection and write assembly. It checks every read offer, unpack edge, live score, release and output line. Independent signs and power-of-two scales keep each K64 result exact on this fixture. Signed weights exercise the ordered FP32 reduction. Masked scales contain code 255. A directed live fault checks owner capture and cancellation. Use the separate scorer regression for arithmetic boundary cases.

The engine test injects latency and backpressure at the L2 client. It delays the oldest successful write response until all later stores retire and checks simultaneous admission and retirement. AXI ID matching, address validation and launch closure belong to the cache and cluster tests.
