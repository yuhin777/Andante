# Folded selector and tile regressions

Run from the repository root with Verilator, C++17, Python and the [pinned Vortex source](../../../README.md).

```sh
openbpu4/test/folded/engine/run.sh all
```

- `bank` checks all 640 addresses, holds across writes and idle cycles, every rank bit, first-pass tail masking and both branches of the split masks.
- `select` tests the candidate banks with up to 32 consecutive rank slots per group. It compares every ID against a full sort. A second check uses sorted prefix survivors to predict each merge pause. Cases include both budgets, maximum IDs, partial groups, asymmetric thresholds, rejected records, stalls and reset during append, split, copy and export.
- `engine` runs actual Q programming, K fills, D128 scoring, selection and write assembly. It checks every read offer, unpack edge, live score, release and output line. A shadow of each candidate bank checks its 51-bit read and write payloads through compaction and export stalls. Independent signs and power-of-two scales keep each K64 result exact on this fixture. Signed weights exercise the ordered FP32 reduction. Masked scales contain code 255. A directed live fault checks owner capture and cancellation. Use the separate scorer regression for arithmetic boundary cases.

The engine test injects latency and backpressure at the L2 client. It delays the oldest successful write response until all later stores retire and checks simultaneous admission and retirement. AXI ID matching, address validation and launch closure belong to the cache and cluster tests.

## Fixed K-line service

Run `openbpu4/test/folded/engine/run.sh service` for the [E11 sweep](../../../../experiments/level3-rtl/e11-subsystem-timing/README.md). The benchmark uses two complete 512-key rows to isolate K refill without merge stops. It programs Q with a fixed eight-edge response latency. A K request accepted at t receives its reply at t + L − 1, making the earliest subsequent offer t + L if a slot is available. Vary L across 63, 64, 68, 123, 124 and 128 to include both sides of the H32 and H64 refill limits. The late case adds two group service intervals to the final line of block 1. Use the same data for all service conditions at each H. Every score and output line still passes through the RTL checker.

`first` measures submission to the first group. `interval_min` and `interval_max` cover the 31 observed start intervals. `blocked` counts inter-group cycles beyond scorer service. `slots` lists cycles with zero, one or two fully committed K blocks from the first edge after submission through final B. The scorer releases its current slot before group drain. `drain` includes export and write retirement after the last group. `tile` includes submission through the accepting edge of the last B response. This imposed line service is a controlled subsystem test. Use the XRT replay for arbitration and complete kernel costs.
