# E5. Full-operator speedup on the calibrated SM120 baseline

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep the B1/P3 run settings and full-operator replay drivers here. Select the baseline and Andante units from the same [model revision](../../../model/README.md) and link its [E4 validation record](../e04-validation/README.md).

For each supported input, check selected IDs and final output. Record preparation start, first Indexer QK start, and final batch output write for each design. Report both complete-operator and sparse-path cycles and ratios.

Use the [Andante B32 protocol](andante/README.md) for the independent bounds, full-input
correctness checks, matched native controls and joint memory replay.
