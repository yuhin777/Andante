# E4 · B1/128K/Q1024 sparse-path replay

The prefill batch contains one request with a final context of 131,072 tokens and 1,024 incoming queries. The first input is the held-out E1 fixture (seed 713). Seed 714 changes the TopK winner set at every query position. The two seeds replace 516,056 of the 524,288 row-wise selections. Both native references and the CUDA standalone replay agree bit-for-bit on every selected ID, physical slot and BF16 output. The numerical simulation reference is the native BF16 output for the corresponding seed.

## Hardware reference and partial-path validation

| First-pass interval | Native median kernel span, µs (713 / 714) | Native median CUDA events, µs (713 / 714) | Simulated cycles (713 / 714) | Predicted µs (713 / 714) |
| --- | ---: | ---: | ---: | ---: |
| Row setup through inactive scorer | 2.112 / 2.112 | — | 8,777 / 8,777 | 3.072 / 3.072 |
| Isolated count → physical-slot mapping | 7.519 / 7.391 | 9.824 / 9.824 | 17,495 / 17,506 | 6.124 / 6.127 |
| All six kernels, row setup → final attention write | 2,815.521 / 2,816.945 | 2,847.264 / 2,847.232 | Pending | Pending |

Each physical measurement follows a 192 MiB L2 sweep. Times are medians of 21 observations per seed and measurement method. The fresh simulator process starts with empty modeled caches, preserves their state across launches, and uses 2,857 MHz to convert cycles to time. The thresholds for simulated BF16 versus native BF16 are elementwise absolute plus relative tolerance (0.005 + 0.03 × magnitude of reference), finite outputs and relative RMS below 0.05. The FP32 comparison in the native record is a separate check. [Native measurements](../native/README.md) · [Model configuration](../../../../model/README.md)

- Row setup reproduced the causal interval for all 1,024 queries and all four resident-class masks. The inactive scorer left all 524,288 poisoned ID slots untouched. On the GPU the two kernel activity intervals overlap. The simulator serializes them and the functional implementation of `griddepcontrol` does no work. The 45.5% overprediction applies to this two-kernel prefix. [Metadata, seed 713](../replay/results/metadata-713/) · [Seed 714](../replay/results/metadata-714/)
- Isolated count and mapping consumed each seed's saved native IDs and produced exact valid counts, window lengths, 131,072 local slots and 524,288 compressed slots. Predicted elapsed times are 18.6% and 17.1% below the matching native kernel spans. The simulator has zero launch latency, and CUDA events add substantial overhead at this interval length. [Seed 713 comparison](mapping-713.json) · [Seed 714 comparison](mapping-714.json)
- A diagnostic with the two attention CTAs for query zero read each seed's actual slot lists and caches, including its attention sink. Of 32,768 BF16 outputs for each seed, six and 27 differed bitwise respectively, all within tolerance. Both maximum absolute errors were 0.0000610352. These two launches supply numerical evidence for one query per seed. [Seed 713 log](../replay/results/attention-row-713/) · [Seed 714 log](../replay/results/attention-row-714/)

The full-grid run uses device-generated IDs from the active resident scorer, two Triton kernels, and 2,048 attention CTAs. The working directories on ProArt are `~/work/andante-e4-sparse-20261201/full-sink-713` and `full-sink-714`. The native fixture hashes, simulator patch, preset and reproducer identify this run. [Fixture manifests](../native/results/) · [Standalone replay](../replay/) · [Dispatch held out from E1](held-out-dispatch.json)
