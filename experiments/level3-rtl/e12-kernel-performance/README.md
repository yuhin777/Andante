# E12. RTL kernel performance

Use the [paired V2 driver](v2/README.md) and
[experiment protocol](../../../doc/andante-openbpu4/experiments.md).
Native and Andante run the same linked Main section and
[absolute AXI service](v2/absolute-service.md). Only Andante enables
one Folded engine per core.

Start with the 24 Ki CSA two-batch profile for schedule and score
controls. Use [dots3](v2/dots3/README.md) for the independent 14 Ki BF16
path with tiled Top-2,048. Partial-head diagnostics do not establish
full-row throughput. The 88 Ki CSA profile covers all 64 Main heads.

Keep run inputs, traces, generated programs, reports and checks in the
main checkout under `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/`.
Record the source revision, profile, schedule, toolchain, clocks and
correctness gates with the [run record](../../run-record.md).

Historical replay code and its matching RTL remain together at
`openbpu4/v1-indexer` and `openbpu4/v1-folded`. Use `openbpu4/fold-quad`
for the pre-cleanup directory layout and SIMT FPU diagnostics.
