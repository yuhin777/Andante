# OpenBPU4 evaluation

[Prepared-input Sparse Attention Batch Speedup](../README.md#prepared-input-sparse-attention-batch-speedup)
uses the time from resident inputs through final drain. Compare Native,
Andante Serial and Andante Async within the same workload and service
conditions. Preserve interior rates as separate diagnostics.

| Experiment | Inputs and evidence |
| --- | --- |
| [E6 Verilator](e6-verilator/README.md) | Six CSA requests at 18 Ki, four rows each and 16 of 64 Main heads. Count cycles over the finite batch. |
| [E7 ASIC](e7-asic/README.md) | Map both clusters at the same corner and compare area and pre-layout timing. Power requires activity for each mapped graph. |
| [E8 FPGA](e8-fpga/README.md) | Build both U250 images. Check all heads and report measured command times only with matching hardware. |

## Hardware configuration

Both clusters use two cores, synchronous L2 and unified completion.
Native computes the index on the original Tensor Core and selects in
software. Andante uses the [streaming Indexer](../../doc/openbpu4/streaming.md)
with one shared heap per core and ordered ID writes to DDR. Both use
the same Main binary within a pair. The Andante schedules change the
order and overlap of independent work on identical hardware.

Use [the Q1024 driver](e6-verilator/stream/q1k/README.md) to exercise
a single causal suffix on shared history, including 1 Mi-token contexts.
Its four-row tiles belong to one request. Keep that comparison separate
from the four-row-per-request batch.

Use a fresh output directory and the [run record](../run-record.md).
See the [archive map](../archive-ids.md) for older results and revisions.
