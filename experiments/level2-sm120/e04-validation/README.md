# Internal RTX 5090 calibration and instruction validation

This directory retains archive ID **E4**. Current [E4](../e4-operator/README.md)
uses the calibration inputs for operator measurements. Current
[E5](../e5-projection/README.md) checks native-model error against that
measured pipeline.

The [hardware probes](native/) collect device, occupancy, service and
memory records. The [board reader](../e05-operator/prefill/board.py)
checks the frozen calibration. Keep [instruction validation](rtx5090/)
and external benchmark IDs separate from the [current inventory](../../README.md#experiment-inventory).
Keep archived measurements under `e04-validation/results/<run-id>/`.
