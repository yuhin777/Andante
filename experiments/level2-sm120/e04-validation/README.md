# E4. RTX 5090 inputs and validation

Use the [native probes](native/) for device, occupancy, service and memory measurements.
The [board reader](../e05-operator/prefill/board.py) extracts the frozen calibration used by E7.
Keep the [instruction validation tools](rtx5090/) separate from the throughput calculation.

Check the [three-stage estimate](../../../model/sm120/prefill.py) against the measured
[E5 pipeline](../e05-operator/) using the [nine-case comparison](../e07-design-space/README.md#selected-512-ki-comparison).
Record the offsets, batch, timing boundaries, absolute errors and tested revision.
Store measurements and logs under `experiments/level2-sm120/e04-validation/results/<run-id>/`
in the main checkout.
