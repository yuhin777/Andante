# RTX 5090 hardware probes

- [Service and memory](probes/) measures native clock behavior, arithmetic, launch service and memory traffic.
- [Occupancy](occupancy/) records device limits and CUDA kernel occupancy.

Keep raw measurements and manifests in the [calibration archive](../README.md).
The [board reader](../../e05-operator/prefill/board.py) verifies the frozen board
profile and link calibration used by the [SRAM-CIM scheduler](../../e07-design-space/README.md#request-throughput).
