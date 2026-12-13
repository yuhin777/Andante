# RTX 5090 experiments

For cached-prefill throughput, use the [E7 comparison](../../e07-design-space/README.md#selected-512-ki-comparison).

For instruction validation and calibration, build FlashGPU-Sim on Linux and select the protocol below. The joint protocol runs the published GEMM, prefill and decode captures and Andante sparse-attention prefixes using one runtime. It checks numerical output, launch geometry and timing for each workload. [Model build and clock profiles](../../../../tools/flashgpu-sim/rtx5090/) · [Joint replay commands](rtx5090-joint/release-forward.md)

| Workload | Procedure |
| --- | --- |
| Full B32 CSA | [Resident and sampled indexer routes, mapping and attention](csa/) |
| FlashGPU-Sim E3 GEMM and E5 prefill | [GEMM captures and clocks](rtx5090-paper/) · [Single-launch prefill replay](rtx5090-calibration/) |
| Concurrent index-key reads | [One CSA attention wave with shared and private K traffic](indexer/) |
| Sparse attention | [Seed-713 wave boundary](rtx5090-attention/) · [Independent prefix pair](rtx5090-holdout/) |
| Board clocks and MXFP4 | [Clock sampling](rtx5090-clock/) · [K64 arithmetic and service](rtx5090-k64/) |
| Instruction timing and synchronization | [Timing probes](rtx5090-joint/timing/) · [Early barrier completion](rtx5090-joint/barrier-credit.md) |

Keep outputs in the main checkout under `experiments/level2-sm120/e04-validation/results/<run-id>/`. Record the hardware, source revision, commands, clock and profiling conditions, validation status, and files supporting each comparison. The paper scorer reads archived reference data at its original paths in a caller-supplied reference bundle. [Reference extraction](rtx5090-joint/release-forward.md#five-paper-regressions)
