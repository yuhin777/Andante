# Andante performance models

Start with the [hybrid framework](hybrid/). Its CPU predictor accepts a
hardware profile, calibrated services and an untimed workload description.
Workload packages define the computation, controls and timing boundaries.
Run `python3 -B -m model.hybrid list` from this checkout.

| Task | Entry point |
| --- | --- |
| Validate an untimed SM120 capture bundle or run SM120 plan prediction | [SM120 native model](sm120/) |
| Predict a captured workload or add a new one | [Request, result and adapter contract](hybrid/) |
| Check a simple memory service against a held-out size | [Streaming copy](../experiments/level2-sm120/hybrid/copy/) |
| Compare RTX 5090 with Andante-SM120 at 512 Ki and B=8 | [Three-stage estimate and SRAM-CIM replay](../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison) |
| Run the hybrid CSA comparison | [CSA model](hybrid/workloads/csa/) and [E4–E8 reproduction](../experiments/level2-sm120/hybrid/csa/) |
| Inspect reusable hardware behavior | [Board profile](hybrid/hardware/rtx5090.json), [sector cache](hybrid/hardware/cache.hpp) and [Andante controllers](hybrid/hardware/andante/) |

The [experiments](../experiments/level2-sm120/hybrid/) own capture, fitting,
validation, parameter sweeps and reports. Keep the revision, calibration
and experiment-specific overrides with each [local run](../experiments/run-record.md).

## Instruction validation and calibration

Use the [FlashGPU-Sim tools](../tools/flashgpu-sim/) to regenerate instruction
evidence. Portable prediction and CPU joint replay run independently of this
toolchain. The old `model/build.sh` command forwards to the tool entry point.
