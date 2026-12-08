# Andante performance models

Start with the [hybrid framework](hybrid/). Its CPU predictor accepts a
hardware profile, calibrated services and an untimed workload description.
Workload packages define the computation, controls and timing boundaries.
Run `python3 -B -m model.hybrid list` from this checkout.

| Task | Entry point |
| --- | --- |
| Predict a captured workload or add a new one | [Request, result and adapter contract](hybrid/) |
| Check a simple memory service against a held-out size | [Streaming copy](../experiments/level2-sm120/hybrid/copy/) |
| Compare the RTX 5090 software baseline with Andante | [CSA model](hybrid/workloads/csa/) and [E4–E8 reproduction](../experiments/level2-sm120/hybrid/csa/) |
| Inspect reusable hardware behavior | [Board profile](hybrid/hardware/rtx5090.json), [sector cache](hybrid/hardware/cache.hpp) and [Andante controllers](hybrid/hardware/andante/) |

The [experiments](../experiments/level2-sm120/hybrid/) own capture, fitting,
validation, parameter sweeps and reports. Keep the revision, calibration
and experiment-specific overrides with each [local run](../experiments/run-record.md).

## Instruction validation and calibration

Use `bash model/build.sh flashgpu-sim NEW_DIRECTORY` on Linux to regenerate
instruction evidence for CSA. The build joins the [pinned RTX 5090 patches](rtx5090/)
and [Andante simulator hooks](andante-sm120/). The `sm120-hybrid` and
`andante-sm120` aliases select the same build. Use separate build directories
for historical controls. Portable prediction and the CPU joint replay run
independently of this toolchain.

For software-only instruction checks, `rtx5090-csa` supports the
[CSA prefix protocol](../experiments/level2-sm120/e04-validation/rtx5090/csa/).
`rtx5090` and `release-forward` preserve the timing and functional publication
targets. See [build prerequisites and profiles](rtx5090/) and
[replay commands](../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md).
