# FlashGPU-Sim instruction validation and calibration

Use FlashGPU-Sim to check instruction behavior and collect calibration evidence.
The [hybrid predictor](../../model/hybrid/) and CPU replay run without a simulator
build. The [CSA experiments](../../experiments/level2-sm120/hybrid/csa/) own
the captures, fits and comparisons.

## Build and test

Follow the [Linux prerequisites](rtx5090/README.md#build-the-publication-runtime).
From the repository root, set `BUILD` and `CONTROLS` to fresh absolute paths
outside the checkout.

```bash
bash tools/flashgpu-sim/build.sh flashgpu-sim "$BUILD"
bash tools/flashgpu-sim/andante-sm120/tests/check.sh
bash tools/flashgpu-sim/andante-sm120/tests/replay.sh "$BUILD" "$CONTROLS"
```

The shared build combines the [RTX 5090 profile and patches](rtx5090/)
with the [Andante hooks and marker checks](andante-sm120/). It accepts
unmarked CSA and marked Andante kernels. The aliases `sm120-hybrid` and
`andante-sm120` select this build. For software-only controls, use
`rtx5090-csa` for the [CSA prefix protocol](../../experiments/level2-sm120/e04-validation/rtx5090/csa/),
`rtx5090` for timing or `release-forward` for [functional replay](../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md).
Use a separate build directory for each target.

The hooks use the [shared hardware definitions](../../model/hybrid/hardware/andante/).
The [native control generator](../../experiments/level2-sm120/e05-operator/andante/native/generate.py)
also reads the [attention kernel](andante-sm120/attention/) and removes simulator
markers. Only run the marked entry under the simulator.
