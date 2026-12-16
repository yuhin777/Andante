# FlashGPU-Sim instruction validation and calibration

The [RTX 5090 toolchain](rtx5090/) runs independent instruction checks.
The [Andante-SM120 model](../../sm120/) uses a separate C++17 scheduler.

Follow the [Linux prerequisites](rtx5090/README.md#build-the-publication-runtime).
From the repository root, set `BUILD` to a new absolute path outside the checkout.
Use a separate build directory for each target.

```bash
bash tools/flashgpu-sim/build.sh rtx5090 "$BUILD"
```

| Target | Scope |
| --- | --- |
| `rtx5090` | [Instruction timing and calibration](../../experiments/level2-sm120/e04-validation/rtx5090/) |
| `rtx5090-indexer` | [Delivery and contention controls](../../experiments/level2-sm120/e04-validation/rtx5090/indexer/) |
| `rtx5090-csa` | [CSA prefix checks](../../experiments/level2-sm120/e04-validation/rtx5090/csa/) |
| `release-forward` | [Functional replay](../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md) |
