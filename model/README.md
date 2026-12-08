# SM120 architecture model

Use the [hardware-calibrated SM120 model](sm120-hybrid/) for the RTX 5090
software baseline and Andante comparison. Build both paths together with
`bash model/build.sh sm120-hybrid NEW_DIRECTORY` and run the
[E4–E8 study](../experiments/level2-sm120/hybrid/). The common runtime
combines the [RTX 5090 instruction model](rtx5090/) with the
[Andante controller and persistent attention](andante-sm120/).
Keep separate build directories for historical software-only controls.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

## Build and replay

For a standalone B32 software CSA control, build `rtx5090-csa` and follow the
[RTX 5090 operator protocol](../experiments/level2-sm120/e04-validation/rtx5090/csa/).
It combines a checked FlashGPU-Sim prefix with calibrated graph activity rates
and an untimed native execution of every request.

On Linux, run `bash model/build.sh rtx5090 NEW_DIRECTORY` for the RTX 5090 timing model or `bash model/build.sh release-forward NEW_DIRECTORY` for its functional baseline. Both targets build from the pinned publication artifact and stage clock profiles for E3 GEMM, E5 prefill and decode, and Andante sparse attention. [Build prerequisites and profile selection](rtx5090/) · [Replay commands and acceptance gates](../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md)

For the [Andante SM120 architecture](../doc/andante-sm120/rtx5090.md), run
`bash model/build.sh andante-sm120 NEW_DIRECTORY`. This target stages the
same `sparse-5090` profile and adds a launch manifest for simulator-only
controls. See [control and attention replay](andante-sm120/README.md).
