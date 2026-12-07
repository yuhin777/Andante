# SM120 architecture model

This directory is the home for the shared Level 2 model. Keep the FlashGPU-Sim revision pin, integration patches or source changes, and reusable hardware configurations here. Andante extensions belong here as well, including K64 FP4 resource reallocation, scoring, TopK, and asynchronous queue and memory behavior.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

## Build and replay

For the full B32 software CSA comparison, build `rtx5090-csa` and follow the
[RTX 5090 operator protocol](../experiments/level2-sm120/e04-validation/rtx5090/csa/).
It combines a checked FlashGPU-Sim prefix with calibrated graph activity rates
and an untimed native execution of every request.

On Linux, run `bash model/build.sh rtx5090 NEW_DIRECTORY` for the RTX 5090 timing model or `bash model/build.sh release-forward NEW_DIRECTORY` for its functional baseline. Both targets build from the pinned publication artifact and stage clock profiles for E3 GEMM, E5 prefill and decode, and Andante sparse attention. [Build prerequisites and profile selection](rtx5090/) · [Replay commands and acceptance gates](../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md)
