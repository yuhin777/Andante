# RTX 5080 SM120 model

## Build the shared publication runtime for RTX 5080

From a clean Andante checkout on Linux, build the shared Zenodo-pinned FlashGPU-Sim runtime (`record 21537301`) and stage the RTX 5080 board profiles:

```bash
export BUILD="$PWD/flashgpu-rtx5080"
bash model/build.sh rtx5080 "$BUILD"
export SIM="$BUILD/simulator"
(cd "$SIM" && sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256")
```

This target shares the exact same Zenodo `record 21537301` source, [`release.series`](../rtx5090/release.series), and [`timing.series`](../rtx5090/timing.series) patch pipeline as `rtx5090`, and isolates board-level overrides in [`stage.sh`](stage.sh).

## Device parameters vs RTX 5090

| Parameter | RTX 5090 (`SM120_RTX5090`) | RTX 5080 (`rtx5080/stage.sh`) |
| --- | --- | --- |
| SMs (`-gpgpu_n_clusters`) | 170 | 84 |
| Memory channels (`-gpgpu_n_mem`) | 16 (512-bit GDDR7) | 8 (256-bit GDDR7) |
| L2 sub-partitions (`-gpgpu_n_sub_partition_per_mchannel`) | 8 (128 slices, 24-way = 96 MiB) | 8 (64 slices, 32-way = 64 MiB) |
| L2 config string (`-gpgpu_cache:dl2`) | `S:256:128:24,L:B:m:L:P,A:192:96,32:0,32` | `S:256:128:32,L:B:m:L:P,A:192:96,32:0,32` |
| L1 / L2 ROP / DRAM latency | 24 / 260 / 254 (1800 MHz base) | 24 / 340 / 268 (pointer-chase calibrated) |
| `paper-e3` clocks (MHz) | `2580:2580:2580:14001` | `2849:2849:2317:14748` |
| `paper-e5` clocks (MHz) | `1800:1800:1800:14001` | `2872:2872:2317:14765` |
| `sparse-*` clocks (MHz) | `2895:2895:2317:13801` | `2872:2872:2317:14801` |

## Shared SM120 functional extensions

Additional single-responsibility patches ported onto the shared SM120 [`release.series`](../rtx5090/release.series) and [`timing.series`](../rtx5090/timing.series) maintain parity across both boards:
- `artifact-bfind-shiftamt.patch` & `artifact-min-relu.patch`: scalar/ALU semantics for SM120 kernels.
- `artifact-redux-sync.patch`: divergent-lane reconvergence handling (`set_current_lane` / active-mask tracking) and `redux.sync`.
- `artifact-mma-block-scale.patch`: `.kind::mxf4` implicit `2X` scaling and `.kind::mxf8f6f4` `.scale_vec::1X` (`mma_mxf8_k32_scale1x`).
- `artifact-launch-kernel-exc.patch` & `artifact-ptxinfo-warning.patch`: `cudaLaunchKernelExC` handling (rejecting cluster launch cleanly) and non-fatal `ptxas warning` pragma tolerance.
- `artifact-bar-red.patch`, `artifact-shfl-divergent-lane.patch`, `artifact-atom-shared-addr.patch`, & `artifact-fma-f32.patch`: `bar.red` predicate polarity / per-generation reset, active-lane `shfl` indexing, shared-memory atomics masking, and single-rounded FMA.
- `artifact-k64-mxf4nvf4-schedule.patch`: registers `.kind::mxf4nvf4` alongside `.kind::mxf4` in the K64 native issue scheduler.

## `andante-sm120` overlay compatibility

`rtx5080` preserves the full `andante-sm120` stacking contract:
- `-specialized_unit_1` and `-specialized_unit_2` remain free for custom functional units.
- `-gpgpu_num_sched_per_core 4`, `is_sm120_target()`, `MMA_M16N8K64` (`E2M1_TYPE`), `native_k64_schedule.py`, `.ptx`/`.ptxinfo` sidecar loading, `observer.so`, and `FGSIM_ISSUE_TRACE_FILE` remain intact.

When stacking an older `andante-sm120/functional.patch` onto the updated SM120 `release.series`, `timing.patch` applies cleanly with zero conflicts, while `functional.patch` requires a two-hunk context rebase:
1. `src/cuda-sim/cuda-sim.cc`: keep `inst.set_current_lane(lane_id);` (from `artifact-redux-sync.patch`) immediately above the tensorcore/Andante single-lane gate.
2. `src/gpgpu-sim/flash/mma/tensor_mma.cc`: preserve `mma_mxf8_k32_scale1x` (from `artifact-mma-block-scale.patch`) adjacent to the removed `mma_mxf4_k64` and `E2M1_TYPE` guard.

## Known scope and model boundaries

- **Lightweight validation scope**: Evaluation intentionally focuses on functional probes, microbenchmarks, the six FlashGPU-Sim paper kernels, `q1`/`q42`/`q43` (`2`/`84`/`86` CTAs) sparse-attention wave-boundary prefixes, and the `andante-sm120` smoke tests; full-graph 2,048-CTA sparse attention, 40-GEMM sweeps, 16-launch Llama3, standalone FlashAttention, and full 31-kernel preparation graphs are excluded.
- **Memory-bound RMSNorm ceiling**: Both `Prefill input RMSNorm` and `Decode post-attn RMSNorm` remain limited by the simulator's fixed-latency DRAM/CTA-wave overhead model at 2.87 GHz rather than curve-fitted per kernel.
- **1-CTA MXFP4 scorer (`scorer-1g`)**: Under the frozen `release.series` functional patches, `scorer-1g` passes early words `0..95` before diverging at word `96` in `projected_scores.bin` and `projected_ids.bin` and exits unsuccessfully; full `scorer-1g` functional parity remains out of scope for this baseline.

## Validation

Procedural validation scripts and instructions live in [`experiments/level2-sm120/e04-validation/rtx5080/`](../../experiments/level2-sm120/e04-validation/rtx5080/README.md). Store all raw measurements and reports locally under gitignored `experiments/level2-sm120/e04-validation/results/<run-id>/`.
