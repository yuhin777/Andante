# SM120 Board Profile Calibration and Blind Evaluation

This directory implements [PROTOCOL.md](PROTOCOL.md) to calibrate the [SM120 engine](../../../../../model/sm120/engine.md) and [memory path](../../../../../model/sm120/memory.md) against RTX 5090 probe runs collected by [`../probes/`](../probes/), assemble and freeze a validated `andante.sm120.profile.v3`, and evaluate held-out controls once without inspecting held-out data prior to freeze.

All fitted profiles, predictions, residual tables, freeze records, and run reports (`RUN.md`) live locally in the main checkout's gitignored `experiments/level2-sm120/e04-validation/results/<run-id>/` directory.

## Files

| File | Role |
| --- | --- |
| [common.py](common.py) | Summary loader joined against frozen `roster.json` (with explicit `--mixed-run-dir` override for `mixed_pairs`), `held_out` freeze guard, `assert_calibration`, `predict`, `compare`, `mape`, `base_profile` (`andante.sm120.profile.v3` skeleton), and `FIT_SCHEMA` contract |
| [mirror_compute.py](mirror_compute.py) | `andante.sm120.plan.v3` mirror generators (`interval.graph_launch`, SASS loop-control/uniform/branch/timer ops, real 1-lane partial marker store in `cta_dispatch`, shared-memory exit synchronization in `split_warps`) and difference/interval extractors for compute, launch, and barrier probes, reporting unsupported (`clock`, `arbitration`, `lat_HMMA_BF16_op`) and unmirrorable (`local_bytes > 0` spills) probes explicitly |
| [fit_compute.py](fit_compute.py) | Calibration-only fitter for `core_mhz`, `arbitration`, `units` (`fma`, `imad`, `sfu`, `tensor_bf16`, `tensor_fp8`, `uniform`, `branch`, `timer`), `issue_per_partition`, `graph_launch_cycles`, `grid_launch_cycles`, `cta_launch_cycles`, `cta_dispatch_q16`, `barrier_release_cycles`, and `barrier_cycles_per_warp`, plus parameter sweeps and calibration residual evaluation |
| [mirror_memory.py](mirror_memory.py) | `andante.sm120.plan.v3` mirror generators for memory path and co-running compute+memory probes |
| [fit_memory.py](fit_memory.py) | Calibration-only fitter for L2/DRAM/port/LSU memory parameters and sensitivity sweeps |
| [assemble.py](assemble.py) | Merges base profile, compute fit, and memory fit into `andante.sm120.profile.v3`, validates via `model.sm120.ir.profile`, enforces the calibration gate (overall MAPE <= 10%, compute/launch/barrier subset MAPE <= 10%, and memory subset MAPE <= 10% over supported mirrors; records every residual > 20% with its implicated mechanism) unless `--report-only`, and writes `freeze.json` (recording hashes of primary and subprobe override summaries plus outlier summary) |
| [evaluate.py](evaluate.py) | Verifies `freeze.json` (including all frozen source summaries), generates blind held-out predictions and seals their SHA-256 hashes, then joins held-out measurements once to report per-family and overall MAPE, worst point, and all residuals |
| [test_calibration.py](test_calibration.py) | Stdlib `unittest` suite using synthetic summaries and profiles (split guard, multi-run override, v3 mirror validation/lowering, slope arithmetic, gate enforcement, freeze, and blind evaluation) |
| [test_memory_calibration.py](test_memory_calibration.py) | Stdlib `unittest` suite for memory-path mirrors, synthetic memory fits, and metric arithmetic |

## Commands

Run from the repository root (`python3 -B` avoids `__pycache__` clutter):

1. **Unit tests (no GPU or probe data required):**

```bash
python3 -B -m unittest \
  experiments/level2-sm120/e04-validation/native/calibration/test_calibration.py -v
```

2. **Check mirror coverage on the frozen roster:**

```bash
python3 -B experiments/level2-sm120/e04-validation/native/calibration/mirror_compute.py \
  --split calibration
```

3. **Fit compute, launch, and barrier parameters (calibration split only):**

```bash
python3 -B experiments/level2-sm120/e04-validation/native/calibration/fit_compute.py \
  <probe-run-dir> \
  [--mixed-run-dir <mixed-probe-run-dir>] \
  --admission <admission-profile.json> \
  [--memory-fit <calibration-results-dir>/fit_memory.json] \
  --out-dir <calibration-results-dir> \
  [--jobs N] [--engine <sm120-engine>] [--overwrite]
```

4. **Fit memory parameters (calibration split only):**

```bash
python3 -B experiments/level2-sm120/e04-validation/native/calibration/fit_memory.py \
  <probe-run-dir> \
  --admission <admission-profile.json> \
  --compute-fit <calibration-results-dir>/fit_compute.json \
  --out-dir <calibration-results-dir> \
  [--overwrite]
```

5. **Assemble profile v3, check calibration gate, and freeze (`--report-only` skips freeze):**

```bash
python3 -B experiments/level2-sm120/e04-validation/native/calibration/assemble.py \
  <probe-run-dir> \
  [--mixed-run-dir <mixed-probe-run-dir>] \
  --admission <admission-profile.json> \
  --compute-fit <calibration-results-dir>/fit_compute.json \
  [--memory-fit <calibration-results-dir>/fit_memory.json] \
  --out-dir <calibration-results-dir> \
  [--jobs N] [--engine <sm120-engine>] [--report-only] [--overwrite]
```

6. **Evaluate held-out controls after `freeze.json` is written:**

```bash
python3 -B experiments/level2-sm120/e04-validation/native/calibration/evaluate.py \
  <probe-run-dir> \
  [--mixed-run-dir <mixed-probe-run-dir>] \
  --profile <calibration-results-dir>/profile-rtx5090.json \
  --freeze <calibration-results-dir>/freeze.json \
  --out-dir <calibration-results-dir>/held_out \
  [--jobs N] [--engine <sm120-engine>] [--predict-only | --join-only] [--overwrite]
```

`--jobs` controls the thread pool around independent `sm120-engine` invocations (`0`, the default, selects `min(48, cpu_count)`) while preserving deterministic output ordering. Pass `--mixed-run-dir <mixed-probe-run-dir>` explicitly when `mixed_pairs` comes from a separate replacement run directory.

## Outputs

- `fit_compute.json` (`common.FIT_SCHEMA`): fitted compute/launch/barrier entries, evidence, sweeps, and regime diagnostics.
- `compute_calibration_residuals.{json,csv}`: calibration comparisons (`measured`, `mad`, `predicted`, `signed_rel_error`, `signed_error_pct`) and unsupported/unmirrorable probe records.
- `profile-rtx5090.json` (`andante.sm120.profile.v3`): assembled board profile preserving admission-rule provenance.
- `calibration_report.json`: combined calibration gate report across supported calibration probes and parameter sweeps.
- `freeze.json` (`common.FREEZE_SCHEMA`): custody digest record (profile, engine binary, mirror/fit sources, roster, and primary + override probe summary SHA-256) written only when the calibration gate passes without `--report-only`.
- `held_out_predictions.json` and `held_out_predictions.sha256`: sealed blind held-out predictions generated without reading held-out measurements.
- `held_out_evaluation.{json,csv}`: single-join held-out evaluation with per-family and overall MAPE, worst residual, and all per-probe residuals.
