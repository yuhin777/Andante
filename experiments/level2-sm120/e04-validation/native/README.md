# Native SM120 capture exporters

These exporters write untimed, numerically validated capture bundles conforming to the [SM120 capture contract](../../../../model/sm120/capture.md) and [endpoint manifest](../../../../model/sm120/endpoints.json). They import directly from the existing timed drivers without modifying any timed path, verify the eager reference checks, replay the selected CUDA graph from poisoned output buffers, and write bundles via `model.sm120.ir.bundle.write_bundle`.

## Files

| File | Role |
| --- | --- |
| [capture_csa.py](capture_csa.py) | Exports CSA `Batch` bundles from [shared-baseline/batch.py](../../../level1-rtx5090/shared-baseline/batch.py) after `Batch.validate()` and poisoned CUDA-graph replay |
| [eval_stage2_csa.py](eval_stage2_csa.py) | Compiles archived captures or CSA `capture.v1` bundles into `plan.v4`, runs sealed `sm120-engine` predictions, builds fixed-useful-bytes locality controls, and scores predictions against external reference timings |
| [bench_stage2_csa.py](bench_stage2_csa.py) | Generates deterministic Stage 2 CSA consumer sweep and locality-control captures, builds and verifies the registered attention launchers, collects alternating-block nsys timings with L2 sweeps and clock logs, and exports sealed capture metadata |
| [_export.py](_export.py) | Shared tensor serialization (raw little-endian C-order bytes, raw 2-byte `bfloat16`), endpoint resolution from `endpoints.json`, git/device metadata, and bundle writer dispatch |
| [occupancy/](occupancy/README.md) | Probes RTX 5090 CUDA device attributes and occupancy sweeps (`probe.cu`, `build.sh`) and fits `model/sm120/engine.md` admission rules (`compare.py`) |
| [probes/](probes/README.md) | Probes RTX 5090 clock regime, compute units, launch/barrier service, and L2/DRAM memory path (`probe_*.cu`, `roster.json`, `summarize.py`) |
| [calibration/](calibration/README.md) | Mirrors probe kernels into `model/sm120` plans, fits board parameters from calibration splits, enforces the freeze gate, and runs one-time blind held-out evaluation |

## Required environment

Native capture requires a physical RTX 5090 (SM120) with the Level 1 Python/CUDA 13 environment (PyTorch `2.13.0+cu130`, Triton `3.7.1`, CUDA 13.0+ toolkit matching the driver, NumPy, `pynvml`, `nvidia-cutlass-dsl==4.9.0`, `apache-tvm-ffi==0.1.16`, and the pinned FlashInfer checkout `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` verified by [shared-baseline/reference.py](../../../level1-rtx5090/shared-baseline/reference.py)). CPU checks of captured bundles (`python3 -B -m model.sm120 check ...`) require only the repository Python environment and run anywhere (ICT server 32 by default).

## Output location

Store generated bundles and check reports in the main checkout's local (gitignored) results directory under `experiments/level2-sm120/e04-validation/results/<run-id>/`, even when running from a PR worktree, and record run context per [experiments/run-record.md](../../../run-record.md). Output bundle directories must not already exist.

## Endpoint semantics

Endpoints are resolved directly from [model/sm120/endpoints.json](../../../../model/sm120/endpoints.json):

| Workload | Endpoint | First stage | Behavior |
| --- | --- | --- | --- |
| `csa` | `complete` | `prepare` | Runs projection, compression, FP4 packing, cache append, scoring/selection, counting, mapping, and sparse MLA (`prepare` through `attend`). |
| `csa` | `index_to_output` | `select` | Default. Assumes prepared FP4 index operands and appended caches; captures `select`, `count`, `map`, and `attend`. |
| `csa` | `consumer_only` | `attend` | Assumes pre-mapped `local`/`extra` slots and counts (`ids`, `counts`, `local`, `extra`, `lens` labeled `input`); captures `attend` only. |

Note on optional arrays and driver limits:
- In `capture_csa.py`, `scores` is omitted because the timed CUDA graph (`Batch.full()` / `select(weights)`) does not return them (`scores=None`), and `Batch.validate()` keeps its local verification `scores` buffer internal. Pass `--no-out` on large batches (such as `b32-h128k-q1024`, where `out` alone is 2 GiB) to omit the optional `out` array while keeping full validation and replay verification.
- `Batch.validate()` requires `first >= 4` and distinct winner lists per row (`unique_winner_lists == rows`) plus distinct per-request `ids_sha256`, so it fails whenever several rows see the same visible compressed range below `top_k` (for example `first // 4 < 512` with `rows >= 4`).

## Commands

Run from the repository root (pass `--compact` on CSA for the sliding-window two-page-table layout with `-1` non-resident leading pages):

```bash
RUN_DIR="/path/to/main/Andante/experiments/level2-sm120/e04-validation/results/<run-id>"

# CSA: compact two-page-table regression and full B32 128K capture
python3 -B experiments/level2-sm120/e04-validation/native/capture_csa.py \
    --batch 1 --rows 128 --history 4096 --compact --endpoint index_to_output \
    --output "$RUN_DIR/csa-b1-h4k-compact"

python3 -B experiments/level2-sm120/e04-validation/native/capture_csa.py \
    --batch 32 --rows 1024 --length-k 128 --compact --no-out --endpoint index_to_output \
    --output "$RUN_DIR/csa-b32-h128k-q1024"
```

After capturing a bundle on the RTX 5090, run the independent reader check (anywhere, ICT server 32 by default) to validate digests, producers, addresses, and sector totals:

```bash
python3 -B -m model.sm120 check "$RUN_DIR/csa-b1-h4k-compact" "$RUN_DIR/csa-b1-h4k-compact-report.json"
```

## Stage 2 CSA consumer

Run the neighboring grid sweep and fixed-useful-bytes locality controls on
the designated RTX 5090 with `nvcc`, `nsys` and the registered
[`attention.o`](../rtx5090/sparse/registered.sha256). Supply the exact object
using `--attention-o`. Use seven alternating blocks for the archived protocol.

```bash
python3 -B experiments/level2-sm120/e04-validation/native/bench_stage2_csa.py \
    --suite all --blocks 7 --attention-o "$ATTENTION_O" --out-dir "$RUN_DIR/stage2-csa"
```

Preserve `sources/` and `env.json` with the raw samples. They record the
driver bytes, launcher sources, registration file, any adjacent slot
evaluator and the separate executable hashes. A cached launcher is reused
only when its build inputs and both binary digests still match. A digest
for the registered object alone cannot identify a Python driver.

Check input identity without a GPU using a fresh destination.

```bash
native=experiments/level2-sm120/e04-validation/native
python3 -B -E -S "$native/test_stage2_native.py"
python3 -B -E -S "$native/bench_stage2_csa.py" --suite all --generate-only \
    --out-dir "$RUN_DIR/stage2-inputs"
```

Compare all ten tensor digests in each capture manifest. Six address and
length arrays are materialized. Query, sink and both KV pools are hashed
without writing the heavy files. This check covers inputs only. A staged
driver without the evaluator uses the tested standard-library slot mirror.

`shape.prefix` records populated rows and `shape.capacity_rows` records the
1,024-row CUDA allocation. `predict-archived` uses the latter by default.
For earlier locality captures lacking this field, pass `--capacity-rows 1024`
explicitly to reproduce the allocation. The benchmark's sweep
`--capacity-rows` setting controls causal index generation.
