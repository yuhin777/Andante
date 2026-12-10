# Native SM120 capture exporters

These exporters write untimed, numerically validated capture bundles conforming to the [SM120 capture contract](../../../../model/sm120/capture.md) and [endpoint manifest](../../../../model/sm120/endpoints.json). They import directly from the existing timed drivers without modifying any timed path, verify the eager reference checks, replay the selected CUDA graph from poisoned output buffers, and write bundles via `model.sm120.ir.bundle.write_bundle`.

> [!NOTE]
> Native capture has not been run yet in this PR (no GPU was available during authoring). Only Python syntax compilation (`python3 -m py_compile`) and contract inspection have been performed.

## Files

| File | Role |
| --- | --- |
| [capture_csa.py](capture_csa.py) | Exports CSA `Batch` bundles from [shared-baseline/batch.py](../../../level1-rtx5090/shared-baseline/batch.py) after `Batch.validate()` and poisoned CUDA-graph replay |
| [capture_msa.py](capture_msa.py) | Exports MSA bundles from [control-minimax-msa/measure.py](../../../level1-rtx5090/control-minimax-msa/measure.py) after `measure.validate()` and poisoned CUDA-graph replay |
| [_export.py](_export.py) | Shared tensor serialization (raw little-endian C-order bytes, raw 2-byte `bfloat16`), endpoint resolution from `endpoints.json`, git/device metadata, and bundle writer dispatch |

## Required environment

Native capture requires a physical RTX 5090 (SM120) with the Level 1 CUDA 13.2 environment: PyTorch, Triton, NumPy, `pynvml`, and the pinned FlashInfer build `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` verified by [shared-baseline/reference.py](../../../level1-rtx5090/shared-baseline/reference.py). CPU checks of captured bundles (`python3 -B -m model.sm120 check ...`) require only the repository Python environment and run anywhere (ICT server 32 by default).

## Output location

Store generated bundles and check reports in the main checkout's local (gitignored) results directory under `experiments/level2-sm120/e04-validation/results/<run-id>/`, even when running from a PR worktree, and record run context per [experiments/run-record.md](../../../run-record.md). Output bundle directories must not already exist.

## Endpoint semantics

Endpoints are resolved directly from [model/sm120/endpoints.json](../../../../model/sm120/endpoints.json):

| Workload | Endpoint | First stage | Behavior |
| --- | --- | --- | --- |
| `csa` | `complete` | `prepare` | Runs projection, compression, FP4 packing, cache append, scoring/selection, counting, mapping, and sparse MLA (`prepare` through `attend`). |
| `csa` | `index_to_output` | `select` | Default. Assumes prepared FP4 index operands and appended caches; captures `select`, `count`, `map`, and `attend`. |
| `csa` | `consumer_only` | `attend` | Assumes pre-mapped `local`/`extra` slots and counts (`ids`, `counts`, `local`, `extra`, `lens` labeled `input`); captures `attend` only. |
| `msa` | `complete` | — | Unavailable; refused because `measure.py` starts from pre-packed NVFP4 index operands. |
| `msa` | `index_to_output` | `score` | Default. Captures `score`, `select`, `layout`, and `attend` (`visible` labeled `input`). |
| `msa` | `consumer_only` | `attend` | Assumes transposed per-query block lists (`visible`, `scores`, `ids`, `q2k` labeled `input`); captures `attend` (`out`; union arrays are not exported yet). |

Note on optional arrays and driver limits:
- In `capture_csa.py`, `scores` is omitted because the timed CUDA graph (`Batch.full()` / `select(weights)`) does not return them (`scores=None`), and `Batch.validate()` keeps its local verification `scores` buffer internal.
- `Batch.validate()` requires `first >= 4` and distinct winner lists per row (`unique_winner_lists == rows`) plus distinct per-request `ids_sha256`, so it fails whenever several rows see the same visible compressed range below `top_k` (for example `first // 4 < 512` with `rows >= 4`).
- In `capture_msa.py`, `union_blocks`, `union_masks`, and `union_count` are omitted (`backend["union_export"] = "not exported: native builder output order not yet inspected on the pinned backend"`). Follow-up: export them after reading the native union builder source on the GPU host so row ordering comes directly from that source.

## Commands

Run from the repository root (pass `--compact` on CSA for the sliding-window two-page-table layout with `-1` non-resident leading pages, and `--history-k 3` on MSA for the 17-visible-block boundary case):

```bash
RUN_DIR="/path/to/main/Andante/experiments/level2-sm120/e04-validation/results/<run-id>"

# CSA: compact two-page-table regression and full B32 128K capture
python3 -B experiments/level2-sm120/e04-validation/native/capture_csa.py \
    --batch 1 --rows 128 --history 4096 --compact --endpoint index_to_output \
    --output "$RUN_DIR/csa-b1-h4k-compact"

python3 -B experiments/level2-sm120/e04-validation/native/capture_csa.py \
    --batch 32 --rows 1024 --length-k 128 --compact --endpoint index_to_output \
    --output "$RUN_DIR/csa-b32-h128k-q1024"

# MSA: 17-visible-block regression (q=0 sees 17 blocks at history_k=3) and 32K capture
python3 -B experiments/level2-sm120/e04-validation/native/capture_msa.py \
    --history-k 3 --endpoint index_to_output \
    --output "$RUN_DIR/msa-h3k"

python3 -B experiments/level2-sm120/e04-validation/native/capture_msa.py \
    --history-k 32 --endpoint index_to_output \
    --output "$RUN_DIR/msa-h32k"
```

After capturing a bundle on the RTX 5090, run the independent reader check (anywhere, ICT server 32 by default) to validate digests, producers, addresses, and sector totals:

```bash
python3 -B -m model.sm120 check "$RUN_DIR/csa-b1-h4k-compact" "$RUN_DIR/csa-b1-h4k-compact-report.json"
python3 -B -m model.sm120 check "$RUN_DIR/msa-h3k" "$RUN_DIR/msa-h3k-report.json"
```
