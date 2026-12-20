# E5. Projected Andante Performance on SM120

Compare the **elapsed time of one complete finite batch**. Start at
Preparation and finish when the last required output is complete.
Include input conversion where required, indexing, mapping, attention,
synchronization, dispatch, pipeline fill and drain. Use the same workload,
length, number of requests and input offset in all three arms.

| Arm | Source and schedule |
| --- | --- |
| Native | [E4](../e4-operator/README.md) RTX 5090 measurement. Choose the faster median of the two measured full-operator schedules per offset. Each may prepare requests as they enter. |
| Andante Serial | Projection. Prepare and convert every request before starting any indexer. Process each request through the dedicated Indexer, ID visibility, join, mapping and Attention before starting the next request. |
| Andante Async | Projection. Use the same preparation barrier, conversion, hardware and service costs. Admit another request to the Indexer when producers are free. A native consumer starts only after its own request's IDs have retired and joined. |

For **speedup**, divide the same measured Native time by each projected time.
The measured Native code can overlap its per-request producer with a
previous consumer. Serial captures the net effect of hardware replacement
and the change to serialized execution. Comparing Serial with Async
isolates the benefit of asynchronous scheduling on Andante.

## Recompute the comparison

Run E4 first. Set `MAIN` to the checkout containing the local archives.
From the repository root use Python 3.11.4+ and a fresh output path.

```bash
set -euo pipefail
level=experiments/level2-sm120
archive="${MAIN:?Set MAIN}/$level"
e5="$level/e5-projection"
python3 -B "$e5/run.py" "$archive" "$PWD/build/e4" "$PWD/build/e5"
cat "$PWD/build/e5/summary.csv"
python3 -B "$e5/test_finite.py" -v
```

The [reader](run.py) verifies the pinned finite-batch source, input and
output digests under `e07-design-space/results/20261220-batch-final`.
The [checks](finite.py) match E4 calibration, device, raw digest, service
medians and both finite Native timings. They validate the preparation
barrier, join timing, serial ordering and final completion before producing
the comparison.

- `by-offset.csv` holds 84 paired nominal cases. Times in microseconds
  cover four requests at 128 Ki and eight at 256 Ki, 512 Ki and 1 Mi.
- `summary.csv` holds 28 shape medians. Compute every ratio at the same
  offset before taking the median across the three offsets. Preserve
  slowdowns. The median of a ratio can differ from the ratio of medians.
- `serial_speedup` divides Native by Andante Serial. `async_speedup`
  divides Native by Andante Async. `scheduling` divides Andante Serial
  by Andante Async. The first and third factors multiply to the second
  within each offset.
- `native_model_us` extrapolates batch-one Preparation, Index and
  mapping-plus-Attention times over B requests. `native_time_error_pct`
  is 100 times the projected-to-measured Native time ratio minus 100.
  Keep this diagnostic separate from the measured reference. The
  summary flags offsets with absolute error above 5%.
- `external-by-offset.csv` and `external-summary.csv` repeat the check
  under all-external index-key and Main KV traffic. They are a memory
  sensitivity control.

## Replay the model

The current finite-batch replay uses the archived implementation of
`e07-design-space/sram-cim/finite_batch.py`. It targets 170 SMs at
2,730 MHz. Both Andante arms reuse the same per-shape tile/service
inputs across requests within a batch. This does not sample the variation
of every request's selector traffic. The model adds a fixed dispatch
charge per request outside the simulated timeline. Confirm the sum of
that charge and the final completion against each batch time.

To run with a separate CPU host, stage the verified source, score file
and fixtures in a new directory. Copy the entire directory to the
reserved host and set `staged` to its new path. The `e4/` subdirectory
keeps the measured input table separate from the E5 output table.

```bash
staged="$PWD/build/e5-input"
python3 -B "$e5/run.py" "$archive" "$PWD/build/e4" "$staged" --stage-only
```

Use Linux, Python 3.11.4+, Make and C++17 for the replay.

```bash
python3 -B "$staged/finite.py" "$staged" --jobs 2
```

On a reserved host with direct access to the archives, use
`--replay --jobs 2` on the first comparison command with a different
output directory. Both paths retain `study/batches.csv` and
`study/timelines.csv`. Keep source, digests, replay commands and tests
with the [run record](../../run-record.md).

## Earlier studies

The [v4 staging driver](replay.py) restores the four-length source at
`9ac480b` for the original RTX 5090 acquisitions. For the former
steady-state and v5 grid-policy scripts use the historical E4/E5
checkout at `b34b9d8` and its documented archives. The v5 study pins
the simulator at `440cbdd`. Keep those windowed rates and dispatch
experiments with their own revisions. The finite-batch reader never
substitutes a rate-derived period for a Native batch time.
