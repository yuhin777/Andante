# E5. Prepared-input Sparse Attention Batch Speedup

Compare the elapsed time of **one finite sparse batch** from ready
inputs and resident KV through the final output. Use the same profile,
context, batch size and offset across arms. Count scoring, Top-K,
ID writeback, transfer and visibility, mapping, KV gather, Sparse
Attention, required movement and format conversion, launch, waits,
contention, fill and drain. Exclude all Preparation, new KV production
and cache writes, and output projection.

| Arm | Source and schedule |
| --- | --- |
| Native | [E4](../e4-operator/README.md) RTX 5090 measurement. Use the single-stream request graph median in the four-arm acquisition. Complete one request before starting the next. |
| Andante Serial | Projection. Finish each request through the dedicated Indexer, ID visibility, join, mapping, gather and Attention before indexing another request. |
| Andante Async | Projection. Use the same hardware and service costs. Admit another request when Indexer resources permit. Each consumer waits for its own ordered IDs. |

The three primary ratios all use the same offset and batch.

- `native_over_serial` compares two request-serial schedules. It includes
  the dedicated Indexer, its interface and layout costs and the difference
  between a GPU measurement and a calibrated model.
- `serial_over_async` keeps the Andante model fixed and changes its
  scheduling. It includes both cross-request Indexer utilization and
  overlap with a native consumer. For B=1 the times must be equal.
- `native_over_async` reports the combined effect. It equals the product
  of the other two ratios at each offset.

For the competitive control, `best_native_over_async` uses the minimum
of the same run's Serial, Pipeline, Barrier and Batched medians. Report
this separately from the primary result. Retain each supplemental
Native arm and its ratio to Async. The old two-arm campaign contributes
independent `prior_native_serial_us`, `prior_native_pipeline_us` and
`prior_native_us` (the faster old median), with their own ratios.

## Recompute the comparison

Run E4 first. Set `MAIN` to the checkout containing local archives.
From the repository root use Python 3.11.4+ and a fresh output path.

```bash
set -euo pipefail
level=experiments/level2-sm120
archive="${MAIN:?Set MAIN}/$level"
e5="$level/e5-projection"
python3 -B "$e5/test_finite.py" -v
python3 -B "$e5/run.py" "$archive" "$PWD/build/e4" "$PWD/build/e5"
cat "$PWD/build/e5/summary.csv"
```

The [reader](run.py) rechecks E4 against the raw confirmations.
It verifies the model source, fixture and table digests under
`e07-design-space/results/20261221-prepared-batch/model-current`.
The [checks](finite.py) bind the four-arm Native and earlier model
calibration to distinct captures on the same GPU. Main and adapter
costs stay at their original values from the earlier two-arm capture.
The new batch-wide marked probes do not replace those B=1 measurements.
The reader verifies the historical trace source, empty Preparation
interval, ID join, consumer order, serialization, single-request
equivalence and final drain.

- `by-offset.csv` has 168 nominal points. `summary.csv` has 56 medians.
  Report the 28 target rows with `batch > 1` separately from B=1.
  B=4 at 128 Ki and B=8 at 256 Ki, 512 Ki and 1 Mi.
- `geomean.csv` takes geometric means of the shape medians for each
  length and across all 28 shapes, separately for B=1 and target B.
  Compute each ratio before the offset median. Independently reduced
  ratios need not multiply exactly. Keep slowdowns in the aggregation.
- The same three filenames with the `external-` prefix apply the
  all-external index-key and Main KV traffic sensitivity. Both memory
  scenarios use the same measured Native observations.
- To inspect the two Andante schedules with the earlier calibration
  under `model/`, omit the E4 directory deliberately. The reader marks
  Native as pending and leaves Native time and both associated ratios
  blank. It never substitutes a windowed rate, a full operator time
  or a duration obtained by subtracting Preparation.

```bash
python3 -B "$e5/run.py" "$archive" "$PWD/build/e5-model-only"
```

## Replay the model

The [driver](../e07-design-space/sram-cim/prepared_batch.py)
targets 170 SMs at 2,730 MHz. Main uses the serial B=1 mapping and
Attention median. The model adds 32 microseconds of dispatch and one
measured adapter copy per request outside the core timeline. The copy
repackages already prepared queries and the packed index-key suffix.
It leaves historical KV intact. The no-copy diagnostic omits this
adapter cost. Timed joins and resource contention remain inside the
timeline through the last consumer.

A batch reuses representative selector traffic and a common Main service
across requests. Five profiles through 512 Ki use one historical score
stream per shape. The other shapes use per-offset request-zero traces.
This limits coverage of request-level variation. The Andante times are
projections calibrated on GPU measurements.

To use a separate CPU host, stage the verified source, score file,
fixtures and E4 inputs. Transfer the entire directory to the reserved
host and set `staged` to its new path.

```bash
staged="$PWD/build/e5-input"
python3 -B "$e5/run.py" "$archive" "$PWD/build/e4" "$staged" --stage-only
```

Use Linux, Python 3.11.4+, Make and C++17 for the replay.

```bash
python3 -B "$staged/finite.py" "$staged" --jobs 2
```

On a reserved host with direct access to the archives, add
`--replay --jobs 2` to the comparison command with a new destination.
Both paths retain `study/batches.csv` and `study/timelines.csv`.
Keep the commands, tests and digests with the [run record](../../run-record.md).

## Earlier studies

To regenerate the original prepared two-arm tables, use fresh paths and
the same explicit mode at both stages. The archived Native selection
uses the faster of the earlier single-stream and two-stream medians.
The Andante times and timeline checks are identical to the primary run.

```bash
python3 -B "$level/e4-operator/run.py" "$archive" "$PWD/build/e4-paired" --legacy-paired
python3 -B "$e5/run.py" "$archive" "$PWD/build/e4-paired" "$PWD/build/e5-paired" --legacy-paired
```

Use the [E4 and E5 readers at 712e0cc](https://github.com/yuhin777/Andante/tree/712e0ccbd2d4483645c2a48622c86205eebeda65/experiments/level2-sm120)
with their own instructions and archives for the supplementary
Preparation-inclusive finite operator. The [v4 staging driver](replay.py)
restores the four-length source at `9ac480b`. Use `b34b9d8` for the
earlier steady-state and v5 policy scripts. The v5 study pins its
simulator at `440cbdd`. Keep replenished throughput windows and
full-operator deployment sensitivity separate from prepared-input ratios.
