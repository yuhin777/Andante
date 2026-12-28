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
| Native | [E4](../e4-operator/README.md) RTX 5090 measurement. Use the single-stream request graph median. Complete one request before starting the next. Keep the original four-arm acquisition at both anchor sizes. |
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

At the measured anchors, `best_native_over_async` uses the minimum of
the same run's Serial, Pipeline, Barrier and Batched medians. Report
this separately from the primary result. Retain each supplemental
Native arm and its ratio to Async. The old two-arm campaign contributes
independent `prior_native_serial_us`, `prior_native_pipeline_us` and
`prior_native_us` (the faster old median), with their own ratios.

## Model selection

For current shared-heap projections run [V11 Ports](../../../sm120/model/README.md#run-the-model).
The [archived revision](../../../sm120/model/README.md#historical-reproduction)
preserves the V10 and V11 Base comparisons.
For the separate [V8 memory replay](../../../doc/sm120/contention.md)
run [contention_sweep.py](contention_sweep.py) with `--per-source` and
select `scenario=nominal` for the primary rows. The [cache study](../../../doc/sm120/cache.md)
varies overlap traffic. Keep those scenarios separate from the frozen V7
tables and the serving transfer that reads them.

## Measured Native Serial sweep

Use the [measured sweep](measured-sweep.md) for the three primary
comparisons at B=1…16. It pairs verified Serial measurements with the
frozen V7 model at the same offset. Only groups with all three measured
offsets report a Native ratio. Gaps remain visible in the charts.

## V7 replay

Use [grid.py](grid.py) and the [V7 service contract](../../../doc/sm120/grid-service.md)
to reproduce the original projection of all 448 batch-size points. The V6 commands
below reproduce the earlier sweep. Keep both trees and all signed-off
inputs at their original paths. Results are local.

From the checkout root, set `MAIN` to the archival checkout. Use Python
3.11.4 or later, a C++17 compiler, Make and Matplotlib. Stage from the
reviewed source tree and use a new path on the CPU replay host.

```bash
set -euo pipefail
e5=experiments/level2-sm120/e5-projection
archive="$MAIN/experiments/level2-sm120"
dir="$PWD/build/grid-replay"
python3 -B "$e5/grid.py" stage "$archive" "$dir"
python3 -B "$dir/grid.py" run "$dir" --jobs 2
python3 -B "$e5/grid.py" report "$dir" "$dir/study" "$dir/verified"
diff -r "$dir/tables" "$dir/verified"
python3 -B "$e5/tile_audit.py" "$dir/study" "$dir/tiles"
python3 -B "$e5/plot_sweep.py" "$dir/verified/summary.csv" "$dir/figures"
```

Staging validates the frozen prepared E4 captures and both measured
anchors, the continuous traces, the old sweep, the [direct producer](../e05-operator/prefill/native/direct.md),
the three descriptor-graph repetitions, same-card bandwidth probes,
the archived aligned scan controls and the independent application
ranges. The `20261221-model-audit` inputs under the E05 and E07 archive
IDs retain their original environment and source identities. Keep
`v7-inputs.json` with its staged sources. Copy the complete staged
directory to a CPU host if needed. For a later report, return the two
directories `study` and `tables` and point `report` at the staged inputs
and the returned study.

* The acquisition supplies measured Native Serial, Pipeline, Barrier
  and Batched at B=1 and B*=4 (128 Ki) or 8 (longer). At other B,
  independently extend each policy's two matched anchors by
  `T(1)+(B−1)(T(B*)−T(1))/(B*−1)`. Label the minimum of these four
  curves as an estimated policy envelope. Cross-request graph behavior
  and memory capacity at an unmeasured B remain unverified. Use only
  `tables/anchors/by-offset.csv` for claims about the fastest measured
  policy or [E9](../../level4-serving/e9-serving/README.md).
* The two Andante arms are separate complete predictions at every B.
  Use only nominal traffic. Each row in `tables/by-offset.csv` contains
  that offset's three ratios, the competitive control, original V6 stages,
  V7 charge changes and diagnostic sensitivities. `tables/summary.csv`
  takes the three paired ratios' median per profile, length and B. Time
  medians are separate. Never multiply medians or pool shapes.
* `tables/solo.csv` compares B=1 directly with the calibration and a
  separate GPU follow-on probe. `tables/losses.csv`, when present, gives
  the time budget for each Async loss by offset. The optional
  `tables/below-parity.csv` decomposes every below-parity median for all
  four reported ratios at its actual middle offset. `study/batches.csv`
  contains served bytes, capacities, reader and writer counts, scan
  utilization and busy time. Scan and Main loss fields ending in `_us`
  are microseconds. The per-client `alone`, `joint`, port `busy` and
  `scan_cycles` counters use cycles. Port peaks are capacity fractions.
  The first-output and visibility times are core-relative. The one
  software control charge is outside `study/timelines.csv`.
* The sensitivity file tests priority and locality on the same inputs
  separately from the nominal tables. The unadjusted proxy diagnostic
  allows a different device's traffic to violate the target solo rate.
  Review discrepancies before interpreting the calibrated result.
  The [tile analysis](tile_audit.py) uses 128 individual service spans,
  waits at the Main queue and split-tile resource bounds. It supplies
  no timing result for a redesigned physical engine.

## Archived V6 comparison

### Recompute the comparison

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

### Replay the model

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

## Batch-size sweep

For the historical V6 protocol use the [nominal E5 sweep](sweep.py) to plot prepared-input speedup
as local batch size varies. Keep the original E5 comparison intact.
For each of seven profiles, replay 1,024 causal rows per request at
128 Ki, 256 Ki, 512 Ki and 1 Mi, with every integer B from 1 to 16.
The numerator is **request-serial Native**. The denominator is always
the **modeled Andante Async** batch duration.

### Two measured Native batch sizes

Use `e07-design-space/results/20261221-request-serial/e5/by-offset.csv`
with its matched E4 records. Recheck all input identities and the
single-stream selections. Each offset uses the RTX 5090 median at B=1
and at B=T, where T=4 at 128 Ki and T=8 elsewhere. Return these two
observations unchanged. For the remaining B use

```text
N(B) = N(1) + (B - 1) × (N(T) - N(1)) / (T - 1)
```

The schedule repeats one full graph per request. Estimate the cost of
each additional request from the measured difference within that offset.
The line interpolates for 1 < B < T and extrapolates for B > T. The
intercept at zero has no physical interpretation. This model cannot
establish the size of cache, capacity or launch effects at unmeasured
loads. B=16 is extrapolated for every profile and length. Avoid treating
a crossing near 1× as a measured threshold.

### Replay and aggregation

Stage the same V6 source, prepared services, continuous-issue traces,
and four-policy reference used by E5. The [sweep driver](../e07-design-space/sram-cim/prepared_batch.py)
expands only the batch loop and selects nominal traffic. The replay
starts each batch from an empty execution window after all Preparation.
It reuses an existing representative trace and calibrated Main service
for each request. Retain ID joins and visibility, conversion, dispatch,
contention, fill, and the final drain. The hardware resources and clock
remain fixed. Additional requests can affect the timing of earlier work,
so always simulate each B independently. The replay also checks Andante
Serial against B times its single-request model cost.

For each offset compute N(B) divided by that offset's Async time. Plot
the median of three paired ratios. Do not divide separately reduced
times. Report each model and length separately, keeping points below
1×. The interval from `ratio_min` to `ratio_max` is the spread across
offsets. It does not measure extrapolation uncertainty.

### Reproduce the sweep

Use Python 3.11.4+ and a C++17 toolchain for replay. Use a Python
environment with Matplotlib for the charts. From the repository root,
set `MAIN` to the local archive checkout and `RUN` to a fresh path.

```bash
set -euo pipefail
e5=experiments/level2-sm120/e5-projection
archive="${MAIN:?Set MAIN}/experiments/level2-sm120"
dir="${RUN:?Set RUN}"
python3 -B "$e5/test_sweep.py" -v
python3 -B "$e5/sweep.py" stage "$archive" "$dir"
python3 -B "$dir/sweep.py" run "$dir" --jobs 2
python3 -B "$e5/sweep.py" report "$dir" "$dir/study" "$dir/verified"
cmp "$dir/sweep/by-offset.csv" "$dir/verified/by-offset.csv"
cmp "$dir/sweep/summary.csv" "$dir/verified/summary.csv"
python3 -B "$e5/plot_sweep.py" "$dir/verified/summary.csv" "$dir/figures"
```

To execute remotely, copy the staged directory to the reserved CPU
host, run its `sweep.py run` there and return `study` and `sweep`
before the local check. The report verifies the original E5 anchors
and the complete nominal timeline. Expect 1,344 paired rows and 448
summary rows, with 56 measured, 140 interpolated and 252 extrapolated
Native numerators. Keep all outputs local. The [renderer](plot_sweep.py)
creates seven individual PDF, SVG and PNG figures and one seven-page PDF.
