# Replaying the V11 experiments

Read the [service description](../../../../sm120/model/v11/README.md),
[primary-source review](../../../../doc/sm120/v11-sources.md) and
[kernel map contract](mapping.md) first. Use Python 3.11 or newer,
a C++17 compiler and GNU Make. Rebuilding the maps and exercising the
archive tests additionally require NumPy. Replaying exported data is CPU-only.

## Evidence boundaries

| Study | Inputs and split | Independent output |
| --- | --- | --- |
| [Paired clients](probe-protocol.md) | Use only the registered training board rates, programmed geometry, release and the matching unprofiled solo durations. Freeze before starting the test process. | Two profiler ranges per point, 21 shuffled timing rounds and a second process. Three releases of one geometry are correlated. |
| [Addressed K scan](../../e4-operator/v11-scan/protocol.md) | Predict 20 shared-prefix cases from the planned 17-sector cadence before measurement. | L2 and DRAM reads, with actual per-warp gate slip. Keep the slower gate experiment as a separate post hoc diagnostic. |
| [Main traffic](main-protocol.md) | Two original calibration requests per family, remaining historical requests diagnostic, one new seed per family. | Four range byte counts, totals and a read reuse proxy. No duration target enters the calibration. |
| [Prepared sparse batch](projection.py) | V10 launch, retirement and service boundary, new address replay, same per-offset Native observations. | A projection. There is no independent hardware time for the dedicated architecture. |

For fresh collection see the [paired](../../e4-operator/v11/README.md),
[scan](../../e4-operator/v11-scan/protocol.md) and
[Main](../../e4-operator/v11-main/protocol.md) methods. GPU-specific paths
and the original raw data remain in the run records in the main checkout.
Use a separate identifier for every new capture. Preserve the split even
on poor predictions. A new device requires new independently frozen port
rates and a board-specific acquisition plan.

## Reproduction from the local archive

From this worktree root, set `R` to the main checkout and `T` to the
graduation materials directory. The fifth argument controls parallel jobs.
Give the runner a new destination. It performs no remote operations.

```bash
P=experiments/level2-sm120/e5-projection/v11
X="$R/experiments/level2-sm120"
E="$X/e05-operator/results/20261224-v11"
D="$X/e07-design-space/results/20261224-v11"
REF="$T/thesis-degree/figures/sm120-cim-heap-b8/SM120-Heap-B8-pairs.csv"
bash "$P/replay.sh" "$E" "$D" "$REF" "$D/reproduced" 8
```

To regenerate just the mapped inputs, choose an empty destination.

```bash
python3 -B -m sm120.model.v11.main_trace --archive "$R/experiments" --out "$D/rebuilt-maps"
cmp "$D/rebuilt-maps/SHA256SUMS" "$D/maps/SHA256SUMS"
```

The archive stores calibrated coefficients, digests, panel scores, compiler
invocations, per-case JSON, the full-cycle residual history and comparison
tables. Floating-point tolerances are explicit in [projection.py](projection.py).
Replay runtime and binary hashes can vary by machine and compiler.

## Interpreting the output

* `train` and `test` separate acquisition panels. `cases.csv` contains
  signed row errors. `summary.csv` has absolute and signed means, nearest-rank
  p95 and maxima. `cost.csv` gives simulation cost. `deltas.csv` compares
  against each serial order. `analysis/probes-test.csv` also reports
  percentiles under 5,000 resamples of whole geometries. These describe
  dependence on the particular finite panel.
* `fit/historical.csv` labels old calibration and diagnostic rows.
  `new/holdout.csv` is exclusively the new Main panel. `scan` and `scan4`
  contain the planned and slower issue checks. An error of the DRAM/L2
  ratio in percentage points has a different denominator from DRAM MAPE.
* `nominal` pairs three offsets at each of seven profiles and four lengths,
  for both serial and asynchronous execution. B=8 has the frozen figure
  reference. At 128 Ki rerun B=4 for the matched four-arm comparator.
  `single` checks the no-overlap case. `analysis/shapes.csv` takes medians
  of ratios computed within each paired seed. Use `comparison.csv` for
  geometric means across shapes. A blank fastest-Native field indicates
  missing simultaneous measurements.
* `sensitivity` changes one assumption per run for the 512 Ki, first-offset
  cases. `small` uses 64 MiB, `dense` uses 1/64 sets, `split` staggers four
  K cohorts by a few cycles, `two_cta` doubles native CTA slots and
  `row_order` serializes CTA arrivals. `private` gives each client a full
  cache and loses producer-to-reader ID hits. `admission` and `late` change
  pending slots and fill time. `dominant` uses the alternative V10
  dominant-share grant. `dram80` and `l280` reduce one port by a fifth.
  `extra_pass` doubles the iteration count. Check residuals for every variant.
* `inspect` is a post-freeze diagnostic. Holding K at 50%, K alone at
  100%, Main alone at 100% or both cold tests exposure to lost locality.
  The same grants and progress rules apply. Nominal cycles must reproduce
  the frozen run. Per-interval CSV files contain wall cycles and serviced
  bytes per cycle when 170 Indexers are scanning and a native grid is live.
  `full_both_cycles` removes incomplete CTA waves under the assumed schedule.
  In `analysis/exposure.csv`, all-cold cases are stresses, not worst-case
  bounds. The missing 128 Ki B=8 four-arm comparator is never imputed.
