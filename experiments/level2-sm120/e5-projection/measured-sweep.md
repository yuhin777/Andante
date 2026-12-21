# E5 measured Native Serial sweep

Pair the single-stream Native Serial time with both [prepared V7 schedules](README.md).
All three arms finish the same finite batch of B private requests, each with
1,024 ready query rows. The two Andante times remain model projections.
This report changes the Native numerator at previously unmeasured batch
sizes and leaves the V7 services and scheduling unchanged.

## Reproduce

Use Python 3.11.4 or later. Plotting also requires Matplotlib. Run from the
repository root, set `MAIN` to the checkout containing the local archives
and choose a new output directory. Start from verified acquisition files.
The [E4 verifier](../e4-operator/supplemental.py) checks the raw measurements,
request identities and device before the E5 join.

```bash
set -euo pipefail
level=experiments/level2-sm120
e5="$level/e5-projection"
archive="${MAIN:?Set MAIN}/$level"
original="$archive/e07-design-space/results/20261221-model-audit/tables"
out="$PWD/build/measured-sweep"
mkdir -p "$out"
python3 -B "$level/e4-operator/supplemental.py" "$archive" "$out/verified"
python3 -B "$e5/measured_sweep.py" "$original" "$out/verified/supplemental.csv" "$out/tables"
python3 -B "$e5/plot_measured.py" "$out/tables/summary.csv" "$out/figures"
python3 -B "$e5/test_measured_sweep.py" -v
python3 -B "$e5/test_plot_measured.py" -v
```

The [merge](measured_sweep.py) pins both V7 CSV digests at
[revision 8f7ee2b](https://github.com/yuhin777/Andante/tree/8f7ee2b3ec1f9dd37da153352568c39141b46920/experiments/level2-sm120/e5-projection).
It expects exactly one supplemental outcome per non-anchor key. The key is
profile, length, offset and B. It rejects extra, duplicate or absent keys,
a different anchor digest, and timing data assigned to a failed attempt.
Keep the verified input CSV, its source files and the generated
`inputs.json` with the outputs.

## Evidence and coverage

| Native origin | Eligible cases | How to read the record |
| --- | --- | --- |
| `anchor` | B=1 and B=4 at 128 Ki or B=8 at longer lengths | Retain all 168 original offset rows, including the four-policy comparison. |
| `heldout` | Mistral 128 Ki and GLM 256 Ki at offset 400000, excluding anchors | Reuse the 28 eligible Serial prefix medians from the verified earlier campaign. |
| `supplemental` | All other non-anchor keys | Use the verified Serial-only median if the acquisition completed. |

Each successful offset supplies a median of 21 unmarked whole-batch GPU
event times. Measurements come from different acquisitions on the same
RTX 5090. The supplement runs a Serial-only graph. The earlier holdout
campaign also collected Pipeline timings. Only the frozen anchors provide
all four Native policies together. The new tables clear the other policy
times and ratios away from the anchors and set `best_native_source` to
`unavailable`. Continue to use the original `anchors/by-offset.csv` for E9.

`by-offset.csv` keeps the full grid and identifies the input source,
request digest, capture or failure record and reason. A successful capture
uses `native_status=measured`. The remaining statuses distinguish a direct
out-of-memory attempt (`oom`), an unattempted later size following an
earlier failure (`not_run`), and absent data (`missing`). No time enters
these three cases. If any occur, `gaps.csv` lists the affected offsets.
Allocation failures describe the test setup and do not establish a
universal batch limit.

## Reduction and figures

Form each ratio within one offset before taking the median over 200000,
300000 and 400000. Never multiply reduced ratios or divide reduced time
columns. The `summary.csv` table has one row per model, length and B.
`offsets` is the expected group size. `measured_offsets` and the three
`status_*` columns describe actual coverage.

- `native_over_serial` and `native_over_async` require three measured
  Native offsets. If any are unavailable, both ratios, Native time and
  its ratio range remain empty. Individual successful offsets stay in
  the detailed table.
- `serial_over_async` always uses the three original model pairs.
- `original_*` retains the old Native source, time and three ratios.
  `delta_*` subtracts the old value from the current value. The
  corresponding `change_pct_*` divides that difference by the old value
  and multiplies by 100. At summary level these compare the two medians.
  The historical `v6_*` fields are carried through unchanged.

The [plotter](plot_measured.py) writes one seven-page PDF and individual
PDF, SVG and PNG files. Each length has one curve. Filled circles mark
four-policy anchors, open circles mark supplemental Serial measurements
and diamonds identify groups containing a held-out measurement. Incomplete
groups break the curve. A strip at the corresponding length and B shows
the completed fraction and reason codes O, N or U for the three gap
types above. No historical interpolation or extrapolation fills a gap.

## Explain ratios below 1×

The merge also checks where an arm takes longer than its reference. It
writes each table only when that table has at least one deficit. The
`losses` and `below_parity` counts in `inputs.json` are grouped by metric.

- `losses.csv` contains one row for each available offset and metric below
  1×, including successful measurements in a group with a missing offset.
- `below-parity.csv` contains one row for each reported median below 1×.
  Sort the three offset ratios independently for each metric and take
  the middle observation. Break ties in increasing offset order. The
  recorded offset supplies every time in that row.

The four eligible metrics are Native / Serial, Serial / Async,
Native / Async and Best Native / Async. The last requires a measured
four-policy anchor. Native comparisons use only measured times from the
current merge. Neither the historical predictions nor the estimated
policy minimum can supply a reference. Serial / Async remains defined
when Native data are missing. In this case `reference_source` is
`V7 model` and `native_status` still records the acquisition outcome.

Both tables use the same timing ledger in microseconds. `ref_us` is the
numerator and `total_us` is the denominator. The reported ratio uses that
offset's times. The program checks both identities before emitting a row.

```text
total_us = solo_main_us + exposed_us + main_wait_us + control_us
deficit_us = total_us − ref_us
           = exposed_us + main_wait_us + control_us − ref_above_solo_main_us
```

`solo_main_us` is B times isolated Main service. `exposed_us` includes
the scan, ID publication, join and any idle time outside Main. Serial
has no concurrent Main penalty. Async charges its incremental shared-port
wait in `main_wait_us`. The dispatch proxy is `control_us`. For Serial /
Async, `common_control_us` identifies that same charge on both sides.
It cancels exactly, so the time deficit also equals Async core time
minus Serial core time. Do not add this field to the ledger again.

Read `reason` as a diagnosis of the timing budget. For example, a wait
large enough to cover a deficit need not be removable in isolation.
The exact partition does not establish a hardware counterfactual.
