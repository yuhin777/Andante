# Full development evaluation

[The suite](suite.py) evaluates only the development manifest in
[the preregistration](protocol.json). It cannot acquire blind observations,
authorize a freeze or promote a result to the paper split. A successful
process exit means the evidence was processed. Read `accepted` and every
entry in `gates` to determine whether the numerical targets were met.

## Inputs and runs

Stage the E3 raw directory, E1 context sweep, historical SQLite profiles
and [GPU evidence](probes/README.md) outside the model tree. A directory
may link to several separate run archives. Keep source, sidecars, activity
files and event records together. Do not overwrite an earlier capture.
Use Python 3.10 or newer on the CPU evaluation host.

```bash
export WORKERS=6
# If evaluating a Git archive, export ANDANTE_REVISION with its commit.
bash reproduce.sh "$E3" "$E1" "$DATA" "$OUT/core" "$PROFILES"
db="$OUT/core/hardware.json"
bash supplement.sh "$E3" "$E1" "$DATA" "$PROFILES" "$db" "$OUT/extended"
(cd "$OUT/extended" && sha256sum -c SHA256SUMS)
```

[The second wrapper](supplement.sh) requires the additional data listed
in the [probe guide](probes/README.md#additional-development-evidence).
It reruns the independent mechanism checks and two distinct editions of
the full suite. For a single edition choose the call explicitly.

```bash
python3 -B suite.py "$E3" "$E1" "$PROFILES" "$DATA" "$db" "$OUT/stock" --workers 6 --stock
python3 -B suite.py "$E3" "$E1" "$PROFILES" "$DATA" "$db" "$OUT/intervention" --workers 6
```

Use the stock edition as the primary software comparison. Its 32 EXACT
records use the ordinary indexer binary on two **constructed inputs**.
The intervention edition uses the same 32 identities with a **changed
threshold assignment**. Both are development stress tests. They differ in
initial candidate counts and physical winner lists. Never combine them
into 64 observations of the same path or choose the smaller error for
each configuration. [The detailed EXACT report](full_validation.md)
also checks resource declarations and the paired path contrasts.

## Evidence and interpretation

- The two editions share 16 historical cases, 64 fresh ordinary B0/B1
  cases, four held-out E3 shared access patterns and 432 concurrent
  controls. A group of three controls uses the same foreground work for
  solo, compute and memory competitors. The 144 memory contrasts use the
  separately observed auxiliary byte rate. They test the effect of
  competing traffic and do not isolate one link's bandwidth.
- Historical predictions use a static winner scenario and only the
  projected launch geometry. Fresh ordinary predictions require explicit
  candidate counts, an empty fallback map and 512 physical slots per row.
  Each EXACT input identifies one queued row and a four- or seven-pass
  path. A missing dynamic field fails the evaluation.
- The suite serializes the entire analytical forecast, the launch
  projections and their digests before reading measurement labels or the
  linear comparator's historical anchor. Only the comparator uses this
  anchor. The anchor itself is included in its development score. The
  ideal roofline uses compulsory traffic and operation counts. PR 34
  declines shapes outside its published domain. Neither coverage nor an
  observed anchor is evidence of out-of-sample accuracy.
- The [fixture](../../experiments/level1-rtx5090/shared-baseline/batch.py)
  checks causal visibility, independent winner ordering, page translation,
  cache writes and attention values. The CPU replay checks per-request
  evidence, source revision, fixed precision bounds and both graph arms'
  hashes. The physical compressed-slot bytes must reproduce the hash for
  each request with a dynamic address sidecar. The CPU check cannot recover
  a logical mask from a digest. It depends on the verified capture program
  running with assertions enabled. Historical LSE comes from a separate
  [untimed replay](numerical_check.py) tied to the original fixture and
  output. The original E1 graph did not expose that value.
- Validate the concrete score specialization and ordered launch roster.
  A fused selection contributes to its enclosing grid exactly once. New
  activity records include relative starts and streams. Older ordinary
  records supply only duration series. Keep profiled durations, marked
  stage times and unmarked complete times separate. A model-internal first
  QK event has no measured counterpart here.
- `analytical.json` includes work sources, schedules and internal estimates.
  `development-predictions.json`, `development-measurements.json` and
  `development-launches.json` are [custody](custody.md) inputs.
  `diagnostics.json` contains all per-case errors, absolute differences,
  noise-excluded pairs, wrong directions, unsupported comparisons, worst
  identities and decision flags. Use the public manifest to decode IDs.
  No observations are trimmed. A checksum supports replay and corruption
  detection. Independent source review and a separate custodian are still
  required for a blind release.

## Matched regression analysis

[The review program](review_suite.py) reconstructs the custody metrics
and records absolute errors, underprediction counts and worst cases for
each metric and kernel family. It reports ties and incorrect directions
by axis. To compare revisions, use archives of the same edition with
identical measurements and launch projections.

```bash
python3 -B review_suite.py "$NEW/suite-stock" "$REPORT" --previous "$OLD/suite-stock"
```

A regression is any increase in per-point absolute percentage error.
This comparison never drops an unfavorable case. It does not classify
a change in the model as statistically significant.
