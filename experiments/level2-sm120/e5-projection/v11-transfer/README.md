# SM120 V11 cross-device validation

This directory adds observers, adapters and offline scoring to the
[contention study](../v11-contention/). V10 and the original V11 model
are unchanged. The [registration](registration.md) fixes the demand
criteria and primary timing rule. Treat the physical 5090 as a
timing-only target. No measurement of simultaneous duration, joint
traffic or observed lag enters a prediction.

## Reproduce from the retained evidence

From the validation worktree, set `ARCHIVE` to the absolute path of
`Andante/experiments/level2-sm120` in the data checkout. Use a fresh
output path. The comparison was tested on macOS with Python 3.14.6.
The timing workers used Python 3.12 on Linux.

```bash
P=experiments/level2-sm120/e5-projection/v11-transfer
O=experiments/level2-sm120/e4-operator
F="$ARCHIVE/e07-design-space/results/20261224-v11-transfer"
A="$ARCHIVE/e05-operator/results/20261224-v11-transfer"
D="$(mktemp -d)"
bash "$P/reproduce.sh" "$ARCHIVE" "$D/replay"
```

This expands the full projection trace, checks the 168 source rows
against the previous projection, reproduces the correlated pressure
targets and checks CUDA timing cuts, range order, placement and
predictions. It compares the outputs with the archive. For independent
implementations starting from lower-level event records, see
`$F/review/README.md`, `$A/native/run-record.md` and
`$A/target/cache-compare/README.md`. The `$F/history` replay uses the
[historical adapter](../v11-transfer-history/). Those timing observations
were already examined before registration.

## Projection and portable forecast

The CPU worker under `$F/jobs/v11xf-trace-a` contains a sealed input
stage, the exact compilation command and the observer output. Its
`run.sh` expects the V11 map directory on the source server. Use
`$ARCHIVE/e07-design-space/results/20261224-v11/maps` on another machine.
`trace.py` adds logging to a new scratch tree. `distribution.py` counts
only the common cycles of full attention waves with 170 active K
readers. Keep offered demand, granted service and full-batch time
separate. Quantiles are sampled by A DRAM demand weighted by those
cycles. Each vector comes from a single observed joint step. There
is no construction from separate marginal peaks.

```bash
python3 -B "$P/build_native.py" "$D/model" \
  "$ARCHIVE/e07-design-space/results/20261224-v11-contention/freeze"
python3 -B "$O/v11-transfer/pack.py" "$ARCHIVE" "$D/kit"
python3 -B "$O/v11-transfer-hybrid/match.py" prepare \
  "$ARCHIVE" "$D/replay/trace/targets.csv" "$D/windows"
```

Follow the [native acquisition instructions](../../e4-operator/v11-transfer/)
for the independent stage. With `SOLO` set to that stage and `SMS` to
84 or 170, bind numerical predictions before starting a paired worker.

```bash
python3 -B "$D/model/native.py" predict --solo "$SOLO" --sms "$SMS" \
  --maps "$D/kit/maps" --jobs 8 --out "$D/pred"
python3 -B "$D/kit/freeze.py" "$SOLO" "$D/pred/predictions.csv" "$D/pred/cut.json"
# Once the native joint phase has produced BENCH
python3 -B "$D/model/native.py" score --solo "$SOLO" --pred "$D/pred" \
  --bench "$BENCH" --out "$D/scored"
```

Use a Linux host with g++ and C++17. The portable replay keeps the
earlier sampling, latency, calibration and kernel boundaries. The
adapter sets cache size and SM count and accepts the corresponding
historical rates. The primary uses admission delay, independent
partition solos for available-SM service and the half-strength port
term. The linear fallback is recorded if a partition is unavailable.
Both boards provided both requested partitions.

## Controlled and accelerated readers

The [pressure worker](../../e4-operator/v11-pressure/) is independent
of PyTorch. Stage all four source files with the trace target CSV.
Its driver records solo and joint schedules, gate spread, CTA locations,
timestamps, checksums, both serial controls and both client times.

```bash
mkdir "$D/press"
cp "$O/v11-pressure/"* "$D/press/"
cp "$D/replay/trace/targets.csv" "$D/press/"
python3 -B "$D/press/run.py" --sms "$SMS" --reps 21 --out "$D/pressure-data"
```

See [the accelerated-reader protocol](../../e4-operator/v11-transfer-hybrid/protocol.md)
and [the matching rule](../../e4-operator/v11-transfer-hybrid/matched.md)
for the two supplements. The exact captured run directories contain
both `src` and an outer `run.sh`. For a fresh stage with the native
dependencies and CUDA 13.2, use a separate parent folder per run.
The 84-SM path also needs the source-board NCU tool and permissions.

```bash
H="$O/v11-transfer-hybrid"
mkdir "$D/hybrid" "$D/matched"
python3 -B "$H/stage.py" "$D/kit" "$D/model" "$O/v11-pressure" "$D/hybrid/src"
python3 -B "$H/match.py" stage "$D/windows" "$D/model" "$O/v11-pressure" "$D/matched/src"
(cd "$D/hybrid" && MAPS="$D/kit/maps" bash src/run.sh "$SMS")
(cd "$D/matched" && MAPS="$D/windows/maps" bash src/run.sh "$SMS")
for job in hybrid matched; do test "$(cat "$D/$job/out/exit")" = 0; done
```

The acquisition wrapper preserves failed runs for inspection. Check
the inner `exit`, the presence of all files, and the checksums before
accepting any job. The minimal target SDK needed a separate profiler
API declaration header for compilation only. No target profiling was
performed. The CPU scores are reproducible from retained outcomes.
Fresh GPU timings will vary.

## Reporting contract

`metrics.py` uses equal weight over medians per geometry and commanded
release. The denominator for the signed and absolute percentage errors
is measured duration. `slowdown_mae_pp` uses the separately measured
solo denominator. The `clusters` column counts distinct geometries.
The separate audit clusters by workload family. `summarize.py` includes
both family and geometry counts, empty strata and a fixed-trajectory
counterfactual. `exposure.py` and `recount.py` are diagnostic only.
The alternative historical port values and paired durations never
relabel the main score. Keep the seven-input and four-window supplements
separate from the primary registered panels.
