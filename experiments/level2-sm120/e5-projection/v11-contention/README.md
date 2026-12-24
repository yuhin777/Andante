# Evaluating contention with disjoint SMs

This independent harness builds on the [V11 validation](../v11-validation/README.md).
Keep the original runtime, candidate files and measurements unchanged.
Read the [registration](protocol.md) and [GPU acquisition procedure](../../e4-operator/v11-contention/README.md)
before interpreting any scores. The placement sweep tests conditional
latency, given a known independent solo for each arm and a known
resource configuration. It cannot validate an entire future device.

## Reproduce

From the validation worktree root, use Python 3.12 or newer and C++17.
The only Python dependencies for reduction and CPU replay are in this
repository or the standard library. The GPU acquisition needs its own
environment. Keep results outside the worktree.

```sh
R=$(cd ../../Andante/experiments/level2-sm120 && pwd)
A=$R/e05-operator/results/20261224-v11-contention
F=$R/e07-design-space/results/20261224-v11-contention
MAPS=$R/e07-design-space/results/20261224-v11/maps
P=experiments/level2-sm120/e5-projection/v11-contention
TMP=$(mktemp -d)
python3 -B "$P/check.py"
python3 -B "$P/score.py" "$F" --panel "$A/test" --out "$TMP/check"
```

To regenerate the predictions from source, first stage the two
executables in fresh directories. Compiler options below assume GCC
on Linux. On macOS use the local SDK and Clang instead.

```sh
python3 -B "$P/proxy.py" stage "$TMP/paired"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -I"$P" "$TMP/paired/proxy.cpp" -o "$TMP/paired/predict"
python3 -B "$P/proxy.py" run --engine "$TMP/paired/predict" --maps "$MAPS" \
    --priors "$F/freeze" --solos "$A/test/solos.csv" --design "$A/design" \
    --out "$TMP/pair.csv" --jobs 8

python3 -B "$P/stage.py" "$TMP/grid"
g++ -std=c++17 -O3 -Wall -Wextra -Werror "$TMP/grid/project.cpp" -o "$TMP/grid/project"
python3 -B "$P/project.py" --engine "$TMP/grid/project" --maps "$MAPS" \
    --inputs "$F/jobs/v11-con-proj-1224-a/src" --workers 8 --out "$TMP/projection.csv"
python3 -B "$P/score.py" "$TMP" --panel "$A/test"
```

`prep_s`, `warm_s` and `run_s` are host costs and change between runs.
Compare matched rows by case, variant and mode for the CUDA proxy,
and by profile, length, offset and scenario for the prepared B8 replay.

## What crosses the boundary

* `proxy.py` verifies map digests and filters the input schema before
  invoking the solver. New concurrent observations and profiled values
  are absent from both forecast jobs. Input pilots are single-client
  releases. The priors contain link probes, auxiliary byte estimates
  and normalized native kernel edges from earlier solo activity.
* `M5` reuses the V11 pair adapter on the actual geometry. `admit`
  holds a late scanner until the end of the current consumer kernel.
  `sm` also reduces overlapping Attention progress by the ratio of full
  to restricted solo time, capped at one. Both interventions are off
  on disjoint SMs. Every active control uses its own compute-only solo.
* `dual` adds a pressure bound. Normalize each client's L2 and DRAM
  offers by link service, then by the larger of one and its two
  normalized offers. Multiply the two clients' feasible fractions
  on each link. Let C be the larger product. A half-quantum symmetric
  tie gives a candidate progress cap of solo progress divided by
  (1 + 0.5 C). Take the slower of this cap and the joint grant. The
  link products approximate simultaneous demand. Neither independence
  nor the quantum is a measured hardware property. `strong` uses one
  quantum, `l2only` and `dramonly` apply the half quantum to one link.
* `computed_as` marks identical calculations. Solos and serial orders
  are invariant. Controls have no scanner memory demand. On disjoint
  SMs the scheduler variants coincide with `M5`. Waiting is included
  in the I event, excluded from predicted active overlap. Measured
  activity is a separate trace. A single profile-wide uniform duty
  cannot describe CTA packing, last waves or gaps between kernels.
* `project.py` uses the V10 heap schedule and the original sector
  feedback. The only interventions are in temporary copies of the
  timing loop. The common service interval counts positive K or Q
  reads with positive Attention demand. The older K-only overlap
  counter has a different boundary. A floor on K fills affects the
  entire replay. The additional DRAM offer multiplier and progress
  loss apply only during mixed service. `traffic` includes half-quantum
  pressure. `adverse` uses the traffic stress and both progress losses
  without the pressure term. No SM sharing penalty transfers.

## Scoring

`points.csv` keeps all true and compute-only concurrent comparisons.
The independent baseline is the maximum of the two solo completion
times at their programmed starts. Within a placement, measured and
predicted client slowdown use the same solo denominator. Their
relative percentage errors therefore equal their latency percentage
errors. Absolute differences of the normalized ratios are reported in
percentage points. `metrics.csv` and `diagnostics.csv` group all rows
before stratifying by workload, occupancy, release and fan. Percentiles
use nearest rank. Bootstrap resampling pairs the seven profile/length
clusters, each retaining all releases, fans and CTA choices. These are
finite-panel diagnostics. `paired.csv` contains signed real-minus-control
differences in the units of each observation. `mechanisms.csv` gives
their means. Joint differences cannot establish a uniquely additive
split between causes.

`shapes.csv` takes the median of paired ratios across offsets.
`architecture.csv` gives geometric means and worst shapes. The
`native_serial` field compares Native with Andante Serial and
`native_v10` compares Native with V10 Async. The other fields divide
the named comparator by the modeled Async time. The best available
Native baseline excludes lengths without a matched B8 observation.
The whole-interval stress applies a fractional underestimate relative
to truth and keeps comparators fixed. A relative tolerance of 1e-9
distinguishes numerical ties.


## Follow-up diagnostics

The application-range counter panel was designed after timing.
It uses the same green contexts and filters the acquisition plan to
six modes and two replicates. Each replay writes its own event log.
Retain the first pass's solo control duration, verify matching event
order and checksums, and compare both passes with the unprofiled runs.
Only the aggregate range counters are observable. The new counter
readings never enter the prediction jobs.

```sh
python3 -B "$P/ranges.py" "$A/t1-source" "$TMP/collect"
# Run the generated launch.sh as in the operator acquisition guide.
# For offline verification, use the successfully archived replay.
RAW="$F/jobs/v11-con-traffic-1224-b/archive/artifacts/out"
python3 -B "$P/traffic_check.py" "$RAW" "$A/test" "$F/pair.csv" "$TMP/check"
```

`ranges.csv` includes counters in bytes except the explicit read-hit
sector count and the first pass's instrumented event clocks. `passes.csv`
includes every profiling pass. `traffic.csv` uses two-repetition means
to evaluate joint readings against each serial order, the sum of the
solos and the control. `traffic-summary.csv` includes absolute and
signed errors. Avoid percentage error on near-zero signed deltas.

The supplemental stress calculation keeps both progress losses and
increases mixed DRAM offers by 20%. It floors K fills at 5% and 50%
in separate runs, before the offer multiplier. This is a hypothetical
sensitivity test, with no fitted coefficients. Use a fresh destination.

```sh
python3 -B "$P/stage.py" "$TMP/stress"
python3 -B "$P/envelope.py" "$TMP/stress"
g++ -std=c++17 -O3 -Wall -Wextra -Werror "$TMP/stress/project.cpp" -o "$TMP/stress/project"
python3 -B "$TMP/stress/envelope_driver.py" --scenarios adverse external20 external20_half \
    --engine "$TMP/stress/project" --maps "$MAPS" --out "$TMP/extra.csv" \
    --inputs "$F/jobs/v11-con-proj-1224-a/src" --workers 8
python3 -B "$P/score.py" "$TMP" --extra "$TMP/extra.csv" --out "$TMP/post"
```

The extended scorer requires exact reproduction of the original base
and adverse records on the same build. The original scenario table
stays separate from the extended table. Do not substitute either
stress scenario for hardware evidence.
