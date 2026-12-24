# Falsifying the SM120 V11 predictions

This is a validation harness for V11 commit
`5d5b48441607675d5ab6dcd6148fe9dd1c9ca835`. The original architecture
and runtime remain unchanged. The forecast, acquisition and scoring
programs are separate. See the [registration](protocol.md), [method
references](../../../../doc/sm120/v11-validation-sources.md), [scanner
acquisition](../../e4-operator/v11-validation/scan/protocol.md) and
[native acquisition](../../e4-operator/v11-validation/real/README.md).

## Inputs and replay

Run from this worktree's root. The study uses the original main checkout
as a data store. Python 3.12 or newer, a C++17 compiler and the original
AM11 maps suffice for CPU replay. Never put the output inside an input
archive. The command refuses an existing destination.

```sh
R=../../Andante/experiments/level2-sm120
A=$R/e05-operator/results/20261224-v11-validation
F=$R/e07-design-space/results/20261224-v11-validation
P=experiments/level2-sm120/e5-projection/v11-validation
python3 -B "$P/test_validation.py"
scratch=$(mktemp -d)
python3 -B "$P/reproduce.py" "$A" "$F" "$scratch/scores" --score-only
diff -qr "$F/analysis" "$scratch/scores/analysis"
python3 -B "$P/reproduce.py" "$A" "$F" "$scratch/full" --jobs 6
```

Use `--panels scan extra` for just the scanner or choose any of `real`,
`wide`, `split` and `paced`. Full replay recompiles the predictors and
regenerates the tables. Compare numerical values up to floating point
roundoff. Host time columns and bootstrap summaries of costs can vary.
On macOS with an SDK-only libc++ install, set
`CXXFLAGS="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"`.
Final score-only replay reads post-processed bench tables. For raw
acquisition checks use the two records in `$A/scan` and `$A/real`. The
study's independent implementations and cross-checks are in `$F/review`
and `$F/review-new`.

## Prediction boundaries

* Scanner forecasts use physical buffer offsets, integer group counts,
  release cycles and issue periods. A background reader has a distinct
  history. One CTA schedules eight warps in round-robin half-groups.
  V11 orders 16 data sectors and one scale sector in a short burst.
  A GPU vector instruction may coalesce the data inside that burst.
  Replays using reconstructed gate times are labeled diagnosis.
  [Second panel](extra.md) tests a tree-PLRU hypothesis with no refit.
* `real_predict.py` verifies each map hash, rejects non-solo and duplicate
  rows, reads only geometry, prior port probes and auxiliary coefficients,
  release instructions, and separately timed solos. Nominal dry runs with
  no solos use a synthetic 1.6 ms A duration for exercising the interface
  only. All headline timing scores use the conditional mode. A single test
  shape is one 1,024-query consumer, not an eight-request serving batch.
* `real.cpp` adapts the V11 pair probe. Reuse its sector tags, MSHR,
  `MainTemplate` with eight byte bins, and grid grants. The adapter
  does not execute the dedicated heap frontend. Model 128 prefix warps
  with fan-dependent disjoint histories, not just one prefix times 128.
  Imported candidate records are pool-relative, not physical GPU slice
  addresses. Auxiliary reads and writebacks are historical residuals.
  Model ID reads as misses when cold and reuse their tags when prewarmed.
  Warm A preloads the same map. In the native panels, M0–M3 change the
  K rule and use an isolated tag simulation of A. Full M4 and M5 allow
  cross-client replacement. M3 equals M0 if all readers start together.
  `private` retains per-client tags and the same bandwidth grants.
  `no_merge` charges a new outstanding read on each pending lookup. It
  is a stress case, not a candidate implementation.
* Durations are the maximum of the independent solo and each predicted
  link floor. Compute one aggregate per-client demand per active phase,
  redistribute spare capacity on completion, regenerate issue times with
  the resulting progress clocks, and iterate up to four cache passes.
  Record the last fraction change. The adapter starts with zero predicted
  external bytes, as in the historical synthetic pair probe. The 170-SM
  architecture replay instead starts cold and uses its original multi-bin
  feedback. Neither adds a second memory delay to an observed solo.
  Nominal M5 uses one source per requested scanner CTA and 84 A sources,
  irrespective of actual placement. Alternatives include equal client
  weight, dominant resource, 128 warps and either priority. For [wide](wide.md),
  [split](split.md) and paced use the staged transformations in
  `geometry.py`. Paced keeps the split gap and changes the issue period
  to 128 cycles per element, or 1,024 per half-group.
* `direction.py` uses the same cache to model isolated rereads after
  conditioning, including the effect of an intervening client. It was
  proposed after seeing the primary data. The no-change comparator is
  zero extra bytes. `boundary.py` is a separate CUDA scheduling hypothesis
  from the primary failure analysis. A negative release falling inside a
  native kernel waits until that kernel's end. Use only the primary solo A
  activity intervals, normalized by its own active span, and scale to the
  new independent A duration. No joint measurements enter the prediction.
  Recompute traffic and grants, then restore queue time to I's event
  duration. Active overlap excludes it. This rule was frozen before paced
  acquisition. It does not describe a dedicated hardware Indexer.
* `stress.py` generates copies of the original architectural inspector
  and driver in a separate staging tree. See the recorded invocation in
  `$F/infra/stress.sh`. These 28 fixed-offset runs override only K fill
  feedback and compare the base case with the archived full V11 results.
  They reuse historical simulated device parameters. No new 5090 runs.

## Reading the ledgers

`analysis/<panel>/points.csv` and `metrics.csv` use the original units
(bytes, ns, ratios, percentage points). For the two scan panels use group
`all` or `separating`. For the real panels use `concurrent` to exclude
serial, solo and resource controls. `i_slow` and `a_slow` divide each
duration by its measured solo, while `i_ratio` and `a_ratio` also normalize
the forecast by its modeled solo. `IA_dr` is concurrent minus I then A,
`AI_dr` uses the opposite order. Report absolute errors for small or
signed differences. `k_pp` uses logical K bytes only on K-only ranges.
`cost_s` stores runtime under `avg_pred` with no hardware target. Its
relative metrics are intentionally empty. Costs include amortized map
setup and warmup in native runs. The secondary M3_clock comparison is
computed from the design table and has no measured runtime.

`paired.csv` uses 4,000 paired bootstrap draws over shared K lengths for
scans and profile-length clusters for native panels. Five-shape results
are exploratory. `diagnostic/` compares the predicted and observed event
and active windows, no-interference clocks, admission hypothesis and
reread evidence. Inputs for the independent panel remain out of the
predictor apart from programmed commands and unconditional solo timing.
Look at the raw ranges, not the aggregate hit rate, when lookup counts
from different profiler passes disagree.
