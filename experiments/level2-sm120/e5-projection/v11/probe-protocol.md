# E4 scoring registration for V11

This extends the [acquisition protocol](../../e4-operator/v11/protocol.md).
Freeze the source digests and this document before starting the test panel.
The eight training geometries are development data. The twelve reserved
geometries form the holdout. Each contributes one observation per release
mode after aggregation. Joint starts from a single geometry are correlated.
Keep all geometries, including negligible overlaps, profiler shifts, poor
predictions and large iteration residuals.

## Inputs and scope

The experiment measures a cooperative RTX 5080 kernel with 84 SMs split
between a scanner I and a gather A. This validates synthetic shared-resource
behavior. It cannot by itself identify a 170-SM GPU's cache organization,
a dedicated Indexer, a native Attention kernel or a complete operator.

[score_probes.py](score_probes.py) sends only the registered geometry, mode,
programmed release offset, and first-process **solo** I and A durations to
[probe.cpp](../../../../sm120/model/v11/probe.cpp), along with fixed rates and
simulator controls. The trained rates are the arithmetic means of the
pre/post independent training probes from the `time` series, in bytes/ns.
Use 4073.638291335505 for L2 and 911.4752071876343 for DRAM throughout.
The training `ports.csv` SHA-256 is
`3c78efa74593f1e8068db5f728786e7ac007174f9ae65fc2d022a0bbd68e85c7`.

No counter, serial or concurrent duration, actual release time, repeated
process timing or profiler timing enters prediction. The held-out panel
supplies its own solo service observations. This is a conditional timing
test. Solo traffic remains a prediction. Exclude solo timing errors from
claims of independent timing accuracy. Keep the test bandwidth probes
separate from calibration. Do not refit the primary variant on either
panel's concurrent outcomes.

## Frozen predictor and comparisons

Each warp consumes an aligned 512-byte region. Scanner copies follow the
programmed fanout. Gather addresses use the registered modular stride and
lap count. Progress within each stream provides its relative issue order.
The cache starts cold on every mode and retains state across the two
stages of a serial mode. Address ties give I first access. Model one shared
64 MiB cache with 128-byte tags, four 32-byte sectors per line, LRU,
16 ways, 1/32 set sampling, hash seed 0, up to 32 consumers per pending
sector, 16,384 outstanding entries before sampling and 312 ns fill latency.
The set transformation, synchronized scanner progress and these cache
parameters are assumptions. The pre/post bandwidth observations do not
identify them.

Use four trace and scheduling iterations, starting with zero miss fractions.
At each step, take the maximum of the observed solo duration and each
predicted bandwidth floor. Apply the V10 source-count grants during
overlap and return unused bandwidth on completion. Use the last miss
fractions for a final schedule. Report the maximum absolute change of
either stream's DRAM fraction from iteration three to four in percentage
points. A large residual indicates a possible failure to converge. Never
drop or silently rerun such cases with more iterations.

| Variant | Change from primary |
| --- | --- |
| primary | Registered LRU settings |
| half | Set I DRAM/L2 to 0.5 for final traffic and scheduling. Preserve A from the primary model. Residual and pending counts describe the shared replay. |
| private | Separate identical caches and pending tables. Retain shared bandwidth. This also increases available capacity. |
| fifo | Replace LRU by FIFO |
| rd | Fully associative sampled sector reuse distance, without pending misses |
| no_merge | Disable coalescing of outstanding requests |
| sample8, sample128 | Sample 1/8 and 1/128 of sets |
| seed13 | Shift the set transformation, keeping 1/32 sampling |
| ways8, ways32 | Change associativity while retaining total capacity |

Run an additional exhaustive set replay for **train03 joint**. Its distinct
I and A regions sum to the nominal cache size. Compare this case with the
sampled alternatives in `convergence.csv`. It is a numerical check at a
single operating point. Keep every sensitivity result separate. The
fixed-half control shares primary replay work and cannot estimate the
execution cost of an analytical constant-fraction model.

## Scoring

* Use the two-replay counter means and the 21-round first-process median
  durations from E4. Read metrics use whole-range L2 and DRAM bytes
  separately. Predicted diagnostic writes are zero. Report write errors in
  bytes. Compare I-only DRAM reads divided by I-only L2 reads in percentage
  points as the K reuse proxy. Apply the same calculation to A alone.
  Aggregate counters cannot identify arm-specific traffic during overlap.
* For each active arm compare predicted and observed duration divided by
  the **same measured solo duration**. Also report the difference between
  those slowdown factors times 100. Wall time spans the earliest start to
  the last finish. Compare overlap in ns, including zero-overlap cases.
* Compare each concurrent release against IA, AI and the sum of two cold
  solos separately. Deltas equal concurrent minus baseline for each read
  total and elapsed time. Report signed delta error in bytes or ns and as
  100 times that error divided by the measured baseline. Speedup divides
  baseline duration by concurrent duration in each arm of the comparison.
* Relative error is 100 times prediction divided by reference minus 100.
  MAPE is the mean absolute relative error. Bias is the signed mean.
  Report nearest-rank 95th percentile and maximum over absolute errors.
  Give each geometry one vote per mode. The `concurrent` group pools joint,
  plus and minus, with equal weight per mode. The `serial` group pools the
  two orders. Report no confidence interval treating release modes or
  repetitions as independent geometries.
* Keep second-process and profiler shifts separate from accuracy. Calculate
  percent changes in duration and absolute-unit changes in overlap and lag,
  all relative to the first process. Report measured minus commanded lag.
  Simulator wall seconds include trace generation and replay. Counts of
  joined consumers, retries and blocked entries are sampled diagnostics.
  Run cost depends on the host and concurrent workers.

## Reproduction

Use a C++17 compiler and Python 3.10 or later. Set `DATA` to the reduced E4
benchmark root and `RUN` to the new result root. Record source and binary
digests. The operator running the holdout must reserve test acquisition
until the freeze is recorded.

```sh
dir=experiments/level2-sm120/e5-projection/v11
mkdir -p "$RUN"
c++ -O3 -std=c++17 sm120/model/v11/probe.cpp -o "$RUN/probe"
python3 -B "$dir/score_probes.py" --workers 8 --probe "$RUN/probe" \
    --train "$DATA/train" --panel "$DATA/train" --out "$RUN/train"
python3 -B "$dir/score_probes.py" --workers 8 --probe "$RUN/probe" \
    --train "$DATA/train" --panel "$DATA/test" --out "$RUN/test"
```

Each new or empty output directory receives `cases.csv`, `summary.csv`,
`deltas.csv`, `measurement.csv`, `sensitivity.csv`, `cost.csv` and `run.json`.
Training also receives `convergence.csv`. Filter `summary.csv` by variant,
group, metric and unit. Units are relative percentages (`pct`), percentage
points (`pp`), nanoseconds or bytes. Only `pct` rows contain MAPE. Record
failures outside the result directory and keep the original registration
if a correction becomes necessary.
