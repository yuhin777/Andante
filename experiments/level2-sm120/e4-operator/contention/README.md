# Conditional memory interference on disjoint SMs

This is a controlled proxy experiment. The scanner and permuted record reader occupy
different SMs under one cooperative launch. Neither is a dedicated Indexer or a complete
attention kernel. The question is how well two known solo services predict their slowdowns
and elapsed time given the planned start times and estimates of L2 and DRAM traffic.

## Reproduction

Use a fresh directory for each acquisition. The scripts target Linux, CUDA 12.8 or
compatible, Python 3.11+ and C++17. Build the event driver from the repository root.

```sh
p=experiments/level2-sm120/e4-operator/contention
c++ -std=c++17 -O2 -I. "$p/predict.cpp" -o "$out/predict"
python3 -B "$p/design.py" "$out/design"
(cd "$p" && python3 -B -m unittest test_validation)
```

1. Reserve an idle 170-SM RTX 5090. Stage `pair.cu`, `run.sh` and the selected manifest
   from `design` in each job. Run `SEED=1222 bash run.sh train`. Preserve its `output`
   directory as `$out/train`. Use `test` and `repeat` only after selection.
2. Score the no-fit equal-client baseline first. Use the training-only rule in
   `select_model.py` to decide whether to retain source-count weighting. Save the decision,
   input digests, executable source revision and the protocol before acquiring holdout data.
3. Run `SEED=1223 bash run.sh test`, then `SEED=1224 bash run.sh repeat` in fresh jobs.
   To share one compilation, stage both manifests and run `./pair 1224 <repeat.txt >output/repeat.csv`
   immediately after the test command and use the same input directory for both scores. Inspect the generated machine code for a live
   warm load, its shared store before the first grid barrier, eight timed loads and no spills.
4. For the independent traffic check, run `bash counters.sh` with `pair.cu` and
   `traffic.txt` on an 84-SM RTX 5080 with counter access. Set the path to Nsight Compute
   to the local installation. Keep raw counters and CUDA timestamps separate.

```sh
python3 -B "$p/validate.py" train "$out/train" "$out/predict" "$out/base" --baseline
python3 -B "$p/validate.py" train "$out/train" "$out/predict" "$out/train-scores"
python3 -B "$p/select_model.py" "$out/train-scores/scores.csv" > "$out/choice.json"
# After the rule is frozen and the two other cohorts have run
for s in test repeat; do
    python3 -B "$p/validate.py" "$s" "$out/$s" "$out/predict" "$out/$s-scores"
done
```

## Measurement and analysis

Each CTA reserves 64 KiB of shared memory. Reject devices where two CTAs can coexist.
Check occupancy, the number of unique active SM IDs, stable work digests per CTA, and
device-wide timer ordering. There are 512 threads per CTA. An isolated run keeps the
same grid and split with the other side returning after the common barrier. Each side
starts at a prescribed device timestamp. A positive offset delays Main by a fraction
of the scanner's pilot time, a negative one delays the scanner. The pilot is separate
from the 21 measured trials. Shuffle solo, concurrent, disjoint and arithmetic peer
launches within each repetition. A timed span starts at the earliest recorded CTA start
and ends after every CTA has consumed its loads, before host collection. A compute
control holds its partition near the corresponding solo duration without timed data
reads. It cannot reproduce the peer's exact power or execution-unit activity.

One warp loads a complete 512-byte record via coalesced 16-byte cache-global loads per
thread. H cycles through a preconditioned 64 KiB per CTA. C streams a private 8 MiB,
P streams the same extent from pairs of neighboring CTAs. The Main walk permutes the
records with a stride coprime to the extent. A dependent FMA chain varies intensity.
Expect 0, 1 and 1/2 of H, C and P payload at DRAM respectively. Count the full payload
on L2. These are hypotheses. The counters include conditioning, timing and trace I/O.
The activity of the other SMs, boosting, caches and memory partitions can still interact.

Use medians of per-trial client spans and of whole elapsed spans separately. Compute
a slowdown as a simultaneous median divided by its own isolated median. One observation
is one group and delay. Models receive only solo services, release offsets, bandwidths,
source counts and traffic. A full-board independent stream supplies each capacity in
decimal GB/s, numerically bytes/ns. The frozen variants use the archived V7 port rates.
Record the raw normalized rates even if an inferred solo offer exceeds a measured
capacity. Limit only these calibration offers to one. The E5 sensitivity replay instead
holds the reference bytes fixed. Recompute joint duration using the actual runtime
allocator and check every result by bisection and a closed-form solo tail.

Signed percentage error is 100 × (prediction / observation − 1). Report its mean and
the mean, nearest-rank 95th percentile and maximum of the absolute values. The primary
score covers the three overlapping delays. The disjoint control is separate. Preserve
all points and retain the most adverse ones with their identities. Bootstrap complete
groups including all staggerings together for a descriptive interval on mean absolute
percentage error. This interval reflects case composition on one board.

## Address transfer diagnostic

`stage_winners.py ARCHIVE OUT` takes the main checkout's `experiments/level2-sm120` as
ARCHIVE. It verifies each profile's complete first-request winner list against the frozen
counter table. Send the staged files together with `pair.cu`, `winners.cuh` and
`winners.sh` to both devices. Preserve a short scope note as `scope.md` and create
`inputs.sha256` with `sha256sum ids.bin winners.txt origins.csv >inputs.sha256`.
Run `bash winners.sh 5080` and `bash winners.sh 5090`. Use the three fetched output
directories as the first three arguments below.

```sh
python3 -B "$p/audit_traffic.py" "$panels5080" "$ordered5080" "$ordered5090" "$out/predict" "$out/traffic"
```

Replay the exact logical ID array once per case, before mapping, in 42 gather CTAs.
The other 42 CTAs stream paired private panels. A warp reads one 512-byte record per ID.
The ID checks include shape, range and order. Only the logical IDs are shared with
the application. This intentionally excludes mapping, tails, additional head passes,
attention math, stores and scratch. A 5080 solo range supplies each offer, including
range overhead. The target solo span comes from the 5090. Use joint counters only as
an additivity diagnostic. This transfer test stays separate from both model selection
and the controlled holdout.
