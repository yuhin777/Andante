# Disjoint-SM cache probe

Use this synthetic experiment to test conditional timing predictions and to distinguish the effect of initial cache history from the effect of overlapping read streams. The scanner and Main-like stream use separate address ranges. This experiment excludes the actual mapping, KV formats, attention math and the dedicated Indexer.

## Acquisition

Stage `run.sh`, `design.py` and `cache.cu` on the designated device. Use Linux, Python 3.11 or later, nvcc with SM120 support and a counter-enabled installation of Nsight Compute for the profile pass. Archive each job's output before starting a new one. Keep the generated manifest and matching sources. Freeze the protocol, both manifests and selection criteria before collecting the primary data. Reserve test results for validation.

```sh
board=5080                      # or 5090 for timing
cohort=train                    # then test after the decision
bash run.sh "$board" "$cohort" time
if [[ $cohort == test ]]; then
    OUT=output/$board-test-repeat SEED=1224 bash run.sh "$board" test time
fi
if [[ $board == 5080 ]]; then
    bash run.sh 5080 "$cohort" profile
fi
```

`design.py` specifies two patterns per cohort, ten ratios and two absolute size grids on both devices. C is either 64 or 96 MiB in a design, independent of the GPU used. Analysis distinguishes this design scale from the actual capacity. W is the total unique Main working set. Each CTA completes all its own laps within one slice before moving to the next. The nominal reuse footprint is W divided by the number of slices. Across CTA boundaries progress is asynchronous. The record permutation is coprime to the slice length. The scanner walks 4C bytes once. Every active warp reads one coalesced 512-byte record per valid slot. CUDA vector loads use the global cache policy. The dependent FMA loop also runs for padding slots in the last partial group of eight.

Each of 84 cooperative CTAs requires 64 KiB of dynamic shared memory. Reject multiple-CTA occupancy, duplicate active SM IDs and changes in per-block data digests across launches. The remaining SMs on RTX 5090 are idle during the probe. Before every trial sweep a separate 384 MiB region and then the whole Main region once, outside the timing and profiling windows. This gives a defined recent access sequence. The sweep cannot ensure perfect eviction or residency.

Timing uses three separate pilot solos per side and 21 shuffled rounds. Use the pilot median for the planned stagger or arithmetic peer length. Positive offsets delay Main relative to the scanner. The opposite sign delays the scanner. Estimate each client's duration from its earliest CTA start through the last CTA completion after consumption of all loads. Record the span of the entire pair independently. Serial controls include a grid barrier, so their L2 counters can include additional polling traffic. Arithmetic peer controls retain the peer CTA geometry. They cannot remove differences in clock, occupancy outside the probe or power.

NCU application replay uses the same executable and preconditioning sequence. A separate pilot pass freezes exact release commands across replays. Each capture encloses a single cooperative kernel. Check `order.csv` against NCU IDs and geometry, overlap, data digests and the unprofiled outputs. Do not substitute profiled times for independent normal timing. Inspect the resource log and any available SASS for spills, the conditioning load and the shared sink.

## Local analysis

Build the existing event driver from the repository root. Use the 5080 profile from the same cohort for both targets. Run once per timing directory, including the repeat, using fresh result paths.

```sh
base=experiments/level2-sm120/e4-operator
mkdir "$results"
c++ -O2 -std=c++17 -I. "$base/contention/predict.cpp" -o "$results/predict"
(cd "$base/cache/micro" && python3 -B -m unittest -v test_micro)
python3 -B "$base/cache/micro/analyze.py" "$profile" "$timing" "$results/predict" "$results/scores"
```

The predictor takes only target solo medians, per-board pre-run hot and cold rates from the same 84-CTA geometry, prescribed lag, solo byte counts and source counts. The reducer retains the raw offers before capping each at one. Traffic includes reads and writes, with 32 bytes per L2 sector. Equal absolute size uses the measured 5080 solo totals directly. For the 96 MiB design on 5090, equal normalized size also uses the corresponding 64 MiB design on 5080 with both byte totals multiplied by 1.5. Timing at 64 MiB design scale on 5090 uses direct transfer only. Never average the two methods.

M0 uses unconstrained overlap. M1 uses V7 dominant-share max-min. M2 grants L2 bandwidth in proportion to each side's active source count under both link limits. An independent progressive-filling solver checks the event results. Divide each joint median by the corresponding solo median. Score elapsed time separately, including the release offset. Signed error is 100 × (predicted / observed − 1). Percentiles use nearest ranks. Bootstrap entire cases with both offsets for the descriptive 95% MAPE intervals and paired method differences. These intervals measure case composition on the tested device.

The outputs include per-condition medians in `timing.csv`, calibration in `ports.csv` and `controls.csv`, and paired predictions in `scores.csv`, `metrics.csv` and `paired.csv`. For RTX 5080 only, `counters.csv`, `mechanism.csv` and `associations.csv` join the separate timing and counter passes after prediction. History is serial minus both solos. Overlap is joint minus that serial order. Report both orders. Percentages use the isolated total as denominator. The association residual uses 100 × (observed / predicted − 1), so positive values indicate underestimated delay. A service time calculated from joint bytes and the measured stream rate is a post hoc diagnostic. Neither it nor any joint count enters the prediction.
