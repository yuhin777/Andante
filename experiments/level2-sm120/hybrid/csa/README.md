# Reproduce the RTX 5090 and Andante study

Use this entry point for the [common SM120 model](../../../../model/hybrid/workloads/csa/).
The code has no dependency on another PR checkout. A prediction requires
verified workload captures and independent calibrations. Keep inputs,
generated outputs and machine records outside source control. All paths
below are absolute unless explicitly relative to the checkout.

## Predict from frozen inputs

For a software-only request, let `A` point to the experiments archive and
`R` to a writable scratch directory. Run at the checkout root. This path
reads the archived calibration card, untimed traces and frozen-ID controls.
Use a card whose evidence was checked during calibration. The export does
not refit it or load instruction logs, profiles or native full-graph times.

```bash
H=experiments/level2-sm120/hybrid/csa
python3 -B "$H/prepare.py" "$A" "$R/software.json"
python3 -B -m model.hybrid predict "$R/software.json" "$R/software-prediction.json"
```

To include Andante without a simulator or target graph measurements,
supply the primary schedules to the exporter. This path uses only the
E1 scoring and E2 selection controls, the E3 copy rate, the software
inputs above, the matching fixtures and persistent consumer captures.
With a C++17 compiler on Linux, generate the six schedules as follows.
Skip the build and replay if an existing run already has them.

```bash
bash model/hybrid/workloads/csa/replay/build.sh "$R/replay"
python3 -B "$H/replay.py" "$A" "$R/replay" "$R/primary" --primary-only --jobs 2
python3 -B "$H/prepare.py" "$A" "$R/joint.json" --runs "$R/primary"
python3 -B -m model.hybrid predict "$R/joint.json" "$R/joint-prediction.json"
python3 -B "$H/check_request.py" "$R/joint.json"
```

The checker verifies that the joint services preserve all software
predictions. Both P2 and P3 must include `score_sum` so that the replay
checks cover first grant, queue capacity and K64 accounting. The checker
also tests invalid timing edges, schedule identity, selection work
and calibration inputs. The six
schedules suffice for prediction. The study below also needs dense prefix
checks, ablations, sensitivity runs and validation evidence.

The full study writes `e05-operator/request.json` and
`e05-operator/prediction.json`. Use the same prediction command on this
request to reproduce all seven designs at each context, including both
matched controls. Its P2/P3 schedules come from the standalone CPU replay.
Keep the study records for input hashes, raw validation and attribution.

## Replay an existing collection

Start at the repository root on a little-endian Linux CPU host with Python
3.10 or newer, Bash and a C++17 compiler. Python assertions must be enabled.
Set `A` to the experiments directory in the main checkout, or a read-only
mirror with the relative paths below. Set `R` to new scratch space.
The CPU replay needs no CUDA installation when using completed prefix logs.

```bash
set -eo pipefail
H="$PWD/experiments/level2-sm120/hybrid/csa"
D="$PWD/experiments/level2-sm120/e05-operator/andante"
V="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
C="$V/csa"
REV=$(git rev-parse HEAD)
mkdir -p "$R"
bash model/hybrid/workloads/csa/replay/build.sh "$R/replay"
python3 -B "$H/run.py" "$A" "$R/study" --revision "$REV" --binary "$R/replay" --jobs 2
```

On an exported tree record the source commit before export and supply that
full hash as `REV`. Each joint process can use two host threads. The scratch
output must be new. To run the expensive part separately and repeat analysis
without repeating simulations, use the following commands instead.

```bash
python3 -B "$H/replay.py" "$A" "$R/replay" "$R/runs" --jobs 2
python3 -B "$H/run.py" "$A" "$R/analysis" --revision "$REV" --runs "$R/runs"
python3 -B "$H/report.py" "$R/analysis"
```

The driver refits the Q2048 card, checks functional and hardware references,
and validates the source and input hashes for reused joint runs. Retain the
executable hash and build log with these records. A source receipt cannot
certify the provenance of an arbitrary external binary. Prefer a fresh build.
A changed input requires new simulations. The complete default matrix has
26 jobs. For each context run P2, P3, four active slots and reduced DRAM
service for 26 waves each. Check two dense prefixes against both schedules.
Run disjoint-Key and longer-latency two-wave controls. At 128K also run two
full disjoint-Key controls to test interference at the shortest length.
These additional controls target a risk exposed by transferring the 512K
synthetic pressure experiment to much lower Key volume.

## Instruction replay and regression

For a fresh runtime use CUDA 13.2 and the pinned FlashInfer tree at
`4f3c43cf9029a5028fb0b8e039e91f75b44d6fee`. Set `FI`, `OBJECT`, `CAP`
and `HOLDOUT` as in the [CSA protocol](../../e04-validation/rtx5090/csa/).
`CAP` is the original seed-713 capture. `HOLDOUT` contains the independent
seed-642807 manifest and both raw references. The [sparse driver](../../e04-validation/rtx5090/sparse/)
builds from the pinned attention object. Set `NATIVE85` to the
[seed-713 native Q85 outputs](../../e04-validation/rtx5090/rtx5090-attention/).
Runtime and apps must have unused output directories.

```bash
bash tools/flashgpu-sim/build.sh flashgpu-sim "$R/build"
bash "$V/sparse/build.sh" --object "$OBJECT" "$R/apps"
bash "$C/build.sh" "$FI" "$CAP" "$R/build" "$OBJECT" "$R/modules"
bash "$C/run.sh" "$R/build" "$R/modules" "$CAP" "$R/joined" 2
CSA_PARALLEL_WAVES=1 bash "$C/waves.sh" "$R/build" "$R/apps/attention_sim" "$HOLDOUT" "$R/waves"
bash tools/flashgpu-sim/andante-sm120/tests/replay.sh "$R/build" "$R/controls"
python3 -B -m unittest discover -v -s model/hybrid -t .
for suite in "$C" "$H" "$H/../copy"; do
    python3 -B -m unittest discover -v -s "$suite"
done
python3 -B "$D/replay/test_diagnostics.py"
bash tools/flashgpu-sim/andante-sm120/tests/check.sh --long
```

Also run the [address and vector-store controls](../../e04-validation/rtx5090/csa/#1-build-and-replay-on-a-linux-cpu-host).
For the two-CTA real-data check, first follow the [panel build and tail tests](../../../../tools/flashgpu-sim/andante-sm120/attention/)
with `BUILD=$R/build` and `OUT=$R/tail`. Reuse its two-panel object.
Place the inputs at the following paths or link them there in the fresh
scratch directory. Skip either link if the corresponding input is already
at that path.

```bash
mkdir -p "$R/inputs"
ln -s "$CAP" "$R/inputs/seed-713"
ln -s "$NATIVE85" "$R/ref85"
bash "$H/paired/run.sh" "$R/build" "$R/tail" "$CAP" "$NATIVE85" "$R/paired"
python3 -B "$H/run.py" "$A" "$R/verified" --revision "$REV" --runs "$R/runs" \
    --fresh "$R" --holdout "$HOLDOUT"
```

The paired test issues two adjacent one-row scans and drains both
consumers. It checks statuses, exact IDs and slots, BF16 tolerances and
FP32 LSE against the frozen native prefix. The log must record two scans,
two releases and zero peer reports. The fresh check rejects changed
anchors and reruns the numeric scorer on both raw wave captures.
Omitting `--fresh` checks the original calibration evidence only.

## Hardware collection and input slots

Keep the archival names below as input slots in a separate collection root.
They identify the reference experiment. Preserve actual run dates and
machine identities in the new records. Never overwrite a historical run.
Linux symlinks can map collection directories into these slots. Use the
[functional manifest contract](../../../../model/hybrid/workloads/csa/functional.md)
and [calibration split](../../../../model/hybrid/workloads/csa/baseline.md).
Collect on an idle RTX 5090 with the pinned [Level 1 environment](../../../level1-rtx5090/).
Keep raw samples, clock telemetry, profiler exports, source revisions and
the build evidence. No performance-counter permission is required.

### E4 baseline and E5 native graph

Let `E4=$A/level2-sm120/e04-validation/results/20261207-csa-O7ugsi6E`
and `LOOP=$A/level2-sm120/e05-operator/results/20261207-loop-5090`.
Use [CSA fit, prediction and measurement](../../e04-validation/rtx5090/csa/)
with the instruction runtime. Keep these slots below `E4`.

| Slot | Producer |
| --- | --- |
| `matrix/e1`, `matrix/profiles` | Independent Q2048 sweep and Nsight Systems exports at all five fitting lengths. Include Q1024 native records and matching profile exports at the three paper lengths for retrospective checks. |
| `evidence/joined-complete`, `evidence/fixed-642807-q84`, `evidence/fixed-642807-q86` | The three simulator run directories used in the fit, including identity files, logs and profiles. |
| `traces`, `calibration.json`, `predictions` | CSA functional execution and the original `evaluate.py fit` and `predict` outputs. Preserve the exact prediction bytes bound to the capture. |
| `matpool/artifacts/data/native` and alias `native` | Second intact Q1024 hardware sweep on a different RTX 5090 from `matrix/e1`. Each sweep must retain one `environment.uuid` across all three contexts. |
| `map-matpool/artifacts/data/controls` | [Seed-1009 driver](../../e04-validation/rtx5090/csa/map_control.py) with `--baseline "$E1" --length-k K --rows Q --output DIR` for K in 96, 384 and Q in 768, 1280. |

Follow the [Andante native procedure](../../e05-operator/andante/). Put each
collection under `$LOOP/NAME/artifacts/data` as follows.

| NAME | Files |
| --- | --- |
| `fixture` | `hK/manifest.json` and the three signed int32 tensors |
| `selector01` | `hK.json` from the independent model selector |
| `bench04` at 128K and 256K, `bench03` at 512K | `hK/{native.json,trace.bin}` for `--arms consumer trace` |
| `bench07` | Fresh independent `hK/{native.json,trace.bin}` for `--arms consumer trace schedule` |
| `fair03`, `fair04` | `hK/stock.json` for the frozen-ID graph and the complete `--full` graph, respectively |

Build the persistent library with `consumer trace schedule`. The initial
manifest consumed by native runs belongs under
`$A/level2-sm120/e05-operator/results/20261207-b32-5090/functional/artifacts/data/hK`.
For a single new collection, link the fixture directory there as well.
Capture a separate `stock_test.py ... --full --marked` series into
`$MARKED/hK` to enable `run.py --marked "$MARKED"`. A marked complete
duration cannot stand in for the plain graph. The driver rejects
`index_boundary` or any per-arm `index_to_output` in `fair03` and `fair04`.
The marked path checks the
original fixture, stock build, FP32 LSE and the external CUDA event boundary.
Record board identity separately for the two runs. Run validation on the
original candidate set before drawing conclusions for another collection.

### Independent calibration inputs

Use [the memory probe](../../e05-operator/andante/probes/) for a fresh copy
sample file. Both the E3 and E5 copy formats use 13 timed launches and
a combined transfer of eight L2 capacities. Keep `samples.csv` under
`$A/level1-rtx5090/e03-microarchitecture/results/`. Under
`$A/level2-sm120/e04-validation/results/pr26-progress-20261205/`, place
the registered [holdout](../../e04-validation/rtx5090/rtx5090-holdout/) in
`blind/seed-642807` and the two-length native
[measurement](../../e04-validation/rtx5090/sparse/measure-prefix.py) in
`final/04e478c/runner/blind/native/blocks.jsonl`. Use the native executable
on the holdout with rows 84 and 86 and the sealed executable digest.
In a new root run `python3 -B "$H/calibration.py" "$A" --create` to generate
the E3 bandwidth CSV and `20261207-5090-validation-Xn8pM4uL/prefixes.json`
under E4 results. Without `--create` the reducer checks both stored values.
The two native prefix medians support the independent analytical estimate.
The main graph rates use simulator prefix intervals.

For E1 through E3 use B32 at 128K and 512K with the same Q1024 matrix
records. Each path below starts at
`$A/level1-rtx5090/EXPERIMENT/results/20261204-pr25-39ce381/`.
Set `E1=$PWD/experiments/level1-rtx5090/shared-baseline` and use
`PYTHONPATH=$E1:$FI` on the GPU host.

- `e1-scoring/data/b32-hKk.json` comes from the [single-pass control](../../../level1-rtx5090/e1-scoring/)
  with `FLASHINFER_SRC=$FI`, `CUDA_HOME` set, its `build.sh` and
  `run.py --batch 32 --length-k K --library LIB --output FILE`.
- `e2-selection/captures/andante-p2-matched-5090-20261204T1135Z/artifacts/andante-p2-sync/results/b32-hKk-q1024.json`
  comes from [selection replay](../../../level1-rtx5090/e2-selection/).
  Run `build.py CSRC STOCK_JIT_DIR BUILD ROLE` for the roles in `ROLE`
  using the installed indexer's source and Ninja build. Run
  `measure.py MATRIX_POINT BUILD RESULTS` for each length. Retain 13 pairs.
- `e3-pipeline/data/b32-hKk-q1024.json` comes from the
  [pipeline driver](../../../level1-rtx5090/e3-pipeline/) with
  `pipeline.py MATRIX_POINT DATA`. Retain 21 rounds. The native group
  timings are diagnostics only.

### Independent contention checks

The analytical study's [co-run probe](corun.cu) is self-contained.
Run on the native GPU in a new
`$A/level2-sm120/e04-validation/results/20261208-analytical-v2/corun01`
slot. Copy `corun.cu` there before entering it. The following commands
assume the CUDA toolkit is on PATH.

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v corun.cu -o corun 2>build.log
cuobjdump -sass corun | gzip -n >corun.sass.gz
./corun >probe.csv 2>check.log
sha256sum corun.cu corun.sass.gz build.log probe.csv check.log >SHA256SUMS
PYTHONPATH="$H" python3 -B -c 'from pathlib import Path; import corun; corun.analyze(Path.cwd())'
```

Use the [pressure build](traffic/build.sh) on the same FlashInfer headers.
The driver reconstructs the original B32 fixture outside timing. The
one-panel graph runs with the same shared allocation and the same two
probe warps idle or generating traffic. It checks modular sums, BF16 and
LSE before and after four warmups and 15 randomized rounds.

```bash
bash "$H/traffic/build.sh" "$FI" "$R/traffic"
P="$A/level2-sm120/e07-design-space/results/20261207-pr31-overlap-decision"
for arm in stream aligned; do
    layout=adjacent
    if [[ $arm == aligned ]]; then layout=framed; fi
    dir="$P/andante-e7-dec-$layout-5090-20261207-01/artifacts"
    mkdir -p "$dir"
    PYTHONPATH="$E1:$FI" python3 -B "$H/traffic/measure.py" \
        "$LOOP/fixture/artifacts/data/h512" "$R/traffic/$arm.so" "$arm" "$dir/bench.json"
done
```

## Results and interpretation

Install each generated stage directory under the main checkout's
`experiments/level2-sm120/STAGE/results/RUN_ID/`. Keep one run ID across
E4–E8. When using `--runs`, copy the independent replay directory to
E5 as well. Preserve the original archive and the profile, build receipts,
jobs, host identities and logs. The self-contained E5 `REPORT.html` and companion `REPORT.md` combine the validation
tables, graph intervals, attribution, finite-resource counters, two vector
figures, uncertainties and break-even conditions. Every stage has a
`summary.json`, `record.json`, `RUN.md`, `tables.md` and separate CSV tables.
The figure and table sources are the JSON records. Rerun `report.py` against
the common scratch output to regenerate them. Do not commit these products.
