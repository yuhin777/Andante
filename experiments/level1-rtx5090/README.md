# Level 1 · CSA scoring, selection and overlap

The three experiments below characterize a single cached-prefill layer with DeepSeek-V4-Flash CSA dimensions and seeded inputs. Cross batches of 1 and 32 with final contexts of 128K and 512K tokens. Each request adds 1,024 queries and selects up to 512 compressed keys per query. Validate the full-batch reference before comparing variants.

| Main experiment | Driver |
| --- | --- |
| E1 · FP4 scoring | [e1-scoring/run.py](e1-scoring/run.py) |
| E2 · Exact Top-K selection | [e2-selection/measure.py](e2-selection/measure.py) |
| E3 · Query-group pipeline | [e3-pipeline/run.sh](e3-pipeline/run.sh) |

The [shared drivers](shared-baseline/) use the [SM120 CSA kernels](../../sm120/kernels/csa/) to prepare inputs and validate all three experiments. The checksum-instrumented FlashInfer launch and patches stay with the scoring experiment.

## Reproduce the four fixtures

Use one reserved RTX 5090 and the [pinned Linux environment](../level2-sm120/e05-operator/prefill/native/README.md#gpu-environment).
Activate it, install Matplotlib for plots and make Nsight Systems available for E3.
Run Bash from the repository root with `RUN` set to an absolute scratch directory.
Set `FLASHINFER_SRC` to the same FlashInfer checkout used by the Python package.
Keep Python assertions enabled throughout.

```bash
set -euo pipefail
gpu=experiments/level1-rtx5090
export FLASHINFER_SRC="$RUN/fi"
bash "$gpu/e1-scoring/build.sh" "$RUN/build/e1"
for b in 1 32; do
  for k in 128 512; do
    python -B "$gpu/shared-baseline/sweep.py" --rows 1024 --batch "$b" \
      --length-k "$k" --output "$RUN/points"
    python -B "$gpu/e1-scoring/run.py" --library "$RUN/build/e1/scoring.so" \
      --batch "$b" --length-k "$k" --output "$RUN/scoring/b$b-h${k}k.json"
  done
done
python -B "$gpu/e1-scoring/plot.py" "$RUN/scoring"
```

E2 needs the `build.ninja` generated for `sm120_dsa_indexer` by the same
installation during the full-batch sweep. Set `STOCK_BUILD` to the directory
containing that file. Keep each role in a fresh build directory.

```bash
csrc="$FLASHINFER_SRC/flashinfer/experimental/sm120_dsa_indexer/csrc"
e2="$gpu/e2-selection"
for role in stock bypass trace replay read dump stock_sink replay_sink paced_read paced_selector; do
  python -B "$e2/build.py" "$csrc" "$STOCK_BUILD" "$RUN/build/e2" "$role"
done
for point in "$RUN"/points/*-q1024.json; do
  python -B "$e2/measure.py" "$point" "$RUN/build/e2" "$RUN/selection"
done
long="$RUN/points/b1-h512k-q1024.json"
python -B "$e2/pace.py" "$long" "$RUN/build/e2" "$RUN/selection/pace.json"
python -B "$e2/forced.py" "$long" "$RUN/build/e2" "$RUN/selection/forced.json"
python -B "$e2/summarize.py" "$RUN/selection" --scoring-results "$RUN/scoring"
bash "$gpu/e3-pipeline/run.sh" "$RUN/points" "$RUN/pipeline"
```

The shared sweep and the E2 controls check the same fixture and selected IDs.
The summary also verifies E1 and E2 operand digests and visible score counts.
Archive each experiment separately with its run record and fixture identities.

## E1. Scoring work grows with the visible history at a fixed attention budget

Isolate one pass over every visible key through MXFP4 dot products, ReLU, FP32 head weighting and reduction. Time the distinct-key baseline, then compare fetching and reusing identical periodic tiles with the same scoring instructions and checksum sink. Report completed scores per microsecond and time per query. The paired difference measures the time saved by changing key and scale delivery.

## E2. Exact selection must reduce the score stream and publish ordered winners

Replay stock and selection-bypass variants with identical thresholds, sampled and rescanned tiles, and score sinks. Separate the resident path from the long-history scan. Report the paired change in scan time, repeated evaluations, and the interval from the last required score to readable IDs. Sweep the delivery rate in a selector-only replay against a matched read-only control. Validate winner IDs and cutoff ties. Label forced fallback separately from fallback observed on the original inputs.

## E3. Grouping exposes overlap and can also reduce batch efficiency

Compare the full batch with serial and two-stream schedules using groups of 128 and 512 queries. Each group consumes its own computed IDs. Hold preparation fixed and verify identical IDs, slots and attention outputs. Compare serial with overlapped groups to measure time recovered, then compare the overlapped schedule with the full batch to measure the net operator effect. Record group completion intervals as well as time to the final output.

Store measured samples, figures and run records locally under the corresponding experiment and run ID.
