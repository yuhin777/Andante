# E9. Serving latency projections

## Cached prefill with measured GPU components

The [component replay](cached/run.py) times a single ready batch. Each request
has a private resident prefix and 1,024 fresh causal tokens. Length includes
the suffix. Start at embedding and stop at the last on-device first-token
choice. Exclude prefix construction, trace collection, queueing and decode.

| Workload | Lengths | Component source | Placement |
| --- | --- | --- | --- |
| DeepSeek-V2-Lite-DSA | 32K, 64K, 128K | Trained weights and every layer's hidden states | One stage, or two for 64K B=8 and 128K B=4/8 |
| A.X-K2 | 128K, 256K | Synthetic operators, one dense and 60 routed layers | 32 stages |

Every length uses batches of 1, 2, 4 and 8. Lite at 128K exceeds the training
length. Only the resident Lite shapes have independent full GPU graph checks.
All Andante times and multi-stage placements are projections.

### Replay existing measurements

Run from the repository root with C++17, Python 3.11+, NumPy and optionally
Matplotlib. Set `MAIN` to the checkout with the local E5 and E15 archives and
`OUT` to an unused directory. A source checkout alone lacks the traces and
calibration. Use the CPU tests below without local measurements.

```bash
cached=experiments/level4-serving/e9-serving/cached
level2="$MAIN/experiments/level2-sm120"
runs="$MAIN/experiments/level4-serving/e15-prefill-sensitivity/results"
run="$runs/20261224-v11-component-replay"
fit="$runs/20261224-ax-lite-v11-ports/tables/fit.csv"
make -C sm120/model/runtime -j2 test
make -C sm120/model/v11 -j2 test
python3 -B -m unittest discover -s "$cached"
python3 -B "$cached/run.py" --archive "$level2" --fit "$fit" --workers 2 \
  --lite "$run/raw" --ax "$run/ax/acquire/fetch-5090" --out "$OUT"
python3 -B "$cached/plot.py" "$OUT" "$OUT/figures"
```

[Input checks](cached/measurements.py) require both measurement inventories,
complete candidate sets, ordered request IDs and matching Lite activation
hashes. The Native policy minimizes the sum across all layers at each shape.
The [independent graph](cached/lite/resident.py) chooses its own winner.
Untimed reference passes check ordered Top-K IDs. Captures check final
logits and greedy choices. `validation.csv` compares the two latency estimates
and also substitutes the measured graph as the speedup numerator.

[Replay](cached/schedule.py) uses the [V11 Ports engine](../../../sm120/model/v11/README.md)
with one map per request, original tie order and request-zero isolated
attention time. V7 uses representative selector traces. The fixed-traffic
control changes the heap and scheduler first, then V11 applies the port model.
`schedules-us.csv` includes first wait, gaps, service and both controls.
Keep each batch duration intact. Only A.X-K2 repeats a sparse layer across
the stack. Count fresh layout conversion and dispatch once per layer.
Each stage boundary adds 6.6 microseconds and one BF16 hidden tensor at an
assumed 25 GiB/s. A single batch pays every handoff.

`pairs.csv` preserves the crossed A.X-K2 seeds and offsets. `matrix.csv`
takes separate medians of paired ratios and absolute times. `policies.csv`
retains all measured candidates. Mixed, sparse and whole timing stresses
divide only the selected interval by 0.85 with Native fixed. These are
sensitivity scenarios. The initial schedule, request-zero map substitution
and Lite cache displacement diagnose dependence on cache assumptions.

### Collect new components

Use one visible RTX 5090, record its UUID in `EXPECTED_UUID` and keep Python
assertions enabled. Use fresh absolute directories for `RAW` and `KIT`.
[Lite setup](cached/lite/run.sh) specifies the pinned DSA checkpoint and
token preparation. The [Native setup](../../level2-sm120/e05-operator/prefill/native/README.md)
specifies the pinned SGLang source file and FlashInfer environment. Stage
A.X-K2 where the local E4 reference fingerprints are available. Transfer the
complete kit to the GPU host.

```bash
python3 -B "$cached/ax/stage.py" --sglang "$SGLANG_SOURCE" \
  --operators "$level2/e05-operator/results" --output "$KIT"

# With PyTorch 2.10 cu128, Triton 3.6, safetensors and SM120a nvcc
export EXPECTED_UUID
bash "$cached/lite/run.sh" --help
bash "$cached/lite/run.sh" "$CHECKPOINT_DIR" "$RAW"
bash "$KIT/run.sh" common "$RAW/axcommon/out"

# With the Native PyTorch 2.11 cu130 and FlashInfer environment
bash "$KIT/run.sh" native "$RAW/axnative/out"
```

For the new captures pass `--lite "$RAW" --ax "$RAW"` to the same replay.
Keep the same frozen calibration. Store generated data outside the source tree.

## Prepared-input comparison

Estimate the effect of the three [E5 schedules](../../level2-sm120/e5-projection/README.md)
on first-token latency and closed-loop request rate. Replay the **fixed
stage costs** of archived H200 simulations with a 1,024-token suffix
and independent resident prefixes. The schedules differ only within
each layer's fresh index and sparse attention window.

| Schedule | Time assigned to each fresh window |
| --- | --- |
| Native | Complete index and attention for one request before starting the next. Use local batch size B times the same model, length and TP's H200 B=1 index plus MLA cost. |
| Andante Serial | Multiply Native by the E5 ratio `serial_us / native_us` for the same B, length and offset. Retain request order. |
| Andante Async | Multiply Native by `async_us / native_us`. E5 models the overlap of dedicated indexing and attention across requests, including finite fill and drain. |

The two Andante estimates transfer dimensionless ratios from SM120.
E5's `native_us` is the measured single-stream request graph median.
The H200 request-serial baseline is a model. It has no independent
measurement of launch overhead, cache reuse between requests or the
effect of changing accelerator architecture. The H200 calibration uses
FP8 indexing and head partitioning that differ from SM120. Even the
matching A.X-K2 and Mistral families may have different local head counts.
DeepSeek-V3.2 uses A.X-K2 ratios and GLM-5.1 uses Mistral ratios as
explicit proxies following the H200 archive.

### Reproduce

Use Python 3.11.4+ from the repository root. Set `MAIN` to the checkout
containing the local archives. Generate the verified E4 and V7 E5 tables
first. Set `E5` to the directory containing `anchors/by-offset.csv`. The
stock audit can run independently.

```bash
set -euo pipefail
driver=experiments/level4-serving/e9-serving
results="${MAIN:?Set MAIN}/experiments/level4-serving/e15-prefill-sensitivity/results"
python3 -B "$driver/test_project.py" -v
bash "$driver/run.sh" audit "$results"
bash "$driver/run.sh" project-v7 "$PWD/build/e9-v7" "$results" "${E5:?Set E5 to the V7 output root}"
```

The V7 entry requires all 168 nominal anchor rows with measured Native
Serial times for B=1 and the original B=4 or B=8, depending on length.
It rejects mixed model versions. Interpolated and extrapolated Native
times from the batch sweep do not enter serving projections. Keep the
three primary ratios and the matched four-policy Native minimum separate
for each placement and model. No geometric mean combines these results.

The [driver](project.py) checks the manifest for
`20261221-four-model-h200-sxm-b16` and the fixed sweep in
`20261221-four-model-h200-fixed-summary`. It cross-checks the stage
clock against the 1.0 and 1.6 event simulations. The intermediate
and higher factors are arithmetic sensitivity projections. The sweep
labels its original batch-level H200 service as Native. E9 calls it
`stock`. The old fixed multiplier also scales `reuse_mla`. E9 retains
that time unchanged on Mistral layers that reuse earlier top-k IDs.

Keep batch membership, layer placement, preparation, output projection,
communication, history exchange, MoE and every other stage cost fixed.
Round the replacement time once per fresh layer to nanoseconds. For
population N and global microbatch m, steady TTFT is the larger of
the sum of four pipeline stage times and N/m times the slowest stage.
Request rate is N divided by TTFT in seconds. These metrics are coupled.
The calculation excludes the initial serving pipeline fill and extra
decode. It gives a fixed-schedule estimate without a new online scheduler
or event simulation run.

### Read the output

- `headline.csv` selects 128 Ki, B=4, nominal traffic and the two matching
  families. Compare each model separately in each placement. The
  `low` policy holds N at 16. The full-load `replica` and `stripe`
  policies have N=64 here and use replicated and striped histories.
- `summary.csv` reports per-column medians over three offsets. Each
  `x_over_y` is the paired TTFT ratio, equal to the reciprocal request
  rate ratio. Read the three primary ratios separately. Medians of
  ratios need not multiply exactly.
- `controls.csv` reports the projected time for the fastest of the four
  measured E5 Native medians at each offset. It also preserves the
  independent H200 stock clock for checking the serving event replay.
  Only the four-policy minimum joins the three ratios in the V7 headline.
- `by-offset.csv` keeps every pairing. `inputs.json` records the E5
  table hashes.

Only exact local B and length matches enter. B=1 is a scheduling check.
Multi-request points exist at 128 Ki B=4 and 256 Ki B=8. Keep
`within_config=False` stress shapes and `proxy=True` transfers separate
from in-range matching families. H200 index timing beyond the calibration
range is extrapolated even for supported 256 Ki contexts.

### Archived V6 comparison

Use the original paired `by-offset.csv` and `external-by-offset.csv` in a
separate `E5_V6` directory. Keep the variables from the V7 example.

```bash
bash "$driver/run.sh" project "$PWD/build/e9-v6" "$results" "${E5_V6:?Set E5_V6}"
```

V6 keeps nominal and external-memory traffic separate. The external case
charges cold memory traffic while prefixes remain resident. Its controls
include Pipeline, Barrier and Batched individually. The historical
`fastest_available_over_async` takes the faster projected TTFT of the
four-policy minimum and the H200 stock clock at each offset. It is an
optimistic envelope distinct from the four-policy Native minimum.

### Fixed-factor control

[The separate fixed-factor runner](../e15-prefill-sensitivity/fixed/sweep.py)
can rerun full event simulations for selected factors. It scales the
eligible index and MLA work, including MLA that reuses selected IDs.
The prepared-input comparison above changes fresh pairs only. It reads
the original event archive and its fixed sweep, which includes both
event records and stage projections. Only event rows enter the clock
audit. Retain the original source manifests and keep new runner outputs
in separate directories.

## Historical prefill sensitivity

Estimate how faster sparse attention in prefill changes time to first
token (TTFT) and time per output token (TPOT) under a fixed scheduling
policy. Use DeepSeek-V3.2-Exp-16L64E, a 2,048-token iteration budget,
128 Ki prompts and 128 generated tokens. The assumed speedup applies
to the eligible indexer, glue and attention time. It does not scale the
whole model or transfer a kernel or FPGA result directly to serving.

### Rebuild the archived report

Use Python 3 with pandas and Matplotlib. From the repository root,
set `MAIN` to the main checkout with the local records. Choose a new
directory with an existing parent. The driver copies the collected
timestamps and counters before rebuilding the tables and figure.

```bash
set -euo pipefail
level=experiments/level4-serving
driver="$PWD/$level/e9-serving/run.sh"
mkdir -p "$PWD/build"
bash "$driver" report "$PWD/build/e9-report" "${MAIN:?Set MAIN}/$level/e15-prefill-sensitivity/results/e15-mixed"
```

### Run the simulator

Use the [pinned LLMServingSim environment](../e15-prefill-sensitivity/README.md#replay)
with its analytical ASTRA-Sim backend. Set `driver` as above, switch to
the simulator root and use fresh output paths outside that checkout.

```bash
cd "${SIM:?Set SIM}"
bash "$driver" mixed "${RUN:?Set RUN}/e9-mixed"
bash "$driver" pure "$RUN/e9-pure"
```

The [driver](run.sh) keeps burst and PAWS arrivals separate. Compare the
stock and 1.00× outputs before interpreting factors of 1.05, 1.11, 1.18
and 1.25. Use marginal allocation in mixed iterations as the main estimate.
Show proportional allocation and pure-prefill-only scaling as controls.
The pure run adds 4 Ki and 16 Ki prompts. Keep the
[attribution rules](../e15-prefill-sensitivity/README.md#mixed-iteration-replay)
with the reported TTFT and TPOT.
