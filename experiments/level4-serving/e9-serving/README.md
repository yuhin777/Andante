# E9. Serving latency projections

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
containing the local archives. Generate the current four-arm E4 and E5
tables first. The stock audit can run independently.

```bash
set -euo pipefail
driver=experiments/level4-serving/e9-serving
results="${MAIN:?Set MAIN}/experiments/level4-serving/e15-prefill-sensitivity/results"
python3 -B "$driver/test_project.py" -v
bash "$driver/run.sh" audit "$results"
bash "$driver/run.sh" project "$PWD/build/e9" "$results" "$PWD/build/e5"
```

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
- `controls.csv` reports projected Native Pipeline, Barrier and Batched,
  the fastest of the four E5 Native medians at each offset, and the
  original H200 stock clock. The latter stays independent of E5 selection.
  The additional `fastest_available_over_async` control takes the faster
  modeled TTFT between the four-policy minimum and the H200 stock case at
  each offset. This is an optimistic Native envelope. Keep the three
  comparisons with Async side by side in the headline table.
- `by-offset.csv` keeps every pairing. `inputs.json` records the E5
  table hashes. Keep `nominal` and `cold` traffic separate. Cold charges
  external memory traffic while prefixes remain resident.

Only exact local B and length matches enter. B=1 is a scheduling check.
Multi-request points exist at 128 Ki B=4 and 256 Ki B=8. Keep
`within_config=False` stress shapes and `proxy=True` transfers separate
from in-range matching families. H200 index timing beyond the calibration
range is extrapolated even for supported 256 Ki contexts.

### Fixed-factor control

[The separate fixed-factor runner](https://github.com/yuhin777/Andante/pull/97)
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
