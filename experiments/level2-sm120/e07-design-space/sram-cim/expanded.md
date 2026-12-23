# Seven-profile v4 replay

For the four-length study, use the [versioned E5 replay](../../e5-projection/README.md#replay-the-model).
The commands below reproduce the 17-shape input set.

[expanded.py](expanded.py) reproduces the original [five-profile sweep](../README.md#request-throughput)
and adds two fixed-concurrency measurements at offsets 200000, 300000 and 400000.
Both additions index one D128 MXFP4 key per visible token, including the current
row. They return 2,048 ordered IDs per row with no local window or pooling.

| Profile | Final context | Index heads | Main heads | Main KV | Logical KV traffic per visit |
| --- | ---: | ---: | ---: | --- | --- |
| A.X-K2 (`ax`) | 256 Ki | 64 | 64 | Packed FP8 | 656 bytes once |
| dots3-note-prev (`dots_bf`) | 512 Ki | 64 | 128 | BF16 | 1,152 bytes per 32 heads, four passes |

## Inputs

Use the [E4 protocol](../../e05-operator/prefill/native/protocol.md) and
[fixed-B auditor](../../e05-operator/prefill/native/extension.py). For each
addition, retain the final audit containing the check, pilot and all three
confirmations. Supply the six raw confirmation `run.json` files without changing
their encoding. The driver checks each digest and device, verifies dispatch,
recomputes both arms and the pipeline interval with the E4 evaluator, and
compares the medians to the audit. Keep the full E4 archive, including raw
ID arrays, for independent audit. The model needs no pilot timing, control
workload timing or fitted adjustment for the second GPU.

Each confirmation contains the [streaming replay](../../e05-operator/prefill/native/selector_trace.cpp)
of request zero's own ordered synthetic scores from the untimed numerical
check. The reducer checks all selected IDs against the GPU. Each of the 128
eight-row tiles supplies its own pause locations, merged row sizes and final
excesses. The scheduler repeats that request across the modeled pool for its
offset. The data do not represent all resident histories or checkpoint scores.
The five original profiles retain their previous eight shared score streams
per shape. The original `scores.bin` cannot supply either new replay.

Keep the original board calibration, 170 SMs and 2,730 MHz nominal operating
point. The extension checks the original 45 clock snapshots and reports the
new clocks separately. For each offset, native alignment uses the sum of the
three B=1 serial stage medians. Speedup uses the measured B=8 native pipeline
over 32 completion epochs. Schedule preparation and conversion once, replace
indexing with the tile service and retain measured mapping plus attention.
Each completion covers the 1,024 new causal rows through the final latent
output and required CSA LSE. Initial history creation, host serving, downstream
gates, output projection and other layers are outside the boundary.

Use the [v4 controls](../README.md#scheduling-and-traffic-assumptions) without
retuning. Nominal DRAM traffic includes 37.5% of index keys for both additions,
all A.X-K2 KV visits and 40% of dots3 KV visits. These are assumed reuse
fractions. The BF16 consumer performs four separate 32-head calls with layout
copies included in the measured duration. The equivalent CTA grid preserves
that aggregate duration and charges four logical KV passes. It approximates
the wave boundaries and omits separate copy traffic. Report the all-external
case alongside nominal performance. The pressure control uses the upper E4
pipeline interval endpoint as its denominator.

For every B=8 case the [contention study](../contention/) replays each pause
at the observed group. Both additions transfer H64 paired penalties from the
simulated CSA consumer, using random phase and synchronized starts. H32
profiles retain the random and private-stream controls. This cross-workload
extrapolation is a sensitivity assumption. It provides no measured contention
penalty for these consumers and no bound on the requested architecture.

## Reproduce

Run from the checkout root on the RTX 5080 host with Python 3.10+, Make
and a C++17 compiler. Use a clean build directory for the host. Set `REF`
to the original directory containing `services.json`, `scores.bin` and
`schedule.csv`. Set `AX` and `DOTS` to the two E4 output directories, each
with a final `400000-audit.json` and `confirm/<offset>/<length>/<name>/run.json`.
Set `H64` and `H32` to the [calibration scored pairs](../contention/README.md#reproduce).
Set `RUN` to a new local result directory.

```bash
set -euo pipefail
l2=experiments/level2-sm120
e7="$l2/e07-design-space"
export PYTHONPATH=".:$l2/e05-operator/prefill/native"
mkdir "$RUN"
export IMPACT_ENGINE="$RUN/e7-impact"
make -C sm120/model/runtime -j2 test
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -I. \
    "$e7/contention/service.cpp" -o "$IMPACT_ENGINE"
python3 -B -m unittest discover -s sm120/test -t . -v
python3 -B -m unittest discover -s "$e7/sram-cim" -v
python3 -B "$e7/contention/test_impact.py" -v
python3 -B "$e7/sram-cim/expanded.py" \
    --inputs "$REF/services.json" --scores "$REF/scores.bin" \
    --reference "$REF/schedule.csv" --h64 "$H64" --h32 "$H32" \
    --engine "$IMPACT_ENGINE" --out "$RUN/study" \
    --audits "$AX/400000-audit.json" "$DOTS/400000-audit.json" \
    --runs "$AX"/confirm/*/262144/ax/run.json "$DOTS"/confirm/*/524288/dots_bf/run.json
```

## Read the local outputs

- `reference.csv` must match all 450 archived schedules byte for byte.
  `schedule.csv` adds six confirmations under the same ten cases. It retains
  serialized execution and separate preparation intervals for every case.
- `rates.csv` pairs each input with its stage estimates, measured pipeline,
  native alignment error, projected rates in completed rows/s and speedups.
  Conversion appears only on the proposed path. `observed_sm_mhz` records
  telemetry while `sm_mhz` identifies the nominal model point.
- `parameters.csv`, `service.csv` and `by-offset.csv` retain the calibration inputs,
  segmented schedules and paired contention comparisons for every B=8 shape.
  The segmented zero-penalty schedule must reproduce v4 before interpretation.
- `medians.csv` reports all 17 shapes. It takes separate medians of rates
  and paired ratios across the three offsets. A maximum absolute native error
  above 5% is flagged and retained. The original 128 Ki B=4 controls have no
  B=8 contention result. Keep GPU observations, native agreement checks,
  architectural projections and sensitivities separate when reporting.

## Full matrix

The four-length protocol preserves the original 17 workload and context
pairs. Use the [E5 matrix launcher](../../e05-operator/prefill/native/extension.md#four-length-campaign)
for the remaining 11. The same 170 SMs, 2,730 MHz, 136 sector credits, 32 µs
dispatch and ten scenarios apply to every input. The 1 Mi point uses B=8
like 256 and 512 Ki. All 128 Ki pairs use B=4. This is a fixed-concurrency
projection for synthetic single-layer cached prefill.

Use the reproduction command above with a new output directory and both
additional arguments below. Set `MATRIX` to the complete returned E5 tree
including its bundle. Set `PREVIOUS` to the original 17-shape study directory.

```bash
--matrix "$MATRIX" --expanded-reference "$PREVIOUS/schedule.csv"
```

The reader verifies the original 450 schedules, then checks all 510 archived
schedules byte for byte before adding the new shapes. It verifies the E5
plan, frozen inputs, raw ID hashes, audit, dispatch, timing windows and
three offsets per shape. New cases use request zero's own 128 tile traces
for each offset. The previous shared score samples and six per-offset traces
stay unchanged. The 20-bit ID keeps the same issue schedule under an assumed
unchanged array service time. No clock, bandwidth or locality parameter is
refitted for long contexts.

A complete study has 84 paired rows in `rates.csv`, 840 schedules and 28
rows in `medians.csv`. The 33 added native services include the source UUID
and raw file digest in `new-services.csv`. Report nominal and all-external
ratios together. Preserve native alignment misses. E4 contention transfers
apply only at B=8. Their extrapolation to 1 Mi provides no measured delay
bound. A B=1 stage split or an RTX 5080 functional check cannot supply a
missing steady RTX 5090 rate.

## Continuous issue

The [alternative service](../../../../doc/sm120/datapath.md#continuous-issue-model)
changes the group interval, startup, score arrival and drain clocks together.
An earlier run's reduced stops cannot be reused at a different launch cadence.
Keep the native service, offsets, batches, link budgets, scenario parameters
and E4 transfer coefficients fixed. The latter remain per-cycle sensitivity
assumptions for the new cadence.

Use the full matrix inputs above and set `BASE` to the original 28-shape
study. In the matching E5 Python and CUDA environment with PyTorch 2.11,
NumPy, Triton, the pinned FlashInfer checkout, nvcc and a C++17 compiler,
regenerate request zero for the 13 shapes that use per-offset scores.
Use a new trace directory.

```bash
python3 -B "$e7/sram-cim/replay_scores.py" --matrix "$MATRIX" \
    --runs "$AX"/confirm/*/262144/ax/run.json "$DOTS"/confirm/*/524288/dots_bf/run.json \
    --out "$RUN/traces"
```

The replay checks the frozen E5 bundle. It recreates the private normal draws
with the original 170-SM grid. On an 84-SM replay host, GEMM output tiling
and zero padding recover the archived reductions without partitioning the
inner dimension. These adjustments run only during input generation. The
replay requires exact weights, hidden states and full prepared input hashes,
selected IDs and FP32 score bits, and all original tile events and stops.
It reduces the same ordered scores with both pending counts. No new native
timings enter this path. `--check-only` inspects the input records without
CUDA. `--probe --case csa:1048576:200000` checks one tile without exporting.

Run the full matrix command with these additional arguments.

```bash
--continuous-traces "$RUN/traces" --baseline-schedule "$BASE/schedule.csv" --jobs 4
```

The driver checks every original schedule byte for byte before switching
profiles. It reduces the original five shared score streams over three
lengths and joins the 39 other traces by workload, length, offset and
confirmation digest. Inspect `trace-checks.csv` for the join. The optional
worker count applies only to independent contention runs. Compare paired
ratios per offset and the median of those ratios per shape, including
the all-external scenario. The Verilator harness accepts
`Vshortlist scores.bin --continuous` paired with `check.py DIR --continuous`
for the shared scores. This checks selector behavior under the new arrivals.
It supplies no timing validation for the proposed product or DMA hardware.
