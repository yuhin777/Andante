# Seven-profile v4 replay

[expanded.py](expanded.py) reproduces the original [five-profile sweep](../README.md#request-throughput)
and adds two fixed-concurrency measurements at offsets 200000, 300000 and 400000.
Both additions index one D128 MXFP4 key per visible token, including the current
row. They return 2,048 ordered IDs per row with no local window or pooling.

| Profile | Final context | Index heads | Main heads | Main KV | Logical KV traffic per visit |
| --- | ---: | ---: | ---: | --- | --- |
| A.X-K2 (`ax`) | 256 Ki | 64 | 64 | Packed FP8 | 656 bytes once |
| dots3-note-prev (`dots_bf`) | 512 Ki | 64 | 128 | BF16 | 1,152 bytes per 32 heads, four passes |

## Inputs

Use the [E5 protocol](../../e05-operator/prefill/native/protocol.md) and
[fixed-B auditor](../../e05-operator/prefill/native/extension.py). For each
addition, retain the final audit containing the check, pilot and all three
confirmations. Supply the six raw confirmation `run.json` files without changing
their encoding. The driver checks each digest and device, verifies dispatch,
recomputes both arms and the pipeline interval with the E5 evaluator, and
compares the medians to the audit. Keep the full E5 archive, including raw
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
case alongside nominal performance. The pressure control uses the upper E5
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
`schedule.csv`. Set `AX` and `DOTS` to the two E5 output directories, each
with a final `400000-audit.json` and `confirm/<offset>/<length>/<name>/run.json`.
Set `H64` and `H32` to the [E4 scored pairs](../contention/README.md#reproduce).
Set `RUN` to a new local result directory.

```bash
set -euo pipefail
l2=experiments/level2-sm120
e7="$l2/e07-design-space"
export PYTHONPATH=".:$l2/e05-operator/prefill/native"
mkdir "$RUN"
export IMPACT_ENGINE="$RUN/e7-impact"
make -C model/sm120/runtime -j2 test
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -I. \
    "$e7/contention/service.cpp" -o "$IMPACT_ENGINE"
python3 -B -m unittest discover -s model/sm120/tests -t . -v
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
- `parameters.csv`, `service.csv` and `by-offset.csv` retain the E4 inputs,
  segmented schedules and paired contention comparisons for every B=8 shape.
  The segmented zero-penalty schedule must reproduce v4 before interpretation.
- `medians.csv` reports all 17 shapes. It takes separate medians of rates
  and paired ratios across the three offsets. A maximum absolute native error
  above 5% is flagged and retained. The original 128 Ki B=4 controls have no
  B=8 contention result. Keep GPU observations, native agreement checks,
  architectural projections and sensitivities separate when reporting.
