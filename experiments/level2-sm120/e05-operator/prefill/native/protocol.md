# SM120 native measurement protocol

Use [the operator contract](operator_input.md) for the main series and
[the pressure protocol](pressure.md) for the eight diagnostics. Freeze
this protocol, the manifest, the calibration profile, the checkout and
the layout policy together. The target program runs on one explicitly
designated physical RTX 5090. Run one phase at a time with exclusive
device access. A portable archive consists of the bundle, runner source,
environment inventory, phase JSON files, raw observations, checks and
analysis outputs. Keep it under the main E05 results directory.

## Quantities and candidates

For each of five workloads and each final length of 128, 256 and 512 Ki
tokens, start with a resident private prefix of length `L - 1024`. A
request appends 1,024 causal BF16 hidden rows at one synthetic layer.
Keep projection parameters identical across requests and vary histories.
Record seed, prepared operands, weights, ID lists, mappings, BF16 outputs,
required LSE and their hashes. Store the first request's ID array and all
request hashes. Use only matched inputs within a board. Verify the actual
index and MLA kernel names with a separate profiler replay.

| Quantity | Start | End and units |
| --- | --- | --- |
| Finite complete operator | Device event surrounding submission of B independent complete requests | Completion of the last required BF16 output and CSA base-2 LSE store, µs for B × 1,024 rows |
| Marked complete operator | First preparation entry in the captured graph | Last output event in the same execution, µs |
| Index to output | Marker immediately before the first index call in that same execution | Same last output event, µs including all intervening work |
| Closed-loop throughput | Completion after the warm prefix of tickets | Interior completion after W × B further requests, `1024 × W × B × 1e6 / elapsed_us` rows/s |
| Conversion control | Separate B=1 graph of five preallocated copies | Canonical Q, scales, weights and only the appended K blocks are materialized and independently byte-checked |

Use the unmarked finite run for primary elapsed time. Record preparation
start, index entry and final completion together and check additivity.
The field `first_qk_us` marks index entry, which can precede the first
arithmetic instruction. Report marker impact relative to the unmarked
control and flag a ranking change. Record both intervals and every pair.
Keep the separate conversion timing outside native elapsed time. Charge
the conversion on an offload path requiring these writes, or measure a
direct canonical preparation separately. Include submission gaps visible
to the device, append, index, mapping, gather, attention and required
stores. One-time history creation, verification, graph capture, JIT and
host service latency are outside the GPU interval. `setup_wall_s` includes
verification and graph setup. It cannot identify history import alone.
These endpoints exclude output projection, downstream gates, model
execution and any production scheduler.

The native candidates are one complete serial graph per request and a
producer FIFO for preparation plus index with a separate FIFO for mapping
plus attention. Order each pair AB then BA on alternating repetitions.
The fastest verified choice is conditional on this roster. Select one
policy per workload, length and endpoint using the pilot only. Retain
both raw arms and report which was selected. For each offset always
confirm B=1 as well as the chosen common B. Verify layer contract, weights
and actual dispatch against development. Recompute sparse-path results for
the frozen finite candidate. Do not select a faster holdout arm afterwards.

## Replacement, capacity and stability

Ticket `i` owns slot `i % B` and uses prefix `i % (B+1)`. Completion of
ticket `i-B` permits its successor's producer to run. The FIFO completion
stream also retired the previous use of that prefix. Serial order enforces
the same condition. A private history is restored by overwriting its
suffix in preparation. Poisoned buffers and eager results verify both
arms before timing. Count every head and required store before recycling.
Distinct cyclic prefixes expose repeated-history locality. Report this
as closed-loop resident throughput. A fresh, never-repeated serving
population and a continuously busy GPU need additional evidence.

| Stage | Offsets | Active requests | Pairs | Warm completion epochs | Nested windows in epochs |
| --- | --- | --- | ---: | ---: | --- |
| Functional | 0, 100000 | 1 and 2 in the integrated check | 2 | 1 | 1 and 2 |
| Pilot | 0 | 1, 2, 4, 8, 16, 32 up to capacity | 5 | 2 | 4 and 8 |
| Confirmation | 200000, 300000, 400000 | 1 and the frozen common B | 21 | 2 | 8 and 32 |

A measurement has ten additional warm finite submissions per arm.
Submit a further B completions after the longer window to avoid an
intentional drain. Do not add the nested durations. A memory guard
reserves 10% of board memory and uses the observed resident and peak
increments. Retain a finite-only last point when the spare cannot fit.
A failed allocation, hash, source pin, kernel check or correctness check
invalidates the affected phase. Never remove a failing workload to raise B.

The pilot uses the intersection of feasible steady counts at each length.
A plateau candidate needs two further doublings. Require short/long drift
within 3% and the envelope formed by dividing the two endpoint median
intervals within [0.97, 1.03] at each step for every workload and both
policies. Otherwise report the largest common feasible B and scaling curve.
The repeated measurements at a single selected B cannot confirm both
doublings. Make no saturation claim from this protocol alone. Recheck
window drift, clock range, power limit, throttling, capacity and the effect
of a larger resident pool before interpreting the curve.

Use run-pair resampling for within-pool uncertainty and present each
held-out offset separately with an equal-weight summary. The 2,000
resamples use a fixed seed. The two nested windows share work. Keep
within-pool, between-input and model sensitivity separate. Flag estimates
crossing 1 as unresolved. Never report synthetic P2 or P3 as physical
accelerator measurements.

## Assemble and verify

Run in the task checkout. Use an absolute scratch path `RUN` outside
the source tree. `MAIN` contains the local main-checkout archives.
Use the [pinned GPU environment](README.md#gpu-environment). Keep
Python assertions enabled and use `-B` to avoid writing into the bundle.

```sh
e=experiments/level2-sm120/e05-operator/prefill
native="$e/native"
driver="$MAIN/experiments/level1-rtx5090/e01-full-batch/results/20261210-rtx5090-prefill-index-sweep/driver"
python3 -B -E -S -m unittest discover -s "$native"
python3 -B "$native/suite.py" stage --driver "$driver" --bundle "$RUN/bundle"
b="$RUN/bundle"
python3 -B "$b/suite.py" run --output "$RUN/plan" --phase pilot --plan --uuid PLAN
```

On the RTX 5080 run the following with a fresh output directory.
`--quick` reduces only the counter roster to the full seven-arm locality
control. Omit it for all 28 ranges. Check mode discards timing targets.
The dry confirmation uses the development offset and 2B prefixes.

```sh
for phase in smoke pilot confirm pressure counters; do
  python -u -B "$b/suite.py" run --output "$RUN/check" --phase "$phase" --check --max-b 2 --quick
done
python -B "$b/evaluate.py" --root "$RUN/check" --phase pilot --out "$RUN/check-report.json"
```

## Designated RTX 5090 session

Transfer the exact bundle. Keep outputs outside it. Set `EXPECTED_UUID`
to the independently designated UUID and expose only that physical card.
The suite enforces the device name, SM120, 170 SMs and UUID for target
runs. Save a fresh package list, driver, toolchain, clock and power log.
Prefer the same operating point throughout. An unavailable counter leaves
a gap. An unavailable dispatch trace blocks timing admission. Stop on a
wrong board or changed backend. Never retry with weakened assertions.

```sh
set -euo pipefail
b="$RUN/bundle"
o="$RUN/target"
mkdir "$o"
python -m pip freeze > "$o/packages.txt"
nvcc --version > "$o/nvcc.txt"
nvidia-smi -i "$EXPECTED_UUID" -q > "$o/board-start.txt"
python -u -B "$b/suite.py" run --output "$o" --phase smoke --uuid "$EXPECTED_UUID"
python -u -B "$b/suite.py" run --output "$o" --phase pilot --uuid "$EXPECTED_UUID"
python -B "$b/evaluate.py" --root "$o" --phase pilot --out "$o/selection.json"
python -u -B "$b/benchmark.py" --tier pilot --uuid "$EXPECTED_UUID" --counts 1 2 \
  --context 131072 --spare double --offset 0 --output "$o/pool-sensitivity"
python -u -B "$b/suite.py" run --output "$o" --phase pressure --uuid "$EXPECTED_UUID"
python -u -B "$b/suite.py" run --output "$o" --phase counters --uuid "$EXPECTED_UUID"
```

Compare B=2 at 128 Ki with three versus four prefixes, preserving the
first three request hashes. Report this small-pool sensitivity separately.
It cannot qualify higher B or force selection of a different winner.

The pressure pass runs consumer, scan and joint controls at Q=128 and
1,024 for Mistral and Kimi at all lengths and ERNIE at the shorter two.
Use banded, shared-address and rotating-address layouts. The separate
Q=1,024 NCU pass uses three banded arms per shape plus four locality
controls for Mistral 128 Ki. Keep the app-range CSVs. Stop counter
collection on missing permission or unsupported metrics. Never substitute
a timing-derived cache hit rate. For counters use the measured sum of
read and write bytes on each path. The consumer-only graph excludes
mapping. Never charge the joint counter on top of the solo counter.

Retrieve the pilot and diagnostic files for offline review. Use `o` for
their local path and `b` for the matching bundle. Run the following in
the checkout. The CPU simulation runs on the 5080 host. Use the frozen
calibration from [archive staging](../README.md#reproduce-a-development-run).
The same command accepts `check-report.json` instead of `selection.json`
with `o` pointing to functional outputs. It then writes only a join audit.

```sh
python3 -B "$native/remaining.py" --root "$o" --pilot "$o/selection.json"
python3 -B "$e/recheck.py" --root "$o" --pilot "$o/selection.json" --bundle "$b" \
  --calibration "$CALIBRATION" --workers 4 --out "$RUN/recheck"
```

Before confirmation, archive the pilot decisions, input and source hashes,
predictions, exclusions and budgets. Check for differing attention symbols
at Q=128 and Q=1,024. Treat every pressure comparison as development.
Verify the remaining time against the pilot-based budget. Keep the same
board and bundle. On the designated machine use its original `o` and `b`.

```sh
python -u -B "$b/suite.py" run --output "$o" --phase confirm --uuid "$EXPECTED_UUID" \
  --selection "$o/selection.json"
python -B "$b/evaluate.py" --root "$o" --phase confirm --selection "$o/selection.json" \
  --out "$o/confirmation.json"
nvidia-smi -i "$EXPECTED_UUID" -q > "$o/board-end.txt"
```

Stop on the first invalid phase. Preserve partial artifacts and the reason.
Verify the retrieved archive and its SHA-256 inventory before release.
A second device or changed bundle requires a fresh pilot. The three
offsets test the frozen native choices on unseen synthetic inputs.
Do not reuse those observations to choose another memory model and
claim an independent validation on the same data.
