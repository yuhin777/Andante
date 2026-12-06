# B1 Native calibration controls

Use one SM120 GPU with the pinned [E1 environment and Q1024 fixture](../seeded/README.md).
Run from `csa-pipeline/`. Set `FI` to the FlashInfer source checkout, `ROOT`
to one fully materialized request bundle with preparation inputs, and `RUN`
to a new local result directory. Keep the driver and shared object together.

```sh
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
export PYTHONPATH="$FI${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUN"
python seeded/check_bundle.py "$ROOT"
bash calibration/build.sh
python calibration/measure.py "$ROOT" "$RUN/packed.json" --groups 32 84 128 512
python calibration/measure.py "$ROOT" "$RUN/e1.json" --preparation e1 --groups 84 128 256 512
```

The second invocation recreates E1's original PyTorch, Triton and FlashInfer graph.
The regenerated fixture must match the bundle fingerprints before capture.
For numerical controls on a different SM120 device, use the reconstruction below.
This graph includes explicit split projections, so it has a different preparation
dispatch from the original RTX 5090 graph.

```sh
"$CUDA_INSTALL_PATH/bin/nvcc" -arch=sm_120 -shared --compiler-options -fPIC \
  seeded/randn.cu -o "$RUN/randn.so"
python calibration/measure.py "$ROOT" "$RUN/e1-split.json" --preparation e1-split \
  --rng-library "$RUN/randn.so" --groups 84 128 256 512
```

## Measurement scopes

The packed build reuses the preparation, dynamic MXFP4 selector, address mapping
and dual-cache attention in `packed.cu`. A second candidate replaces the selector
with the pinned FlashInfer implementation. It keeps historical key scales in
separate resident storage. Each replay splits the generated query and appended
key records inside the preparation interval. All variants consume the real
dynamic Top-512 results.

* Whole processes all rows together. Serial processes each group to completion.
  Dual alternates complete groups on two streams with independent packed
  scratch. Overlap uses one producer and one consumer stream, with readiness
  events and at most two groups in flight. The shipping selector is used on
  one producer stream at a time. A final short group uses its actual row count.
* Each schedule has separate unmarked and marked CUDA graphs, warmed for at least
  one second. Each of 21 rounds measures C around the entire unmarked graph.
  External events in the marked graph measure preparation, A from the preparation
  boundary until every selection finishes, and B from the same boundary until
  all attention outputs complete. Grouped A includes intervening stalls and
  consumer work. Only whole decomposes B into independent contiguous intervals
  for selection, count/map and attention. Use C for ranking. Per-stage medians
  need not add to the full median. Durations are microseconds for 1,024 rows.
* Each graph must reproduce the exact ID, local slot, compressed slot and BF16
  output digests after poisoning the observables. A grouped attention variant
  that changes BF16 output is recorded under `rejected` and excluded from ranking.
  Errors in IDs, maps or whole output stop the run. A complete report includes
  `fastest_tested`. Compare the shortest validated C across preparation modes
  on the same device and fixtures, keeping hardware and simulation separate.
* In E2, A means selection and B means only attention. Before capture a fresh
  untimed selection and map generate the consumer's physical slots. Timed A
  writes IDs without touching those slots. A, B, AB and BA graph replays use
  25 shuffled rounds after five warmups. AB and BA describe branch submission
  order. Each branch has distinct start and finish events behind a shared gate.
  Use the median of each sample's last completion for wall time and branch
  spans for slowdown, as in [the hardware audit](../../../e04-validation/csa/audit.py).
  These independent branches cannot demonstrate dependent pipeline overlap.

For each fixture, recompute the stage medians, verify both graph receipts and
evaluate E2 branch contention with the shared audit. Pass one completed JSON
file per preparation mode from the same GPU and software environment.

```sh
python calibration/check.py "$ROOT" "$RUN/packed.json" "$RUN/e1.json" > "$RUN/summary.json"
```

## Group service on hardware

Build from the parent experiment directory on a physical SM120 device.
Use one process per validated B1 bundle and partition. Keep the same
projection variant for every control.

```bash
make -B FI="$FI" CSA_PROJECTION=2 waves
mkdir -p "$RUN"
for name in fixed head; do
    unset CSA_GROUP_PLAN
    if [[ "$name" == head ]]; then
        export CSA_GROUP_PLAN=16,84,84,84,84,84,84,84,84,84,84,84,84
    fi
    ./waves "$ROOT" "$RUN/$name" 84 >"$RUN/$name.log"
    mv "$RUN/$name.log" "$RUN/$name/run.log"
    for graph in plain marked; do
        (cd "$RUN/$name/$graph" && sha256sum request-*/*.bin >outputs.sha256)
    done
done
unset CSA_GROUP_PLAN
python3 -B calibration/wave_report.py "$RUN/fixed" "$RUN/head"
```

This serial portable Native control captures the complete index-first
operator, including projections, dynamic selection, mapping and attention.
Warm both graphs for at least one second. The full interval uses external
events around an unmarked replay. A separate graph records group events.
Use the median of the 21 per-replay stage sums. The sum of independently
computed medians need not equal the full interval. Marker overhead can
change latency. Poison and verify both graphs after timing.

The report assumes one resident attention CTA per SM and two CTAs per row.
It checks all starts, widths, stage sums, numerical receipts and output
digests. Record device identity, clocks, software and fixture hashes with
each run. These durations are specific to the device and portable kernels.
Use the shipping control for E1 calibration and keep cross-device wave
experiments separate from simulator speedup.
