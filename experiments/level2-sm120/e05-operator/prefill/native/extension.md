# Fixed-concurrency SM120 confirmations

This extension keeps the [E5 operator and timing boundary](protocol.md) and
fixes the policies before measurement. Run A.X-K2 at 262144 tokens, then
dots3-note-prev at 524288. Each uses B=1 for marked serial stages and B=8
for the measured pipeline denominator. Preserve both native arms at both
counts. The pilot checks capacity, numerical validity and dispatch at these
two counts. It does not search for saturation or choose a faster policy.

The [fixtures](../../../../../doc/workloads.md#additional-sm120-fixtures)
use synthetic weights, positions and private histories. Keep the initial
Q draw for A.X-K2 so later tensors follow the screening RNG sequence. Charge
its fused Q and gate projection during preparation. For dots3 use the BF16
consumer with all four head passes. Its FP8 implementation failed the
screening numerical gate. Both profiles use identity ID mapping, so the
mapping and attention interval includes no extra expansion kernel.
The conversion control copies the packed query, query scales, head weights
and the appended keys and scales only. Charge it once in the proposed path.

## Protocol

Use the [GPU environment](README.md#gpu-environment), Python assertions,
NumPy and a C++17 compiler. Record the target UUID, device and driver,
toolkit, dependency inventory, FlashInfer revision and submodules before
each phase. Reserve a single physical RTX 5090 exclusively, with the same
dynamic clock policy for all cells. Keep the raw files outside the checkout.
If a second board or driver is involved, preserve its separate identity and
record any matched control independently of the two new denominators.

From the repository root, set `MAIN` to the checkout containing the E01
driver, `RUN` to a fresh absolute directory and `EXPECTED_UUID` to the
designated GPU UUID. Stage locally, then transfer the bundle and auditor
unchanged to the target. Use a fresh development directory on a changed
board or bundle. Keep the pilot and its frozen report for later rechecking.

```bash
set -euo pipefail
native=experiments/level2-sm120/e05-operator/prefill/native
driver="$MAIN/experiments/level1-rtx5090/e01-full-batch/results/20261210-rtx5090-prefill-index-sweep/driver"
PYTHONPATH=. python3 -B -m unittest discover -s "$native" -v
python3 -B "$native/suite.py" stage --driver "$driver" --bundle "$RUN/bundle"
cp "$native/extension.py" "$RUN/"
```

Run the following commands with the pinned Python environment on the target.
Keep the same manifest hash for all phases. Archive a read-only copy of the
development inputs, report and bundle before confirmation.

```bash
set -euo pipefail
cd "$RUN"
nvidia-smi -i "$EXPECTED_UUID" -q > board-start.txt
python -m pip freeze > packages.txt
nvcc --version > nvcc.txt
python -B -c 'import sys; sys.path.insert(0, "bundle"); import suite; print(suite.validate(suite.ROOT)); suite.check_board(sys.argv[1])' "$EXPECTED_UUID"
for m in ax dots_bf; do
    l=262144
    if [[ $m == dots_bf ]]; then l=524288; fi
    d="$RUN/$m"
    mkdir "$d"
    args=(--workload "$m" --context "$l" --uuid "$EXPECTED_UUID")
    audit=(--bundle bundle --model "$m" --uuid "$EXPECTED_UUID" --development "$d")
    python -u -B bundle/benchmark.py "${args[@]}" --tier check --counts 1 \
        --offset 100000 --output "$d/check"
    python -u -B bundle/benchmark.py "${args[@]}" --tier pilot --counts 1 8 \
        --offset 0 --output "$d/pilot"
    python -B extension.py "${audit[@]}" > "$d/frozen.json"
    sha256sum "$d/frozen.json" bundle/manifest.json extension.py > "$d/manifest.sha256"
    chmod a-w "$d/frozen.json" "$d/manifest.sha256"
    for offset in 200000 300000 400000; do
        sha256sum -c "$d/manifest.sha256"
        python -u -B bundle/benchmark.py "${args[@]}" --tier confirm --counts 1 8 \
            --offset "$offset" --output "$d/confirm/$offset"
        python -B extension.py "${audit[@]}" --confirm "$d/confirm" \
            --through "$offset" --freeze "$d/frozen.json" > "$d/$offset-audit.json"
        (cd "$d" && find "confirm/$offset" -type f | sort | xargs sha256sum > "$offset.sha256")
    done
done
nvidia-smi -i "$EXPECTED_UUID" -q > board-end.txt
```

Preserve the supervisor telemetry and stdout and stderr as well. Verify the
transferred SHA-256 lists and rerun the auditor on the copies. Require the
same weights, backend and CUDA launch multiset from smoke through all three
offsets. Inspect the paired confidence intervals and short/long window drift.
Keep the three offsets separate before taking the median of paired ratios.
An incomplete pool, a validation failure or a different dispatch invalidates
the corresponding measurement.

## Selector evidence

During untimed verification, request zero sends eight rows of ordered dense
binary32 scores at a time to [the reducer](selector_trace.cpp). It observes
the k+480 watermark before the last two H64 keys finish, drains issued work,
records the position and size of every merge, then checks all final IDs
against the GPU. The final partial group goes directly to drain. The
[reference test](test_selector_trace.py) checks tie handling, partial groups,
asynchronous row crossings and every pause against the v4 heap replay.
Each run stores 128 traces and their stop positions. The timed graphs never
invoke this reducer. Use the six original run files and the two final audit
reports in the [seven-profile v4 replay](../../../e07-design-space/sram-cim/expanded.md).
