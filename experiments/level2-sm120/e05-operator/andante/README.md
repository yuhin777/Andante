# Andante B32 experiment

Use the [persistent consumer](../../../../tools/flashgpu-sim/andante-sm120/attention/README.md) with 170 independent readers, eight rows per tile, six Key slots and two KV panels. Progress feedback is disabled. Each request appends 1,024 queries to resident history. Final lengths include the appended rows. The fixture uses seed 713, 64 heads, a 128-entry local list and Top-512 compressed entries. The native controls run on one SM120 GPU. Simulator markers must only execute under FlashGPU-Sim.

## Inputs and build

Run in Bash on a little-endian Linux host with CUDA 13.2, a C++17 compiler with OpenMP, Python with assertions, PyTorch, Triton, NumPy and the Python NVML bindings. Use the [shared baseline](../../../level1-rtx5090/shared-baseline/) environment and its pinned FlashInfer package and headers at `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee`. Use a clean, absolute output directory external to the source tree. Set the inputs before starting.

- `FI` identifies the read-only FlashInfer source tree.
- `E3` is the independent RTX 5090 microarchitecture calibration CSV.
- `PREFIXES` points to the independent E4 native prefix JSON with both attention launch sizes.
- `E4` holds the matched [validated CSA baseline](../../e04-validation/rtx5090/csa/) with `calibration.json` and `predictions/b32-h{128,256,512}k-q1024.json`. Its workload identities, per-request hashes, calibration and timing boundaries must match. Keep results local under the E5 run directory.

Start from the repository root. Run each hardware experiment without other GPU jobs. Keep the source revision, command lines, compiler output, driver, clock samples, digests, diagnostics and raw measurements with the run.

```bash
set -euo pipefail
root=$PWD
d=$root/experiments/level2-sm120/e05-operator/andante
base=$root/experiments/level1-rtx5090/shared-baseline
model=$root/tools/flashgpu-sim/andante-sm120
export PYTHONPATH="$base:$FI${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"/{selector,fixtures}
cp "$d"/selector/* "$OUT/selector/"
bash "$OUT/selector/build.sh" "$root/model/hybrid/hardware/andante"
bash "$d/native/build.sh" "$FI" "$OUT/lib" consumer trace schedule
python3 -B "$d/native/stock_variants.py" "$FI" "$OUT/stock" --jobs 3
bash "$d/replay/build.sh" "$OUT/replay"
bash "$d/probes/run.sh" "$OUT/probes"
bash "$model/tests/check.sh" --long
```

## Correctness and target freeze

`fixture.py` checks the original API, a stable sort over independently reconstructed causal scores, logical-to-physical translation, the dense attention oracle and an explicit LSE-producing stock launcher. It rejects changed E4 tensors. `selector.py` separately computes ranks using bounded exact dots, ordered FP32 operations and the model's radix merges. It checks four original packed reductions per row. This is an arithmetic test outside the timed path. The packed reduction sampling does not exhaust all operand patterns.

```bash
for k in 128 256 512; do
  f=$OUT/fixtures/h$k
  python3 -B "$d/native/fixture.py" --length-k "$k" --baseline "$base" \
    --reference "$E4/predictions/b32-h${k}k-q1024.json" --stock "$OUT/lib/stock.so" --output "$f"
  (cd "$OUT/selector" && OMP_NUM_THREADS=3 python3 -B selector.py "$k" "$f" "$OUT/selector/h$k.json")
done
python3 -B "$d/derive.py" "$E3" "$PREFIXES" "$E4" "$OUT/fixtures" > "$OUT/targets.json"
sha256sum "$d/derive.py" "$E3" "$PREFIXES" "$E4/calibration.json" \
  "$OUT/targets.json" "$OUT"/fixtures/h*/manifest.json > "$OUT/freeze.sha256"
```

Freeze the target before examining candidate timings. The calculator counts causal scores and the preparation DAG for an ideal compute bound. The resource bound includes scan setup and grants, selector deadlines, finite waves, mandatory shared traffic, physical KV unions, cache capacity, memory ports and miss slots. The achievable target uses independent prefix differences, calibrated mapping and preparation, and the E3 streaming bandwidth. All three use a maximum over overlapping work. Report the fixed-preparation alternatives too. Use `--omit-drain-admission` for a separate sensitivity if no reader submits in the drain. Preserve the original freeze.

## Native controls and joint prediction

Use an uninstrumented median to calibrate durations. Use row timestamps only for placement and relative timing. `stock_test.py` builds its comparison from the same generic weight permutation, paired FP8 conversion and aligned Q copy applied to FlashInfer. The stock source tree stays unchanged. Keep the intact API, explicit LSE graph and count/map/attention graph separate.

```bash
eff=$(python3 -c 'import csv,sys
with open(sys.argv[1]) as f:
    print(next(float(r["median"]) for r in csv.DictReader(f) if r["probe"]=="dram_copy")/(16*32*13.801/4))' "$E3")
for k in 128 256 512; do
  f=$OUT/fixtures/h$k
  t=$OUT/h$k
  m=$f/manifest.json
  python3 -B "$d/native/measure.py" "$k" "$f" "$OUT/lib" "$t" "$m" --arms consumer trace
  python3 -B "$d/native/stock_test.py" "$k" "$f" "$OUT/stock" "$t/fair" "$m"
  python3 -B "$d/native/stock_test.py" "$k" "$f" "$OUT/stock" "$t/graph" "$m" --full
  ms=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["results"]["consumer"]["median_ms"])' "$t/native.json")
  sha256sum "$t/native.json" "$t/trace.bin" "$m" > "$t/input.sha256"
  "$OUT/replay" "$k" "$f" "$t" "$ms" "$eff" 1 26 0 "$t/joint.json"
  "$OUT/replay" "$k" "$f" "$t" "$ms" "$eff" 1 2 1 "$t/dense.json" --serial
  python3 -B "$d/replay/check.py" "$t/joint.json" --dense "$t/dense.json"
  python3 -B "$d/compare.py" "$E4/predictions/b32-h${k}k-q1024.json" "$OUT/targets.json" \
    "$m" "$OUT/selector/h$k.json" "$t/native.json" "$t/joint.json" "$t/fair/stock.json" \
    --full-graph "$t/graph/stock.json" --receipt "$t/input.sha256" > "$t/comparison.json"
done
```

See [replay accounting](replay/README.md) for the cache approximation, launch assumptions, response correction and service denominators. A complete prediction adds the common preparation once. The sparse path starts at the first granted QK instruction. Both end at the last output proxy. Compare the original E4 denominator and its paired software delta. Report a second sensitivity replacing the entire modeled tail by the measured terminal graph. This changes the calibration basis and approximates the last store with event completion. The original convergence statistic is target time divided by predicted time. Hardware counters, marked instruction tests, native events and trace predictions have different meanings.

## Diagnostic controls

Pass the same arm names to `native/build.sh` after its output directory and `native/measure.py --arms`. Use new destinations. Poison and check outputs before and after timing. Run `--unaligned` with `consumer one_panel` for the two-byte Q offset. Use the [independent microbenchmarks](probes/README.md) to check issue, staging and service assumptions.

| Arm | Experiment |
| --- | --- |
| `consumer`, `trace` | Persistent runtime mapping and both head passes with and without row timestamps. |
| `pass`, `prerow`, `pretile`, `prelocal`, `premapped` | Supply checked slots at launch. Change the work per CTA from a single head pass through two passes, eight rows and a resident tile sequence. Only the last arm retains the wave collective. |
| `row`, `tile`, `local` | Repeat with runtime mapping. The local control allows each resident CTA to advance independently. |
| `one_panel`, `serial` | Remove one panel or retain both allocations while waiting for each preceding release. |
| `early_cap`, `uniform` | Restore the pre-loop register cap or remove role changes. Compare SASS, PTXAS and paired events on identical inputs. |
| `late_one`, `late_two` | Delay the eighth math warp at each final release. Check a shared canary after the real free barrier. |
| `schedule` | Carry the previous tile pointer through a 26-wave schedule and stage descriptors. A local row check takes the place of simulated admission. |

These controls isolate software costs. Only the normal two-panel, runtime-mapped, synchronized path supplies the main estimate. For marked instruction replay follow the [attention image and tail procedure](../../../../tools/flashgpu-sim/andante-sm120/attention/README.md). Check the PTX and SASS separately for local spills and tensor instructions.
