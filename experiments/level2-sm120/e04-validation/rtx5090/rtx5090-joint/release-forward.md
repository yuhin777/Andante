# Run the release-forward experiment

The E3 and E5 labels below identify external FlashGPU-Sim workloads. E4 refers to the historical calibration archive. See the [Andante ID map](../../../../archive-ids.md).

Build the publication runtime and all three clock profiles through the repository entry on Linux. Set `BUILD` to a new directory and use the toolchain listed in the build guide. [Build prerequisites and archive identity](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime) · [RTX 5090 workload and clock protocol](../rtx5090-calibration/protocol.md)

```bash
export BUILD="$PWD/flashgpu-release"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
export V="$PWD/experiments/level2-sm120/e04-validation/rtx5090" J="$PWD/experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint"
export SHARED="$V/sparse"
bash tools/flashgpu-sim/build.sh rtx5090 "$BUILD"
export SIM="$BUILD/simulator" E3="$BUILD/paper-e3" E5="$BUILD/paper-e5" BOARD="$BUILD/sparse-5090"
(cd "$SIM" && sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256")
```

The build checks the publisher's simulator bytes, applies the [functional](../../../../../tools/flashgpu-sim/rtx5090/release.series) and [timing](../../../../../tools/flashgpu-sim/rtx5090/timing.series) series in order, and records the resulting source and library identities. To run the functional-only model, select `release-forward` in place of `rtx5090`, verify just `runtime.sha256`, use `ec3f67c99f4956d350ea97ae5a2c84b947b7d4b710bc1150598246cbba06f18a` for the functional sparse preset below, and omit `--shared-word-service` from the scoring commands. For a per-instruction diagnosis, use a separate build for each prefix of the series and record the applied patches, source hash manifest and library hash alongside that round's controls. Use absolute paths for the replay inputs and set `OUT` to a new absolute run directory under the main checkout’s `experiments/level2-sm120/e04-validation/results/`.

## Functional gates

| Standalone source | What to check |
|---|---|
| [packed-conversion.cu](packed-conversion.cu) | Every E4M3 encoding in both byte positions, including signed zero and NaNs. |
| [pack-bf16.cu](pack-bf16.cu) | Both packed destination halves, ties, subnormals, overflow and NaNs. |
| [unsigned-hex.cu](unsigned-hex.cu) | Byte selectors and a 64-bit literal. Build again with `-DPLAIN_HEX` for the suffix-free control. |
| [widen-bf16.cu](widen-bf16.cu) and [narrow-bf16.cu](narrow-bf16.cu) | Verify each scalar direction in a different program, preserving raw bits when widening a BF16 NaN. |
| [barrier-state.cu](barrier-state.cu) and [barrier-phases.cu](barrier-phases.cu) | Compare named and discarded (`-DSINK_STATE`) arrival results with two phase-complete copies. The phase probe compares the relation between consecutive opaque tokens. The publication runtime supports the parity waits used by the production image. |
| [bulk-read-lanes.cu](bulk-read-lanes.cu) | Compare a single lane with full and sparse lane masks issuing independent linear 448-byte copies. Check request sectors, completions, barrier arrivals and the single-lane total with [check-bulk-lanes.py](check-bulk-lanes.py). |
| [satfinite-e4m3.cu](satfinite-e4m3.cu) | Verify saturating packed conversion, signed specials and every adjacent E4M3 midpoint. |
| [permute-fp8.cu](permute-fp8.cu) | Compare each intermediate word and final FP8 packing against a byte-select oracle on the production selectors. |
| [mma-e4m3.cu](mma-e4m3.cu) | Compare all 128 accumulator results of a dense K32 tile against an independent matrix product. |
| [bit-predicates.cu](bit-predicates.cu) | Build with `-DBIT_WIDTH=16`, `32` and `64`. Check EQ and NE when arithmetic carries beyond the declared operand width. |

Build each applicable device probe once with the native toolkit. Run the same binary first with the native CUDA runtime and then with the patched release runtime in a new directory containing its full preset. Confirm the resolved `libcudart` with `ldd`. The probes use asymmetric inputs, compute independent expected words, and exit with an error on a numerical discrepancy.

```bash
mkdir -p "$OUT"
nvcc -std=c++17 -O2 --cudart shared \
    -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
    "$J/packed-conversion.cu" -o "$OUT/packed-conversion"
```

For the TMA trace, export `FLASHGPU_TMA_TRACE_CSV="$PWD/tma.csv"` and `FLASHGPU_TMA_TRACE_MF=1` in each isolated run directory. Run `bulk-read-lanes single` on the preceding and patched runtimes and `bulk-read-lanes` on the patched runtime. Save each stdout as `simulation.log` beside the trace and verify all three directories with `python3 "$J/check-bulk-lanes.py" "$BEFORE_SINGLE" "$AFTER_SINGLE" "$AFTER_MULTI"`. Use a clean environment for the production run.

Run the original E3 GEMM3072 and E5 input RMSNorm in separate new processes for each patch. Each functional port must pass the full FP16 check and reproduce the released total. Evaluate experimental timing changes against the unrounded published hardware error for each kernel. Use the staged `E3` and `E5` directories above. `GEMM` and `PREFILL` point to the extracted original captures. [Captured GEMM inputs](../rtx5090-paper/) · [Per-launch prefill replay](../rtx5090-calibration/table8-replay.sh)

```bash
bash "$V/rtx5090-paper/replay.sh" "$SIM" "$E3" "$GEMM/m3072_n16_k1024" "$OUT/gemm"
bash "$V/rtx5090-calibration/table8-replay.sh" "$SIM" "$E5" "$PREFILL" rmsnorm "$OUT/rmsnorm"
grep '^gpu_tot_sim_cycle = ' "$OUT/gemm/simulation.log"
grep '^gpu_tot_sim_cycle = ' "$OUT/rmsnorm/simulation.log"
```

Replay seed 713 with the original SM120a attention binary, capture and explicit query count 1, which selects the original 1,024-row allocation layout and launches two CTAs. Use the release's own three preset files in the working directory, overriding only the clock domains to `2895:2895:2317:13801`. Build the [completion observer](kernel-boundaries.cc) against that exact simulator tree and its OpenMP flags using the [observer command](README.md#paper-regressions-and-cycle-boundaries). Set `APP` to the immutable simulator launcher, `CAP` to the capture and `NATIVE` to the original seed-713 native results directory containing `blocks.jsonl` and `block-01-q1/`. Verify the binaries, inputs and device image against the [capture instructions](../rtx5090-attention/).

```bash
echo "9f0645345221aa8f71b75d9ce53c498773d0d99f7465fc47e8f6f78762f4a7cb  $APP" | sha256sum -c - || exit 1
echo "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc  $CAP/manifest.json" | sha256sum -c - || exit 1
mkdir -p "$OUT/q1"
cp "$BOARD"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$OUT/q1/"
cd "$OUT/q1"
echo '6d2b031155b12c126417f3cc0fe097a320da2661a7f3e55b778e10ee9914e5e8  gpgpusim.config' | sha256sum -c -
sha256sum "$APP" "$CAP/manifest.json" *.config *.icnt *.rules
(
    cd "$SIM" || exit 1
    source setup_environment || exit 1
    sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256" || exit 1
    cd "$OUT/q1" || exit 1
    ldd "$APP" > runtime.txt
    resolved=$(awk '$1 == "libcudart.so.13" {print $3}' runtime.txt)
    [[ "$(realpath "$resolved")" == "$(realpath "$SIM/lib/$GPGPUSIM_CONFIG/libcudart.so")" ]] || exit 1
    LD_PRELOAD="$OUT/observer.so" OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=true \
        timeout -k 3 597 "$APP" "$CAP" 1 > simulation.log 2>&1
) || exit 1
python3 "$J/score-release-q1.py" --shared-word-service "$PWD" "$NATIVE/block-01-q1/bf16.bin" \
    "$NATIVE/block-01-q1/lse.bin" > score.json || exit 1
python3 - "$NATIVE/blocks.jsonl" score.json <<'PYCODE'
import json
from pathlib import Path
from statistics import median
import sys

blocks = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
q1 = [r for r in blocks if r["rows"] == 1]
score = json.loads(Path(sys.argv[2]).read_text())
assert score["numerics_pass"] and score["launcher_pass"]
assert sorted(r["block"] for r in q1) == list(range(1, 22))
assert all(len(r["ns"]) == 21 and min(r["ns"]) > 0 for r in q1)
assert all(r["bf16"] == score["native_bf16_sha256"] and
           r["lse"] == score["native_lse_sha256"] for r in q1)
hardware_us = median(median(r["ns"]) for r in q1) / 1000
error_pct = 100 * (score["active_us"] / hardware_us - 1)
print("hardware_us", hardware_us, "active_us", score["active_us"], "error_pct", error_pct)
sys.exit(0 if abs(error_pct) <= 10 else 1)
PYCODE
```

Use the first numerically correct run for timing. The two time points are the first CTA issue and kernel retirement in that same process. Compare the active interval in microseconds against seed 713's original native kernel activities. The paper controls retain their official full-process counter, including launch and drain.

## Five paper regressions

Once both q1 numerical gates pass, run each of the three registered E3 GEMMs and each of the two registered E5 prefill kernels in a new process with the same release-forward runtime. Name the output directories `m1760_n16_k1760`, `m3072_n16_k1024`, `m2048_n128_k2048`, `gqa` and `rmsnorm` under `PAPER_RUNS`. Export `LD_PRELOAD="$OUT/observer.so"` for these five driver invocations so each process records first issue and retirement alongside its official total. Compare candidate inputs, configurations and output identities before scoring the totals.

Set `REFERENCE_ARCHIVE` to the absolute path of the E4 reference bundle in the main checkout's local results directory. The scorer expects the bundle to preserve the original `model/validation/` member paths. The official release ZIP supplies the unmodified simulator, captured inputs and published NCU reference tables. To collect new comparison runs, replay its E3 GEMMs and E5 prefill launches on the selected runtimes using the paper clocks, keep the identity manifests and complete logs, and generate the tables with the GEMM and prefill summarizers. The command below compares against the exact archived runs, including their library hashes. [Official artifact](https://zenodo.org/records/21537301) · [GEMM replay](../rtx5090-paper/) · [Prefill replay](../rtx5090-calibration/)

```bash
RUNTIME_SHA=$(awk '{print $1}' "$BUILD/runtime.sha256")
mkdir -p "$OUT/baseline" "$OUT/release-e3"
tar -xzf "${REFERENCE_ARCHIVE:?set the absolute reference bundle path}" -C "$OUT/baseline"
BASE="$OUT/baseline/model/validation"
tar -xzf "$BASE/rtx5090-paper/simulation-evidence.tar.gz" -C "$OUT/release-e3"
tar -xzf "$BASE/rtx5090-calibration/table8-evidence.tar.gz" -C "$OUT"
python3 "$J/verify-release-paper.py" "$PAPER_RUNS" "$OUT/release-e3" \
    "$OUT/table8-evidence" "$RUNTIME_SHA" --shared-word-service --require-observer > "$OUT/verified-totals.csv" || exit 1
python3 "$J/score-paper.py" "$BASE" --verified-totals "$OUT/verified-totals.csv"
```

Save the per-case scores, process exits, wall times and numerical checks with the local run record.

## Seed-713 wave boundary

After freezing the q1 runtime and checking all five paper cases, retain the same executable, observer, release preset and full 1,024-query allocation layout. Run 85 and 86 in fresh processes with explicit query counts. These launch 170 and 172 CTAs. Set `CPU_LIST` to the same eight assigned CPUs for both. The per-case budget is 2,100 wall seconds. The original full capture or its byte-verified 86-row prefix supplies the same uploads and device allocation sizes. [Launcher allocation code](../sparse/attention_row.cu) · [Capture and native reference procedure](../rtx5090-attention/)

For a native simulator build, source its environment and confirm with `ldd` that `APP` resolves the library that passed q1. For a [portable replay](../rtx5090-holdout/), use its loader, toolkit and launcher-identity shim. Copy the verified native K64 schedule helper next to the actual library file. Put the frozen release library ahead of the portable bundle libraries in the loader's library path and preload the release-built observer alongside the shim. Inspect the loader's `--list` output and hash the resolved library before launching.

```bash
pair_status=0
for rows in 85 86; do
    run="$OUT/q$rows"
    mkdir "$run" || exit 1
    cp "$OUT/q1"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$run/"
    if (
        cd "$SIM" || exit 1
        source setup_environment || exit 1
        sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256" || exit 1
        cd "$run" || exit 1
        ldd "$APP" > runtime.txt
        resolved=$(awk '$1 == "libcudart.so.13" {print $3}' runtime.txt)
        [[ "$(realpath "$resolved")" == "$(realpath "$SIM/lib/$GPGPUSIM_CONFIG/libcudart.so")" ]] || exit 1
        export OMP_NUM_THREADS=8 OMP_PLACES=threads OMP_PROC_BIND=true
        /usr/bin/time -f %e -o wall.txt timeout -k 3 2097 taskset -c "$CPU_LIST" \
            env LD_PRELOAD="$OUT/observer.so" "$APP" "$CAP" "$rows" > simulation.log 2>&1 &&
        python3 "$J/score-release-q1.py" --shared-word-service . "$NATIVE/block-01-q$rows/bf16.bin" \
            "$NATIVE/block-01-q$rows/lse.bin" --queries "$rows" > score.json
    ); then rc=0; else rc=$?; pair_status=1; fi
    echo "$rc" > "$run/gate.exit"
done
if (( pair_status != 0 )); then exit 1; fi
python3 - "$OUT" <<'PY'
import csv
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
with (out / "release-predictions.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(("rows", "sim_us"))
    for rows in (1, 85, 86):
        score = json.loads((out / f"q{rows}/score.json").read_text())
        assert score["numerics_pass"] and score["launcher_pass"]
        writer.writerow((rows, score["active_us"]))
PY
python3 "$V/score-prefix.py" "$OUT/release-predictions.csv" "$NATIVE/blocks.jsonl" \
    --absolute-limit-pct 10 --pair 85 86 --check-replays "$OUT" --require-pass
```

A deadlock or timeout before retirement leaves the activity interval and output checks unavailable. Preserve the process exit, last CTA progress and memory-transfer counters. A paired ratio requires both kernels to retire and pass the numerical checks.

## Joint controls on the frozen build

Use the same `SIM`, observer and complete staged profiles for each case. For E5 Decode, extract the [registered launch-5 archive members](decode-inputs.json) and stage the historical replay as described in the [Decode capture instructions](README.md#independent-sparse-pair-and-decode-launch). Set `DECODE` to the extracted launch-5 capture and store its historical replay in `$OUT/decode/historical`. Run the candidate in a fresh directory. The release scorer checks the released opcode guide, reports the observed interval, and compares the official integer total with the unrounded hardware reference.

```bash
LD_PRELOAD="$OUT/observer.so" bash "$J/non-sparse-replay.sh" "$SIM" "$E5" "$DECODE" "$OUT/decode/candidate"
python3 "$J/non-sparse-score.py" "$OUT/decode" \
    "$(awk '{print $1}' "$BUILD/runtime.sha256")" "$(sha256sum "$E5/gpgpusim.config" | cut -d' ' -f1)" \
    --candidate-profile release
```

For seed 92741 use 84/86 queries, for seed 384619 use 83/86, and for the independently registered seed 642807 use 84/86. The [generator and native environment](../rtx5090-holdout/) produce the input manifest, tensors and untimed native references at both requested prefixes. For each seed, set `CAP` to a new directory, and use its `SEED`, `LOW`, the untimed native executable `REF` as in the [fixture build commands](README.md#independent-sparse-pair-and-decode-launch).

```bash
python3 "$V/rtx5090-holdout/generate.py" "$REF" "$CAP" --seed "$SEED" --rows "$LOW" 86
```

Repeat the wave commands with the applicable pair and a fresh results directory. The launcher uses full 1,024-row device capacities. For each retired prefix use the registered manifest and its native arrays for scoring.

```bash
python3 "$J/score-release-q1.py" --shared-word-service "$run" "$CAP/ref-q$rows/bf16.bin" \
    "$CAP/ref-q$rows/lse.bin" --queries "$rows" --manifest "$CAP/manifest.json" > "$run/score.json" || exit 1
```

For a blind comparison, use a new absolute `PAIR_OUT` containing `q$LOW` and `q86` from the two completed simulations. Save both unrounded predictions and seal their evidence before native collection. Set `NATIVE_APP` to the frozen native timing executable, `NSYS` to the Nsight Systems CLI and `NATIVE_PYTHON` to a Python 3.11 or later interpreter. The command below checks the registered native executable hash. [Holdout profiling procedure](../rtx5090-holdout/)

```bash
cd "$PAIR_OUT" || exit 1
python3 - "$LOW" <<'PYCODE' > predictions.csv || exit 1
import csv, json, sys
from pathlib import Path
writer = csv.writer(sys.stdout)
writer.writerow(("rows", "sim_us"))
for rows in (int(sys.argv[1]), 86):
    score = json.loads(Path(f"q{rows}/score.json").read_text())
    assert score["numerics_pass"] and score["launcher_pass"] and score["ctas"] == 2 * rows
    writer.writerow((rows, score["active_us"]))
PYCODE
sha256sum predictions.csv "q$LOW"/{score.json,bf16.bin,lse.bin,simulation.log} \
    q86/{score.json,bf16.bin,lse.bin,simulation.log} "$CAP/manifest.json" "$OUT/observer.so" \
    "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256" "$BOARD"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} \
    > predictions.sha256 || exit 1
date -u +%FT%TZ > predictions-sealed.utc
(cd "$SIM" && sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256") || exit 1
"${NATIVE_PYTHON:-python3.11}" "$SHARED/measure-prefix.py" "$NATIVE_APP" "$CAP" "$PAIR_OUT/native" "$LOW" 86 \
    --nsys "$NSYS" --expected-app-sha256 ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a || exit 1
sha256sum -c predictions.sha256 || exit 1
python3 "$V/score-prefix.py" predictions.csv native/blocks.jsonl --absolute-limit-pct 10 \
    --pair "$LOW" 86 --check-replays "$PAIR_OUT" --require-pass
```

For MXFP4, build the shared service probe and compare all four 192-minus-64 MMA slopes using the [registered K64 control](../rtx5090-k64/). Set `PRESET="$BOARD"` and `SIM="$BUILD/simulator"` for simulation. Build [the nonuniform fragment check](mxf4-fragments.cu) with the device flags above and run the same binary on native hardware and on this release. For the signed transaction balance, use [the one-thread control and first-divergence debugger](barrier-credit.md). Load the debugger interposer only for diagnostics.
