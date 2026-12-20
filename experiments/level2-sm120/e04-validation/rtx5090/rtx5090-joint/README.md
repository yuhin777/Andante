# Joint RTX 5090 validation

The E3 and E5 labels below identify external FlashGPU-Sim workloads. E4 refers to the historical calibration archive. See the [Andante ID map](../../../../archive-ids.md).

Use one simulator binary and one set of architecture parameters for all launches. Choose the clock tuple from the hardware measurement protocol before scoring. The paper metric is the original whole-process cycle count. Andante's metric is elapsed kernel cycles divided by the selected core frequency. Each result has its own acceptance gate. The [publication runtime protocol](release-forward.md) specifies the model, inputs and numerical criteria. The commands below reproduce the historical integrated simulator control.

Run commands from the Andante checkout on Linux with the CUDA toolkit used for the executable. Use fresh output directories under the main checkout's `experiments/level2-sm120/e04-validation/results/<run-id>/`. Set `V=$PWD/experiments/level2-sm120/e04-validation/rtx5090`, `J=$V/rtx5090-joint`, `SHARED=$V/sparse`, and `OUT` to an absolute results directory. Preserve each resolved library, companion file, complete configuration, launcher, device image, input manifest, output check, timer and simulator wall time. [Simulator build](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime) · [Published FlashGPU-Sim archive](https://zenodo.org/records/21537301)

## Paper regressions and cycle boundaries

Set `HISTORICAL` to a separate checkout of Andante at `34be0b5854ea9bbf6e7a96da67d9b93f0d2f6ef3`. Use its integrated simulator with the RTX 5090 preset included in this checkout for the comparisons below. The paper archive supplies the simulator release, E3 GEMM and E5 prefill captures and the original NCU references. The public simulator pin is `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`. Use the [E3 capture instructions](../rtx5090-paper/) and [E5 single-launch driver](../rtx5090-calibration/table8-replay.sh). Stage the integrated runtime's complete preset for the two published clock conditions. Give each earlier runtime its own preset and the same clocks as its counterpart.

```bash
python3 "$J/stage-control.py" "$PWD/tools/flashgpu-sim/rtx5090" "$OUT/e3" --control starting-model --clocks 2580:2580:2580:14001
python3 "$J/stage-control.py" "$PWD/tools/flashgpu-sim/rtx5090" "$OUT/e5" --control starting-model --clocks 1800:1800:1800:14001
bash "$V/rtx5090-paper/replay.sh" "$SIM" "$OUT/e3" "$GEMM/m3072_n16_k1024" "$OUT/gemm3072"
bash "$V/rtx5090-calibration/table8-replay.sh" "$SIM" "$OUT/e5" "$PREFILL" rmsnorm "$OUT/prefill-rms"
```

To observe startup, execution and drain, compile the completion observer against **each** runtime's actual sources with its layout flags. Set the preload only on the replay command. Read its `first_issue` and `retired` counters and the existing `gpu_tot_sim_cycle` from the same log. Compute startup as first issue, active cycles as retirement minus first issue, and drain as total minus retirement. Check the observed total and all original FP16 outputs against the original run. For instruction counts, run `attribution-instructions.py ARTIFACT_GEMM_RUN PUBLIC_GEMM_RUN` on the replay directories containing both `gpgpu_inst_stats.txt` and the extracted PTX.

```bash
g++ -std=c++17 -O2 -shared -fPIC -DFLASH_GPGPU_SIM -DFLASH_GPGPU_SIM_OMP \
    -I"$SIM/src" -I"$CUDA_INSTALL_PATH/include" "$J/kernel-boundaries.cc" -ldl -o "$OUT/observer.so"
LD_PRELOAD="$OUT/observer.so" bash "$V/rtx5090-paper/replay.sh" "$SIM" "$OUT/e3" \
    "$GEMM/m3072_n16_k1024" "$OUT/observed-gemm"
```

Set `REFERENCE_ARCHIVE` to the local E4 reference bundle described in the [paper comparison procedure](release-forward.md#five-paper-regressions). Extract its reference tables to score a new five-row CSV with columns `case,total_cycles` after validating its geometry, inputs, complete config, runtime and numerical output. The scorer compares the two absolute distances to the same decimal reference before rounding. Exit status 1 reports a failed scientific gate. `--reuse-start` uses the starting totals only when the full execution identities match.

```bash
mkdir -p "$OUT/baseline"
tar -xzf "${REFERENCE_ARCHIVE:?set the absolute reference bundle path}" -C "$OUT/baseline"
python3 "$J/score-paper.py" "$OUT/baseline/model/validation" --verified-totals "$OUT/totals.csv"
```

## Independent sparse pair and decode launch

Use the [prefix build and native profiling procedure](../rtx5090-holdout/). Build the fixture with the frozen compiler, allocator and native reference binary. Set `BUNDLE` to the portable simulator bundle, `APP` to the hashed native launcher and `REF` to the corresponding untimed launcher. Set `CPU_LIST` to the same eight available CPUs for both prefix simulations.

```bash
H="$V/rtx5090-holdout"
D="$OUT/sparse"
mkdir "$D"
python3 "$H/generate.py" "$REF" "$D/input" --seed 384619 --rows 83 86
fixture=ee8eefa60d4824ff1b868df9a37f5788da12b16fbb08eef14313f3b42d29153f
cfg=24f61b8273942066c6a5a99fb7ea0111b65a196b7a786d05683a338ac2980c51
bash "$PWD/tools/flashgpu-sim/rtx5090/stage.sh" matpool "$D/board"
for rows in 83 86; do
    bash "$H/simulate.sh" "$BUNDLE" "$D/input" "$D/board/gpgpusim.config" "$cfg" \
        "$rows" "${CPU_LIST:?set an eight-CPU affinity list}" 8 "$D/q$rows" "$fixture"
    mkdir -p "$D/reference/q$rows"
    cp "$D/input/ref-q$rows/lse.bin" "$D/reference/q$rows/"
done
python3 "$H/check.py" "$D" "$cfg" --fixture "$D/input/manifest.json" --bf16-reference "$D/input" > "$D/predictions.csv"
sha256sum "$D/predictions.csv" > "$D/predictions.sha256"
python3 "$SHARED/measure-prefix.py" "$APP" "$D/input" "$D/native" 83 86 --nsys "$NSYS" \
    --expected-app-sha256 ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a
python3 "$H/check.py" "$D" "$cfg" --fixture "$D/input/manifest.json" --bf16-reference "$D/input" --native
```

For the independent paper case, extract the members named in [the decode capture manifest](decode-inputs.json) from the official ZIP into `$OUT/decode/archive`. Preserve the member paths and copy the manifest to `$OUT/decode/archive-manifest.json`. Set `DECODE` to the resulting `test_llama3_decode_layer_full_tiled/b256_hq32_hkv8_q1_kv128_d128_h4096_i14336_mt64_nt128` directory. Make its launch-5 executable runnable. This checks the archived post-attention activation and golden output of E5 Decode. It shares RMSNorm arithmetic and the device image with E5 Prefill input RMSNorm.

```bash
bash "$J/non-sparse-replay.sh" "$PAPER_SIM" "$PAPER_PRESET" "$DECODE" "$OUT/decode/historical"
bash "$J/non-sparse-replay.sh" "$SIM" "$OUT/e5" "$DECODE" "$OUT/decode/candidate"
python3 "$J/non-sparse-score.py" "$OUT/decode" \
    7926b0a58042c94c2bfcbb125bb679d3aea42abba146ef9e05a8bc61f14ffc35 \
    c416ba88733e7f61b3c6e92568af36a0024fdd377e7adfd8b516c91357d425f0
```

## Single-mechanism controls

Stage each experimental preset independently from `tools/flashgpu-sim/rtx5090` with `stage-control.py`. Supply the same clock tuple as the paired starting replay. Each intervention uses one architecture rule for all inputs. For launch admission compare startup and active cycles in GEMM3072, prefill RMSNorm and seed-713 one-query attention. For fixed DRAM delay compare memory latency and scoreboard stalls in RMSNorm, GEMM3072 and the one-warp serial K64 register chain. For TMA compare outstanding child requests, transferred sectors and wait behavior in GEMM3072, RMSNorm and one-query attention. Cap each new short simulation at 600 wall seconds.

The fixed-work TMA probe compares one warp's 32 KiB copy as 8, 16 and 32 KiB transactions. Compile with CUDA 12.8, run `native` on the board and `sim 8192`, `sim 16384` and `sim 32768` in separate simulator processes. Repeat for the tensor-map build with `-DTMA_PROBE_TENSOR_MAP -L"$CUDA_INSTALL_PATH/lib64/stubs" -lcuda`. Keep the same binary for native and simulated measurements within each arm. The [analysis script](tma-probe-summary.py) checks the launch order, outputs and child-credit counters. Add `--tensor-map` for the tensor-map arms.

```bash
nvcc -O3 -std=c++17 -lineinfo -gencode 'arch=compute_120,code=[compute_120,sm_120]' \
    --cudart shared "$J/tma-probe.cu" -o "$OUT/tma-probe"
```

The [release-forward procedure](release-forward.md) applies the experimental patch series to a separate copy of the published simulator. It includes the per-instruction native probes, the two per-patch paper sentinels, the unmodified production q1 launch and the five-case publication check. [K64 controls](../rtx5090-k64/)
