# Sparse attention at the RTX 5090 wave boundary

## Reproduction

For the publication runtime use the [release replay and scoring commands](../rtx5090-joint/release-forward.md#seed-713-wave-boundary). The commands below reproduce the historical integrated-model control. Set `HISTORICAL` to a separate Andante checkout at `34be0b5854ea9bbf6e7a96da67d9b93f0d2f6ef3`. Build its integrated runtime with `bash "$HISTORICAL/model/build.sh" "$SIM"` and prepare the prefix executables from the fixture instructions. Use the same production attention object for both executables. Extract their embedded images with `cuobjdump -xelf all -xptx all` in separate empty directories and verify that each contains the attention object's native CUBIN and PTX by SHA-256. Verify the seed-713 capture using the pinned E4 `verify_capture.py`. Supply the complete KV pools and the first 86 or more rows of query data, reference outputs and per-row metadata. Both hosts must use identical prefix bytes. [Fixture and build commands](../sparse/)

Set `CAP` to the capture, `APPS` to the directory containing the verified executables and `BUILD` to an absolute run directory. From the checkout root in Bash on the simulator host, set `SIM` and `CUDA_INSTALL_PATH` to the simulator checkout and its CUDA toolkit.

```bash
v="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
export HISTORICAL
bash "$v/rtx5090-attention/simulate.sh" "$SIM" "$CAP" "$APPS/attention_sim" "$BUILD/simulation"
```

On the RTX 5090 host, use a shell with the native CUDA runtime and Python 3.11 or later. Set `NSYS` to the Nsight Systems CLI and use the registered timing executable.

```bash
v="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
python3 "$v/sparse/measure-prefix.py" "$APPS/attention_native" "$CAP" "$BUILD/native" \
    1 85 86 --nsys "$NSYS" --expected-app-sha256 ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a
```

Collect both output directories on one host. The following commands regenerate the per-case functional checks, durations and paired score from a live run.

```bash
v="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
python3 "$v/rtx5090-attention/predictions.py" "$BUILD/simulation" "$BUILD/native" --preset "$PWD/tools/flashgpu-sim/rtx5090" > "$BUILD/predictions.csv"
python3 "$v/score-prefix.py" "$BUILD/predictions.csv" "$BUILD/native/blocks.jsonl" --pair 85 86
```
