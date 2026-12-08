# RTX 5090 attention holdout at 168 and 172 CTAs

## Reproduction

Build and verify the three prefix executables using the shared sparse harness. Set `APPS` to the resulting directory and `BUILD` to a separate absolute run directory. The untimed reference executable writes BF16 and LSE for each prefix. The generator requires RTX 5090, PyTorch 2.13.0+cu130, NumPy and Triton 3.7.1. Use CUDA toolkit 13.2 to build the prefix applications and extract the images. [Prefix build](../sparse/)

Run the generator in a new directory. It uses only the first 88 input positions for projection, 86 rows for selecting winners and 168 or 172 attention CTAs for its untimed references.

```bash
v="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
h="$v/rtx5090-holdout"
SHARED="$v/sparse" E1="$v/sparse/e1"
python "$h/generate.py" "$E1" "$APPS/attention_reference" "$BUILD/seed-92741"
echo "1525ea46e4ad7d1b5c319a2e9a68ad80ff228c6c704580cd3cd0e521e4e0eef6  $BUILD/seed-92741/manifest.json" | sha256sum -c -
```

For the historical integrated-model control, set `BUNDLE` to the portable simulator distribution with its manifests, loader, toolkit and launcher. For a source build use the [release runtime replay procedure](../rtx5090-joint/release-forward.md#joint-controls-on-the-frozen-build). The portable runner verifies the bundle and fixture, applies the same CPU affinity to both simulations, and enforces a 35-minute timeout per prefix. Run both simulations once. Set `BUILD` to an absolute work directory and `CPU_LIST` to eight CPUs available to both runs.

```bash
bash "$PWD/tools/flashgpu-sim/rtx5090/stage.sh" matpool "$BUILD/config"
config="$BUILD/config/gpgpusim.config"
sha=24f61b8273942066c6a5a99fb7ea0111b65a196b7a786d05683a338ac2980c51
for q in 84 86; do
    bash "$h/simulate.sh" "$BUNDLE" "$BUILD/seed-92741" "$config" "$sha" \
        "$q" "${CPU_LIST:?set an eight-CPU affinity list}" 8 "$BUILD/q$q"
    mkdir -p "$BUILD/reference/q$q"
    cp "$BUILD/seed-92741/ref-q$q/lse.bin" "$BUILD/reference/q$q/"
done
python3 "$h/check.py" "$BUILD" "$sha" --bf16-reference "$BUILD/seed-92741" > "$BUILD/predictions.csv"
sha256sum "$BUILD/predictions.csv" > "$BUILD/predictions.sha256"
```

Freeze both predictions before profiling. The native recorder checks the executable, CUDA runtime, graph order, grid dimensions, thread count, shared memory, L2 sweep and numerical result. Use the registered native executable and set `$NSYS` to the Nsight Systems CLI. The scorer reopens all 42 SQLite exports to check the raw activities and verifies each measured BF16 and LSE identity against the corresponding untimed reference.

```bash
python3 "$SHARED/measure-prefix.py" "$APPS/attention_native" "$BUILD/seed-92741" \
    "$BUILD/native" 84 86 --nsys "$NSYS" --expected-app-sha256 ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a
python3 "$h/check.py" "$BUILD" "$sha" --bf16-reference "$BUILD/seed-92741" --native
```
