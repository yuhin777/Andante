# RTX 5090 MXFP4 K64 arithmetic

## Reproduction

Collect the native and simulated comparisons with the same probe executable. Record the native device UUID, driver, toolkit and clock policy, and the loaded simulator library hash. The probe uses the in-kernel SM clock. [Preset](../../../../../tools/flashgpu-sim/rtx5090/README.md) · [Simulator build](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime)

From the repository root on the RTX 5090 host, build the shared-runtime fatbinary and collect the native samples. Set `OUT` on each host to an absolute local run directory. Each command creates a fresh subdirectory.

```bash
bash experiments/level2-sm120/e04-validation/rtx5090/rtx5090-k64/run.sh build "$OUT/k64-image"
bash experiments/level2-sm120/e04-validation/rtx5090/rtx5090-k64/run.sh native "$OUT/k64-image/probe" "$OUT/k64-native"
```

Copy the exact `k64-image/probe` to the simulator host. From the repository root, set `BUILD` to the publication runtime build directory and `CUDA_INSTALL_PATH` to its toolkit.

```bash
export SIM="$BUILD/simulator" CUDA_INSTALL_PATH
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
export PRESET="$BUILD/sparse-5090"
bash experiments/level2-sm120/e04-validation/rtx5090/rtx5090-k64/run.sh sim "$OUT/k64-image/probe" "$OUT/k64-sim"
```

Compare the first hashes in both `runtime.sha256` files to verify the shared executable. The second hash identifies the runtime loaded on each host. Each sample row contains `K64 warps chains count sample span`. Whole-kernel rows contain `warps chains count cycles`.
