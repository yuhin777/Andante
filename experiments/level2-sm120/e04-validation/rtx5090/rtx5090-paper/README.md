# RTX 5090 paper GEMMs

## Reproduction

The Zenodo ZIP has MD5 `41900aa0018aea795150406ed977dd2c`. Extract the three directories under `MICRO2026_AE/datasets/e3_gemm/tracking/test_tma_gemm/` and enable execution of each original launcher. Check the selected files against the ZIP member sizes and CRC32 and the input SHA-256 manifest. The hardware table is `datasets/e3_gemm/ncu-rep/summary.csv`, SHA-256 `735d7038f8143c61c8d4bf5cc233598f131fa08f6ae89d3220818f0bbd722246`. [Official archive](https://zenodo.org/records/21537301) · [Input identities](inputs.csv) · [Runtime and preset identities](builds.csv)

Run the captured executable from a new simulator process on a CPU host with a complete CUDA 13.2 toolkit, including `nvdisasm`. For the current model use the [publication build](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime) and set `sim="$BUILD/simulator"`, `preset="$BUILD/paper-e3"`. For historical controls use the paper or public upstream's own `configs/SM120_RTX5090`. Copy its complete preset, dereferencing symlinks, and set only its single `-gpgpu_clock_domains` line to `2580:2580:2580:14001`. Compare historical identities against the E3 entries in the identity table.

```bash
bash experiments/level2-sm120/e04-validation/rtx5090/rtx5090-paper/replay.sh "$sim" "$preset" "$inputs/m3072_n16_k1024" "$out/upstream-m3072_n16_k1024"
```

For the publication runtime use the [five-case verifier and scorer](../rtx5090-joint/release-forward.md#five-paper-regressions). For the historical matrix, pass all three shapes for every runtime/configuration identity in `builds.csv` to `summarize.py --out OUTPUT_CSV` to collect cycle counts and wall times. Run `extract-native.py` on the native trace directory to extract activity durations.
