# RTX 5090 clock-domain control

## Sample loaded clocks

From a fresh run directory on the native RTX 5090 host, build the probe with CUDA 13.2 and run the selector with board clocks unlocked. It selects the most frequent SM and memory clock pair sampled from two seconds after probe start up to, but excluding, six seconds. It writes the raw queries to `samples.csv` and the probe output to `probe.log`. Set `V` to the absolute path of the repository's `experiments/level2-sm120/e04-validation/rtx5090` directory.

```bash
/usr/local/cuda-13.2/bin/nvcc -arch=sm_120 -O3 "$V/rtx5090-clock/clock-probe.cu" -o clock-probe
python3 "$V/rtx5090-clock/sample.py" > clock-selection.txt
```

Use the `sparse-5090` preset from the [publication runtime build](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime) and run the same prefix and K64 executables. [Attention harness](../rtx5090-attention/) · [K64 controls](../rtx5090-k64/)
