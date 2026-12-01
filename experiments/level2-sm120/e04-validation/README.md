# E4. SM120 model validation against RTX 5080 measurements

Keep the calibration drivers, held-out cases, and validation reports here. Record the revision of the [shared model](../../../model/README.md) containing the simulator pin and calibrated SM120 configuration. Use [E3](../../level1-rtx5080/e03-microarchitecture/README.md) to fit parameters and the reserved E1/E2 cases to evaluate them.

Record instruction coverage and substitutions, reference index/output checks, and measured versus predicted cycles and slowdowns by shape. Identify the paths covered by E5.

## First sparse-path replay

The B1/128K/Q1024 cached-prefill case starts with 130,048 historical tokens. Each of the 1,024 new queries scores up to 32,768 compressed keys, selects 512 entries and attends to those entries and its 128-token local window. E4 starts from the actual E1 prepared operands. The timed interval begins with indexer row setup and ends with the final BF16 attention write. The E1 4.30032 ms full-operator time includes projection, compression and cache preparation.

The [held-out E1 launch trace](results/held-out-dispatch.json) records six kernels. The two resident scorer specializations both launch 84 CTAs of 384 threads. Every query in this shape belongs to the second class. The first score launch checks its class mask and returns. The active scorer produces IDs, Triton counts them and computes physical slots through the page tables, and the 2,048-CTA FlashInfer attention kernel reads both caches. The standalone harness keeps those data dependencies on the device.

1. Build the [frozen 84-SM model](../../../model/README.md) and check the [128-query predecessor](smoke/).
2. Reproduce the [5080 reference](native/README.md) for seeds 713 and 714. The native run saves packed inputs, exact integer references, BF16 output, both compiled Triton modules and a manifest of hashes.
3. Run the [sparse-path replay](replay/) against the same captures. The metadata diagnostic stops after the inactive score launch. The separate count/map diagnostic starts from saved native IDs. The full run computes the IDs it consumes.

For timing, compare first-pass simulator cycles divided by the preset core clock with a native run preceded by a 192 MiB L2 sweep. The sweep ends before timing begins. The record includes median CUDA-event time and a separate median Nsight interval from first kernel start to last kernel end, including intervening gaps. Those boundaries are especially important for the microsecond-scale diagnostics. The cache sweep approximates a fresh simulator cache. The baseline preset uses zero launch latency and was frozen before running either seed.

From this experiment directory, the following commands regenerate the evidence for a completed run. Set `run` to its simulator output directory. Use `mapping` or `full` to select the recorded interval.

```bash
python3 compare.py native/results/seed-713 "$run/simulation.log" mapping "$run/gpgpusim.config"
python3 executed_ptx.py "$run" > executed-opcodes.csv
```

The instruction audit joins positive per-source-line execution counts to the exact PTX source saved by the simulator. Each CSV identifies its module by SHA-256 and retains the opcode modifiers, including precision and synchronization forms. Counts use FlashGPU-Sim's PTX line statistic. The two standalone diagnostics produced identical per-opcode counts on both seeds. [Row setup and inactive score](results/metadata-opcodes.csv) · [Count and map](results/mapping-opcodes.csv)

[Validation results for the held-out sparse path](results/held-out-sparse.md)

The [matrix-load comparison](matrix-load/README.md) tests how the frozen model accounts for `ldmatrix.x4` by running the same microbenchmark on the RTX 5080 and on two simulator builds with matched per-SM work.
