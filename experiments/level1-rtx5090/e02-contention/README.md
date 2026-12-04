# E2. Resource contention on the RTX 5090

E2 measures a production FlashInfer MXFP4 indexer and DSv4 sparse attention on independent CUDA streams, then places TopK or gather warps alongside BF16 MMA warps in the same CTA. The production experiment measures scheduling and contention across the GPU. The warp experiment guarantees placement on the same SM and measures the interval when both roles execute.

The [matrix driver](matrix.py) consumes each validated E1 input, including the shape-specific FlashInfer dispatch. Attention reads the physical slots computed before timing while the indexer independently recomputes winners. Measure isolated index, isolated attention and both launch orders, with 25 randomized repeats per mode. Report each branch span and time from common release until both finish. A separate Nsight Systems replay measures device overlap. Use the instrumented 128-query production case to record per-SM placement. Keep the same-CTA 1:1 and 1:2 stress cases fixed across the matrix.

## Reproduction

From this directory, activate a CUDA-enabled environment with the E1 dependencies and the pinned FlashInfer source tree and submodules. Set `FLASHINFER_ROOT` to that tree and `CUDA_HOME` to the CUDA 13.2 toolkit. The default run writes fresh output files under `results/`. [Shared fixture and independent oracles](../e01-full-batch/reference.py) · [Pinned FlashInfer source](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee)

```sh
export PATH="$CUDA_HOME/bin:$PATH"
bash build.sh "$FLASHINFER_ROOT"
bash run.sh
python analyze.py results
```

[Production launcher](production.cu) instantiates the two upstream kernels. The separate diagnostic build adds a thread-zero SM ID and timer scope to each CTA. [Warp kernels](stress.cu) use a fixed CTA footprint for all participant counts. [Measurement](measure.py) generates the inputs, schedules the isolated and concurrent replays, and checks results. [Analysis](analyze.py) derives the reported medians, percentile intervals, placement and E4 validation target.

To collect the stress counters with Nsight Compute, run `bash profile_stress.sh` after the timing run creates `results/run.json`. The script validates the compressed-cache and slot hashes against the primary timing run, exports the native report and writes a labeled table under `diagnostics/`. Set `NCU` to the profiler executable when it is outside `PATH`. In unprivileged containers where host driver policy blocks hardware performance counters (`ERR_NVGPUCTRPERM`), run `SKIP_NCU=1 bash profile_stress.sh` to record `diagnostics/ncu-status.txt` and exit cleanly; all CUDA-event branch spans, Nsight Systems (`nsys`) overlap traces, `%smid` placement checks, and `%globaltimer` / `clock64()` same-SM contention measurements run natively without `ncu`.

After the matrix finishes, run `bash export_matrix.sh DATA` from the Level 1 directory. In each paired trace the interval intersection of active index kernels and sparse MLA kernels measures device overlap. The portion where the two CTA shared-memory requests sum to more than 102,400 bytes must run on different SMs. The remaining interval gives no direct same-SM placement information. Check each branch span against the matching isolated measurement and use the later completion within the same replay for the paired interval.

## Completed runs

- [170-SM production overlap & same-CTA stress contention (`andante-e2-stress-5090-20261204T080546Z`)](results/andante-e2-stress-5090-20261204T080546Z.md)
- [24-shape prefill matrix overlap (`andante-level1-matrix-5090-20261204T083000Z`)](../results/andante-level1-matrix-5090-20261204T083000Z.md)
