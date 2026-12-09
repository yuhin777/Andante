# GEMM hardware validation protocol

Frozen before any RTX 5090 measurement is collected. The metric, the scope
and the acceptance threshold below are fixed; a later round may not change
them to make a result pass.

## What is measured

Dense GEMM latency on one RTX 5090 through cuBLAS, timed with CUDA events.

- Precisions: TF32 (`CUBLAS_COMPUTE_32F_FAST_TF32`) and FP16
  (`CUDA_R_16F` with `CUBLAS_COMPUTE_32F`).
- Problem set: the `small`, `medium` and `large` suites in
  `benchmark_gemm.py`.
- Timing: 5 warmup runs, then the median of 20 timed runs.

## Scope

A point counts toward acceptance only when `K >= 512` and `M >= 1024` and
`N >= 1024`. Smaller points are reported in full but excluded, because kernel
launch overhead and wave quantization dominate them and the model is not
claimed to predict that regime.

## Metric and threshold

For every in-scope point, the relative error between the predicted and the
measured end-to-end latency:

```
abs(predicted_us - measured_us) / measured_us
```

Acceptance: every in-scope point is at or below 10%. One in-scope point above
10% fails the workload. The mean is reported alongside but is not the
acceptance metric.

## Rules

- This file is committed before the measurement run starts.
- After the run, the threshold, the scope and the metric stay as written
  here. Improving the model and re-measuring is allowed; editing this file to
  fit the data is not.
