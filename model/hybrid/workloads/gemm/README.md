# GEMM Workload Validation

This directory contains the GEMM workload evaluator and validation infrastructure for the unified performance model.

## Overview

The GEMM workload evaluator predicts matrix multiplication (GEMM) performance on NVIDIA GPUs using a DAG-based simulation approach. The validation framework compares these predictions against real hardware measurements to assess model accuracy.

## Files

- **`__init__.py`**: Core GEMM workload evaluator (DAG simulation)
- **`benchmark_gemm.py`**: GPU benchmark driver (requires CuPy + RTX 5090)
- **`validate_predictions.py`**: Prediction validation and comparison script
- **`test_validate_predictions.py`**: Unit tests for validation logic
- **`calibration_synthetic.json`**: Baseline synthetic calibration parameters

## Validation Workflow

### Step 1: Run GPU Benchmarks

The benchmark driver measures real GEMM execution latency on RTX 5090 hardware.

**Prerequisites:**
- Access to RTX 5090 GPU
- CuPy installed: `pip install cupy-cuda12x`

**Check dependencies:**
```bash
python benchmark_gemm.py --check
```

**Run benchmarks:**
```bash
# Small problem sizes (quick test)
python benchmark_gemm.py \
    --size small \
    --precision tf32 fp16 \
    --output measurements_small.json

# Full validation suite
python benchmark_gemm.py \
    --size all \
    --precision tf32 fp16 \
    --output measurements_full.json
```

**Problem size suites:**
- `tiny`: 2 problems (64×64×64, 128×128×128) - for quick smoke tests
- `small`: 2 problems (128×256×64, 256×256×128) - basic validation
- `medium`: 2 problems (1024×1024×512, 2048×4096×1024)
- `large`: 2 problems (4096×4096×4096, 8192×8192×2048)
- `batched`: 2 problems with batch > 1
- `all`: All of the above (10 total problem configurations)

**Measurement protocol:**
- Warmup runs: 3
- Timing runs: 10 (median reported)
- Metrics: latency (μs), throughput (TFLOP/s), bandwidth (GB/s)

### Step 2: Run Framework Predictions

The validation script loads benchmark measurements, runs framework predictions for the same problems, and compares results.

**Run validation:**
```bash
python validate_predictions.py \
    --measurements measurements_full.json \
    --calibration calibration_synthetic.json \
    --hardware rtx5090 \
    --output validation_results.json \
    --markdown validation_report.md
```

**Outputs:**
- `validation_results.json`: Full validation data (measurements, predictions, comparisons)
- `validation_report.md`: Human-readable summary table

### Step 3: Interpret Results

The validation report includes:
- **Summary statistics**: Mean/max/min error, pass rate
- **Detailed table**: Per-problem comparison sorted by error
- **Pass/fail**: Mean absolute error < 10% threshold

**Example report snippet:**
```markdown
## Summary Statistics

- **Total problems**: 10
- **Mean absolute error**: 7.35%
- **Max absolute error**: 12.80%
- **Within 10% error**: 8 (80.0%)
- **Within 20% error**: 10 (100.0%)

✅ **PASS**: Mean error < 10%

## Detailed Results

| Problem ID | Measured (μs) | Predicted (μs) | Error (%) | TFLOP/s |
|------------|---------------|----------------|-----------|---------|
| m2048_n4096_k1024_tf32 | 1234.5 | 1321.8 | +7.07 | 27.85 |
| ...
```

### Step 4: Calibration Refinement

If validation fails (mean error ≥ 10%), refine calibration parameters:

1. **Inspect per-problem errors** in the markdown report
2. **Identify patterns**:
   - High errors across all problems → adjust global parameters (MMA efficiency, launch cycles)
   - Errors vary by problem size → adjust memory model (bandwidth, latency)
   - Errors vary by precision → adjust per-precision MMA efficiency
3. **Update calibration** and re-run validation
4. **Iterate** until mean error < 10%

**Key calibration parameters** (see `calibration_synthetic.json`):
- `mma_efficiency`: Per-precision tensor core efficiency (0.0-1.0)
- `kernel_launch_cycles`: Kernel launch overhead
- `dram_read_gbs`, `dram_write_gbs`: Memory bandwidth
- `l2_bw_gbs`: L2 cache bandwidth
- `dram_latency_cycles`, `l2_latency_cycles`: Memory latency

## Unit Tests

Run validation logic tests (no GPU required):

```bash
pytest test_validate_predictions.py -v
```

Tests cover:
- Problem ID parsing
- Comparison logic
- Error calculation
- Report generation
- Edge cases (failed measurements, missing predictions)

## Integration with Experiment Framework

Store results in the standard experiment directory:

```bash
RESULTS_DIR=/Users/liuyuxuan/Grad/final/Andante-project/experiments/level2-sm120/unified-framework/results/round-03/gemm_validation

mkdir -p $RESULTS_DIR

# Run benchmarks on RTX 5090
python benchmark_gemm.py \
    --size all \
    --precision tf32 fp16 \
    --output $RESULTS_DIR/measurements.json

# Run validation
python validate_predictions.py \
    --measurements $RESULTS_DIR/measurements.json \
    --calibration calibration_synthetic.json \
    --hardware rtx5090 \
    --output $RESULTS_DIR/validation.json \
    --markdown $RESULTS_DIR/validation_report.md

# Review results
cat $RESULTS_DIR/validation_report.md
```

## Model Status

**Current level: L1** (Basic bring-up with synthetic calibration)
- Synthetic calibration parameters (not measured)
- Simple tile-based model
- No validation against hardware yet

**Target level: L2+** (Calibrated + validated with <10% error)
- Measured calibration from real workloads
- Validated against RTX 5090 hardware
- Mean absolute error < 10%

## Future Work

1. **Measure real calibration** from representative GEMM kernels
2. **Expand problem coverage** (more sizes, aspect ratios, precisions)
3. **Refine tiling model** (actual CUTLASS/cuBLAS tile sizes)
4. **Add advanced features**:
   - Tensor core pipelining
   - Shared memory bank conflicts
   - Register spilling
   - Multi-CTA scheduling
5. **Cross-validate** with other frameworks (cuBLAS profiling, Nsight Compute)

## References

- **Framework core**: `model/hybrid/core.py` (request/evaluate interface)
- **Hardware model**: `model/hybrid/hardware_model.py` (BoardConfig, occupancy)
- **Simulation**: `model/hybrid/sim.py` (execute_dag)
- **Services**: `model/hybrid/services.py` (calibration validation, MMA cycles)
