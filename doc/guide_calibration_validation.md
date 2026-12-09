# Calibration and Validation Workflow Guide

This guide explains the calibration and validation workflow for the unified framework. Calibration cards provide hardware-specific efficiency parameters, while validation confirms prediction accuracy against real measurements.

## Overview

The unified framework separates concerns:
- **Hardware profiles** (`model/hybrid/hardware/*.json`): Physical architecture parameters (SM count, clocks, cache geometry, peak rates)
- **Calibration cards** (`*.json`): Measured efficiency factors and effective bandwidths (MMA efficiency, memory throughput, latency)
- **Validation**: Statistical comparison of predictions vs measurements

**Key principle:** Hardware profiles are static architecture specs. Calibration cards capture observed performance on that hardware.

## Calibration vs Validation Data

### Calibration Data (Training Set)

Calibration parameters are efficiency factors and effective performance metrics measured on representative workloads:

- **MMA efficiency:** Achieved vs peak FLOP/s for each precision
- **Memory bandwidth:** Effective GB/s for DRAM/L2 read, write, copy operations
- **Latency:** Observed round-trip latency in core cycles
- **Launch overhead:** Kernel, graph, and cooperative launch cycles

**Purpose:** Tune framework predictions to match hardware behavior.

**Collection strategy:**
- Use synthetic microbenchmarks for bandwidth and latency
- Use representative workload samples for MMA efficiency
- Target median behavior, not best case

### Validation Data (Test Set)

Validation measurements are end-to-end latency for complete workload problems:

- **Input:** Problem specification (dimensions, precision, etc.)
- **Measurement:** Median latency over multiple runs (3 warmup + 10 timing)
- **Comparison:** Predicted vs measured latency, calculate error percentage

**Purpose:** Verify framework prediction accuracy on unseen problems.

**Pass criteria:** Mean error < 10% across validation set

**Important:** Do not use the same data for both calibration and validation. Calibration sets framework parameters; validation confirms generalization.

## Calibration Card Schema

Calibration cards are JSON files with schema `andante.calibration.v1`.

### Required Parameters

```json
{
  "schema": "andante.calibration.v1",
  "description": "Human-readable description",
  "hardware": "rtx5090",
  "calibrated_core_mhz": 2895,
  
  "kernel_launch_cycles": 15000,
  "graph_launch_cycles": 5000,
  "cooperative_launch_cycles": 20000,
  
  "dram_read_gbs": 800,
  "dram_write_gbs": 800,
  "dram_copy_gbs": 900,
  "dram_gather_gbs": 400,
  "dram_latency_cycles": 300,
  
  "l2_bw_gbs": 2000,
  "l2_gather_gbs": 1000,
  "l2_latency_cycles": 100,
  
  "sfu_cycles_per_op": 8,
  "alu_cycles_per_op": 1,
  
  "mma_efficiency": {
    "bf16_k16": 0.85,
    "fp16_k16": 0.85,
    "fp8_k32": 0.80,
    "int8_k32": 0.80,
    "int4_k64": 0.75
  }
}
```

### Parameter Descriptions

**Launch overheads (in core cycles):**
- `kernel_launch_cycles`: Single kernel launch overhead
- `graph_launch_cycles`: CUDA graph node launch overhead
- `cooperative_launch_cycles`: Cooperative kernel launch overhead

**DRAM bandwidth (GB/s):**
- `dram_read_gbs`: Sustained DRAM read bandwidth
- `dram_write_gbs`: Sustained DRAM write bandwidth
- `dram_copy_gbs`: Bidirectional copy bandwidth (read + write in same kernel)
- `dram_gather_gbs`: Random access (gather) bandwidth from DRAM
- `dram_latency_cycles`: Round-trip latency to DRAM in core cycles

**L2 cache bandwidth (GB/s) and latency:**
- `l2_bw_gbs`: Sustained L2 cache bandwidth
- `l2_gather_gbs`: Random access (gather) bandwidth from L2
- `l2_latency_cycles`: Round-trip latency to L2 in core cycles

**Compute unit cycles:**
- `sfu_cycles_per_op`: Cycles per special function unit operation (transcendentals)
- `alu_cycles_per_op`: Cycles per FP32 ALU operation

**MMA efficiency (mapping from precision key to efficiency factor 0.0-1.0):**
- Efficiency = observed_flops / peak_flops for each tensor core precision
- Keys must match hardware profile `tensor_rates` keys
- Typical ranges: 0.75-0.90 for dense GEMM, lower for irregular workloads

**Calibrated core clock (MHz):**
- `calibrated_core_mhz`: Measured effective core clock (may differ from nominal due to boost/throttle)

### Optional Parameters

```json
{
  "notes": [
    "Free-form notes array",
    "Document measurement conditions, known limitations, etc."
  ]
}
```

### Forbidden Keys

The framework rejects calibration cards containing target leakage keys:
- `target_ms`, `measured_ms`, `holdout_ms`, `oracle_ms`

These keys would leak validation targets into calibration, breaking the train/test separation.

## Collecting Hardware Measurements

### Standard Benchmark Protocol

For reproducible measurements, use this protocol:

1. **Warmup:** 3 runs to prime caches and reach stable clock
2. **Timing:** 10 runs with CUDA events for microsecond precision
3. **Statistic:** Use median (not mean) to reject outliers

**Example implementation (from GEMM benchmark):**

```python
import cupy as cp
from statistics import median

WARMUP_RUNS = 3
TIMING_RUNS = 10

def benchmark_kernel(A, B):
    # Warmup runs
    for _ in range(WARMUP_RUNS):
        C = cp.matmul(A, B)
        cp.cuda.Stream.null.synchronize()
    
    # Timing runs
    timings_us = []
    for _ in range(TIMING_RUNS):
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        
        start.record()
        C = cp.matmul(A, B)
        end.record()
        end.synchronize()
        
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        timings_us.append(elapsed_ms * 1000.0)  # Convert to μs
    
    # Return median latency
    return median(timings_us)
```

**Key points:**
- Use CUDA events (`Event.record()`, `get_elapsed_time()`) for accurate GPU timing
- Synchronize after warmup to ensure completion
- Record all timing runs and calculate median after
- Convert to microseconds for consistency with framework predictions

### Bandwidth Microbenchmarks

**Sequential read (DRAM):**
```python
# Large buffer to exceed L2 capacity
size_bytes = 200 * 1024 * 1024  # 200 MB
src = cp.zeros(size_bytes // 4, dtype=cp.float32)
dst = cp.zeros(1, dtype=cp.float32)

latency_us = benchmark_copy_kernel(src, dst)  # dst = reduce_sum(src)
bandwidth_gbs = size_bytes / (latency_us * 1e3)
```

**Sequential write (DRAM):**
```python
dst = cp.zeros(size_bytes // 4, dtype=cp.float32)
latency_us = benchmark_fill_kernel(dst, value=1.0)
bandwidth_gbs = size_bytes / (latency_us * 1e3)
```

**Copy bandwidth:**
```python
src = cp.random.randn(size_bytes // 4, dtype=cp.float32)
dst = cp.zeros_like(src)
latency_us = benchmark_copy_kernel(src, dst)  # dst = src
bandwidth_gbs = (2 * size_bytes) / (latency_us * 1e3)  # Read + write
```

**L2 bandwidth:**
Use smaller buffer that fits in L2 (e.g., 32 MB for ~96 MB L2 cache).

### MMA Efficiency Microbenchmarks

**GEMM efficiency measurement:**
```python
# Problem size designed to be compute-bound
M, N, K = 4096, 4096, 4096
A = cp.random.randn(M, K, dtype=cp.float32)
B = cp.random.randn(K, N, dtype=cp.float32)

latency_us = benchmark_gemm(A, B)

# Calculate achieved FLOP/s
flops = 2 * M * N * K
achieved_tflops = flops / (latency_us * 1e6)

# Calculate efficiency
peak_tflops = board.sms * board.tensor_rates['bf16_k16'] * board.core_mhz / 1000
efficiency = achieved_tflops / peak_tflops
```

**Guidelines:**
- Use large problems to amortize launch overhead
- Ensure compute-bound (not memory-bound) by checking FLOP/s vs bandwidth-limited rate
- Measure multiple precisions separately
- Typical efficiency: 0.80-0.90 for optimized GEMM kernels

### Latency Microbenchmarks

**DRAM latency (pointer chasing):**
```python
# Create linked list in memory to force serial access
chain_length = 1000
latency_us = benchmark_pointer_chase(chain_length, in_dram=True)
latency_cycles = (latency_us / 1e6) * calibrated_core_mhz * 1e6 / chain_length
```

**L2 latency:**
Same pattern but with smaller working set that fits in L2.

## Building Calibration Cards

### Step 1: Collect Measurements

Run microbenchmarks for all required parameters:

```python
# Collect measurements
measurements = {
    "dram_read_gbs": measure_dram_read(),
    "dram_write_gbs": measure_dram_write(),
    "dram_copy_gbs": measure_dram_copy(),
    "dram_gather_gbs": measure_dram_gather(),
    "dram_latency_cycles": measure_dram_latency(),
    
    "l2_bw_gbs": measure_l2_bandwidth(),
    "l2_gather_gbs": measure_l2_gather(),
    "l2_latency_cycles": measure_l2_latency(),
    
    "kernel_launch_cycles": measure_kernel_launch(),
    "graph_launch_cycles": measure_graph_launch(),
    "cooperative_launch_cycles": measure_cooperative_launch(),
    
    "sfu_cycles_per_op": measure_sfu(),
    "alu_cycles_per_op": measure_alu(),
    
    "calibrated_core_mhz": measure_effective_clock(),
}

# MMA efficiency per precision
mma_efficiency = {}
for prec in ["bf16_k16", "fp16_k16", "fp8_k32", "int8_k32", "int4_k64"]:
    mma_efficiency[prec] = measure_gemm_efficiency(prec)
```

### Step 2: Create Calibration JSON

```python
import json
from pathlib import Path

calibration = {
    "schema": "andante.calibration.v1",
    "description": "Measured calibration for RTX 5090 - 2026-12-09",
    "hardware": "rtx5090",
    **measurements,
    "mma_efficiency": mma_efficiency,
    "notes": [
        "Measured on NVIDIA GeForce RTX 5090",
        "Driver version: 565.57",
        "CUDA version: 12.4",
        "Measurement date: 2026-12-09",
    ]
}

# Save calibration card
output_path = Path("model/hybrid/workloads/gemm/calibration_measured_rtx5090.json")
with output_path.open("w") as f:
    json.dump(calibration, f, indent=2)
```

### Step 3: Validate Calibration Card

```python
from core import Hardware
from hardware_model import BoardConfig
from services import validate_calibration_card

# Load and validate
with open("calibration_measured_rtx5090.json") as f:
    calibration = json.load(f)

# Framework validation (checks required keys and types)
validate_calibration_card(calibration)

# Check MMA efficiency keys match hardware tensor rates
hardware = Hardware.load("rtx5090")
board = BoardConfig.from_hardware(hardware)

for prec in calibration["mma_efficiency"]:
    if prec not in board.tensor_rates:
        print(f"WARNING: Efficiency key {prec!r} not in hardware tensor_rates")

for prec in board.tensor_rates:
    if prec not in calibration["mma_efficiency"]:
        print(f"WARNING: Hardware tensor rate {prec!r} missing from calibration")
```

## Validating Predictions

### Validation Workflow

1. **Collect validation measurements** (benchmark script on hardware)
2. **Run framework predictions** (same problems, using calibration card)
3. **Compare results** (calculate error metrics)
4. **Generate validation report** (JSON + markdown summary)

### Example: GEMM Validation

**Location:** `model/hybrid/workloads/gemm/validate_predictions.py`

**Step 1: Collect measurements**

```bash
cd model/hybrid/workloads/gemm
python benchmark_gemm.py --size medium --precision tf32 fp16 --output measurements.json
```

Output: `measurements.json` with schema `andante.gemm_benchmark.v1`

**Step 2: Run validation script**

```bash
python validate_predictions.py \
    --measurements measurements.json \
    --calibration calibration_measured.json \
    --hardware rtx5090 \
    --output validation_report.json \
    --markdown validation_report.md
```

**Step 3: Review results**

```
Validation Statistics:
  Mean error: 7.3%
  Max error: 15.2%
  Pass rate (<10%): 85.0%

✅ PASS: Mean error < 10%
```

### Validation Script Structure

```python
# 1. Load measurements
measurements = load_measurements("measurements.json")

# 2. Load calibration
calibration = load_calibration("calibration.json")

# 3. Build prediction request
hardware = Hardware.load("rtx5090")
problems = [{"M": m["M"], "N": m["N"], ...} for m in measurements["results"]]
pred_request = request("gemm", hardware, calibration, {"problems": problems})

# 4. Run predictions
pred_result, analysis = evaluate(pred_request)

# 5. Compare results
for problem_id in measurements["results"]:
    measured_us = measurements["results"][problem_id]["latency_us"]
    predicted_us = pred_result["results"][problem_id]["latency_us"]
    error_pct = abs(predicted_us - measured_us) / measured_us * 100

# 6. Calculate statistics
mean_error = sum(errors) / len(errors)
max_error = max(errors)
pass_rate = sum(1 for e in errors if e < 10.0) / len(errors)
```

### Validation Metrics

**Per-problem metrics:**
- `error_pct`: Absolute percentage error `|predicted - measured| / measured × 100`
- `predicted_us`: Framework prediction
- `measured_us`: Hardware measurement
- `problem`: Full problem specification

**Aggregate statistics:**
- `mean_error_pct`: Average error across all problems
- `median_error_pct`: Median error (robust to outliers)
- `max_error_pct`: Worst-case error
- `min_error_pct`: Best-case error
- `pass_rate_10pct`: Percentage of problems with error < 10%
- `num_problems`: Total problems in validation set

**Pass criteria:**
- **L2+ target:** `mean_error_pct < 10.0%`
- Recommended: also check `pass_rate_10pct > 80%` (most problems accurate)

### Validation Report Format

**JSON output** (`validation_report.json`):
```json
{
  "schema": "andante.gemm_validation.v1",
  "measurements_file": "measurements.json",
  "calibration_file": "calibration.json",
  "hardware": "rtx5090",
  "statistics": {
    "mean_error_pct": 7.3,
    "median_error_pct": 6.8,
    "max_error_pct": 15.2,
    "min_error_pct": 2.1,
    "pass_rate_10pct": 85.0,
    "num_problems": 20
  },
  "per_problem": {
    "m1024_n1024_k512_tf32": {
      "measured_us": 125.3,
      "predicted_us": 118.7,
      "error_pct": 5.3
    },
    ...
  }
}
```

**Markdown output** (human-readable summary):
```markdown
# GEMM Validation Report

**Hardware:** rtx5090  
**Calibration:** calibration_measured.json  
**Problems:** 20  

## Summary

| Metric | Value |
|--------|-------|
| Mean error | 7.3% |
| Median error | 6.8% |
| Max error | 15.2% |
| Pass rate (<10%) | 85.0% |

**Result:** ✅ PASS (mean error < 10%)

## Per-Problem Results

| Problem | Measured (μs) | Predicted (μs) | Error (%) |
|---------|---------------|----------------|-----------|
| m1024_n1024_k512_tf32 | 125.3 | 118.7 | 5.3 |
...
```

## Troubleshooting

### High Validation Errors

**Symptom:** Mean error > 10% or many problems with large errors

**Diagnosis:**
1. Check if calibration parameters are realistic (compare to hardware specs)
2. Verify validation measurements used same GPU and driver as calibration
3. Check for memory-bound vs compute-bound classification errors
4. Inspect per-problem errors for systematic patterns (e.g., all small problems over-predicted)

**Fixes:**
- Re-measure calibration parameters with larger problem sizes
- Adjust MMA efficiency factors
- Check for missing launch overhead in predictions
- Verify memory traffic calculations match actual access patterns

### Missing Precision in Calibration

**Symptom:** `ValueError: Precision 'fp16_k16' not in calibration['mma_efficiency']`

**Fix:** Add missing precision to calibration card or update workload to use supported precisions.

### Calibration Validation Errors

**Symptom:** `ValueError: Missing required calibration parameter 'dram_read_gbs'`

**Fix:** Ensure calibration card has all required keys (see [Required Parameters](#required-parameters)).

### Measurement Variance

**Symptom:** Repeated measurements give different results (>5% variation)

**Diagnosis:**
- GPU not reaching stable clock (extend warmup)
- Thermal throttling (check temperatures)
- Background processes interfering (isolate GPU)

**Fixes:**
- Increase warmup runs
- Use exclusive GPU mode
- Run benchmarks under consistent thermal conditions

## Reference Files

### GEMM Validation Framework

- **Benchmark script:** `model/hybrid/workloads/gemm/benchmark_gemm.py`
- **Validation script:** `model/hybrid/workloads/gemm/validate_predictions.py`
- **Validation utilities:** `model/hybrid/workloads/gemm/validation_utils.py`
- **Example calibration:** `model/hybrid/workloads/gemm/calibration_synthetic.json`

### Framework Code

- **Calibration validation:** `model/hybrid/services.py` (`validate_calibration_card()`)
- **Hardware configuration:** `model/hybrid/hardware_model.py` (`BoardConfig`)
- **Evaluation entry point:** `model/hybrid/core.py` (`evaluate()`, `request()`)

## Next Steps

1. Review GEMM benchmark and validation scripts as reference implementation
2. Collect hardware measurements using standard protocol (3 warmup + 10 timing, median)
3. Build calibration card from measurements
4. Run validation to confirm <10% mean error
5. Use validated calibration for new workload predictions

For creating new workloads, see [New Workload Development Guide](guide_new_workload.md).  
For hardware configuration, see [Hardware Configuration Guide](guide_hardware_config.md).
