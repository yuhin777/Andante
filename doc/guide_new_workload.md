# New Workload Development Guide

This guide walks you through developing a new workload evaluator for the unified framework. The GEMM workload serves as the reference implementation demonstrating zero-engine-change onboarding—you can build a complete workload evaluator using only the standard `execute_dag` simulation without touching the framework core.

## Overview

A workload evaluator is a Python module under `model/hybrid/workloads/<name>/` that implements an `evaluate()` function. The framework calls this function with hardware configuration, calibration parameters, and workload-specific inputs, and expects back a list of timing predictions.

**File location:** `model/hybrid/workloads/<workload_name>/__init__.py`

**Function signature:**
```python
def evaluate(hardware, calibration, inputs):
    """Evaluate workload and return predictions.
    
    Args:
        hardware: core.Hardware instance with device specs
        calibration: dict with calibration parameters
        inputs: dict with workload-specific problem definitions
    
    Returns:
        (predictions, analysis) tuple where:
        - predictions: list of Prediction instances
        - analysis: dict with per-case detailed metrics
    """
```

## Request Schema Design

Your `evaluate()` function defines its own input schema. Follow these patterns from existing workloads:

### Single-Stage Workload (GEMM Pattern)

GEMM uses a list of independent problems:

```python
inputs = {
    "problems": [
        {
            "id": "m2048_n4096_k1024_tf32",
            "M": 2048,
            "N": 4096,
            "K": 1024,
            "batch": 1,
            "precision": "tf32",
        },
        # ... more problems
    ]
}
```

**Validation example from GEMM:**
```python
# Validate inputs structure
if set(inputs) != {"problems"}:
    raise ValueError(f"Expected inputs with 'problems' key, got {set(inputs)}")

problems = inputs["problems"]
if not isinstance(problems, list) or len(problems) == 0:
    raise ValueError("Expected non-empty list of GEMM problems")

# Validate each problem has required fields
for prob in problems:
    required = {"id", "M", "N", "K", "batch", "precision"}
    if set(prob.keys()) != required:
        raise ValueError(f"Problem must have exactly {required}, got {set(prob.keys())}")
```

### Multi-Stage Workload (CSA Pattern)

CSA uses separate trace data and optional schedule configurations:

```python
inputs = {
    "study": {"profile": ..., "workload": ..., "andante": ..., "designs": ...},
    "traces": {
        "128": {"chunks": [...], "shape": ...},
        "512": {"chunks": [...], "shape": ...},
    },
    "schedules": {  # Optional for joint schedule evaluation
        "128": {"P2": {...}, "P3": {...}},
        "512": {"P2": {...}, "P3": {...}},
    }
}
```

### Copy Workload (Simplest Pattern)

Copy uses a simple list of transfer sizes:

```python
inputs = {
    "sizes_bytes": [8192, 16384, 32768, 65536]
}
```

**Design principle:** Match your schema to the natural problem description. Use `"id"` or case identifiers to track results.

## Building the DAG with OperatorStage

The DAG-based simulation uses `OperatorStage` to model kernel execution. Each stage represents one kernel launch with compute and memory operations.

### Single-Stage DAG (GEMM Example)

```python
from ...sim import OperatorStage, execute_dag

stage = OperatorStage(
    name="gemm_compute",
    launch_mode="kernel",           # "kernel", "graph_node", or "cooperative"
    threads_per_cta=256,            # Total threads per CTA
    regs_per_thread=128,            # Register allocation per thread
    smem_bytes=64 * 1024,           # Shared memory per CTA in bytes
    num_ctas=num_tiles,             # Total CTAs to launch
    mma_flops=flops_per_tile * num_tiles_k,  # Tensor core FLOPs per CTA
    mma_precision=hw_precision,     # e.g., "bf16_k16", "fp16_k16"
    read_bytes=read_bytes // num_tiles,      # Bytes read per CTA
    write_bytes=write_bytes // num_tiles,    # Bytes written per CTA
    after=[],                       # Dependencies (empty for single stage)
)

# Execute simulation
summary = execute_dag(board, calibration, [stage])
```

### Multi-Stage DAG (Hypothetical Pipeline)

```python
# Stage 1: Load and preprocess
load_stage = OperatorStage(
    name="load",
    launch_mode="kernel",
    threads_per_cta=128,
    regs_per_thread=64,
    smem_bytes=32 * 1024,
    num_ctas=num_load_blocks,
    read_bytes=input_bytes_per_cta,
    write_bytes=0,  # Writes stay in cache
    after=[],  # No dependencies
)

# Stage 2: Main compute (depends on load)
compute_stage = OperatorStage(
    name="compute",
    launch_mode="kernel",
    threads_per_cta=256,
    regs_per_thread=128,
    smem_bytes=96 * 1024,
    num_ctas=num_compute_blocks,
    mma_flops=total_flops_per_cta,
    mma_precision="fp16_k16",
    read_bytes=0,  # Data from L2 (loaded by previous stage)
    write_bytes=output_bytes_per_cta,
    after=["load"],  # Depends on load stage
)

# Execute multi-stage DAG
summary = execute_dag(board, calibration, [load_stage, compute_stage])
```

**Launch modes:**
- `"kernel"`: Standard kernel launch (use `kernel_launch_cycles` from calibration)
- `"graph_node"`: CUDA graph node (use `graph_launch_cycles`)
- `"cooperative"`: Cooperative groups launch (use `cooperative_launch_cycles`)

## Memory Traffic Calculation

Memory traffic estimation depends on the access pattern and data reuse.

### K-Dimension Tiling with Reuse (GEMM Pattern)

GEMM multiplies `A[M×K]` and `B[K×N]` to produce `C[M×N]`. When tiled into `tile_m × tile_n × tile_k` blocks:

```python
# Tile counts
num_tiles_m = (M + tile_m - 1) // tile_m
num_tiles_n = (N + tile_n - 1) // tile_n
num_tiles_k = (K + tile_k - 1) // tile_k
num_output_tiles = num_tiles_m * num_tiles_n * batch

# For each K-tile, read A and B tiles
bytes_per_elem = 2 if precision in ("fp16", "bf16") else 4
read_a_per_tile = tile_m * tile_k * bytes_per_elem
read_b_per_tile = tile_k * tile_n * bytes_per_elem

# Total reads: A and B read once per K-tile for each output tile
read_bytes = (read_a_per_tile + read_b_per_tile) * num_tiles_k * num_output_tiles

# Output C written once per output tile
write_c_per_tile = tile_m * tile_n * bytes_per_elem
write_bytes = write_c_per_tile * num_output_tiles

# Per-CTA traffic (for OperatorStage)
read_per_cta = read_bytes // num_output_tiles
write_per_cta = write_bytes // num_output_tiles
```

### Streaming Access (No Reuse)

For workloads without data reuse:

```python
# Example: Element-wise operation on array of N elements
bytes_per_elem = 4  # FP32
read_bytes = N * bytes_per_elem * num_input_arrays
write_bytes = N * bytes_per_elem * num_output_arrays
total_bytes = read_bytes + write_bytes

# Per-CTA with simple partitioning
elements_per_cta = (N + num_ctas - 1) // num_ctas
read_per_cta = elements_per_cta * bytes_per_elem * num_input_arrays
write_per_cta = elements_per_cta * bytes_per_elem * num_output_arrays
```

### Gather/Scatter Access

For indirect memory access patterns:

```python
# Use gather bandwidth from calibration (typically lower than sequential)
# Example: sparse attention with index-based access
num_accessed_elements = num_queries * avg_neighbors_per_query
read_bytes = num_accessed_elements * bytes_per_elem

# Note: Framework will apply gather bandwidth automatically based on access pattern
# Specify in calibration: l2_gather_gbs, dram_gather_gbs
```

**Rule of thumb:** Calculate the minimum bytes that must cross the memory interface. The framework's cache model will determine L2 hits vs DRAM traffic based on the access pattern.

## Precision Name Mapping

Common precision names (used in research papers and APIs) must map to hardware-specific tensor rate keys defined in the hardware profile.

### RTX 5090 Precision Mapping

```python
# Map common precision names to hardware-specific tensor rates
# RTX 5090 uses _k16/_k32/_k64 suffixes for inner dimension sizes
precision_map = {
    'tf32': 'bf16_k16',      # TF32 uses same hardware as BF16
    'fp32': 'bf16_k16',      # FP32 compute falls back to BF16 tensor rate
    'bf16': 'bf16_k16',      # BF16 with K=16 inner dimension
    'fp16': 'fp16_k16',      # FP16 with K=16 inner dimension
    'fp8': 'fp8_k32',        # FP8 with K=32 inner dimension
    'int8': 'int8_k32',      # INT8 with K=32 inner dimension
    'int4': 'int4_k64',      # INT4 with K=64 inner dimension
}

hw_precision = precision_map.get(precision, precision)
if hw_precision not in board.tensor_rates:
    raise ValueError(
        f"Precision {precision!r} maps to {hw_precision!r} which is not supported by {hardware.name}"
    )
```

### SM120 Precision Mapping

```python
# SM120 has similar structure but may have different rates
# Check hardware/<profile>.json for available tensor_rates keys
precision_map = {
    'tf32': 'bf16_k16',
    'fp32': 'bf16_k16',
    'bf16': 'bf16_k16',
    'fp16': 'fp16_k16',
    'fp8': 'fp8_k32',
    'mxfp4': 'mxfp4_k64',
    'nvfp4': 'nvfp4_k64',
    'int8': 'int8_k32',
    'int4': 'int4_k64',
}
```

**Convention:** Always validate that the mapped precision exists in `board.tensor_rates` before using it. Hardware profiles define what precisions are actually supported.

## Tile Size Estimation Guidelines

Tile sizes affect occupancy, shared memory usage, and register pressure. Here are starting points based on workload type:

### GEMM-Style Matrix Operations

```python
# CUTLASS-style tiles (commonly used in production kernels)
if precision in ("tf32", "fp32"):
    tile_m, tile_n, tile_k = 128, 128, 32
elif precision in ("fp16", "bf16"):
    tile_m, tile_n, tile_k = 128, 128, 64  # Double K for smaller elements
elif precision in ("fp8", "int8"):
    tile_m, tile_n, tile_k = 128, 128, 128
elif precision in ("int4", "nvfp4", "mxfp4"):
    tile_m, tile_n, tile_k = 128, 128, 256
else:
    raise ValueError(f"No default tile size for precision {precision!r}")
```

### Sparse Attention

```python
# Tile sizes for block-sparse attention
# Typically use head dimension as tile size
tile_q = 64   # Query sequence tile
tile_kv = 64  # Key/Value sequence tile
tile_d = 128  # Head dimension (64 or 128 common)
```

### Element-wise Operations

```python
# Simple 1D tiling
elements_per_thread = 4  # Process 4 elements per thread for vector loads
threads_per_cta = 256
elements_per_cta = elements_per_thread * threads_per_cta
num_ctas = (total_elements + elements_per_cta - 1) // elements_per_cta
```

**Guidelines:**
- **Shared memory limit:** SM120 has 101376 bytes per SM, typical kernels use 48-96 KB
- **Register pressure:** 128-255 registers per thread is common for compute-heavy kernels
- **Occupancy target:** Aim for 24-48 warps per SM (50-100% theoretical occupancy)
- **Tile alignment:** Align tiles to warp size (32) and memory transaction sizes (128 bytes)

**Validation:** Use the framework's occupancy calculator to verify your tile choices:

```python
occ = board.occupancy(
    threads_per_cta=256,
    regs_per_thread=128,
    smem_bytes=64 * 1024
)
print(f"CTAs per SM: {occ.ctas_per_sm}, limiting factor: {occ.limiting_factor}")
print(f"Warp occupancy: {occ.warp_occupancy:.1%}")
```

## When to Use `is_macs` vs Direct FLOPs

**Current convention: Always specify FLOPs directly via `mma_flops` parameter.**

The `is_macs` flag exists in some legacy code but is not used in modern workload evaluators (GEMM, CSA). Directly specifying FLOPs is clearer and matches how hardware specifications are documented.

```python
# ✓ PREFERRED: Direct FLOPs specification
mma_flops = 2 * M * N * K  # 2 FLOPs per MAC (multiply + add)

stage = OperatorStage(
    name="gemm_compute",
    # ... other params ...
    mma_flops=mma_flops,  # Total FLOPs for this stage
    mma_precision="bf16_k16",
)
```

```python
# ✗ AVOID: Using is_macs flag (legacy pattern)
# This pattern is deprecated
macs = M * N * K
# Don't use is_macs flag; specify FLOPs = 2 * MACs directly
```

**Why FLOPs?**
- Hardware specs (e.g., "512 BF16 FLOPs/cycle/SM") use FLOPs
- Avoids confusion about whether MAC counts as 1 or 2 operations
- Matches calibration parameters (`mma_efficiency` multiplies against peak FLOPs)

## Integration with execute_dag

The `execute_dag` function simulates DAG execution and returns a summary with timing breakdowns.

### Basic Integration

```python
from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag

# Build board configuration from hardware spec
board = BoardConfig.from_hardware(hardware)

# Create stage(s)
stage = OperatorStage(...)

# Execute simulation
summary = execute_dag(board, calibration, [stage])

# Extract timing
complete_cycles = summary.complete_cycles
stage_summary = summary.stages[stage.name]

# Build prediction
from ...core import Prediction
pred = Prediction(
    case=problem_id,
    design="my_workload",
    method="calibrated_dag_simulation",
    cycles={
        "complete": complete_cycles,
        "launch": stage_summary.launch_cycles,
        "compute": stage_summary.cycles - stage_summary.launch_cycles,
    }
)
```

### Accessing Stage Details

The returned `summary` provides per-stage metrics:

```python
stage_summary = summary.stages["gemm_compute"]

# Occupancy information
print(f"Waves: {stage_summary.waves}")
print(f"CTAs per SM: {stage_summary.ctas_per_sm}")

# Memory traffic breakdown
print(f"DRAM read: {stage_summary.dram_read_bytes} bytes")
print(f"DRAM write: {stage_summary.dram_write_bytes} bytes")
print(f"L2 hits: {stage_summary.l2_hit_bytes} bytes")

# Store in analysis dict
analysis[problem_id] = {
    "simulation": {
        "waves": stage_summary.waves,
        "ctas_per_sm": stage_summary.ctas_per_sm,
        "dram_read_bytes": stage_summary.dram_read_bytes,
        "dram_write_bytes": stage_summary.dram_write_bytes,
        "l2_hit_bytes": stage_summary.l2_hit_bytes,
    }
}
```

## Complete GEMM Example (Zero-Engine-Change Onboarding)

This is the actual GEMM evaluator from `model/hybrid/workloads/gemm/__init__.py`, demonstrating a complete workload implementation using only standard framework features:

```python
"""GEMM workload evaluator using execute_dag simulation."""

from ...core import Prediction
from ...service import positive
from ...sim import OperatorStage, execute_dag


def evaluate(hardware, calibration, inputs):
    # Validate hardware
    if hardware.name != "rtx5090":
        raise ValueError(f"GEMM workload currently supports RTX 5090 only")
    
    # Validate inputs structure
    if set(inputs) != {"problems"}:
        raise ValueError(f"Expected inputs with 'problems' key")
    
    problems = inputs["problems"]
    if not isinstance(problems, list) or len(problems) == 0:
        raise ValueError("Expected non-empty list of GEMM problems")
    
    # Build board configuration
    from ...hardware_model import BoardConfig
    board = BoardConfig.from_hardware(hardware)
    
    predictions = []
    analysis = {}
    
    for prob in problems:
        problem_id = prob["id"]
        M, N, K = prob["M"], prob["N"], prob["K"]
        batch = prob["batch"]
        precision = prob["precision"]
        
        # Map precision to hardware-specific name
        precision_map = {
            'tf32': 'bf16_k16',
            'fp32': 'bf16_k16',
            'bf16': 'bf16_k16',
            'fp16': 'fp16_k16',
            'fp8': 'fp8_k32',
            'int8': 'int8_k32',
            'int4': 'int4_k64',
        }
        
        hw_precision = precision_map.get(precision, precision)
        if hw_precision not in board.tensor_rates:
            raise ValueError(f"Unsupported precision {precision!r}")
        
        # Tile size estimation
        if precision in ("tf32", "fp32"):
            tile_m, tile_n, tile_k = 128, 128, 32
        elif precision in ("fp16", "bf16"):
            tile_m, tile_n, tile_k = 128, 128, 64
        else:
            raise ValueError(f"Unsupported precision {precision!r}")
        
        # Calculate tile counts
        num_tiles_m = (M + tile_m - 1) // tile_m
        num_tiles_n = (N + tile_n - 1) // tile_n
        num_tiles_k = (K + tile_k - 1) // tile_k
        num_tiles = num_tiles_m * num_tiles_n * batch
        
        # Calculate memory traffic
        bytes_per_elem = 2 if precision in ("fp16", "bf16") else 4
        read_a_per_tile = tile_m * tile_k * bytes_per_elem
        read_b_per_tile = tile_k * tile_n * bytes_per_elem
        write_c_per_tile = tile_m * tile_n * bytes_per_elem
        
        read_bytes = (read_a_per_tile + read_b_per_tile) * num_tiles_k * num_tiles_m * num_tiles_n * batch
        write_bytes = write_c_per_tile * num_tiles_m * num_tiles_n * batch
        
        # Build GEMM DAG: single stage
        stage = OperatorStage(
            name="gemm_compute",
            launch_mode="kernel",
            threads_per_cta=256,
            regs_per_thread=128,
            smem_bytes=64 * 1024,
            num_ctas=num_tiles,
            mma_flops=2 * tile_m * tile_n * tile_k * num_tiles_k,
            mma_precision=hw_precision,
            read_bytes=read_bytes // num_tiles,
            write_bytes=write_bytes // num_tiles,
            after=[],
        )
        
        # Execute simulation
        summary = execute_dag(board, calibration, [stage])
        
        # Extract timing
        complete = summary.complete_cycles
        stage_summary = summary.stages["gemm_compute"]
        
        # Build prediction
        pred = Prediction(
            case=problem_id,
            design="gemm_dag",
            method="calibrated_dag_simulation",
            cycles={
                "complete": complete,
                "launch": stage_summary.launch_cycles,
                "compute": stage_summary.cycles - stage_summary.launch_cycles,
            }
        )
        predictions.append(pred)
        
        # Store analysis
        analysis[problem_id] = {
            "tiles": {
                "m": num_tiles_m,
                "n": num_tiles_n,
                "k": num_tiles_k,
                "total": num_tiles,
            },
            "simulation": {
                "waves": stage_summary.waves,
                "ctas_per_sm": stage_summary.ctas_per_sm,
            }
        }
    
    return predictions, analysis
```

## Testing Your Workload

Create tests under `model/hybrid/workloads/<name>/tests/`:

```python
# test_basic.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[3]))

from core import Hardware, request, evaluate

def test_simple_problem():
    hardware = Hardware.load("rtx5090")
    calibration = {
        "kernel_launch_cycles": 15000,
        "mma_efficiency": {"bf16_k16": 0.85},
        # ... other required calibration parameters
    }
    inputs = {
        "problems": [
            {"id": "test_small", "M": 128, "N": 128, "K": 128, "batch": 1, "precision": "tf32"}
        ]
    }
    
    req = request("your_workload", hardware, calibration, inputs)
    predictions, analysis = evaluate(req)
    
    assert len(predictions) == 1
    assert predictions[0].case == "test_small"
    assert predictions[0].cycles["complete"] > 0
```

Run tests with: `pytest model/hybrid/workloads/<name>/tests/`

## Checklist

Before submitting your workload evaluator:

- [ ] `evaluate()` function implemented with correct signature
- [ ] Input schema validation with clear error messages
- [ ] Hardware profile validation (check supported precisions)
- [ ] Precision mapping to hardware-specific tensor rate keys
- [ ] Tile size calculation with occupancy validation
- [ ] Memory traffic calculation matching access pattern
- [ ] DAG construction with correct OperatorStage parameters
- [ ] Prediction objects with positive `complete` cycles
- [ ] Analysis dict with useful debugging information
- [ ] Unit tests covering basic cases
- [ ] Documentation of input schema in docstring

## Reference Files

- **GEMM evaluator:** `model/hybrid/workloads/gemm/__init__.py`
- **CSA evaluator (multi-stage):** `model/hybrid/workloads/csa/__init__.py`
- **Copy evaluator (simple):** `model/hybrid/workloads/copy/__init__.py`
- **Hardware model:** `model/hybrid/hardware_model.py`
- **Simulation engine:** `model/hybrid/sim.py`
- **Calibration validation:** `model/hybrid/services.py`
- **Core types:** `model/hybrid/core.py`

## Next Steps

1. Create your workload module: `model/hybrid/workloads/<name>/__init__.py`
2. Implement `evaluate()` following the patterns above
3. Add unit tests under `model/hybrid/workloads/<name>/tests/`
4. Create a calibration card (see [Calibration and Validation Workflow Guide](guide_calibration_validation.md))
5. Run validation against hardware measurements

For hardware configuration details, see [Hardware Configuration Guide](guide_hardware_config.md).
