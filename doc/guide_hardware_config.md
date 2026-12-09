# Hardware Configuration Guide

This guide explains how to configure hardware profiles for the unified framework, add new hardware targets, and use optional Andante accelerator extensions.

## Overview

Hardware profiles are JSON files in `model/hybrid/hardware/` that define GPU architecture parameters. The framework provides a `BoardConfig` class that wraps these profiles with validation, computed properties, and occupancy calculations.

## Hardware Profile Structure

### Basic Profile Example (RTX 5090)

Location: `model/hybrid/hardware/rtx5090.json`

```json
{
  "name": "NVIDIA GeForce RTX 5090",
  "sm": 120,
  "sms": 170,
  "mhz": {
    "core": 2900,
    "interconnect": 2900,
    "l2": 2900,
    "dram": 1750
  },
  "l2": {
    "partitions": 24,
    "sets": 2048,
    "ways": 16,
    "line_bytes": 128,
    "sector_bytes": 32
  },
  "dram": {
    "channels": 16,
    "bytes_per_burst": 32,
    "ticks_per_burst": 1
  },
  "tensor_rates": {
    "bf16_k16": 512,
    "fp16_k16": 512,
    "fp8_k32": 1024,
    "int8_k32": 1024,
    "int4_k64": 2048
  }
}
```

### Complete SM120 Reference

Location: `model/hybrid/hardware_model.py` (_SM120_DEFAULTS)

```python
_SM120_DEFAULTS = {
    "sm_version": 120,
    "sms": 170,
    "warps_per_sm": 48,
    "warp_size": 32,
    "regs_per_sm": 65536,
    "reg_alloc_granularity": 256,
    "max_regs_per_thread": 255,
    "smem_per_sm": 101376,
    "smem_alloc_granularity": 128,
    "max_ctas_per_sm": 24,
    "tensor_partitions_per_sm": 4,
    "tensor_rates": {
        "bf16_k16": 512,
        "fp16_k16": 512,
        "fp8_k32": 1024,
        "mxfp4_k64": 4096,
        "nvfp4_k64": 4096,
        "int8_k32": 1024,
        "int4_k64": 2048,
    },
    "fp32_alus_per_sm": 128,
    "sfu_pipes_per_sm": 16,
    "smem_bytes_per_cycle_per_sm": 128,
    "extensions": {
        "enabled": False,
        "dedicated_k64": False,
        "streaming_selector": False,
        "selector_merge_cycles": 32,
        "private_sram_bytes": 94976,
        "key_ring_slots": 6,
        "dma_fifo_depth": 8,
        "dma_pending_credits": 136,
        "onchip_index_sram_bytes": 0,
        "k64_partitions": 4,
    },
}
```

## BoardConfig Factory Pattern

The framework provides `BoardConfig.from_hardware()` to construct validated board configurations from hardware profiles.

### Basic Usage

```python
from core import Hardware
from hardware_model import BoardConfig

# Load hardware profile
hardware = Hardware.load("rtx5090")

# Build board configuration with defaults
board = BoardConfig.from_hardware(hardware)

# Access validated parameters
print(f"SMs: {board.sms}")
print(f"Core clock: {board.core_mhz} MHz")
print(f"L2 capacity: {board.l2_capacity_bytes} bytes")
print(f"DRAM peak: {board.dram_peak_gbs:.2f} GB/s")
```

### With Overrides

You can override specific parameters when building a board configuration:

```python
# Override clock speeds for underclocked testing
board = BoardConfig.from_hardware(
    hardware,
    overrides={
        "mhz": {
            "core": 2500,  # Override core clock
            "dram": 1500,  # Override DRAM clock
        }
    }
)

# Override tensor rates for custom accelerator
board = BoardConfig.from_hardware(
    hardware,
    overrides={
        "tensor_rates": {
            "bf16_k16": 600,  # Higher rate for custom hardware
            "fp16_k16": 600,
        }
    }
)
```

### Direct Profile Loading

```python
# Load profile by name without creating Hardware object first
board = BoardConfig.from_profile("rtx5090")

# With overrides
board = BoardConfig.from_profile(
    "rtx5090",
    overrides={"sms": 180}  # Hypothetical SKU variant
)
```

## Adding New Hardware Profiles

### Step 1: Gather Hardware Specifications

Collect the following information from hardware documentation or measurement:

**Required parameters:**
- SM count (`sms`)
- Clock frequencies (`mhz.core`, `mhz.interconnect`, `mhz.l2`, `mhz.dram`)
- L2 cache geometry (`l2.partitions`, `l2.sets`, `l2.ways`, `l2.line_bytes`, `l2.sector_bytes`)
- DRAM channels and burst parameters (`dram.channels`, `dram.bytes_per_burst`, `dram.ticks_per_burst`)
- Tensor core rates per precision (`tensor_rates`)

**Parameters with defaults (can override if needed):**
- Warps per SM (`warps_per_sm`, default: 48)
- Registers per SM (`regs_per_sm`, default: 65536)
- Shared memory per SM (`smem_per_sm`, default: 101376)
- FP32 ALUs per SM (`fp32_alus_per_sm`, default: 128)
- SFU pipes per SM (`sfu_pipes_per_sm`, default: 16)

### Step 2: Create Profile JSON

Create `model/hybrid/hardware/<profile_name>.json`:

```json
{
  "name": "Custom GPU Model",
  "sm": 120,
  "sms": 128,
  "mhz": {
    "core": 2500,
    "interconnect": 2500,
    "l2": 2500,
    "dram": 1500
  },
  "l2": {
    "partitions": 16,
    "sets": 2048,
    "ways": 16,
    "line_bytes": 128,
    "sector_bytes": 32
  },
  "dram": {
    "channels": 12,
    "bytes_per_burst": 32,
    "ticks_per_burst": 1
  },
  "tensor_rates": {
    "bf16_k16": 448,
    "fp16_k16": 448,
    "fp8_k32": 896,
    "int8_k32": 896,
    "int4_k64": 1792
  }
}
```

### Step 3: Validate Profile

```python
# Test loading the profile
from core import Hardware
from hardware_model import BoardConfig

hardware = Hardware.load("custom_gpu")
board = BoardConfig.from_hardware(hardware)

# Verify computed properties
print(f"L2 capacity: {board.l2_capacity_bytes / (1024**2):.2f} MB")
print(f"DRAM bandwidth: {board.dram_peak_gbs:.2f} GB/s")
print(f"Core clock: {board.core_mhz} MHz")

# Test occupancy calculation
occ = board.occupancy(
    threads_per_cta=256,
    regs_per_thread=128,
    smem_bytes=64 * 1024
)
print(f"CTAs per SM: {occ.ctas_per_sm}")
print(f"Limiting factor: {occ.limiting_factor}")
```

### Step 4: Create Calibration Card

New hardware profiles require calibration data (see [Calibration and Validation Workflow Guide](guide_calibration_validation.md)).

## Tensor Rate Configuration

Tensor rates specify peak FLOPs per core cycle per SM for different precisions. The naming convention uses `<type>_k<size>` format where `<size>` is the inner dimension.

### Understanding Tensor Rate Keys

```python
# Format: <precision>_k<inner_dim>
"bf16_k16": 512,   # BF16 with K=16 inner dimension: 512 FLOPs/cycle/SM
"fp16_k16": 512,   # FP16 with K=16 inner dimension
"fp8_k32": 1024,   # FP8 with K=32 inner dimension (2x rate due to smaller type)
"int8_k32": 1024,  # INT8 with K=32 inner dimension
"int4_k64": 2048,  # INT4 with K=64 inner dimension (4x rate)
```

**Calculation example for SM120:**
- 4 tensor partitions per SM
- Each partition: 128 FP16 FLOPs/cycle (for K=16)
- Total: 4 × 128 = 512 FP16 FLOPs/cycle/SM

**Scaling for different precisions:**
- FP8 (K=32): 2× rate of FP16 (K=16) → 1024 FLOPs/cycle/SM
- INT4 (K=64): 4× rate of FP16 (K=16) → 2048 FLOPs/cycle/SM

### Adding Custom Precisions

```python
# In your hardware profile JSON
"tensor_rates": {
  "bf16_k16": 512,
  "fp16_k16": 512,
  "fp8_k32": 1024,
  "custom_fp12_k24": 768,  # Custom precision
  "experimental_fp6_k48": 1536
}
```

**Requirements:**
- Key must be a non-empty string (use lowercase with underscores)
- Value must be positive number (FLOPs per core cycle per SM)
- Workload evaluators must map their precision names to your keys

**Example workload mapping:**

```python
# In your workload evaluator
precision_map = {
    'fp12': 'custom_fp12_k24',
    'experimental_fp6': 'experimental_fp6_k48',
}

hw_precision = precision_map.get(precision, precision)
if hw_precision not in board.tensor_rates:
    raise ValueError(f"Precision {precision!r} not supported")
```

## AndanteExtensionConfig (Optional Accelerator Features)

Andante extensions model custom SM-level hardware for sparse attention acceleration. These are optional and disabled by default.

### Extension Parameters

```python
extensions = {
    "enabled": True,                    # Enable Andante extensions
    "dedicated_k64": True,              # Dedicated K64 tensor partitions
    "streaming_selector": True,         # Hardware streaming selector
    "selector_merge_cycles": 32,        # Cycles to merge selector results
    "private_sram_bytes": 94976,        # Private SRAM per SM
    "key_ring_slots": 6,                # Ring buffer depth for keys
    "dma_fifo_depth": 8,                # DMA FIFO depth
    "dma_pending_credits": 136,         # Outstanding DMA requests
    "onchip_index_sram_bytes": 0,       # On-chip index buffer (0=disabled)
    "k64_partitions": 4,                # Number of K64 tensor partitions
}
```

### Using Extensions in Hardware Profile

```json
{
  "name": "Andante SM120 Extension",
  "sm": 120,
  "sms": 170,
  "extensions": {
    "enabled": true,
    "dedicated_k64": true,
    "streaming_selector": true,
    "private_sram_bytes": 94976,
    "key_ring_slots": 6
  }
}
```

### Querying Extensions in Workload Code

```python
board = BoardConfig.from_hardware(hardware)

# Check if extensions are available
if board.extensions.enabled:
    print("Andante extensions available")
    
    if board.has_dedicated_k64():
        print("Dedicated K64 partitions available")
        k64_precs = board.get_k64_precisions()
        print(f"K64 precisions: {k64_precs}")
    
    if board.has_streaming_selector():
        print("Hardware streaming selector available")
        print(f"Selector merge cycles: {board.extensions.selector_merge_cycles}")

# Access extension parameters
if board.extensions.enabled:
    private_sram = board.extensions.private_sram_bytes
    ring_slots = board.extensions.key_ring_slots
```

**When to use extensions:**
- Modeling custom sparse attention hardware (CSA workload)
- Evaluating architectural variants with specialized features
- Research on sparse operation acceleration

**Default behavior:**
- Extensions are disabled by default (`enabled: False`)
- Standard workloads (GEMM, copy) ignore extension parameters
- CSA workload validates extension availability when needed

## Cache Hash Mode Selection

The framework uses different cache hashing strategies based on hardware. This affects how memory addresses map to L2 cache sets.

### RTX 5090 Configuration

```python
# RTX 5090 uses hash-based cache indexing
hardware = Hardware.load("rtx5090")
board = BoardConfig.from_hardware(hardware)

# Cache parameters
print(f"L2 partitions: {board.l2['partitions']}")  # 24
print(f"L2 sets: {board.l2['sets']}")              # 2048
print(f"L2 ways: {board.l2['ways']}")              # 16
print(f"Line size: {board.l2_line_bytes}")         # 128 bytes
print(f"Sector size: {board.l2_sector_bytes}")     # 32 bytes
```

**RTX 5090 uses hash mode in cache simulator:**
- Address hashing across partitions for load balancing
- Partition selection based on address hash, not simple modulo
- Configured automatically based on hardware name in cache_sim.py

### Generic Hardware Configuration

```python
# Other hardware uses simple modulo-based indexing
hardware = Hardware.load("sm120")
board = BoardConfig.from_hardware(hardware)

# Same cache parameter structure
# Different indexing strategy in cache simulator
```

**Mode selection is automatic:**
- Framework detects hardware name in cache simulator
- RTX 5090: uses hash-based partition selection
- Other profiles: uses modulo-based partition selection
- No manual configuration needed

**Customizing cache model:**
If you need custom cache behavior, modify `cache_sim.py` and add your hardware name to the hash mode check:

```python
# In cache_sim.py
def _select_partition(address, num_partitions, hardware_name):
    if hardware_name in ("rtx5090", "custom_hash_gpu"):
        # Hash-based selection
        return hash_function(address) % num_partitions
    else:
        # Simple modulo
        return (address // line_size) % num_partitions
```

## Computed Properties

`BoardConfig` provides convenience properties computed from raw parameters:

```python
board = BoardConfig.from_profile("rtx5090")

# Clock frequencies
core_mhz = board.core_mhz              # board.mhz["core"]
l2_mhz = board.l2_mhz                  # board.mhz["l2"]
dram_mhz = board.dram_mhz              # board.mhz["dram"]
interconnect_mhz = board.interconnect_mhz  # board.mhz["interconnect"]

# Cache properties
l2_capacity = board.l2_capacity_bytes  # partitions × sets × ways × line_bytes
l2_line = board.l2_line_bytes          # board.l2["line_bytes"]
l2_sector = board.l2_sector_bytes      # board.l2["sector_bytes"]

# DRAM bandwidth
peak_bw = board.dram_peak_gbs          # Computed from channels, burst, clocks

# Time conversions
cycles = 1000000
ms = board.ms(cycles)                  # Convert cycles to milliseconds
cycles_back = board.cycles(ms)         # Convert milliseconds to cycles

# With calibrated clock (from calibration card)
cal_card = {"calibrated_core_mhz": 2895, ...}
effective_mhz = board.effective_core_mhz(cal_card)  # Uses calibrated value
ms_calibrated = board.ms(cycles, cal_card)
```

## Occupancy Calculation

The `occupancy()` method calculates CTA residency per SM based on resource limits:

```python
board = BoardConfig.from_profile("rtx5090")

# Calculate occupancy for a kernel configuration
occ = board.occupancy(
    threads_per_cta=256,      # Threads per CTA
    regs_per_thread=128,      # Registers per thread
    smem_bytes=64 * 1024      # Shared memory per CTA in bytes
)

# Results
print(f"CTAs per SM: {occ.ctas_per_sm}")
print(f"Active warps per SM: {occ.active_warps_per_sm}")
print(f"Max concurrent CTAs (device): {occ.max_concurrent_ctas}")
print(f"Warps per CTA: {occ.warps_per_cta}")
print(f"Limiting factor: {occ.limiting_factor}")  # "warps", "regs", "smem", or "ctas"
print(f"Warp occupancy: {occ.warp_occupancy:.1%}")

# Wave calculations
total_ctas = 1024
waves = occ.waves(total_ctas)                    # Number of execution waves
efficiency = occ.tail_efficiency(total_ctas)     # Last wave packing efficiency
```

**Occupancy limits:**
- **CTAs:** Max 24 CTAs per SM (SM120)
- **Warps:** Max 48 warps per SM → limits CTAs based on `threads_per_cta`
- **Registers:** 65536 regs per SM → limits CTAs based on `regs_per_thread`
- **Shared memory:** 101376 bytes per SM → limits CTAs based on `smem_bytes`

**Example limiting factors:**

```python
# Warp-limited (threads_per_cta=1024, warps=32, 48/32=1 CTA)
occ1 = board.occupancy(1024, 64, 16*1024)
assert occ1.limiting_factor == "warps"
assert occ1.ctas_per_sm == 1

# Register-limited (regs_per_thread=255, need 255*32=8160 per warp)
occ2 = board.occupancy(256, 255, 16*1024)
assert occ2.limiting_factor == "regs"

# Shared memory-limited (smem_bytes=96KB > 101KB/2)
occ3 = board.occupancy(256, 64, 96*1024)
assert occ3.limiting_factor == "smem"
assert occ3.ctas_per_sm == 1
```

## Examples from Real Profiles

### RTX 5090 Profile

```json
{
  "name": "NVIDIA GeForce RTX 5090",
  "sm": 120,
  "sms": 170,
  "mhz": {"core": 2900, "interconnect": 2900, "l2": 2900, "dram": 1750},
  "l2": {"partitions": 24, "sets": 2048, "ways": 16, "line_bytes": 128, "sector_bytes": 32},
  "dram": {"channels": 16, "bytes_per_burst": 32, "ticks_per_burst": 1},
  "tensor_rates": {
    "bf16_k16": 512, "fp16_k16": 512, "fp8_k32": 1024,
    "int8_k32": 1024, "int4_k64": 2048
  }
}
```

**Computed values:**
- L2 capacity: 24 × 2048 × 16 × 128 = 100,663,296 bytes (~96 MB)
- DRAM bandwidth: 16 × 32 × 1750 / 1000 = 896 GB/s

### SM120 Reference Profile

The SM120 defaults in `hardware_model.py` serve as the architecture reference. Any parameter not specified in a hardware JSON file inherits from these defaults.

**Usage pattern:**
1. Hardware JSON specifies only deltas from SM120 baseline
2. `BoardConfig.from_hardware()` merges JSON with defaults
3. Result is a complete, validated configuration

## Troubleshooting

### Profile Not Found

```
ValueError: Unknown hardware profile 'my_gpu'
```

**Solution:** Ensure `model/hybrid/hardware/my_gpu.json` exists and is valid JSON.

### Validation Errors

```
ValueError: Expected positive integer sms, got 0
```

**Solution:** Check all required parameters are positive integers/floats as expected.

### Tensor Rate Missing

```
ValueError: Precision 'fp16_k16' not supported by my_gpu
```

**Solution:** Add the precision to your profile's `tensor_rates` dictionary.

### Occupancy Errors

```
ValueError: CTA threads (2048) exceed SM thread limit (1536)
```

**Solution:** Reduce `threads_per_cta` to fit within `warps_per_sm * warp_size`.

## Reference Files

- **BoardConfig implementation:** `model/hybrid/hardware_model.py`
- **Hardware profiles:** `model/hybrid/hardware/*.json`
- **Core Hardware class:** `model/hybrid/core.py`
- **Cache simulator:** `model/hybrid/cache_sim.py`

## Next Steps

1. Review existing hardware profiles in `model/hybrid/hardware/`
2. For new hardware: create profile JSON and validate with `BoardConfig.from_hardware()`
3. Create calibration card for your hardware (see [Calibration and Validation Workflow Guide](guide_calibration_validation.md))
4. Use `BoardConfig` in your workload evaluator (see [New Workload Development Guide](guide_new_workload.md))
