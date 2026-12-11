# SM120 CUDA occupancy probe and admission rule check

This directory calibrates and checks the occupancy and board-profile admission rules in [`model/sm120/engine.md`](../../../../../model/sm120/engine.md) against a physical RTX 5090 (SM120) via CUDA Runtime API queries. Store all measured probe outputs, fitted profiles, logs, and run reports (`RUN.md`) in the main checkout's local (gitignored) directory under `experiments/level2-sm120/e04-validation/results/<run-id>/`, following [experiments/run-record.md](../../../../run-record.md).

## Files

| File | Role |
| --- | --- |
| [probe.cu](probe.cu) | Queries `cudaDeviceGetAttribute`, `cudaGetDeviceProperties`, `cudaFuncGetAttributes`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, and `cudaOccupancyAvailableDynamicSMemPerBlock`, emitting JSON to stdout |
| [build.sh](build.sh) | Builds `probe` with CUDA 13.0 (`nvcc -std=c++17 -O3 -arch=sm_120a`), linking separate `-maxrregcount` translation units alongside forced-pressure, `__launch_bounds__`, and static-SMEM kernels |
| [compare.py](compare.py) | Standard-library-only analyzer that extracts device facts, exhaustively fits allocation rules against the occupancy sweep under `engine.md` per-partition register admission (with the SM-wide register pool retained as a reported alternative), emits profile/template/plan JSON artifacts, and optionally cross-checks `python3 -B -m model.sm120 occupancy` |

## Methodology

1. **Device attributes**: `probe.cu` queries CUDA device properties and `cudaDeviceGetAttribute` counts/limits (`multiProcessorCount`, `warpSize`, `maxThreadsPerBlock`, `maxThreadsPerMultiProcessor`, `maxBlocksPerMultiprocessor`, `maxRegistersPerMultiprocessor`, `maxRegistersPerBlock`, `maxSharedMemoryPerMultiprocessor`, `maxSharedMemoryPerBlock`, `maxSharedMemoryPerBlockOptin`, `reservedSharedMemoryPerBlock`, `clockRate`, `memoryClockRate`, `computeCapabilityMajor`/`Minor`, `l2CacheSize`). Runtime clocks are recorded separately via `nvidia-smi -q`.
2. **Occupancy sweep**: Kernels spanning static shared-memory sizes, forced register pressure, `__launch_bounds__`, and `-maxrregcount` caps are inspected with `cudaFuncGetAttributes` (actual `numRegs` and `sharedSizeBytes`) and swept across aligned and unaligned block sizes, static/dynamic shared-memory combinations (with `cudaFuncAttributeMaxDynamicSharedMemorySize` opted in up to `maxSharedMemoryPerBlockOptin - sharedSizeBytes`), and `cudaFuncAttributePreferredSharedMemoryCarveout` settings (default vs `100`, plus diagnostic carveout percentages).
3. **Exhaustive fit and model check**: `compare.py` searches candidate integer values for `partitions_per_sm`, `reg_alloc_unit`, `smem_alloc_unit`, `smem_reserved_per_block`, and `smem_per_sm` against the `engine.md` per-partition admission formula, checks uniqueness across the searched ranges, retains the legacy SM-wide register pool as a comparative alternative, evaluates boundary checks (`> maxThreadsPerBlock`, `> maxSharedMemoryPerBlockOptin`, `> func.maxThreadsPerBlock`), and compares against `python3 -B -m model.sm120 occupancy`.

## Commands

Build and run the probe on the physical RTX 5090 (`ssh 5090`, CUDA 13.0 toolkit):

```bash
CUDA_HOME=/data/andante-capture/cuda-13.0 OUT_DIR=/data/andante-stage1/<run-id>/build \
  bash experiments/level2-sm120/e04-validation/native/occupancy/build.sh
/data/andante-stage1/<run-id>/build/probe > /data/andante-stage1/<run-id>/probe.json
```

Analyze fetched `probe.json` anywhere (Python 3.10+ stdlib only) and optionally cross-check `model.sm120 occupancy`:

```bash
python3 -B experiments/level2-sm120/e04-validation/native/occupancy/compare.py \
  <results-dir>/probe.json \
  --run-id <run-id> \
  --out-dir <results-dir> \
  [--cross-check-repo .] [--overwrite]
```

Or run the CLI cross-check directly:

```bash
python3 -B -m model.sm120 occupancy \
  <results-dir>/occupancy-cross-check-plan.json \
  <results-dir>/profile-rtx5090-admission.json
```

## Outputs

When `--out-dir` is passed, `compare.py` writes outputs exclusively (failing if a target file already exists unless `--overwrite` is given):

- `profile-fragment.json`: partial `andante.sm120.profile.v3` JSON containing all `device_attribute` and `fit` board entries grounded by the run.
- `profile-rtx5090-admission.json`: complete `andante.sm120.profile.v3` skeleton combining the `device_attribute` and `fit` entries with `assumption` placeholders (`evidence: ""`) for unmeasured timing, launch, and memory-path parameters.
- `occupancy-compare.json`: exhaustive parameter-search results, primary per-partition `engine.md` agreement and mismatch report, SM-wide register pool alternative comparison, `boundary_checks` agree/mismatch counts, carveout comparison summary, and optional CLI cross-check summary.
- `occupancy-templates.json`: deduplicated launchable CTA templates (`threads`, `regs_per_thread`, `static_smem`, `dynamic_smem`, `device_occupancy`).
- `occupancy-cross-check-plan.json`: batched valid `andante.sm120.plan.v3` (`interval.graph_launch = false`, `buffers = {}`) covering all sweep points (1-CTA grid per template) for `python3 -B -m model.sm120 occupancy`.
- `model-occupancy-crosscheck.json` (when `--cross-check-repo` is supplied): per-point cross-check report from `python3 -B -m model.sm120 occupancy`.

## What is device fact vs fitted allocation rule vs assumption

1. **Reported device facts (`source: "device_attribute"`)**: Read directly from `cudaDeviceGetAttribute`:
   - `sms` (`cudaDevAttrMultiProcessorCount`)
   - `warp_size` (`cudaDevAttrWarpSize`)
   - `max_threads_per_block` (`cudaDevAttrMaxThreadsPerBlock`)
   - `max_blocks_per_sm` (`cudaDevAttrMaxBlocksPerMultiprocessor`)
   - `max_warps_per_sm` (`cudaDevAttrMaxThreadsPerMultiProcessor / cudaDevAttrWarpSize`)
   - `regs_per_sm` (`cudaDevAttrMaxRegistersPerMultiprocessor`)
   - `smem_per_sm` (`cudaDevAttrMaxSharedMemoryPerMultiprocessor`)
   - `smem_per_block_optin` (`cudaDevAttrMaxSharedMemoryPerBlockOptin`)
   - `smem_reserved_per_block` (`cudaDevAttrReservedSharedMemoryPerBlock`)
2. **Derived allocation rules (`source: "fit"`)**: Fitted by exhaustive integer search over the occupancy sweep (with sweep evidence recording the run ID):
   - `partitions_per_sm`: partition count under per-partition register admission (`floor(P * floor((regs_per_sm // P) / reg_per_warp) / warps)`).
   - `reg_alloc_unit`: per-warp register allocation granularity.
   - `smem_alloc_unit`: per-CTA shared-memory allocation granularity.
   - `compare.py` also verifies that the sweep-fitted `smem_reserved_per_block` and `smem_per_sm` equivalence interval match the corresponding `device_attribute` entries.
3. **Unmeasured / placeholder entries (`source: "assumption"`, `evidence: ""`)**: `core_mhz`, `max_regs_per_thread`, `barriers_per_cta`, `grid_launch_cycles`, `cta_launch_cycles`, `cta_dispatch_q16`, `issue_per_partition`, `barrier_release_cycles`, `barrier_cycles_per_warp`, `graph_launch_cycles`, `arbitration`, `units`, and the memory-path parameters (`l2_mhz`, `dram_mhz`, `l2_partitions`, `l2_sets`, `l2_ways`, `l2_mshrs`, `l2_merge_limit`, `l2_lookup_queue`, `l2_hash`, `dram_channels`, `rop_cycles`, `return_cycles`, `dram_latency_q16`, `dram_service_q16`, `sm_sector_q16`, `sm_line_q16`, `sm_queue_sectors`, `l2_writeback_entries`, `dram_banks`, `dram_row_bytes`, `dram_row_miss_q16`, `dram_row_window`) remain assumptions in `profile-rtx5090-admission.json` until calibrated by dedicated timing and memory probes.

Recorded measurements and run summaries live locally under `experiments/level2-sm120/e04-validation/results/<run-id>/RUN.md` (not tracked in Git).
