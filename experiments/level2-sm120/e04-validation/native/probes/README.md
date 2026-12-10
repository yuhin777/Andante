# SM120 service and memory probes

This directory contains the native CUDA probes, build script, frozen calibration/held-out configuration roster, and summary analyzer for calibrating and cross-checking the RTX 5090 (SM120) timing and memory parameters in [`model/sm120/engine.md`](../../../../../model/sm120/engine.md) and [`model/sm120/memory.md`](../../../../../model/sm120/memory.md). Store all collected raw CSVs, logs, summaries, draft mappings, and run reports (`RUN.md`) only in the main checkout's local (gitignored) results directory under `experiments/level2-sm120/e04-validation/results/<run-id>/`, following [experiments/run-record.md](../../../../run-record.md).

## Files

| File | Role |
| --- | --- |
| [common.cuh](common.cuh) | Shared RTX 5090 device guards, `%globaltimer` / `%smid` / `clock64` ratio sampling, and CSV output helpers |
| [probe_clock.cu](probe_clock.cu) | Sustained clock-regime probe measuring `clock64() / %globaltimer` across single-CTA compute, full-SM compute, and full-SM memory workloads |
| [sample_clock.py](sample_clock.py) | Runs `probe_clock` while concurrently polling `nvidia-smi` for P-state, SM/memory clocks, power, temperature, and clock throttle reasons |
| [probe_units.cu](probe_units.cu) | Measures dependent chain latency (`FFMA`, `IMAD`, `MUFU_SIN`, `MUFU_EX2`, `HMMA_BF16`, `MMA_FP8`), independent throughput across `1..12` warps/partition, mixed-pair interference, and intra/multi-CTA partition arbitration |
| [probe_launch.cu](probe_launch.cu) | Measures CUDA graph empty-kernel chain intervals (`grid_launch_cycles`), CTA dispatch/stagger (`cta_launch_cycles`, `cta_dispatch_per_cycle`), and `__syncthreads()` release latency (`barrier_release_cycles`) |
| [probe_memory.cu](probe_memory.cu) | Measures pointer-chase latency vs footprint/burst, `cudaMemcpyDeviceToDevice` vs copy/read kernels, fixed-useful-bytes stride/permutation sweeps, store/writeback contrasts, `linear` vs `xor7` L2 partition/set conflicts, MSHR merge scaling, and co-running compute+memory grids |
| [build.sh](build.sh) | Builds all four probe binaries with CUDA 13.0 (`nvcc -std=c++17 -O3 -arch=sm_120a`) |
| [roster.json](roster.json) | Frozen calibration vs held-out control configuration roster (`calibration` and `held_out` roles, target parameters, metrics, and units) |
| [summarize.py](summarize.py) | Standard-library-only analyzer validating collected CSVs against `roster.json` and computing `median`, `MAD`, `min`, `max`, and `n` plus a draft probe-to-profile mapping |

## Methodology

1. **Frozen roster prior to inspection**: Every probe configuration is pre-registered in `roster.json` as either `calibration` or `held_out` (unseen warp counts, unseen SFU/mixed pairs, unseen graph lengths and CTA geometries, unseen chase/copy/stride sizes, and co-running compute+memory grids). The SHA-256 digest of `roster.json` is recorded in `RUN.md` before collected results are inspected.
2. **Clock regime**: Where clock locking (`nvidia-smi -lgc`) is not permitted, `probe_clock` + `sample_clock.py` establishes the sustained P0 operating clock via device `clock64() / %globaltimer` ratios paired with concurrent `nvidia-smi` telemetry; each service/memory probe also records per-run `aux_mhz` alongside its primary metric.
3. **Compiler and placement checks**: Compute and barrier kernels check `cudaFuncGetAttributes` (`numRegs`, `localSizeBytes`) and `cuobjdump --dump-sass` to prevent dead-code elimination, strength-reduction surprises, or silent register spills; multi-SM probes check `%smid` coverage and exact arithmetic/checksum validation. In `mixed_pair_kernel`, divergent warp groups (`MODE_SPLIT_WARPS`) synchronize at entry and exit using `__syncthreads_and` plus per-warp shared flags consumed by `threadIdx.x == 0` before reading `clock64()`, preventing `ptxas`'s `BAR.SYNC.DEFER_BLOCKING` optimization from letting fast warps sample timestamps before slower warps finish.
4. **Robust summary statistics**: Each configuration runs warmup iterations followed by repeated trials; `summarize.py` reports `median`, raw median absolute deviation (`MAD`), `min`, `max`, and sample count `n` for every `(config_id, metric, unit)`. Passing `--mixed-only` to `probe_units` and `--subprobe mixed_pairs` to `summarize.py` runs and checks only the mixed-pair subset.

## Commands

Build and collect on the physical RTX 5090 (`ssh 5090`, CUDA 13.0 toolkit):

```bash
CUDA_HOME=/path/to/cuda-13.0 OUT_DIR=/data/andante-stage1/<run-id>/build \
  bash experiments/level2-sm120/e04-validation/native/probes/build.sh
python3 experiments/level2-sm120/e04-validation/native/probes/sample_clock.py \
  /data/andante-stage1/<run-id>/build/probe_clock <raw-dir>
/data/andante-stage1/<run-id>/build/probe_units  > <raw-dir>/units_probe.csv  2> <raw-dir>/units_probe.log
/data/andante-stage1/<run-id>/build/probe_launch > <raw-dir>/launch_probe.csv 2> <raw-dir>/launch_probe.log
/data/andante-stage1/<run-id>/build/probe_memory > <raw-dir>/memory_probe.csv 2> <raw-dir>/memory_probe.log
```

Summarize fetched CSVs anywhere (Python 3.10+ stdlib only, failing if outputs exist unless `--overwrite` is passed):

```bash
python3 -B experiments/level2-sm120/e04-validation/native/probes/summarize.py \
  experiments/level2-sm120/e04-validation/native/probes/roster.json \
  <raw-dir> [--out-dir <results-dir>] [--overwrite]
```

## Outputs

When run on a results directory containing `clock_probe.csv`, `clock_nvsmi.csv`, `clock_probe.log`, `units_probe.csv`, `launch_probe.csv`, and `memory_probe.csv`, `summarize.py` writes:

- `summary.json`: structured summary (`coverage`, `clock_regime`, `entries` with `median`, `mad`, `min`, `max`, `n`, `aux_mhz_median`, and `auxiliary_metrics`).
- `summary.csv`: flat fitting-ready table of all primary roster metrics.
- `mapping_draft.json` and `mapping_draft.md`: draft mapping from probe configurations to `engine.md` and `memory.md` board profile entries.

## Fact vs fit vs assumption

1. **Reported device facts (`device_attribute`)**: Static hardware capacities and driver limits from `cudaDeviceGetAttribute` (calibrated separately by [occupancy/](../occupancy/README.md)).
2. **Observed probe measurements (`probe`)**: Direct hardware observations reported here (`core_mhz` sustained operating point, dependent instruction latencies, barrier release slopes, arbitration ordering ratios, pointer-chase latencies, streaming bandwidths, and L2 conflict behaviors).
3. **Fitted parameters (`fit`)**: Model parameters derived by matching `engine.md` and `memory.md` simulation predictions against calibration probe metrics (completed after the memory simulator path lands, then tested blind against `held_out` configurations).
4. **Remaining assumptions (`assumption`)**: Any structural parameters not yet uniquely pinned by a dedicated probe (such as unprobed cache replacement nuances or queue tie-breakers) remain documented assumptions until isolated by a focused probe and test.

Recorded measurements, SHA-256 manifests, summaries, and `RUN.md` live locally under `experiments/level2-sm120/e04-validation/results/<run-id>/` (not tracked in Git).
