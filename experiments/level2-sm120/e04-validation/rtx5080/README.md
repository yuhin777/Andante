# RTX 5080 SM120 validation protocol

Validate RTX 5080 simulator builds under a single frozen `libcudart.so` runtime, switching only `--gpgpu_clock_domains` across benchmark suites via the board presets staged by `model/build.sh rtx5080`.

Keep all raw measurements, Nsight traces, simulation logs, SHA-256 manifests, and run reports inside the gitignored `results/<run-id>/` directory in the main checkout. Never commit raw traces or measured tables to tracked repository files.

## Prerequisites

1. Build the RTX 5080 simulator alongside the RTX 5090 control from the shared Zenodo `record 21537301` pipeline:
   ```bash
   bash model/build.sh rtx5090 "$BUILD_5090"
   bash model/build.sh rtx5080 "$BUILD_5080"
   ```
2. Record board-level GPU clocks (`nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader,nounits -lms 10`) on the target RTX 5080 during each representative workload family to confirm or update `paper-e3`, `paper-e5`, and `sparse-5080`.

## Calibration and regression suites

| Suite | Purpose | Scripts and configuration |
| --- | --- | --- |
| Pointer-chasing memory probes | Measure L1 (`ca`), L2 (`cg`), and DRAM (`cg` + TLB pre-touch) latency on silicon vs `l1`/`l2_rop`/`dram_latency` | [`mem-latency-probe.cu`](mem-latency-probe.cu) (`nvcc -O3 -arch=sm_120a`) |
| Shared SM120 paper control (RTX 5090) | Verify zero regression on the six FlashGPU-Sim paper kernels (`m1760`, `m3072`, `m2048`, `gqa`, `rmsnorm`, `decode_rmsnorm`) | [RTX 5090 release-forward](../rtx5090/rtx5090-joint/release-forward.md) with `paper-e3` / `paper-e5` |
| Native RTX 5080 paper kernels | Evaluate non-sparse GEMM, Prefill GQA, and RMSNorm accuracy under the RTX 5080 preset (`84` SMs, `8` channels, `64 MiB` L2) | Same six binaries replayed under `$BUILD_5080/{paper-e3,paper-e5}` |
| Sparse attention wave boundary (`84` vs `86` CTAs) | Verify BF16/LSE numerics and active-cycle wave step across `q1` (`2` CTAs), `q42` (`84` CTAs), and `q43` (`86` CTAs) | [`generate-holdout.py`](generate-holdout.py) · [`score-prefix-5080.py`](score-prefix-5080.py) · [`measure-prefix.py`](../rtx5090/sparse/measure-prefix.py) |
| Andante SM120 overlay smoke | Confirm `-specialized_unit_1`/`2` availability, `is_sm120_target()`, `MMA_M16N8K64`, and sidecar hooks remain compatible | Overlay `andante-sm120` tests (`ordinary.ptx`, `private.ptx`, `index_gather.ptx`) |

## Prospective SHA-256 blind holdout procedure

1. Generate unseen `(42, 43)` prefix captures using `generate-holdout.py` and the **untimed** `attention_reference` executable only:
   ```bash
   python3 generate-holdout.py "$E1_DIR" "$APPS/attention_reference" "$OUT/seed-<N>" --seed <UNSEEN_SEED> --rows 42 43
   ```
2. Simulate all prefixes with the frozen `build-5080` runtime (`sparse-5080`), extract observer `active_cycles`, and verify BF16/LSE bounds with `score-prefix-5080.py`.
3. Write `predictions.csv`, record the UTC sealing timestamp, and compute `predictions.sha256` covering `predictions.csv`, capture `manifest.json` files, simulation logs, observer `.so`, and staged `gpgpusim.config` files **before** invoking any timed native run.
4. Unseal and measure native RTX 5080 latency via `measure-prefix.py` (21 alternating blocks with `nsys` SQLite export and L2 sweep checks), re-verify `sha256sum -c predictions.sha256`, and score with `score-prefix-5080.py --blocks`. Never re-tune simulator parameters after unsealing; if a model revision is ever needed, generate fresh unseen seeds.
