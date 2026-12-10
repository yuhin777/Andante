# OpenBPU4 Trimmed RTL Simulation Plan: Baseline vs. Andante

This trimmed Verilator RTL simulation plan compares the production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) across `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (serial IDX and lookahead-overlapped IDX). It reduces simulation time by combining `2`-wave-per-core trimming (`Q = 2 * NUM_CORES`, plus `Q = 1` decode and `1-core Q = 3` holdouts) with ratio-preserving scan/attention co-scaling above hardware selector thresholds (`J >= 1,024 > 512` for CSA; `b >= 32..128 > 15` and `R >= 8` for MSA). All ratios and targets below are analytical/structural, and no measured values from local `results/` directories appear here.

## Hardware configurations

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 | SIMT FPU PEs per core | Arms | Role |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 2-core (U250) | `2` | `2` | `128 KiB` | `4` FMA, `1` DIV/SQRT, `4` CVT, `4` NCP | `ENABLE_IDX=0, 1` | Default multi-core sweep |
| 4-core (Sim) | `4` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Full-width anchor & 4-core L2 contention |
| 1-core (control) | `1` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Slot-0 parity-wrap (`Q=3`) & edge checks |

## Workload configurations

| Workload | Hardware profiles | Parameters | Arms | Why this scale | Status |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek CSA (4× co-scaled)** (`mode=1`) | `2-core`, `4-core`, `1-core` | `H = 32 Ki` (`J = 8,191..8,192` on `2-core Q=4`; `8,190..8,192` on `4-core Q=8`), `1` BF16 attention batch (`16` heads, `D = 512`, `L = 640`), `2 queries/core` prefill, `Q = 1` decode, `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Exact `1.600` `IDX/Attn` beat ratio (`30` radix merges, `1,024 B`/token gathers, `81,920 B`/head KV) at `4×` fewer cycles/row (`64×–128×` vs `128q 128 Ki`) | Planned (`-DATTN_BATCHES` in `csa/`) |
| **DeepSeek CSA (index-only)** (`mode=1`, `--index-only`) | `2-core`, `4-core` | `H in {4 Ki, 16 Ki, 32 Ki}` (`J in {1024, 4096, 8192}`), `Q = 1` and `2 queries/core` | `native`, `overlapped IDX` | Isolates scoring offload, `2/14/30` radix merge rounds, and DDR score-spill removal without attention runtime | Available on `main` (`csa/replay.py --index-only`) |
| **DeepSeek CSA (full 64-head)** (`mode=1`) | `1-core`, `2-core`, `4-core` | `H in {32 Ki, 128 Ki}`, `4` batches (`64` heads, `D = 512`, `L = 640`), `Q = 1` and `2 queries/core` + `1-core Q = 2, 3` | `native`, `serial IDX`, `overlapped IDX` | Periodic unscaled anchor checking that `4×` co-scaled CSA preserves `native / serial IDX`, `serial IDX / overlapped IDX`, `native / overlapped IDX` and `128`-query forecasts | Available on `main` (`csa/matrix.py --suite calibration`) |
| **MiniMax MSA (32× co-scaled)** (`mode=0`) | `2-core`, `4-core`, `1-core` | `R = 8`, `b = 128` (`H = 16,512`, `J = 16,384`, `16` exported IDs oracle-checked), `H_attn = 8`, `D = 128`, `K_sel = 4`, `2 jobs/core` (shared-KV & distinct-KV) + `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` | Matches `128 Ki` MSA dot ratio (`0.500` vs `0.4995`), `113` Top-15 replacements, zero `M=8` padding, `32×` less work/job | Planned (`e12-kernel-performance/msa/`) |
| **MiniMax MSA (index-only)** (`mode=0`, `index-only`) | `2-core` | `R in {1, 8, 16}`, `b = 64` (`H = 8,320`, `J = 8,192`) | `native`, `overlapped IDX` | Isolates multi-row Key-stream amortization and `4×` native `M=8` padding at `R = 1` | Planned (`e12-kernel-performance/msa/`) |
| **Controls** (Idle-IDX, edge/ties) | `2-core`, `4-core`, `1-core` | Native kernel with `--enable-idx` (`0`-cycle delta); CSA `H = 2,331 Q = 3`, `H = 2,052 --ties`; MSA equal-score ties | `native` (`IDX=0/1`), `native` vs. `overlapped IDX` | Verifies zero idle regression and tie-breaking / short-tail correctness | Available on `main` for CSA; planned for MSA |

For standalone Group II, dual-fire/SMEM arbitration, and AXI backpressure sweeps, see [E11 subsystem timing](../e11-subsystem-timing/README.md).

## Measurement and reporting

- **Timing & attribution:** Record `launch` and `sparse` intervals per [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries); report `native / serial IDX` (offload + Top-K), `serial IDX / overlapped IDX` (lookahead overlap), and `native / overlapped IDX` (combined).
- **Correctness gate:** Require bitwise score/rank, ascending IDs, every DXA KV gather `(addr, row, len)`, BF16 output & FP32 LSE match, `first_err_o == 0`, and drained AXI/L2 before timing.
- **Counters:** Capture `core_perf_t`, `idx_totals_t` / `idx_snapshot_t` (`simul_k16_idx_k64_cnt`, `stall_*_cnt`), and `l2_idx_perf_o` (per-source hits/misses/joins, AXI bytes) per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters).
- **Separation & archival:** Keep trimmed `2`-wave cycles, calibrated `128`-query forecasts, full-attention anchors, and analytical predictions separate; archive under local `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/` using [run-record.md](../../run-record.md).
