# E12. RTL kernel performance

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md), use the [E5](../../level2-sm120/e05-operator/README.md) event definitions, and compare production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) across `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (serial IDX and lookahead-overlapped IDX).

Use [simt-fpu/](simt-fpu/) for matched scalar FP microbenchmarks, [openbpu4_cycles.py](openbpu4_cycles.py) for the analytical model under [analysis.md](../../../doc/andante-openbpu4/analysis.md), [csa/](csa/) for the executable CSA replay and [calibrated model](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model), and [msa/](msa/) for the executable MiniMax MSA replay.

> [!NOTE]
> All cycle targets and ratios below are **analytical/structural**, with no measured values from local `results/` directories.

## Hardware configurations

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 | SIMT FPU PEs per core | Arms | Role |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 2-core (U250) | `2` | `2` | `128 KiB` | `4` FMA, `1` DIV/SQRT, `4` CVT, `4` NCP | `ENABLE_IDX=0, 1` | Default multi-core sweep |
| 4-core (Sim) | `4` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Full-width anchor & 4-core L2 contention |
| 1-core (control) | `1` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Slot-0 parity-wrap (`Q=3`) & edge checks |

## Paired operator replays

At final context `32 Ki` and `128 Ki` original tokens, the full-scale reference cached prefill covers the last `128` consecutive queries `[H-128, H)` and single-query decode computes the final query `H-1` ([proposal.md](../../../doc/andante-openbpu4/proposal.md), [analysis.md](../../../doc/andante-openbpu4/analysis.md), [verification.md](../../../doc/andante-openbpu4/verification.md)). **MiniMax M3 MSA** runs `4` KV streams, `16` attention heads/stream, `D = 128`, `128`-token blocks, up to `32` rows/job in prefill or `1` row/job in decode, and up to `15` historical winners + forced local block; **DeepSeek V4 Flash CSA** runs `64` index heads, `64` BF16 attention heads, `D = 512`, and `Top-512` compressed entries + `128`-token local window.

The trimmed Verilator simulation suite below combines `2`-wave-per-core execution (`Q = 2 * NUM_CORES`, plus `Q = 1` decode and `1-core Q = 3` holdouts) with ratio-preserving co-scaling above hardware selector thresholds (`J >= 1,024 > 512` for CSA; `b >= 32..128 > 15` and `R >= 8` for MSA).

| Workload | Hardware profiles | Parameters | Arms | Why this scale | Status |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek CSA (4× co-scaled)** (`mode=1`) | `2-core`, `4-core`, `1-core` | `H = 32 Ki` (`J = 8,191..8,192` on `2-core Q=4`; `8,190..8,192` on `4-core Q=8`), `1` BF16 attention batch (`16` heads, `D = 512`, `L = 640`), `2 queries/core` prefill, `Q = 1` decode, `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Exact `1.600` `IDX/Attn` beat ratio (`30` radix merges, `1,024 B`/token gathers, `81,920 B`/head KV) at `4×` fewer cycles/row (`64×–128×` vs `128q 128 Ki`) | Available (`csa/replay.py --attn-batches 1`, `csa/matrix.py --suite trimmed`) |
| **DeepSeek CSA (index-only)** (`mode=1`, `--index-only`) | `2-core`, `4-core` | `H in {4 Ki, 16 Ki, 32 Ki}` (`J in {1024, 4096, 8192}`), `Q = 1` and `2 queries/core` | `native`, `overlapped IDX` | Isolates scoring offload, `2/14/30` radix merge rounds, and DDR score-spill removal without attention runtime | Available on `main` (`csa/replay.py --index-only`) |
| **DeepSeek CSA (full 64-head)** (`mode=1`) | `1-core`, `2-core`, `4-core` | `H in {32 Ki, 128 Ki}`, `4` batches (`64` heads, `D = 512`, `L = 640`), `Q = 1` and `2 queries/core` + `1-core Q = 2, 3` | `native`, `serial IDX`, `overlapped IDX` | Periodic unscaled anchor checking that `4×` co-scaled CSA preserves `native / serial IDX`, `serial IDX / overlapped IDX`, `native / overlapped IDX` and `128`-query forecasts | Available on `main` (`csa/matrix.py --suite calibration`) |
| **MiniMax MSA (32× co-scaled)** (`mode=0`) | `2-core`, `4-core`, `1-core` | `R = 8`, `b = 128` (`H = 16,512`, `J = 16,384`, `16` exported IDs oracle-checked), `H_attn = 8`, `D = 128`, `K_sel = 4`, `2 jobs/core` (shared-KV & distinct-KV) + `2-core R = 1` decode (`Q = 1` shared-KV, `Q = 2` distinct-KV) + `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Matches `128 Ki` MSA dot ratio (`0.500` vs `0.4995`), `113` candidates after the 15-entry fill, full native `M=8` row utilization at `R=8`, `32×` less work/job | Available (`msa/replay.py`, `msa/matrix.py --suite trimmed`, `trimmed-4c`) |
| **MiniMax MSA (index-only)** (`mode=0`, `index-only`) | `2-core` | `R in {1, 8, 16}` at `b = 64` and `b in {32, 64, 128}` at `R = 8` (`Q = 4`) | `native`, `overlapped IDX` | Isolates multi-row Key-stream amortization, one live row per native `M=8` tile at `R = 1`, and history-length scaling (`32/64/128` blocks) | Available (`msa/replay.py --index-only`) |
| **Controls** (Idle-IDX, edge/ties) | `2-core`, `4-core`, `1-core` | Native kernel with `--enable-idx` (`0`-cycle delta); CSA `H = 2,331 Q = 3`, `H = 2,052 --ties`; MSA equal-score ties | `native` (`IDX=0/1`), `native` vs. `overlapped IDX` | Verifies zero idle regression and tie-breaking / short-tail correctness | Available (`csa/` and `msa/`) |

For standalone Group II, dual-fire/SMEM arbitration, and AXI backpressure sweeps, see [E11 subsystem timing](../e11-subsystem-timing/README.md).

## Measurement and reporting

- **Timing & attribution:** Record `launch` and `sparse` intervals per [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries) (complete-operator timing starts at query/cache preparation and is reported as pending for prepared-input fixtures); report `native / serial IDX`, `serial IDX / overlapped IDX`, and `native / overlapped IDX` speedups plus each design's clock when converting cycles to time.

- **Correctness gate & consumer control:** Require bitwise score/rank, exact ascending IDs, every DXA KV gather `(addr, row, len)`, BF16 output for both workloads and FP32 LSE for CSA, `first_err_o == 0`, and drained AXI/L2 before timing; replay frozen/recorded IDs only as an isolated consumer control, never as a complete speedup claim.

- **Counters:** Capture `core_perf_t`, `idx_totals_t` / `idx_snapshot_t` (`simul_k16_idx_k64_cnt`, `stall_*_cnt`), and `l2_idx_perf_o` (per-source hits/misses/joins, AXI bytes) per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters).

- **Separation & archival:** Keep trimmed `2`-wave cycles, calibrated `128`-query forecasts, full-attention anchors, and analytical predictions separate; archive under local `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/` using [run-record.md](../../run-record.md).
