# E12. RTL kernel performance

Use the [E12 protocol](../../../doc/andante-openbpu4/experiments.md) for all RTL performance inputs and timing rules. For [Fast Iteration](../../../doc/andante-openbpu4/experiments.md#fast-iteration), choose the CSA or BF16 diagnostic according to the change. Reserve the [four comparison arms](../../../doc/andante-openbpu4/experiments.md#paired-replay) for [Full Architecture Evaluation](../../../doc/andante-openbpu4/experiments.md#full-architecture-evaluation). The historical drivers below do not implement these V2 replays.

**V2 pair.** The [paired V2 driver](v2/README.md) builds a shared Main section for Native and Andante, checks the active heads and records common-clock activity. Use the 24 Ki two-batch profile for CSA changes and the 14 Ki BF16 diagnostic for the alternate layout.

**Diagnostics.** [Short kernels](short/README.md) generate small launch plans, prepared index data, reference IDs and scan kernels. Partial heads and [historical matrix cases](../../../doc/andante-openbpu4/experiments.md#workload-matrix) stay outside the performance comparison.

**Legacy control.** For [revision 1 at 48 Ki](csa/README.md#measure-latency-and-interior-intervals), use `--suite balance` for four-row latency, `--suite interval` for eight-row interior gaps and `--suite interval-check` for an eight-row prediction checked on 32 rows. Each compares native, serialized IDX and lookahead IDX on two cores with one 16-head BF16 batch. Report [interior and finite timings](csa/interval.py) separately. The remaining sections describe revision 1.

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md), use the [E5](../../level2-sm120/e05-operator/README.md) event definitions, and compare production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) across `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (serial IDX and lookahead-overlapped IDX).

Use [simt-fpu/](simt-fpu/) for matched scalar FP microbenchmarks, [openbpu4_cycles.py](openbpu4_cycles.py) for the [revision 1 analytical model](../../../doc/andante-openbpu4/model.md#analytical-reference-from-pr-45), and [csa/](csa/) for the executable CSA replay harness and [model.md](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model).

> [!NOTE]
> All cycle targets and ratios below are **analytical/structural**, with no measured values from local `results/` directories.

## Hardware configurations

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 | SIMT FPU PEs per core | Arms | Role |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 2-core (U250) | `2` | `2` | `128 KiB` | `4` FMA, `1` DIV/SQRT, `4` CVT, `4` NCP | `ENABLE_IDX=0, 1` | Default multi-core sweep |
| 4-core (Sim) | `4` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Full-width anchor & 4-core L2 contention |
| 1-core (control) | `1` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Slot-0 parity-wrap (`Q=3`) & edge checks |

## Paired operator replays

At final context `32 Ki` and `128 Ki` original tokens, the full-scale reference cached prefill covers the last `128` consecutive queries `[H-128, H)` and single-query decode computes the final query `H-1` ([revision 1](../../../doc/andante-openbpu4/revision-1.md)). The [five-profile target](../../../doc/andante-openbpu4/README.md) requires a separate replay. **DeepSeek V4 Flash CSA** runs `64` index heads, `64` BF16 attention heads, `D = 512`, and `Top-512` compressed entries + `128`-token local window.

The trimmed Verilator simulation suite below combines `2`-wave-per-core execution (`Q = 2 * NUM_CORES`, plus `Q = 1` decode and `1-core Q = 3` holdouts) with ratio-preserving co-scaling above the hardware selector threshold (`J >= 1,024 > 512` for CSA).

| Workload | Hardware profiles | Parameters | Arms | Why this scale | Status |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek CSA (4× co-scaled)** (`mode=1`) | `2-core`, `4-core`, `1-core` | `H = 32 Ki` (`J = 8,191..8,192` on `2-core Q=4`; `8,190..8,192` on `4-core Q=8`), `1` BF16 attention batch (`16` heads, `D = 512`, `L = 640`), `2 queries/core` prefill, `Q = 1` decode, `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Exact `1.600` `IDX/Attn` beat ratio (`30` radix merges, `1,024 B`/token gathers, `81,920 B`/head KV) at `4×` fewer cycles/row (`64×–128×` vs `128q 128 Ki`) | Available (`csa/replay.py --attn-batches 1`, `csa/matrix.py --suite trimmed`) |
| **DeepSeek CSA (index-only)** (`mode=1`, `--index-only`) | `2-core`, `4-core` | `H in {4 Ki, 16 Ki, 32 Ki}` (`J in {1024, 4096, 8192}`), `Q = 1` and `2 queries/core` | `native`, `overlapped IDX` | Isolates scoring offload, `2/14/30` radix merge rounds, and DDR score-spill removal without attention runtime | Available on `main` (`csa/replay.py --index-only`) |
| **DeepSeek CSA (full 64-head)** (`mode=1`) | `1-core`, `2-core`, `4-core` | `H in {32 Ki, 128 Ki}`, `4` batches (`64` heads, `D = 512`, `L = 640`), `Q = 1` and `2 queries/core` + `1-core Q = 2, 3` | `native`, `serial IDX`, `overlapped IDX` | Periodic unscaled anchor checking that `4×` co-scaled CSA preserves `native / serial IDX`, `serial IDX / overlapped IDX`, `native / overlapped IDX` and `128`-query forecasts | Available on `main` (`csa/matrix.py --suite calibration`) |
| **Controls** (Idle-IDX, edge/ties) | `2-core`, `4-core`, `1-core` | Native kernel with `--enable-idx` (`0`-cycle delta); CSA `H = 2,331 Q = 3`, `H = 2,052 --ties` | `native` (`IDX=0/1`), `native` vs. `overlapped IDX` | Verifies zero idle regression and tie-breaking / short-tail correctness | Available on `main` |

For standalone Group II, dual-fire/SMEM arbitration, and AXI backpressure sweeps, see [E11 subsystem timing](../e11-subsystem-timing/README.md).

## Measurement and reporting

- **Timing & attribution:** Record `launch` and `sparse` intervals per [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries) (complete-operator timing starts at query/cache preparation and is reported as pending for prepared-input fixtures); report `native / serial IDX`, `serial IDX / overlapped IDX`, and `native / overlapped IDX` speedups plus each design's clock when converting cycles to time.

- **Correctness gate & consumer control:** Require bitwise score/rank, exact ascending IDs, every TMA KV gather `(addr, row, len)`, BF16 output & FP32 LSE match, `first_err_o == 0`, and drained AXI/L2 before timing; replay frozen/recorded IDs only as an isolated consumer control, never as a complete speedup claim.

- **Counters:** Capture `core_perf_t`, `idx_totals_t` / `idx_snapshot_t` (`simul_k16_idx_k64_cnt`, `stall_*_cnt`), and `l2_idx_perf_o` (per-source hits/misses/joins, AXI bytes) per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters).

- **Separation & archival:** Keep trimmed `2`-wave cycles, calibrated `128`-query forecasts, full-attention anchors, and analytical predictions separate; archive under local `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/` using [run-record.md](../../run-record.md).
