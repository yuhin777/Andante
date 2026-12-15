# E11. RTL subsystem timing and backpressure

**Timing and backpressure.** Use the [folded RTL benches](../../../doc/andante-openbpu4/verification.md#executable-rtl-coverage) for native K64, grouped score service, exact selection, DMA, admission, L2 and XRT. The [paired CSA replay](../e12-kernel-performance/folded/README.md) records complete launch and stage intervals separately.

Keep stimulus configurations and timing analysis here. Drive the existing RTL test infrastructure with known memory service and consumer backpressure.

Record command acceptance, final index visibility, barrier release, and slot reuse by group. Report first-group latency, steady-state interval, queue occupancy, and stalls under each service condition; see [E12 RTL kernel performance](../e12-kernel-performance/README.md) for cluster context.

> [!NOTE]
> All cycle targets and crossover expressions below are **analytical/structural contracts**; no measured values from local `results/` directories appear here.

## Two-row implementation

Run the [engine sweep](../../../test/openbpu4_andante/engine/README.md#fixed-k-line-service) under Verilator for H32 and H64. Check first issue, steady refill, K slot occupancy, delayed lines and blocked stores. Use the [same XRT images as E12](../e12-kernel-performance/folded/README.md) to check contention with concurrent native TMA, K16 and scalar traffic. The [service derivation](../../../doc/andante-openbpu4/analysis.md) distinguishes score service from exposed refill stalls.

## Revision 1 hardware configurations

The following legacy sweeps and counter names belong to `ENABLE_IDX=1`. They do not describe the two-row engine.

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 | Arms | Role |
| --- | ---: | ---: | ---: | --- | --- |
| 2-core (U250) | `2` | `2` | `128 KiB` | `ENABLE_IDX=1` (`0` where native arb. applies) | Default multi-core sweep |
| 4-core (Sim) | `4` | `4` | `256 KiB` | `ENABLE_IDX=1` (`0` where native arb. applies) | Full-width & 4-core contention |
| 1-core / unit | `1` / unit | `2, 4` | `256 KiB` / `—` | `ENABLE_IDX=1` (`0` where native arb. applies) | Isolated Group II & unit benches |

## Workload configurations

| Sweep | Scope | Legal parameters & structural targets |
| --- | --- | --- |
| **Group II & selector** | `idx_ctrl`, `issue`, `reduce`, `select` | CSA `J in {0, 1024..8192}` with `2×256` Rank SRAM and forced `csa_rsv_ready_o = 0` stalls (structural targets: `T_C = 648/1160`, merge `<= 7,058` edges). |
| **Dual-fire & arbitration** | `tc_dot_array`, `smem_fabric`, `cmd_router` | Concurrent native `K16` (`wide_beat`), bursty native `K64` (`fp4_beat`), and disjoint vs. same-row `TC > TMA > IDX > LSU` SMEM accesses (`simul_k16_idx_k64_cnt > 0`, `stall_native_prio_cnt`, `stall_smem_grant_cnt`, `e_ack` alignment). |
| **AXI backpressure** | `l2_cache`, `idx_fetch` | Deterministic read spacing `d in {4, 8, 16}` clocks/64 B beat + controlled `m_axi_arready` / `m_axi_rvalid` stalls with concurrent `TMA + IDX` (`overlapped IDX` vs. `serial IDX`, sweeping across `D(17, d) = 17d + 16`). |

## Telemetry and archival

Verify `idx_drained_o`, `l2_drained_o`, `cta_clear` quiescence, and golden-oracle outputs while recording `idx_time_t`, `idx_totals_t` / `idx_perf_t`, and `l2_idx_perf_o` per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters). Archive raw logs and run reports outside Git under local `experiments/level3-rtl/e11-subsystem-timing/results/<run-id>/` following [run-record.md](../../run-record.md).
