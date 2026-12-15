# E11. RTL subsystem timing and backpressure

**Timing and backpressure.** Use the [folded RTL benches](../../../doc/andante-openbpu4/verification.md#executable-rtl-coverage) for native K64, grouped score service, exact selection, DMA, admission, L2 and XRT. The [paired CSA replay](../e12-kernel-performance/v2/README.md) records complete launch and stage intervals separately.

Keep stimulus configurations and timing analysis here. Drive the existing RTL test infrastructure with known memory service and consumer backpressure.

Record command acceptance, final index visibility, barrier release, and slot reuse by group. Report first-group latency, steady-state interval, queue occupancy, and stalls under each service condition; see [E12 RTL kernel performance](../e12-kernel-performance/README.md) for cluster context.

> [!NOTE]
> All cycle targets and crossover expressions below are **analytical/structural contracts**; no measured values from local `results/` directories appear here.

## Two-row implementation

Run the [engine sweep](../../../test/openbpu4_andante/engine/README.md#fixed-k-line-service) under Verilator for H32 and H64. Check first issue, steady refill, K slot occupancy, delayed lines and blocked stores. Use the [same XRT images as E12](../e12-kernel-performance/v2/README.md) to check contention with concurrent native TMA, K16 and scalar traffic. The [service derivation](../../../doc/andante-openbpu4/analysis.md) distinguishes score service from exposed refill stalls.
