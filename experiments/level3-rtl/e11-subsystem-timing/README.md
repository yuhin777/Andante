# Internal check · RTL subsystem timing and backpressure

Archive ID **E11** belongs to the earlier numbering. See the [ID map](../../archive-ids.md).

Part of the [implementation and verification workflow](../../../doc/openbpu4/folded/verification.md#internal-implementation-checks).

**Timing and backpressure.** Use the [folded RTL benches](../../../doc/openbpu4/folded/verification.md#executable-rtl-coverage) for native K64, grouped score service, exact selection, DMA, admission, L2 and XRT. The [paired CSA replay](../e6-verilator/README.md) records complete launch and stage intervals separately.

Keep stimulus configurations and timing analysis here. Drive the existing RTL test infrastructure with known memory service and consumer backpressure.

Record command acceptance, final index visibility, barrier release, and slot reuse by group. Report first-group latency, steady-state interval, queue occupancy, and stalls under each service condition; see [E6 RTL kernel performance](../e6-verilator/README.md) for cluster context.

> [!NOTE]
> All cycle targets and crossover expressions below are **analytical/structural contracts**; no measured values from local `results/` directories appear here.

## Two-row implementation

Run the [engine sweep](../../../openbpu4/test/folded/engine/README.md#fixed-k-line-service) under Verilator for H32 and H64. Check first issue, steady refill, K slot occupancy, delayed lines and blocked stores. Use the [E6 XRT-wrapper simulations](../e6-verilator/README.md) to check contention with concurrent native TMA, tensor and scalar traffic. Report [board measurements](../e14-fpga/stream/README.md) separately. The [service derivation](../../../doc/openbpu4/folded/analysis.md) distinguishes score service from exposed refill stalls.
