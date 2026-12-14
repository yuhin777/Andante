# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/andante-sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Score selection](frontend/prefill.py) | Compute causal limits, replay ordered scores and count group stops and final merges for each tile. |
| [Direct fill and completion](frontend/dma.py) | Model sector delivery and slot reuse. Check writer retirement, visibility, cancellation and failure. |
| [Request service](prefill.py) | Charge tile bodies and retirement, compute traffic and compare the three-stage native estimate and simulated rate with measured throughput. |
| [v4 scheduler](runtime/) | Overlap scans with native work across requests and account for shared bandwidth, writer visibility and the last reader. |
| [Build helper](predict.py) | Ask Make to update the C++17 scheduler before replay. |

The [selected comparison](../../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison)
runs nine nominal cases. The [full E7 study](../../experiments/level2-sm120/e07-design-space/README.md#request-throughput)
varies clock, link service, traffic and selector timing on the same implementation.
The [seven-profile replay](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md)
adds A.X-K2 at 256 Ki and dots3-note-prev with BF16 KV at 512 Ki. Each added
input offset uses its own E5 selector trace and measured native pipeline.
The native error check applies only to the RTX 5090 estimate. Projected speedups
depend on the [shared clock and locality assumptions](../../experiments/level2-sm120/e07-design-space/README.md#scheduling-and-traffic-assumptions).

See the [model entry point](../README.md) for build and test commands.
