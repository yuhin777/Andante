# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows to reach 128 Ki, 256 Ki, 512 Ki or 1 Mi tokens. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Score selection](frontend/prefill.py) | Compute causal limits, replay ordered scores and count group stops and final merges for each tile. |
| [Direct fill and completion](frontend/dma.py) | Model sector delivery and slot reuse. Check writer retirement, visibility, cancellation and failure. |
| [Request service](prefill.py) | Charge tile bodies and retirement, compute traffic and compare the three-stage native estimate and simulated rate with measured throughput. |
| [Batch scheduler](runtime/) | Finish all preparation before scanning. Overlap indexing and native mapping plus attention and account for shared bandwidth, writer visibility and the last reader. |
| [Build helper](predict.py) | Ask Make to update the C++17 scheduler before replay. |

Use the [finite batch](../../experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py)
for complete-operator timing. It selects continuous issue, models the
whole interval through the final output and uses the archived finite
Native graph as the comparator. [E5](../../experiments/level2-sm120/e5-projection/README.md)
pairs finite runs with [E4 measurements](../../experiments/level2-sm120/e4-operator/README.md).
The following throughput controls use v4.

The [selected comparison](../../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison)
runs nine nominal cases. The [full E7 study](../../experiments/level2-sm120/e07-design-space/README.md#request-throughput)
varies clock, link service, traffic and selector timing on the same implementation.
The [original seven-profile replay](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md)
adds A.X-K2 at 256 Ki and dots3-note-prev with BF16 KV at 512 Ki. Each added
input offset uses its own E5 selector trace and measured native pipeline.
The [full matrix](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md#full-matrix)
extends the same comparison to all four lengths. A 1 Mi scan can use all
65,536 key groups. The wider IDs leave the output format, number of rank
passes and modeled issue rates unchanged.
The native error check applies only to the RTX 5090 estimate. Projected speedups
depend on the [shared clock and locality assumptions](../../experiments/level2-sm120/e07-design-space/README.md#scheduling-and-traffic-assumptions).

The default `CIM_PROFILES` retain the historical four setup clocks per key.
For [continuous issue](../../doc/sm120/datapath.md#continuous-issue-model),
pass the corresponding `CONTINUOUS_PROFILES` entry to the DMA, selector and
tile models. Recompute stops before comparing request rates. The
[paired replay](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md#continuous-issue)
checks the original schedules and reuses the same E5 measurements.

See the [model entry point](../README.md) for build and test commands.
