# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows to reach 128 Ki, 256 Ki, 512 Ki or 1 Mi tokens. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Score selection](frontend/prefill.py) | Compute causal limits, replay ordered scores and count group stops and final merges for each tile. |
| [Direct fill and completion](frontend/dma.py) | Model sector delivery and slot reuse. Check writer retirement, visibility, cancellation and failure. |
| [Request service](prefill.py) | Charge tile bodies and retirement, compute traffic and compare the three-stage native estimate and simulated rate with measured throughput. |
| [Batch scheduler](runtime/) | Finish all preparation before scanning. Overlap indexing and native mapping plus attention and account for shared bandwidth, writer visibility and the last reader. |
| [Build helper](predict.py) | Ask Make to update the C++17 scheduler before replay. |

## Choose a model

For new shared-heap runs, use [V10 request scheduling](heap.md#request-scheduling).
The tile generator returns both the records and the grid needed by the
runtime. Pass them together to both schedules. Record the selector, traffic
assumptions and input source with each run.

| Protocol | Use |
| --- | --- |
| [V10 shared heap](heap.md) | Evaluate streaming selection, eight ordered exports and the per-source memory scheduler. |
| [V9 cache sensitivity](../../doc/sm120/cache.md) | Test conditional changes in memory traffic during overlap. |
| [V8 contention](../../doc/sm120/contention.md) | Replay the watermark selector with separate Q and K phases. Use `--per-source` for the nominal comparison. |
| [V7 paired replay](../../experiments/level2-sm120/e5-projection/README.md#v7-replay) | Reproduce the frozen batch sweep and the original serving inputs under the [V7 service assumptions](../../doc/sm120/grid-service.md). |

Historical drivers retain their original protocols. Changing the selector
requires new timing records for both Andante arms.

## Experimental shared heap

The [opt-in heap model](heap.md) includes packed score evaluation, timed
selection, single-buffer ordering and V10 request scheduling. Its entry
points live in [heap.py](heap.py). Existing profiles and the default grid
retain their original selection and publication policy.

## Archived V6 replay

The [prepared sparse batch](../../experiments/level2-sm120/e07-design-space/sram-cim/prepared_batch.py)
uses the frozen selector traces and fresh, matched B=1 service measurements. It directly schedules all score tiles from
ready inputs, with zero preparation traffic. The [timing definition](../../doc/sm120/sram-cim-ppa.md#prepared-sparse-batch)
accounts for the required packed layout conversion and submission costs.

From the repository root, set `RESULTS` to the local
`experiments/level2-sm120/e07-design-space/results` directory and `OUT`
to a new output directory on the CPU replay host. Set `NATIVE` to the
prepared measurement root with a complete set of
`confirmed/<offset>/<context>/<workload>/run.json` captures.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
PYTHONPATH=. python3 -B "$sel/prepared_batch.py" \
  "$RESULTS/20261220-batch-final/input/fixture.json" \
  "$RESULTS/20261213-sm120-v4-only/verified/artifacts/out/scores.bin" \
  "$OUT" --jobs 2 --native-root "$NATIVE"
```

The driver writes `batches.csv` and `timelines.csv` for each offset at B=1
and the original batch size under nominal and all-external traffic.
For the prepared matrix, the driver checks the B=1 serial mapping and
attention markers and the recurring layout-copy samples on one RTX 5090.
It requires the original prepared input and winner digests for request zero
at all 84 offsets. The board and SHA-256 identify the fresh service source.
The separate `trace_board` and `trace_sha256` columns identify the earlier
confirmation paired with the selector inputs. Shared synthetic score streams
remain unchanged. The native batch durations never supply simulated service.

Omit `--native-root` only for the historical calibration control using stage
and conversion times from the older full-operator confirmations. The driver
reports Serial and Async independently. Pair a measured Native duration only
with the corresponding prepared-input case.

The [historical complete operator](../../experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py)
includes the preparation interval. Replay its archived Native graph and
its own calibrated timing inputs together. The current [E5](../../experiments/level2-sm120/e5-projection/README.md)
pairs prepared-input projections with [E4 measurements](../../experiments/level2-sm120/e4-operator/README.md).
Use the measured single-stream request-serial time in the core ratios.
Report the fastest of the four measured Native policies separately.
Keep the original two-policy minimum with its own acquisition and retain
the original single-request probes for the calibrated consumer.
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
