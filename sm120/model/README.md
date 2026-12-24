# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows to reach 128 Ki, 256 Ki, 512 Ki or 1 Mi tokens. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Score selection](frontend/prefill.py) | Compute causal limits, replay ordered scores and count group stops and final merges for each tile. |
| [Direct fill and completion](frontend/dma.py) | Model sector delivery and slot reuse. Check writer retirement, visibility, cancellation and failure. |
| [Request service](prefill.py) | Charge tile bodies and retirement, compute traffic and compare the three-stage native estimate and simulated rate with measured throughput. |
| [Batch scheduler](runtime/) | Finish all preparation before scanning. Overlap indexing and native mapping plus attention and account for shared bandwidth, writer visibility and the last reader. |
| [B=8 replay](replay.py) | Bind archived inputs to one of three memory models and pair each schedule with its Native baseline. |
| [V11](v11/README.md) | Build sector requests, replay shared L2 tags, feed DRAM offers back into both clocks and optionally bound joint progress. |
| [Build helper](predict.py) | Ask Make to update the C++17 scheduler before replay. |

## Choose a model

Use **V11 Ports** for the updated shared-cache estimate. The default
remains **V10** for compatibility. All three modes use the same shared
heap, prepared request boundary, nominal 170-SM board and native floor.
Only the memory service changes. L2 is shared by the clients across the
GPU. This model does not simulate CUDA block-local shared memory.

| Option | Traffic | Contention |
| --- | --- | --- |
| `v10` (default) | Historical K external fraction near one half, cold Q and measured Main proxy bytes | Reserve ID exports and share the remaining L2 and DRAM rates by source |
| `v11-base` | Issue Q, K, ID, mapped KV and workspace requests on one timeline, replay sector tags and pending fills | Same hard link budgets, recomputed at each phase and event |
| `v11-ports` (recommended V11) | Same replay with the resulting changes to issue time and reuse | Additionally cap simultaneous progress using the frozen 0.5 collision cost |

From the repository root, use Python 3.10+, Make and C++17. Set `ARCHIVE`
to the local `experiments/level2-sm120` containing the original results.
The examples use a new output directory for each run.

```sh
make -C sm120/model/v11 -j2 test
ARCHIVE="$PWD/experiments/level2-sm120"
OUT=$(mktemp -d)
for model in v10 v11-base v11-ports; do
  python3 -B -m sm120.model.replay --archive "$ARCHIVE" --model "$model" \
    --workers 4 --out "$OUT/$model"
done
```

This runs the paper's 84 prepared asynchronous B=8 configurations per
mode. To select one, add `--profile csa --length 131072 --offset 200000`.
Add `--schedule serial` for the serialized Andante control. Every output
contains raw request timestamps and a `cases.csv`. The Native comparator
uses one request at a time. Compute speedup within each offset, take the
median of three offsets and then the geometric mean of 28 shapes.

See the [model equations and validation](v11/README.md), [input maps](v11/mapping.md)
and [offline regression commands](v11/README.md#regression-and-provenance).
The 5080 supplies traffic evidence and the 5090 supplies timing evidence.
The dedicated units and their end-to-end speedups are simulated. The
matched high-pressure test still underpredicts Attention slowdown.
A 15% stress case is a sensitivity assumption.

### Earlier protocols

| Protocol | Use |
| --- | --- |
| [V10 shared heap](heap.md) | Evaluate streaming selection, eight ordered exports and the per-source memory scheduler. |
| [V9 cache sensitivity](../../doc/sm120/cache.md) | Test conditional changes in memory traffic during overlap. |
| [V8 contention](../../doc/sm120/contention.md) | Replay the watermark selector with separate Q and K phases. Use `--per-source` for the nominal comparison. |
| [V7 paired replay](../../experiments/level2-sm120/e5-projection/README.md#v7-replay) | Reproduce the frozen batch sweep and the original serving inputs under the [V7 service assumptions](../../doc/sm120/grid-service.md). |

Historical drivers retain their original protocols. Changing the selector
requires new timing records for both Andante arms.

## Shared heap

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
