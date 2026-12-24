# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows to reach 128 Ki, 256 Ki, 512 Ki or 1 Mi tokens. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Score selection](frontend/prefill.py) | Compute causal limits, replay ordered scores and count group stops and final merges for each tile. |
| [Direct fill and completion](frontend/dma.py) | Model sector delivery and slot reuse. Check writer retirement, visibility, cancellation and failure. |
| [Request service](prefill.py) | Charge tile bodies and retirement, compute traffic and compare the three-stage native estimate and simulated rate with measured throughput. |
| [Batch scheduler](runtime/) | Finish all preparation before scanning. Overlap indexing and native mapping plus attention and account for shared bandwidth, writer visibility and the last reader. |
| [B=8 replay](replay.py) | Bind the maps and calibration to each request and pair each schedule with its Native baseline. |
| [V11](v11/README.md) | Build sector requests, replay shared L2 tags, feed DRAM offers back into both clocks and bound joint progress. |
| [Build helper](predict.py) | Ask Make to update the C++17 scheduler before replay. |

## Run the model

**V11 Ports** is the only maintained memory model for the prepared
shared-heap projection. The [heap frontend](heap.md) produces the Indexer
schedule. The [trace engine](v11/README.md) replays mapped requests in
shared L2 and charges concurrent pressure on L2 and DRAM. Both the
asynchronous projection and its serial control use the same frozen
coefficients and timing boundary.

From the repository root, use Python 3.10+, Make and C++17. Set `ARCHIVE`
to the local `experiments/level2-sm120` containing the original results.
The examples use a new output directory for each run.

```sh
make -C sm120/model/v11 -j2 test
ARCHIVE="$PWD/experiments/level2-sm120"
OUT=$(mktemp -d)
python3 -B -m sm120.model.replay --archive "$ARCHIVE" \
  --workers 4 --out "$OUT/async"
```

This runs all 84 prepared asynchronous B=8 configurations. To select
one, add `--profile csa --length 131072 --offset 200000`.
For the serial control use `--schedule serial --out "$OUT/serial"` in place
of the output option. Every output
contains raw request timestamps and a `cases.csv`. The Native comparator
uses one request at a time. Compute speedup within each offset, take the
median of three offsets and then the geometric mean of 28 shapes.

See the [model equations and validation](v11/README.md), [input maps](v11/mapping.md)
and [offline regression commands](v11/README.md#regression-and-provenance).
The 5080 supplies traffic evidence and the 5090 supplies timing evidence.
The dedicated units and their end-to-end speedups are simulated. The
matched high-pressure test still underpredicts Attention slowdown.
A 15% stress case is a sensitivity assumption.

## Historical reproduction

The current CLI takes no `--model` argument. V10 and V11 Base
comparisons remain available at the [PR 101 revision](https://github.com/yuhin777/Andante/tree/e67099afeaf4cb802dd20d6f03985b44e3d2f3d6/sm120/model).
For those commands use a detached checkout and the original archive.

```sh
git worktree add --detach ../sm120-pr101 e67099afeaf4cb802dd20d6f03985b44e3d2f3d6
```

| Protocol | Use |
| --- | --- |
| [V9 cache sensitivity](../../doc/sm120/cache.md) | Test conditional changes in memory traffic during overlap. |
| [V8 contention](../../doc/sm120/contention.md) | Replay the watermark selector with separate Q and K phases. Use `--per-source` for the nominal comparison. |
| [V7 paired replay](../../experiments/level2-sm120/e5-projection/README.md#v7-replay) | Reproduce the frozen batch sweep and the original serving inputs under the [V7 service assumptions](../../doc/sm120/grid-service.md). |

Historical drivers retain their original protocols. Changing the selector
requires new timing records for both Andante arms.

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
