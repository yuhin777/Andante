# SRAM-CIM cached prefill

The model follows the [Andante-SM120 architecture](../../doc/sm120/) and the [cached-prefill workload contracts](../../doc/workloads.md). Each request appends 1,024 rows to reach 128 Ki, 256 Ki, 512 Ki or 1 Mi tokens. All seven profiles use eight-row tiles, four direct-fill slots and one request join.

| Component | Responsibility |
| --- | --- |
| [Scoring](frontend/mxfp4.py) | Evaluate eligible MXFP4 queries and keys with ordered FP32 reduction. |
| [Tile service](heap.py) | Compute causal bounds, issue and clear timing, shared-heap updates and ordered publication. |
| [Launch reference](frontend/dma.py) | Check writer retirement, visibility, cancellation and failure. |
| [Batch scheduler](v11/schedule.hpp) | Admit prepared requests, wait on their own writer joins and retire each native grid. |
| [Memory service](v11/README.md) | Replay mapped sector accesses, update DRAM offers and enforce Ports grants. |
| [B=8 replay](replay.py) | Verify consumed inputs and pair each schedule with the measured Native comparator. |

## Run the model

**V11 Ports** schedules both prepared sparse paths. The [heap frontend](heap.md) produces the Indexer
schedule. The [trace engine](v11/README.md) replays mapped requests in
shared L2 and charges concurrent pressure on L2 and DRAM. Both the
asynchronous projection and its serial control use the same frozen
coefficients and timing boundary.

From the repository root, use Python 3.11+, Make and C++17. Set `ARCHIVE`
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

Use a separate checkout for each old experiment and point its driver to
the matching read-only archive. The current engine accepts a prepared
V11 Ports batch only. It retains the output fields used by the offline
regression so the original ledger can still be verified.

| Prior study | Source to check out |
| --- | --- |
| Multi-version projections, including V10 and V11 Base | [e67099af](https://github.com/yuhin777/Andante/tree/e67099afeaf4cb802dd20d6f03985b44e3d2f3d6/sm120/model) |
| Watermark selection, earlier schedule protocols and sweep drivers | [d08a910e](https://github.com/yuhin777/Andante/tree/d08a910e6520105e245ec6c4ea09d181f8707a3c/sm120/model) |
| Matched serving comparison with fixed traffic and V7 controls | [3adb7839](https://github.com/yuhin777/Andante/tree/3adb7839f22a603f9fc3f76bda956cca77f7fcfc/experiments/level4-serving/e9-serving) |

For a measured claim, use the exact revision, input hashes and timing
window in the original run record. For example, recover the prior
multi-version interface in a new directory with the following command.

```sh
git worktree add --detach ../sm120-pr101 e67099afeaf4cb802dd20d6f03985b44e3d2f3d6
```
