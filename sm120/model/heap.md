# Experimental shared heap for prepared prefill

This branch models a query-resident D128 scorer and eight logical heaps
served by one replace-min pipeline. The APIs in [heap.py](heap.py) are
independent of the default watermark selector. All tile costs use cycles.
The model assumes prepared operands, fixed scorer issue capacity and the
specified memory service. It makes no physical implementation claim.

## Choose a replay

| Entry point | Input | Scope |
| --- | --- | --- |
| `replay_packed` | Packed queries, signed weights and broadcast keys | Compute eligible scores and replay one tile |
| `replay` | Callback returning an FP32 score or a canonical rank | Select and order IDs with per-offer timing |
| `estimate` | Logical head count, K and row bounds | Fixed delivery, all eligible updates admitted for the final drain |
| `tiles` | Continuous workload profile, context length, board and total Main L2 bytes | Build an entire request with the `Grid.heap` policy enabled |

`Config(heads, k)` accepts 8, 16, 32 or 64 logical heads and K of 512 or
2048. Each tile supplies one to eight exclusive prefix bounds. Key IDs are
the original zero-based indices and must fit in 20 bits. Masked positions
keep their issue slots and never call the value callback. Non-prefix masks
and reordered scans fall outside this interface. A zero bound returns K
padding words. An omitted trailing row has no external stores.

`replay_packed(config, bounds, board, q, weights, keys)` expects
`q[row][head]` and `keys[id]` as 68-byte records. Each contains 64 E2M1
bytes, low nibble first, followed by four UE8M0 scale bytes. The weight
is `weights[row][head]`. H8 and H16 use zero-filled pairs through H32,
including the physical preload and scan costs. Each nonempty row loads
72 bytes per physical head. One tile loads 1,088 bytes per group of
16 keys. A shared K stream serves all rows.

[Arithmetic](frontend/mxfp4.py) uses integer units of the least binary32
subnormal. The digital CIM path gates shifted broadcast magnitudes with
resident query bits. `banked=True` uses a signed multiplication table.
Both paths share block alignment, two dependent K64 truncations, ReLU,
odd multiplication followed by even FMA, four ordered accumulators and
a fixed final adder tree. The epilogue rounds to nearest, ties to even.
Invalid scale codes, nonfinite weights and nonfinite epilogue results
raise errors on eligible pairs. Both modes assume equal supply and
arithmetic throughput. Matching scores say nothing about physical power
or area differences between the two implementations.

## Service and ownership

The [DMA model](frontend/heap_dma.py) uses 136 credits and eight 17-sector
owners distributed over four 1RW banks. Heap clear and Q preload start
together after launch. The first K issue follows both by one command
edge. Let `P = max(32, heads) / 2` and let `L` denote the fixed sector
latency. The first low dot is `L + 20` edges from K issue. In the fixed
schedule each 64-key boundary adds `max(0, L + 21 - 57P)` clocks.
For variable delivery, `dma(half, sector)` returns extra issue delay
and total positive reply latency. At most one issue and one reply occur
per edge. A same-bank write restarts the three local reads. Credits and
owner reuse become available on the following edge.

`Scan.body` charges launch, the greater of clear and preload, startup,
all issue slots and intra-scan supply waits. The scorer tail uses the
existing [continuous reduction schedule](frontend/prefill.py), including
the earlier final burst when the next low misses its adder slot.
`Timing.drain` then covers the time to the first sort command.
`Timing.retirement` includes this tail, drain and all publication costs.

[Selection](frontend/heap.py) keeps the largest unsigned pairs of
32-bit rank and 20-bit ID. Signed zeros share one rank and larger IDs
win ties. Each row has a register root above a unary child and a binary
subtree. The engine issues at even offsets from clear start. It waits
at least two clocks after push, two after any issue and four after the
last accepted update on the same row. Reads and writes at each level
use opposite phases. A rejected score consumes an issue slot.
`Replay.reads` and `writes` count only per-level update accesses.
Clear, sort, root and FIFO operations are excluded from those counters.

### FIFO bound

Let `L_i` be the low issue for key `i` and `C = P - 1 + 34`.
Its row-zero offer `B_i` satisfies `L_i + C + 8 <= B_i <= L_(i+1) + C`
whenever there is a successor. The last burst takes the lower bound.
The shortest spacing between low issues is 16 clocks. Thus a full
eight-row burst can issue all its pops by `L_(i+1) + C + 17`. More
precisely, row `r` pops by `L_(i+1) + C + 3 + 2r`. This follows by
induction using the two-clock issue interval and rounding up to the
next even edge. The previous burst finishes early enough for this bound
and the four-clock same-row guard fits inside the 16-clock interval.
Removing offers or rejecting updates can only relax these constraints.

At offer `B_i + r` only the preceding burst can still hold older credits.
An older row `s` must satisfy `3 + 2s >= 8 + r` to hold one. Adding up to
`r + 1` new scores gives at most ten reserved credits, including a pop
on the same edge. At most nine entries remain after the edge. The
16-entry FIFO therefore supports these bursts without stopping scoring.
`replay` checks the credit on every push and raises `BufferError` if an
unsupported schedule overflows it. The fixed-service estimate replays
only the final group. Its first ordinary burst has no inherited delay
and every earlier update drains before the final tail.

### Ordering and release

Each row scans K positions. Four stable five-bit LSD passes alternate
between the drained heap and one shared scratch array. Returned IDs are
ascending with trailing `-1` padding. For `m` live entries, command
through first output read costs `3K + 6m + 130` clocks if nonempty and
`K + 2` otherwise. Each row adds K read/send pairs and one handoff edge.
`wait(row, j)` gives the number of clocks the writer holds word `j`.
`Publication.windows` includes each active row's first read and excludes
its first free edge. Visibility follows the last active window by the
acknowledgement latency. Reuse waits for both internal completion and
visibility. There is no second heap or cross-tile ID buffer. Reset at a
tile boundary starts a fresh model instance. Mid-transaction electrical
reset and cancellation of external transactions require separate checks.

`Config.storage_bits` counts the full H64-capable query and metadata
arrays, K banks, eight heaps including their roots, a 16 by 55-bit FIFO,
one `20K`-bit scratch and four 32-bin histograms with 12-bit counters.
The total excludes physical macro rounding, interface queues, datapath
registers, control and wiring. It is a logical payload budget.

## Request scheduling

`tiles` takes the total physical Main L2 bytes including Main's ID reads.
The caller supplies a continuous profile with the physical head count.
Use `logical_heads=8` or `logical_heads=16` only with a 32-head profile.
All 128 tiles must have eight full rows. The returned grid selects V10
automatically. Use `dataclasses.replace` on this grid to adjust existing
arbitration or interference controls while retaining its policy.

```python
from sm120.model.heap import tiles
from sm120.model.prefill import simulate
from sm120.model.predict import ensure_engine_binary

records, grid = tiles(profile, length, board, main_l2_bytes)
result = simulate(ensure_engine_binary(), board, profile, records, rest_us,
                  batch=batch, overlap=True, warm=0, epochs=1,
                  delivery=delivery, batch_barrier=True, grid=grid)
```

The scheduler retains the existing board and native service arguments.
V10 uses the V9 header layout and the same shared-link arbitration.
Q can stretch under contention while the local clear advances in wall
cycles. Idle clear waiters receive no bandwidth share. The K body uses
aggregate grants. Per-sector jitter is available only in tile replay.
The grid reserves two bytes per cycle during eight separate output
windows, releasing the links during sorting. It assumes an unblocked
writer with the configured acknowledgement interval. Scan pressure can
include Q delays hidden under clear. Use the returned completion cycles
directly.

## Local checks

Run these commands from the checkout root using Python 3.12 and a C++17
compiler. The final two commands take read-only historical inputs.
`check_packed` additionally requires NumPy. Set `ARCHIVE` to the main
checkout's `experiments` directory.

```sh
make -C sm120/model/runtime test
python3 -B -m unittest discover -s sm120/model/tests
python3 -B -m unittest discover -s sm120/test
python3 -B -m sm120.model.tests.check_captures \
    "$ARCHIVE/level2-sm120/e05-operator/results/20261223-exact-index" \
    --site "$ARCHIVE/level3-rtl/e13-ppa/results/20261223-exact-index/site"
python3 -B -m sm120.model.tests.check_packed "$ARCHIVE" --heap
```

`check_captures` checks manifest digests, replays full eligible rank
streams, compares every ordered output word and prices the original
continuous selector on the same bounds and scores. The optional site
check uses the historical selector's finish edge and adds its recorded
output holds. It compares forward schedules with periods of 16 or 32.
`check_packed` recomputes sampled scores on both paths. Its optional
suffix checks recompute every eligible score in each chosen slice,
renumber the slice locally and sort archived ranks independently.
