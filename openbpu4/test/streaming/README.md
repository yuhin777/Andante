# Streaming Indexer checks

Run from the checkout root with Bash, Verilator, a C++17 compiler, Make,
Python and the [pinned FPU source](../../tools/README.md). The integrated
test imports the repository's [V10 model](../../../sm120/model/heap.md).
The standalone tests need only the OpenBPU4 tree.

```sh
export OB4_BUILD="$(mktemp -d)" JOBS=4
openbpu4/test/streaming/run.sh all
openbpu4/test/folded/system/run.sh
```

The first command also accepts individual test names.

* `select` checks the first legal reuse edge with a fixed-size tree,
  admission with an STL priority queue and publication with a full sort.
  The last pair exercises consecutive root updates, rejection against
  the new root and consecutive writes to slot 1 in the same row.
  It alternates row pairs with deliberate gaps and checks each bank read,
  half write and output handshake against a separate publication plan.
  Coverage includes both budgets, continuous replacement, maximum IDs,
  ties, direct rows on either side, empty and omitted rows, blocked output
  and cancellation from clear through the final send. Cases straddle
  the exclusive bounds 1,024, 32,768 and 524,288 and exercise odd-pass
  bank swaps. The 1,048,576 boundary includes equal ranks and IDs
  distinguished only by bit 19.
  One FIFO-only stress case offers a singleton at `p` and a pair at
  `p+3,p+4`. The waiting first member loses and its queued successor must
  pop on the very next clock. This case exceeds the scorer's burst rate
  while respecting the two-entry limit.
* `fetch` checks all line addresses, tags, slot reads and release edges.
  One bank can finish before the preceding bank. Tests include a lower
  tag returning during a stall, all 65,536 groups, cancellation
  with all credits occupied and immediate restart after the link flush.
  The scoreboard checks every Q data and metadata slice, held responses
  and simultaneous last-slice consumption and refill.
* `engine` drives the real Q and K ports, scorer, heap, ordering and line
  writer. Native FP4 uses every unowned edge. Directed cases place the
  last response on both sides of the chaining and restart boundaries.
  Checks cover H32 and H64, skipped phases, masked odd tails, K64
  saturation, an older fault during new issue, an older rank beside a
  new fault, bad scales on direct and sorted rows, a held reply flushed
  on abort, a cancelled chain, stalled writes and a delayed oldest B.
  A single row of 4,096 tied scores forces full-depth K2048 updates
  every pair with no intervening row. Other tiles force K512 rejections
  immediately followed by winning ties and root-only updates through
  the final rank.

[model.py](model.py) generates an input and expected event stream before
RTL runs. [engine.cpp](engine.cpp) expands those events and compares
timing and payloads at each rising edge. The [two-row schedule](../../../doc/openbpu4/streaming.md)
determines supply and score issue. Unmodified V10 `score` and `_rank`
provide the arithmetic reference. A local Python min-heap selects by
unsigned rank, then larger logical ID. It models the unary root and
empty slots to predict the final insertion depth. The V10 eight-row
`replay` must agree on the ordered IDs and the sum of accepted heap
updates and direct winners.

With descriptor acceptance at zero, only rows longer than K clear on
edges 1 through K/2. K line requests can overlap those edges. A scale
read waits for a complete group and a cleared heap. For each group,
count one phase per row and pair whose even ID is live. The first two
setup clocks precede `2H` issues per visited phase and a 54-clock tail.
If the next bank misses the penultimate issue, restart on an even slip
from 10 through 54 or on any slip of at least 56 clocks.

An offer at `p` can pop from `p+2` onward. A rejection at `t` frees the
heap at `t+1`. A root or slot 1 insertion frees it at `t+3` or `t+5`
respectively. Full descent frees it at `t+20` for K512 or `t+24` for
K2048. At K2048 a pair of full-depth replacements offered at
`p,p+1` pops at `p+2,p+26` and can write through `p+49`, before the
earliest next pair at `p+64`.

Ordering starts two edges after the latest of clear, scan finish, last
pop and final heap write. A direct row offers its first ID or padding
one clock after the row command. The first sorted row packs all required
heaps during count. With `d` significant five-bit digits, the first
sorted ID appears `(2d + 1)K + 32d + 3` clocks after its command.
Each transfer precedes the next offer by one clock or the next row
command by two clocks. A blocked line can accept the next word on the
grant edge. Successful retirement requires the final B response.

## Long contexts

The optional `context` driver keeps a bounded transaction queue and
predicts events online. Run the maximum-length tie case or use a
[Q1024 pair export](../../../experiments/level3-rtl/e12-kernel-performance/stream/q1k/README.md)
from any of the seven profiles. Use an absolute path for the capture.

```sh
openbpu4/test/streaming/run.sh context ties
"$OB4_BUILD/stream-context/Vtb_stream" "$CASE/case.tile"
"$OB4_BUILD/stream-context/Vtb_stream" "$CASE/case.tile" fault
```

The tie case uses H32 and K2048 with a full index and one masked tail
key. Exported cases retain the last two query rows, the entire shared
index plane and the original descriptor addresses. The C++ fixture
provides all live ranks and the ordered winners. With no request stalls
and eight clocks to a response, the driver checks read addresses and
tags, issue continuity, group release, rank values and edges, update
counts, publication timing, store contents and final drain. The `fault`
variant injects a reserved scale at the last key and checks the live
row, key, head, fault edge and cancellation. This test exercises the
two-row engine. It excludes Main, cache arbitration and other query rows.

## Optional captured operands

After building `engine`, supply a packed NPZ, matching eight-row rank
file, K and the NPZ row corresponding to rank row zero. NumPy is needed
only for this check. The example assumes K512 and row 512.

```sh
python3 -B -m openbpu4.test.streaming.capture "$PACKED" "$RANKS" 512 \
    --first-row 512 > "$OB4_BUILD/capture.txt"
"$OB4_BUILD/stream-engine/Vtb_stream" < "$OB4_BUILD/capture.txt"
```

The generator takes two adjacent query rows and the last K+16 keys
visible to both. It compares every recomputed rank with its saved value
before issuing local IDs from zero. The expected IDs are the winners
of this slice. Full-context output equivalence requires the entire
input. Keep generated streams and logs outside the source tree.

Use the [C2 suite](../folded/engine/README.md) to check the historical
selector independently. The [simulation host](../../sim/README.md)
covers command launch, shared L2 arbitration, DDR handoff and attention.
