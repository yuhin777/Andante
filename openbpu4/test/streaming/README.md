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
  It drives adjacent ranks for one row every 64 or 128 clocks, alternating
  rows and preserving masked slots through the last group. It covers both
  budgets, continuous replacement, maximum IDs, ties, empty and omitted rows,
  blocked output and cancellation from clear through the final send.
  One FIFO-only stress case offers a singleton at `p` and a pair at
  `p+3,p+4`. The waiting first member loses and its queued successor must
  pop on the very next clock. This case exceeds the scorer's burst rate
  while respecting the two-entry limit.
* `fetch` checks all line addresses, tags, slot reads and release edges.
  One bank can finish before the preceding bank. Tests include a lower
  tag returning during a stall, the maximum group count, cancellation
  with all credits occupied and immediate restart after the link flush.
* `engine` drives the real Q and K ports, scorer, heap, ordering and line
  writer. Native FP4 uses every unowned edge. Directed cases place the
  last response on both sides of the chaining and restart boundaries.
  Other cases cover masks, K64 saturation, an older fault during new issue,
  invalid scales, a cancelled chain and a delayed oldest B. Dense tiles
  force all K2048 replacements on ties, K512 rejections immediately
  followed by winning ties and root-only updates through the final rank.

[model.py](model.py) generates an input and expected event stream before
RTL runs. [engine.cpp](engine.cpp) expands those events and compares
timing and payloads at each rising edge. The [two-row schedule](../../../doc/openbpu4/streaming.md)
determines supply and score issue. Unmodified V10 `score` and `_rank`
provide the arithmetic reference. A local Python min-heap selects by
unsigned rank, then larger logical ID. It models the unary root and
empty slots to predict the final insertion depth. The V10 eight-row
`replay` must agree on both the acceptance count and ordered IDs.

With descriptor acceptance at zero, clear occupies edges 1 through K/2.
An offer at `p` can pop from `p+2` onward. A rejection at `t` frees the
heap at `t+1`. A root or slot 1 insertion frees it at `t+3` or `t+5`
respectively. Full descent frees it at `t+20` for K512 or `t+24` for
K2048. At K2048 a pair of full-depth replacements offered at
`p,p+1` pops at `p+2,p+26` and can write through `p+49`, before the
earliest next pair at `p+64`.

Ordering starts two edges after the latest of clear, scan finish, last
pop and final heap write. Row zero packs both banks as it counts.
Row one counts its preserved entries after row zero transfers. For
`n = min(K, live)`, the first word appears `3K + 6n + 131` clocks after
the row command, or `K + 3` for an empty row. Each transfer precedes
the next offer or the next row command by two edges. A blocked line
can accept the next word on the grant edge.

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
