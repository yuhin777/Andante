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

* `select` checks heap admission against an STL priority queue and every
  published word against a separate full sort. It covers both budgets,
  maximum IDs, empty and omitted rows, ties, rejection, alternating rows,
  blocked output and cancellation from clear through the final send.
* `fetch` checks all line addresses, tags, slot reads and release edges.
  One bank can finish before the preceding bank. Tests include a lower
  tag returning during a stall, the maximum group count, cancellation
  with all credits occupied and immediate restart after the link flush.
* `engine` drives the real Q and K ports, scorer, heap, ordering and line
  writer. Native FP4 uses every unowned edge. Directed cases place the
  last response on both sides of the chaining and restart boundaries.
  Other cases cover masks, ties, K64 saturation, an older fault during
  new issue, invalid scales, a cancelled chain and a delayed oldest B.

[model.py](model.py) generates an input and expected event stream before
RTL runs. [engine.cpp](engine.cpp) expands those events and compares
timing and payloads at each rising edge. The [two-row schedule](../../../doc/openbpu4/streaming.md)
determines supply and score issue. The unmodified V10 `score`, `SharedHeap`
and `publish` functions determine arithmetic, pop and acceptance, drain,
ordered words and active publication windows. With descriptor start at
zero, translate a local offer by `Config.clear − K/2 − 1` before calling
the eight-row heap. Subtract that offset on return. This accounts for
the shorter clear and the first clear edge at one. The independent
eight-row `replay` also has to return the same IDs. Its GPU supply,
inactive rows and final acknowledgement model do not set RTL timing.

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
