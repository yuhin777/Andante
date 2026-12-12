# Canonical operand append and readback

This RTX 5080 functional check implements the prepared-input byte offsets
in Andante revision `b3dd274`. It uses the unmodified [staged native
package](README.md) and all 15 JSON manifests from its successful check.
Keep `layout.py` beside the package. Its source inventory is closed.

From the repository root, set `RUN` to the directory containing
`package/` and `check/<length>/<workload>.json`. Use the same Python
environment and GPU as the reference capture. Run with assertions enabled.

```sh
python -B experiments/level2-sm120/e05-operator/prefill/native/layout.py \
  --package "$RUN/package" --reference "$RUN/check" --output "$RUN/layout.json"
```

The adapter uses the native CSA batch preparation and E01 DSA operand
generators with the reference seed. For each 16-head query block it writes
eight 128-byte value lines, followed by one line containing 64 scale bytes
and 64 FP32 weight bytes. For each 16-key block it writes 1,024 value bytes
and 64 scale bytes. It checks contiguous and physically reversed blocks,
with 16-entry map padding and a full allocation for the last block.
A directed 15-key history plus 20-key append crosses two boundaries.
Readback must preserve old keys, populate all new keys and leave all 13
inactive lanes at the original byte sentinel.

For the three aligned final contexts, the initial history covers
`L - 1024` tokens. CSA and GLM append 256 compressed entries or groups.
The other profiles append 1,024 token keys, including ERNIE's newest 128
that are excluded from current remote scoring. The JSON separates initial
and recurring logical byte counts. Optional map counts describe an
append to a preallocated fixed pool. They exclude allocator traffic.

Both readbacks must preserve the original packed values, scales and signed
weight bits, then reproduce the native ranked ID and selected-score hashes
on every row. FlashInfer consumes operands converted back to its ragged
layout. This checks data conversion and indexing, with no timing, direct
canonical hardware reader, concurrent append, publication protocol or
attention replay. A later performance comparison must charge recurring
layout and map work separately from one-time history construction.
