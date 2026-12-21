# Native Serial on ready private prefixes

The [four-arm acquisition](README.md) supplies the same two measured
batch sizes on each curve. Keep those records and the two earlier
verified held-out sequences at their own revisions. Supplement only
missing **single-stream** times. No segmented graph, second stream,
barrier schedule or Andante prediction enters this acquisition.

## Admission and coverage

Use the original board UUID, CUDA stack, library revisions, [frozen
prepared graph](../e05-operator/prefill/native/prepared.py) and the
timed request order of the Serial arm. Pass a verified staged bundle to
[serial_sweep.py](../e05-operator/prefill/native/serial_sweep.py).
Each process handles one profile, final length and seed offset. Generate
the same 1,024-row request i with seed base + offset + 97i. The base is
713 for CSA and 20261210 otherwise. Offsets are 200000, 300000 and 400000.
All requests have independent histories and output buffers. Hash-check
shared layer parameters and each private input, selected scores, ordered
IDs, mapped supports, attention output and applicable LSE against the
original request contract.

1. Check each model at 1 Mi and B=16 first. Use offset 200000. A
   successful full confirmation also supplies that offset's B=16.
   Keep the allocator high-water marks for each construction and
   replay, along with sampled total GPU memory. The peak reservation
   includes cached blocks. Device sampling can miss a short peak.
2. Preserve B=1 and B=4 at 128 Ki or B=8 at longer lengths. Reuse
   non-anchor Serial observations for Mistral 128 Ki and GLM 256 Ki
   at offset 400000 from the prior two-arm validation. Keep original
   device, batch identity, timing and provenance in every row.
3. For every remaining shape prepare a private pool of 16 once and
   pass only the first B requests to the graph. Keep the whole pool
   resident for the sweep. Peak process memory at a smaller B cannot
   establish the minimum memory for that B. Failure while constructing
   a request can involve temporary projections, the eager oracle and
   validation buffers. Label that phase explicitly.
4. On memory exhaustion retain all confirmed smaller prefixes. Record
   the first directly failing size and phase. Distinguish unexecuted
   larger prefixes from observed failures. If a longer request list
   later succeeds, use its direct evidence and revisit any intervening
   gap. No missing time can be inferred from an OOM.

### Retry a construction OOM

If temporary eager buffers compete with already captured graphs, use
`--defer-capture` in a fresh process. Finish the same eager preparation
and oracle checks on all private requests before capturing any graphs.
Each request still owns its buffers and an independent Serial graph.
The allocator may choose different addresses. The tensor layout, IDs,
mapping, sparse kernels and stream order are unchanged. Check each
completed graph's allocation separately. No preparation or capture
work enters the timed event interval.

A failed deferred build supplies no timed prefix. A failure while
capturing graph i with a complete pool is evidence about that pool
size only. Retain the failure, then use a fresh process and a smaller
pool for any shorter unresolved prefixes. A later successful timing
takes precedence. The reader retains each failed trial, allocation
phase, zero-based request index and any replacement digest in
`oom-history.csv`.

## Timing and verification

Capture one graph per request with Indexer, mapping and attention.
The same request's attention completes before the next Indexer starts.
Hash the complete prepared inputs at pool admission and drain. For **each
B**, poison and replay the outputs, verify every result buffer, warm up
ten times and collect 21 device event intervals. Each interval begins
before the first Serial graph and ends after the last graph on its stream.
Verify every output again after timing. The host workers only read
tensors after a device synchronization. They complete before timing.
The reported duration is the median of the unmarked intervals.

For a validation-time comparison use identical arguments and add
`--verify-each` to check the full input of every used prefix before
and after its trial. Keep both process wall times and GPU medians. This
flag changes checking work outside the measured interval. If a grouped
input hash fails, isolate the rejected group, rebuild the pool and
verify individual prefixes. An unexplained output error or failed retry
fails the acquisition. Report only verified top-level cases.

The single-arm timing does not alternate policies as the historical
paired control does. Warm-up history, cache residency, temperatures
and boost conditions may therefore differ. This changes neither the
interval nor the input definition. Report the four-policy minimum
only for the original paired anchors. Preserve their separate use by
E9. A fixed-schedule transfer to H200 requires both a measured Native
anchor and the corresponding V7 projection.

## Reproduce

Run on the reserved measurement GPU with the pinned dependencies and
a fresh output location. For example, verify a missing 128 Ki Mistral
sequence on an already staged bundle.

```bash
set -euo pipefail
native=experiments/level2-sm120/e05-operator/prefill/native
python3 -Bu "$native/serial_sweep.py" "$BUNDLE" "$OUT/200000/131072/mistral" \
  --workload mistral --context 131072 --offset 200000 --uuid "$EXPECTED_UUID" \
  --pool-size 16 --workers 4 --batches 2 3 5 6 7 8 9 10 11 12 13 14 15 16
```

The original capacity wrapper uses full prefix verification at its
only B. The grouped wrapper captures the same Serial graph and
records input and output verification separately. Keep the actual
wrapper for each run. The local E05 archive under
`20261221-serial-sweep` retains the staged drivers, matrix of arguments,
device inventory, timing controls, failure records and managed fetch
receipts. Each matrix row begins with profile, length and offset followed
by the exact batch arguments. The [reader](supplemental.py) accepts
`fetch-capacity` and `fetch-fill*`. It excludes diagnostic timing runs.
Use `--partial` only to inspect gaps. For publication use the [strict
E5 join and plot commands](../e5-projection/measured-sweep.md).
