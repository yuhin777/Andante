# E4. Native prepared-input sparse attention

Measure the Native elapsed time for **Prepared-input Sparse Attention
Batch Speedup** on a 170-SM RTX 5090. Each synthetic cached-prefill
request has 1,024 causal rows, its own history and all heads under the
[workload contracts](../../../doc/workloads.md). Use seven profiles at
128 Ki, 256 Ki, 512 Ki and 1 Mi. The primary batch contains four
requests at 128 Ki and eight at the longer contexts. B=1 uses the first
request of the same batch as a control.

The [four-schedule comparison](../e05-operator/prefill/native/batched.md)
separately tests a phase barrier and segmented, cross-request kernels while
remeasuring both original schedules. Its reader checks all four physical
launch profiles. The following two-schedule protocol remains the pinned
reference for the original E5 projections.

## Timing of the original pair

Prepare every input and populate each KV cache before the first CUDA
event. Exclude input projections, normalization, RoPE, compression,
quantization, new cache preparation and writes, and output projection.
Capture and warm up the graphs outside the interval. Reuse the same
private requests for both Native schedules.

| Native schedule | Timed work |
| --- | --- |
| Serial | For each request, run Indexer dot products, scoring, Top-K and ID writeback, then mapping, KV gather and Sparse Attention before starting the next request. |
| Pipeline | Run the Indexer on one stream and signal ID availability. A second stream waits for that request and runs mapping, gather and Attention. The first stream joins the second before the end event. |

Measure elapsed CUDA time from immediately before submission through
the last output. Include exposed launch gaps, data movement, layout work,
resource contention, synchronization, fill and drain. Exclude host
return after the end event. Use the lower of the two 21-sample
`unmarked_us` medians at each profile, context, B and offset. Break
ties in favor of serial. This selection gives one Native reference
for both Andante arms in [E5](../e5-projection/README.md).

## Acquire and verify

Use the [prepared acquisition procedure](../e05-operator/prefill/native/prepared.md)
to stage sources, run functional checks and collect confirmations on
one reserved RTX 5090. Preserve the bundle, environment, raw files
and [run record](../../run-record.md) under the acquisition revision.

Run the [CPU reader](run.py) from the repository root with Python
3.11.4+ and a new output directory. Set `MAIN` to the checkout
containing local archives. The reader expects the pinned acquisition in
`e05-operator/results/20261221-prepared-batch`, with the source bundle
under `ready/bundle` and raw files under
`confirmed/<offset>/<context>/<profile>/`.

```bash
set -euo pipefail
level=experiments/level2-sm120
archive="${MAIN:?Set MAIN}/$level"
python3 -B "$level/e4-operator/test_measure.py" -v
python3 -B "$level/e4-operator/run.py" "$archive" "$PWD/build/e4"
cat "$PWD/build/e4/summary.csv"
```

The [checks](measure.py) verify the source manifest, the digest of all 84 raw records,
target, dispatch,
case files, paired order, conversion payload and ordered winners.
Match each requested seed, weight, hidden state, prepared input, ID
and map digest to its historical confirmation. Compare request-zero
selector events where the historical run recorded them. Require
bitwise output agreement on the same GPU and software environment.
On different environments, retain in-run numerical validation and
the count of requests with changed result hashes. A missing or
inconsistent confirmation stops the comparison.

- `by-offset.csv` retains 168 records covering the target batch and
  B=1 for each of 84 confirmations. It includes both measured medians,
  the selected policy, GPU identifiers, raw digests and result checks.
  `trace_board` and `trace_sha256` identify the historical confirmation
  used to check the inputs.
- `summary.csv` reports 56 medians across three offsets with policy
  counts. Use only the 28 rows with `batch > 1` for the primary result.
- The serial B=1 `marked_us`, `index_us` and `map_attention_us` fields
  summarize a separate instrumented execution. E5 uses the last field
  for Main and the independent `conversion_us` copy probe for its two
  projections. Neither probe replaces the unmarked Native time.

## Earlier measurements

The [full-operator reader at 712e0cc](https://github.com/yuhin777/Andante/tree/712e0ccbd2d4483645c2a48622c86205eebeda65/experiments/level2-sm120/e4-operator)
retains the complete window including Preparation. Later requests can
prepare during earlier attention in those runs. Subtracting Preparation
or starting at the first request's index event cannot recover this
prepared-batch interval. See [E5](../e5-projection/README.md#earlier-studies)
for historical steady-state readers.
