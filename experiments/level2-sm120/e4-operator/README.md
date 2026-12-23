# E4. Native prepared-input sparse attention

Measure the Native elapsed time for **Prepared-input Sparse Attention
Batch Speedup** on a 170-SM RTX 5090. Each synthetic cached-prefill
request has 1,024 causal rows, its own history and all heads under the
[workload contracts](../../../doc/workloads.md). Use seven profiles at
128 Ki, 256 Ki, 512 Ki and 1 Mi. The primary batch contains four
requests at 128 Ki and eight at the longer contexts. B=1 uses the first
request of the same batch as a control.

## Scope and primary schedule

Finish Preparation and populate all KV caches before timing. Exclude input
projections, normalization, RoPE, compression, quantization, new cache writes
and output projection. Measure from the device event before submitting the
first Indexer through the last output and stream join. Charge exposed launch
gaps, ID stores and visibility, transfer, mapping, KV gather, layout work,
contention, synchronization, fill and drain. Warm-up and validation are
outside every measured interval.

The primary Native arm uses **one stream and one complete graph per request**.
It matches the request order of Andante Serial in [E5](../e5-projection/README.md).
The four anchor arms share one acquisition. For the other B values, use
the [Serial-only capture](serial-sweep.md) and its own result checks.

| Arm | Work before the next request can start |
| --- | --- |
| Serial | Finish Indexer scoring, Top-K, ID writeback, mapping, KV gather and Sparse Attention. |
| Pipeline | The Indexer signals a per-request event. The next Indexer may overlap the consumer on a second stream. Join both streams before the final event. |
| Barrier | Replay all per-request Indexer graphs on one stream before any consumer graph. |
| Batched | Use the segmented batch Indexer, translate the resulting private IDs and run batch-wide Attention grids. |

For each shape, B and offset, take each arm's median from 21 unmarked
paired repetitions. Rotate and reverse the launch order between rounds.
Keep Serial as the primary numerator even if another arm wins. Use the
minimum of the four medians for the supplementary competitive reference,
breaking ties in table order. This is retrospective selection among these
four measured schedules. It does not establish optimality across kernels.

## Acquire and verify

Use the [four-schedule acquisition procedure](../e05-operator/prefill/native/batched.md)
on one reserved RTX 5090. Keep the source bundle, environment, raw cases
and [run record](../../run-record.md) in the main checkout. The reader uses
two archives under `e05-operator/results/`.

- `20261221-native-batched` supplies the new four-arm measurements in
  `fetch-matrixa/artifacts/confirmed`, the fetch receipt and the pinned
  `frozen` bundle. The [four-arm audit](../e05-operator/prefill/native/batched_report.py)
  checks the sample order, kernel launch multiplicities, score bits and
  private request identities at B=1 and the target B. The reader also
  pins the digest of all 84 confirmed run records independently of
  the transfer receipt. A fresh measurement needs its own run ID and
  a separately reviewed digest before it can replace this reference.
- `20261221-prepared-batch` supplies the earlier [two-arm measurements](../e05-operator/prefill/native/prepared.md)
  under `confirmed`, their pinned `ready/bundle` and the B=1 Main and adapter
  timings used by the frozen Andante model. The [original checks](measure.py)
  verify the historical traces and source, result and timing digests.

The [pairing check](matched.py) requires the same device and software
environment across acquisitions. It links all private results and retains
a separate path and digest for each timing source. The primary entry
requires the complete matrix. Use Python 3.11.4+ from the repository
root and a fresh destination.

```bash
set -euo pipefail
level=experiments/level2-sm120
archive="${MAIN:?Set MAIN}/$level"
python3 -B "$level/e4-operator/test_measure.py" -v
python3 -B "$level/e4-operator/run.py" "$archive" "$PWD/build/e4"
cat "$PWD/build/e4/summary.csv"
```

- `by-offset.csv` contains 168 rows. `native_us` equals the new
  `native_serial_us`. `best_native_us` is the fastest same-run arm median.
  `prior_native_serial_us` and `prior_native_us` retain the old Serial
  and faster-of-two medians. `native_sha256`, `calibration_sha256` and
  `trace_sha256` identify the new comparison, earlier calibration and
  historical trace respectively.
- `summary.csv` takes medians across three offsets for 28 primary shapes
  and 28 separate B=1 controls. Selection counts refer to the fastest
  four-arm control.
- `audit/` retains per-arm samples, batch probes, dispatch counts,
  request hashes and the native scheduling comparisons. Its marked
  probes describe the segmented graph. The E4 table uses the earlier
  B=1 Serial `map_attention_us` and `conversion_us` to replay the existing
  projections without changing the model.

To reproduce the original paired E4 tables, run the same reader with a
fresh destination and `--legacy-paired`. This mode uses the lower of the
earlier Serial and Pipeline medians, choosing Serial on ties. Pass the
same option to E5.

## Earlier measurements

The [full-operator reader at 712e0cc](https://github.com/yuhin777/Andante/tree/712e0ccbd2d4483645c2a48622c86205eebeda65/experiments/level2-sm120/e4-operator)
retains the complete window including Preparation. Later requests can
prepare during earlier attention in those runs. Subtracting Preparation
or starting at the first request's index event cannot recover this
prepared-batch interval. See [E5](../e5-projection/README.md#earlier-studies)
for historical steady-state readers.
