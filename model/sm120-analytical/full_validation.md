# Full-graph EXACT development diagnostic

[full_validation.py](full_validation.py) compares all 32 intervened B1 graphs
from the [full EXACT probe](probes/full_exact.md) with the analytical model.
It leaves the 80 ordinary development cases, the isolated EXACT controls and
the independent custody evaluation separate. The report always sets
`accepted` to false. It cannot open a new split or authorize a freeze.

## Run on the CPU evaluation host

Use a complete probe output directory, including `full-exact-csrc/`, the
same probe driver revision and an independently calibrated hardware database.
Choose a fresh output directory in the run archive.

```bash
python3 -B -m unittest -v test_full_validation
python3 -B full_validation.py "$data/full-exact" "$db" "$out/full-exact" --workers 8
(cd "$out/full-exact" && sha256sum -c predictions.sha256)
python3 -B full_validation.py "$data/stock-exact" "$db" "$out/stock-exact" --workers 6 --stock
```

The evaluator requires both pass counts for every combination of B2/B4,
Q64/Q256, 224/320 Ki tokens and random/linear pages in the pinned development
manifest. Missing, extra or malformed records abort the run. A failed
observation check leaves the sealed predictions available for inspection
and produces no partial aggregate.

## Prediction boundary

For the modified binary the evaluator reverses the threshold edit, checks all original source
hashes and regenerates the archived patch. Before prediction it reads only
source, protocol, hardware, work and graph files. It checks both launch
sequences, including the fused mapping replacement. The actual
`.b1.graph.json` supplies GEMM grids and resources. The ordinary
`.graph.json` supplies a topology cross-check. The scheduler retains its
static non-GEMM resource assumptions. Each prediction lists differences in
CTA count, threads, registers and shared memory. Grid counts must agree for
the indexer, standalone selection, mapping and attention.

The sidecar supplies all sampled counts, the final row's pass count and
ordered physical slots. The zero initial count follows from the forced
positive-infinity threshold. The post-collection counter serves a different
purpose. The evaluator checks each request's slot bytes against the replay
digest after prediction. This diagnostic is conditional on observed work
and gives no estimate of natural fallback frequency.

The [stock-binary experiment](probes/stock_exact.md) uses a different
root and the explicit `--stock` switch. The first intervention permutes
historical index keys and scales. The second changes the last head-weight
projection. The evaluator checks the actual recovered count against a
separate ordered-score computation, the sample rank, the untouched append
range, the queue and the source hashes. The paired ratios compare two
constructed inputs with different work. Neither run estimates the frequency
of either path on unconstrained inputs.

All graph, stage and kernel estimates are written to `predictions.json`.
The evaluator writes `predictions.sha256`, verifies the bytes and scores
the deserialized predictions. Only then does it read event and CUPTI
records. This local checksum detects accidental changes. It provides no
independent custody or proof of when measurements were collected.

## Read the report

`full_validation.json` retains every point, absolute error in microseconds
and fractional error. It reports pooled and per-path distributions, nearest
rank P90, worst relative errors, kernel families and launch identities.
`failed_diagnostics` lists missed aggregate protocol thresholds for the
complete graph, stages and pooled kernels. No outlier is removed.

| Quantity | Observation |
| --- | --- |
| Complete graph | Median of 21 external CUDA event samples without internal markers |
| Preparation, index, count and mapping, attention, index to output | Medians of 21 separately marked replays |
| Kernel | Median of nine separate CUPTI start-to-end intervals, matched in launch order |
| First QK, last store acknowledgement, individual fused phases | Model estimates only |

The kernel comparison retains one empty-grid increment and folds fused
components into their launching grid. Device fills have no kernel label.
Overlapping kernel intervals can include waits and cannot be added to recover
whole-graph time. The paired diagnostics retain all seven-over-four ratios
for complete, index and EXACT grid durations. Ratios whose median ± 3 MAD
intervals intersect are excluded only from direction and ratio aggregates.

Both paths include a modified threshold store. Seven-pass graphs also read
a separate hidden-matrix copy in the head projection to force tied scores.
This can change cache reuse, and the stock queue for this input already
contains the final row. Four-pass inputs have an empty stock queue. The
matched ratios include these differences and cannot isolate the cost of
three ID digits. The unchanged model has no intervention-specific correction.
