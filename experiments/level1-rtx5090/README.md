# Level 1 motivation experiments on the RTX 5090

The three experiments below characterize a single cached-prefill layer with DeepSeek-V4-Flash CSA dimensions and seeded inputs. Cross batches of 1 and 32 with final contexts of 128K and 512K tokens. Each request adds 1,024 queries and selects up to 512 compressed keys per query. Validate the full-batch reference before comparing variants.

| Main experiment | Driver |
| --- | --- |
| P1 · FP4 scoring | [p1-scoring/run.py](p1-scoring/run.py) |
| P2 · Exact Top-K selection | [p2-selection/measure.py](p2-selection/measure.py) |
| P3 · Query-group pipeline | [p3-pipeline/run.sh](p3-pipeline/run.sh) |

The [shared baseline](shared-baseline/) prepares the CSA fixture and validates outputs for all three experiments. The [MiniMax M3 control](control-minimax-msa/) provides the supplementary cross-model comparison.

## P1. Scoring work grows with the visible history at a fixed attention budget

Isolate one pass over every visible key through MXFP4 dot products, ReLU, FP32 head weighting and reduction. Time the distinct-key baseline, then compare fetching and reusing identical periodic tiles with the same scoring instructions and checksum sink. Report completed scores per microsecond and time per query. The paired difference measures the time saved by changing key and scale delivery.

## P2. Exact selection must reduce the score stream and publish ordered winners

Replay stock and selection-bypass variants with identical thresholds, sampled and rescanned tiles, and score sinks. Separate the resident path from the long-history scan. Report the paired change in scan time, repeated evaluations, and the interval from the last required score to readable IDs. Sweep the delivery rate in a selector-only replay against a matched read-only control. Validate winner IDs and cutoff ties. Label forced fallback separately from fallback observed on the original inputs.

## P3. Grouping exposes overlap and can also reduce batch efficiency

Compare the full batch with serial and two-stream schedules using groups of 128 and 512 queries. Each group consumes its own computed IDs. Hold preparation fixed and verify identical IDs, slots and attention outputs. Compare serial with overlapped groups to measure time recovered, then compare the overlapped schedule with the full batch to measure the net operator effect. Record group completion intervals as well as time to the final output.

Use MiniMax M3 block selection as a second workload to test how the timing balance changes with a different selection unit. Record the scoring, selection, ID layout and sparse attention boundaries for that backend. Store measured samples, figures and run records locally under the corresponding experiment and run ID.
