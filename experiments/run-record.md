# Experiment ID · Run ID

| Run context | Value |
| --- | --- |
| Current experiment | [E1–E9](README.md#experiment-inventory), question and compared implementations |
| Source and tools | Commit, local changes, external tools and configuration |
| Platform | Device or model, resource counts, clock and units |
| Workload | Kernel revision, batch, cached history, query length, Top-K, precision and input identity |
| Reused evidence | [Archive ID](archive-ids.md), original path, source revision, hashes and run record |
| Reproduction | Working directory, commands, configuration and output paths |

## Results

State the timing boundary, denominator, correctness checks and units. Label
measurements, simulations and projections separately.

- E4 records the complete operator, sparse path, stage timings and measured pipeline.
- E5 pairs offsets before aggregation. Identify the issue cadence, grid policy and traffic assumptions. Keep model errors and slowdowns.
- E6 separates total cycles from the interior interval at the prepared operand boundary. Identify the first safe output, each commit and final drain.
- E7 identifies the complete mapped clusters, activity window and energy per request.
- E8 binds resources, timing and board observations to the same image pair. Separate device cycles, host completion times and transfers. Cite matching evidence for power.
- E9 records the assumed speedup, eligible work and scheduler.

## Artifacts

Link the raw inputs, outputs, failures and analyses behind every value.
Include the full remote artifact location in the local record where applicable.
