# E4 V11 registration

Before the first development measurement, fix the two disjoint parameter panels in [design.py](design.py).
No tuple appears in both. Train contains eight geometries, test twelve. Use a single cooperative grid
with 84 active SMs, disjoint reservations and the load schedule defined by [pair.cu](pair.cu).
This is a synthetic traffic experiment. There is no hardware design or full-attention claim.
Do not execute test before the model owner records a predictor freeze. Keep failed jobs,
high-pressure losses and non-overlap cases. A repeated ordering does not increase sample count.

For each geometry, pick signed offsets from one quarter of the leading arm's five solo pilot median
ns, truncated towards zero. Time both solos (I, A), both serial orders (IA, AI) and the three
concurrent releases (joint, plus, minus), in shuffled order over 21 rounds. Store the earliest
start through the last completion for every arm, and the corresponding wall interval for the pair.
The primary point is the median of this interval, including any planned offset and stalls.
Repeat 21 rounds in a separate process, preserving the original release commands. Compare each
joint arm's median span to its own solo median. Use the repeated process for stability only.
Never feed profiled timing or observed joint lags into the predictions.

Use two independently conditioned application-range replays per geometry and mode to validate
whole-interval L2 and DRAM traffic, with reads and writes separate. Average these two counts.
Measure scanner reuse as solo DRAM reads divided by solo L2 reads. For each of the three concurrent
starts report aggregate read errors and slowdown and elapsed errors across cases, then all starts.
Use absolute percentage error for positive read totals, slowdown and elapsed. Report the signed
bias and maximum absolute error. For writes use bytes or absolute byte error. Only diagnostic
and checksum writes exist, so relative errors to a zero or near-zero reference are not meaningful.
Report profiler-induced timing and overlap shifts, with no exclusion by slowdown or timing.
Use rates from the training board's pre and post independent L2 and DRAM probes. NCU is enabled
only in the separate profiling process. Only timing uses unprofiled device timestamps.
