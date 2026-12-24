# RTX 5080 Main acquisition registration

Use the frozen [E5 scoring plan](../../e5-projection/v11/main-protocol.md).
Reserve one independently generated request per workload on the RTX 5080
with offset 500000, final context 524288, 1024 queries and batch one. Use
the original prepared hidden-to-latent generator from the archived E7
`20261221-model-audit/calibration/stage/bundle`. The CSA seed is offset
plus 713. All others use offset plus 20261210. Reject an ID digest matching
any of the 84 historical address replays. Keep every workload in the
predeclared order in [acquire.py](acquire.py).

Run one managed GPU task and three sequential application processes. Generate
fresh local winners with the pinned native Indexer and verify its eager
oracle on each fixture. Each replay uses a captured Mapping and Attention
graph with prepared IDs and a private KV history. Keep preparation, native
index selection, the CPU export and graph validation outside measurement.
Poison and replay results, check the local digest and warm the graph ten
times. Use the first process to report a median of 21 CUDA event intervals.
Collect kernel symbols in a separate untimed replay after each case's timing.
Save raw IDs and actual mapped int32 buffers.

Use the archived `solo_counters.profile` in two independent Nsight Compute
application-range runs. Disable cache and clock controls. Each profiled
range contains one warmed graph replay and synchronization. Preserve
every application pass. Compare device, request, weights, input, address,
layout and result identities before aggregation. Convert separate L2 read
and write sectors to bytes at 32 bytes per sector. Keep separate DRAM read
and write byte counts. Report the arithmetic mean of the two ranges per
metric and preserve both original counts. A range may include unrelated
memory traffic or writebacks from earlier work. Its aggregate read ratio
cannot identify the KV hit rate alone.

Generate physical offsets from the raw GPU tables. Cross-check with the
independent CPU reconstruction and preserve all hashes. [export.py](export.py)
writes one map per profile, observations and manifests. Profiled timing
does not enter timing or prediction. The solo durations are diagnostics
only. Hardware traffic on this board tests the frozen estimator for an
unseen seed and a length excluded from calibration. It does not establish
170-SM behavior or dedicated accelerator accuracy.

Retain failed jobs and raw outputs. Any correction requires a new managed
job identifier and a record of the cause. Do not change score parameters
or remove a case after seeing observations.
