# Development sensitivity audit

[The driver](sensitivity.py) runs the [shared predictor](predict.py) without
opening operator measurements. It accepts only two legacy development cases
from the [protocol](protocol.json). Both have 128 appended tokens per
request, seed 713, the resident selection path, fixed random-locality
expectations, and one warm replay of the same design before accounting.
The smoke case uses one request at 4K. It fits in one producer wave and
cannot demonstrate cross-wave overlap. The development case uses 32 requests
at 32K. Neither case exercises sampled selection or EXACT.

On ICT 32, use Python 3.10 or later in this directory. Set `DB` to the
[generated hardware database](hardware.md), `RUN` to a fresh local E4 run
directory on the execution host, and `GRIDS` to the directory of untimed
[preparation launch descriptors](extract_grids.py). Use the same database
revision for both runs. Retrieve the JSON artifacts into the main checkout's
excluded E4 results directory.

```sh
python3 -B -m unittest -v test_sensitivity
python3 sensitivity.py --hardware "$DB" --case smoke \
  --grid "$GRIDS/b1-h4k.json" --out "$RUN/smoke.json"
python3 sensitivity.py --hardware "$DB" --case development \
  --grid "$GRIDS/b32-h32k.json" --out "$RUN/sensitivity.json"
```

Omit `--grid` to use static GEMM tiling for every design. The report records
the input template, launch source, hardware file SHA-256, changed parameters
and all predictions. Output creation fails if the file already exists.
Keep the database, command, source revision and environment with the report.

## Comparisons and uncertainty

B0 and B1 run native attention. Each of P1, P2 and P3 runs native, minimal
row remapping and persistent attention under the [same contracts](indexer.md).
The hardware has 170 SMs with progress feedback disabled. No point changes
the input or chooses a favorable baseline. The comparisons include both
software references, successive hardware additions at fixed schedule and
all schedule pairs at fixed design. A ratio `A/B` divides A's predicted
time by B's at the **same** parameter point. Values above one favor B.
For each boundary, the sampled range uses paired ratios directly. A
difference between designs includes launch, order, cache, handoff and
mapping changes implied by the schedule. It does not isolate a circuit's
contribution.

For every nonconstant database entry the driver visits each distinct
endpoint with all other parameters held at the center. A parameter unused
by this path can leave the prediction unchanged. The two joint class D
scenarios combine fewer credits with longer reservations and control delays,
or more credits with shorter delays. These scenarios do not establish
extrema of the multidimensional response. Independent variation ignores
unknown correlations, including clock conversion, latency and throughput.
Sample extrema from independent probes do not bound transfer error.

`latency_us` and `comparisons` contain sampled ranges for the full operator
and the sparse path from index start through final attention output.
`by_axis` reports all adjacent parameter pairs whose ratios straddle one.
Numerical ties use relative tolerance 1e-10 and are reported separately.
This tolerance handles arithmetic roundoff only. There is no measurement
noise test here. A bracket can contain a discontinuous scheduling change.
No interpolation or monotonicity is assumed. A censored axis has no
observed bracket or tie. Unsupported points break adjacency and remain
explicit with their reasons in `samples`. An empty range means no supported
pair. Joint points enter sampled ranges but never form a one-axis bracket.

## Accounting checks

Each supported prediction must conserve causal scores, consumer rows,
gathered entries and 32-byte sectors. Read sectors partition into hits,
misses and merges. Fabric and L2 see all reads and stores. DRAM sees misses
and stores. Total service for each shared link must cover its bytes at the
corresponding peak rate. Scattered service can raise this floor. Scan checks
independently reconstruct group counts and Key requests from tile ends,
check returned credits against the P1 store reservation, bound FIFO and
slot peaks, and reconcile grants, results, MACs and private frame stalls.
Private stall cycles sum missed frames across readers. They may overlap
other work. The driver rejects violated invariants even under `python -O`.

For each node let `u` equal its elapsed cycles minus its arbitration stall,
including launch and serial delays. The scheduler serializes nodes on each
engine. For fixed realized cache events and work-conserving arbitration,

```text
max(max_engine sum_engine(u), max_link sum_nodes(link demand))
    <= graph cycles <= sum_nodes(u)
```

For the upper bound, each service interval either advances at least one
node at its standalone rate or saturates a link. On a saturated link the
sum of standalone work retired per cycle is at least one because each
node's standalone service covers its own link demand. Intervals with only
dispatch or serial activity retire at least one corresponding delay.
These are conditional consistency bounds on this replay. They provide no
guarantee for a backend without eventual service or a different cache order.

The audit integrates `max(active nodes - 1, 0)` over node intervals to
obtain excess overlap, including dispatch. Subtract this from summed stage
times in cycles to recover graph elapsed time. Subtract `tail_cycles` again
to reach the final attention output. The tail includes any later release
barrier. Total arbitration stalls cannot exceed excess overlap. The engine's
`overlap_cycles` counts simultaneous service only. The first-QK offset,
queue peaks, cache behavior, utilization, and all timing boundaries here
are model estimates. Neither conservation nor a stable ranking establishes
hardware accuracy, numerical equivalence, blind acceptance or a paper claim.
