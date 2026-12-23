# Prepared-input grid service (V7)

The unit is one finite batch of independent, prepared requests. Each appends
1,024 rows. Main denotes mapping, physical index lookup, KV gather and
sparse attention, including the kernel's scratch traffic, copies and output.
Retire every reader before declaring the batch done. Native Serial and
Andante Serial both run I1, A1, I2, A2. Async can scan later requests on
free sites before the current request joins or finishes Main. One native
consumer grid owns the device until its last reader finishes.

## Independent calibration

Use the median of the 21 marked, prepared RTX 5090 request-zero intervals
for the same profile, length and offset. The interval starts after native
indexing and includes all dependent work through Main output. The measured
duration already includes caching, wave scheduling, incomplete final waves,
synchronization internal to the graph, and the utilization of this kernel.
It gives no per-wave or per-CTA time. V7 advances a whole grid at unit
speed when isolated. All the grid's ownership tokens retire together.
A separate unmarked graph in the [layout study](../../experiments/level2-sm120/e05-operator/prefill/native/direct.md)
checks repeatability under a different preceding operation and cache state.

The [earlier replay](../../experiments/level2-sm120/e07-design-space/sram-cim/prepared_batch.py)
divided the same duration equally over the ceiling of CTA count divided
by SM count. For a one-pass consumer with 1,024 CTAs, six waves of 170
and one of four then had equal durations. This inflates the active-wave
offer by 1,190/1,024 even before assuming a miss on every logical access.
Clamping that offer can delay a consumer running alone. Retain V6 to
reproduce these results and the original submission and layout charges.

## Traffic and progress

Keep three accounts per request.

1. Logical demand includes head passes, compression expansion, tail and local
   visits, Q, output and IDs. This explains the algorithm and data layout.
2. Use 32 bytes per read or write L2 sector in a warmed, isolated application
   range. Include mapping, all consumer launches, scratch traffic and writes.
   The ID read is already present. Recheck both the saved IDs and the mapped
   supports. A stock RTX 5080 range with the same relative addresses is a
   transfer estimate for the RTX 5090. The number of SMs, L2 capacity, cache
   state, physical alignment, data values and execution order can differ.
3. Use the measured range's DRAM reads plus writes separately. Miss traffic
   can be much smaller than logical demand and writebacks can cross a range
   boundary. Transfer L2 and DRAM independently. A proxy above the respective
   calibrated port rate times the target solo time is infeasible on the
   target under this model. Retain that discrepancy, use the largest feasible
   offer and show the unadjusted proxy replay separately. The constrained
   value is an inference. Only the original range has counter evidence.

Use the independent board's measurements only for the relative address
traffic. Capacity comes from the two read streams on the target card,
using [the same prepared calibration environment](../../experiments/level2-sm120/e05-operator/prefill/native/service.md).
Mixed read and write turnarounds are unresolved.

The [driver](../../experiments/level2-sm120/e07-design-space/sram-cim/grid_batch.py)
keeps every 32-byte scan sector on L2. Index Q is private. Number neighboring
tiles from the same history consecutively. Use the largest measured ratio of
DRAM to L2 reads in the four paired scan controls from the aligned panel
experiment. The four-neighbor control tests a different degree of locality.
These are stock scan measurements with replicated histories. They do not
measure an offloaded DMA. The transfer assumes at least pair-like locality
on average without adding a same-cycle barrier, a multicast network or an
extra key buffer. Skew and eviction can invalidate the assumption. Private
requests never share a cache identity. No hit receives lower issue latency.
A scan averages its Q and K reads over its own body, including selector
stops. Credit exhaustion, refill and exact stop durations are already
charged by the tile service. Sub-tile bursts, replacement and individual
memory partitions are unresolved.

Reserve two bytes per active writer per edge on both links for the ID
export interval. This averages a 32-bit word every two clocks into sector
writes. Charge the final acknowledgement separately. No store charge
remains in the scan offer. Writers have priority and cannot alone exhaust
either port on the reference device. Release a producer on its own
retirement and post exactly one request join after the last writer.

For each event interval, divide each client's full-rate demands by the
remaining L2 and DRAM capacities. Define the client's dominant share as
the larger normalized demand. Increase the two grants at equal dominant
share up to full service or the first saturated link. A fully served client
leaves residual service to its peer. This is a work-conserving fairness
assumption. The two strict-priority replays test its sensitivity. They
need not bracket finite batch time. Different client clocks advance by
their granted fractions of the wall interval. Publication, visibility and
joins use wall time. Integrate served bytes and check both capacities at
every step. Check the four client totals and writer bytes at drain.

For wall interval d, client progress fraction g and solo fraction s, the
same amount of work takes d g/s when alone. Its isolation loss is
d g (1/s − 1). Its extra wait is d (1 − g/s). For scans the solo fraction
uses capacity remaining after reserved writers. For Main it uses the
whole device. This attributes writer contention to Main even if the scan
body has finished. Wait integrals overlap and must never be added to
makespan. The timeline reports core-relative events. The overlap counter
counts scan body with Main. The service estimate averages over complete
grids and assumes no change to Main clock, SM occupancy or power budget.

## Submission and layout

| Scope | Work and accounting |
| --- | --- |
| Preparation | Write canonical Q, scales, weights and the new index K suffix directly. Report preparation, same-kernel split versus canonical packing, import of an existing history and the Main follow-on probe separately. |
| Batch | Add the CUDA event median of a warmed [control graph](../../experiments/level2-sm120/e05-operator/prefill/native/control.cu) at exactly B once. One launch materializes B × 128 descriptors of 64 bytes each, followed by one small handoff kernel per request. These transfers finish before the modeled scan. |
| Tile | Keep the local acceptance cost, Q preload, key service, score pipeline, exact selection and retirement in the tile. The submission graph handles staging only. It does not execute a tile. |
| Request | Keep the last data acknowledgement and the launch release/acquire in the scheduler. The control graph's handoff kernel proxies orchestration of the dependent grid. No extra graph launch is added to the measured Main interval. |
| Completion | The event interval includes device completion. Host launch and wait times are recorded separately for diagnostics. Native also uses a device event interval. Neither path includes host polling after completion. |

The software control graph is a conservative serialized charge for this
protocol, with no hiding behind computation. It does not implement a custom
instruction, request completion hardware or a hardware fence. Sample its
submission-only variant and upper quantile, and retain V6's assumed 32 µs
per request as separate diagnostics. V6 supplied no attribution of that
budget to measured events. The new comparison keeps the same control charge
on both Andante schedules. If split-only inputs arrive, charge the measured
adapter before the core. A dynamic prefix conversion or duplicated cache
must also be costed when required. Direct packing presupposes persistent
canonical history. Native keeps its optimized ready layout.

## Tile size and ownership

One SM has one eight-row selector and one scoring engine. A request has
128 indivisible tiles for 170 sites. Its maximum instantaneous scan
occupancy is 128/170. Across B independent requests the idealized wave
count is ceil(128 B / 170). The tail grows from 2 to 130, 4 to 132 and
6 to 134 occupied positions on the steps from 4 to 5, 8 to 9 and 12 to 13.
These steps do not add an ideal wave. A new wave on the following step can
still be hidden by a busy Main queue. The actual scheduler admits a new
tile on each producer's own retirement. No lockstep wave is imposed.

Masking four rows leaves the key scan in place. Two four-row tiles repeat
key traffic and can increase the number of launches. Independent concurrent
half tiles would also need separate cursors, selection state, arbitration
and supply paths. Retain eight rows unless a comparison accounts for those
costs and beats the current design. Use actual per-tile durations, the
optimistic split bounds and the request queue decomposition in E5. Do not
interpret a bound as a synthesized alternative or peak occupancy as useful
throughput.
