# CSA design-space screen

This screen uses the E1 hardware matrix to set required service rates. It estimates service and incremental cost over seven scanner/selector placements and compares each family at common whole-die caps. Use E5 to establish actual throughput and numerical correctness. A configuration marked `endpoint_config` uses knobs exposed by the [SM120 endpoint](../../../../model/andante-sm120/README.md). It may still require a different launch policy or input layout. Other placements and compact rank partitions are analytical alternatives.

Run with Python 3.10+ from this directory. Set `EXP` to the absolute path of the main checkout's experiments directory and `RUN` to a new local run ID. E1 and E13 inputs are archived outside Git.

```sh
export EXP
out="$EXP/level2-sm120/e07-design-space/results/$RUN"
python3 -B -m unittest -v
python3 -B frontier.py "$EXP" "$out"
python3 -B controls.py "$EXP" "$out"
python3 -B trace_cost.py "$EXP" "$out/trace-cost.csv" \
  "$EXP"/level2-sm120/e05-operator/results/20261206-csa-overlap-loop/round0-baseline/andante/lh-*
```

The screen reads prefill-matrix `summary.csv` from E1 and the B component rows in `area.csv` plus `primitives.json` from E13. The relative paths are in `frontier.py`. The control cases also read the [E5 sweep](../../e05-operator/csa-pipeline/screen.json). The trace path accepts verified E5 long-history run directories containing `metrics.json`, `verify.json` and the trace subdirectory. It checks dot conservation and complete Top-512 results. Sharded traces require explicit link and refill counters. Earlier unsharded traces give a one-to-two-record Key read range per busy cycle.

## Interpretation

- `budgets.csv` gives analytical resource requirements for the original unchanged-attention goal. Each query sees the compressed prefix through its current position. Requests never share Keys. `residual` is full time less the two stage medians, retaining counting, mapping and timing residuals.
- `grid.csv` identifies each point. Join `id` to `caps.csv`, `cost.csv`, `power-caps.csv`, `sensitivity.csv`, `capacity-traffic.csv`, `pareto.csv` and `energy-pareto.csv`. The primary ordering maximizes the lower batch-one budget fraction across the two contexts. Ties favor geometric mean stage throughput and then smaller area. The two Pareto tables minimize active-die cost and optionally incremental energy while maximizing that fraction. The physical-die caps price all provisioned SMs while keeping execution on the active preset.
- `service_us` is an optimistic initiation interval. The model takes the maximum of stage and shared-port demands, then charges three round trips and a score pipeline delay per resident cohort. `budget_fraction` subtracts this interval from the sum of the hardware stage budgets and divides by the smaller budget. It measures headroom under an unchanged-consumer assumption. It is neither a simulated recovery fraction nor a claim about complete operator speedup.
- `control-area.csv` prices the configured E5 hardware, including reused hardware across schedules. `control-service.csv` separates optimistic stage service from finite-group arithmetic bounds on the packed schedule. A spread tail assigns each residual row to a distinct domain. The score work is unchanged. `energy.svg` displays dynamic energy and the retention sensitivity.
- The timing screen prices one unsplit, four-CTA-per-row dense consumer for traffic and uses its opt-in shared-memory reservation for occupancy. The fixed E1 attention budget represents the original hardware target. Packed tail CTA counts follow the separate two-CTA mapping. Neither path models the prologue, launches, exact cache behavior, CTA progress, full wave drain or preparation. Use traces to assess them.

## Assumptions

The Key refill bound takes the minimum of SRAM write width, return capacity, credit window divided by round-trip time and lookahead tiles divided by fill latency. One tile is in use. The other banks can receive fills. The base RTT comes from the prior E5 memory sweep. Repeated Key sectors use a miss-rate scenario, bracketed by warm and cold variants. The L2 roof uses two 32-byte requests per slice per L2 clock. The ICNT and L1 issue envelopes each allow one sector per SM per core clock. The SM120 simple-DRAM ceiling uses the profile's channel clocks. Domain links charge remote Q, scores, result and multicast copies. Sharded ranking writes and rereads complete partial runs. The model assumes perfectly phased prefix reuse and even service among participating engines. Bank conflicts, row skew, polling and queue stalls can increase latency. An ID slot stays reserved across the consumer handoff. Descriptor queue depth affects area and available burst storage, with no speculative benefit to steady throughput.

E13 component scaling prices both arithmetic formats, physical SRAM bank counts, glue, placement and integration. Nine independent 64-bit Q banks feed each D128 FP4 lane including weights. A Key tile occupies multiples of 18 single-port banks. Each 16 KiB rank increment uses a 1R1W macro. Area includes descriptor pointer queues, active commands, score storage, MMIO state, extra sector tags, return bitmaps, network pipeline registers and distribution overhead. Native arithmetic remains intact. The separate hypothetical credit applies only to two independently removable K64 units per SM. Power limits are illustrative incremental design scenarios. The E13 activity and memory proxies do not establish full-chip energy, physical timing closure or production-process macro cost.

## Packed trace cost

Pass packed case directories containing `sim.log`, `out` and `trace` to
`trace_cost.py`. It reuses the E5 audit. Compare like preparation scopes,
fixture identities and hardware. The physical columns price all 192 SM
positions while the active configuration uses 170. The incremental dynamic
energy uses simulated activity with E13 component estimates. Dividing by
the observed interval includes idle gaps in the power average. Retention
sensitivity uses the active configuration. These estimates omit baseline
SM and system energy.

For one scoring slot per pair, a nonzero lookahead reserves 16 KiB more
per row inside the existing rank SRAM. Stripe the queue over two 128-bit
1R1W banks for simultaneous 32-byte reads and writes. Round the remaining
work and ID storage separately. The queue needs a partial word per slot,
two pointers with phase bits and a bypass path for same-edge consumption.
The register allowance does not validate routing, arbitration or frequency.
The lower and upper activity cases replace the existing FIFO byte count
with paired and masked 128-bit accesses respectively. They exclude separate
spill copies. The cost tool rejects staged traces with multiple scoring
slots per pair and uses measured merge occupancy instead of the analytical
merge timing for staged runs.

## Paired Q fanout

`controls.py` also writes `paired-area.csv` for even lane counts with one
command queued per slot, eight Key banks, 256 credits, 256 staged tuples
and two rows per domain. Price 192 physical SM positions. With fanout two,
provide nine Q banks per head served, rounded up for capacity. Charge the
full dot array, feeders and reduction, another 64 FP32 values per active
pair and one register stage across the Q port. The broadcast proxy uses
the existing register cost. Its routing and timing need physical validation.

The useful dot ceiling for full Key pairs is 128 / ceil(128/L) at L lanes.
The trace tool checks row-level rounding against each domain's measured
busy cycles and Q and Key bytes. Count one Q macro read set per shared
head and both dot paths in the switching and routing model. There is no
separate characterized clock or broadcast power model. Compare these
proxies with equal-cap single-Key points before choosing a candidate.

## Scanner lead

Use two matched prepared B1 84+84 case directories at the two lengths.

```sh
python3 -B lead.py "$EXP" "$OUT/lead.csv" "$CASE128" "$CASE256"
```

The period is the inclusive interval from the second group's first dot to
the first group's last output store. Hold that period fixed for 13 consumer
waves. Sweep the position of one short group, endpoint depth, lane count,
fanout and rank capacity. Count causal work for each domain separately.
A domain processes groups in order, starting each after both its previous
work and the release of the reused bank. Optimistically release every bank
at the start of its consumer. Independent domains can advance at different
rates. Startup, DMA, selection, mapping, launch and synchronization are free
only in this lower bound.

The maximum cumulative domain demand beyond its deadline gives the lead
with unlimited banks. At finite depth simulate both zero lead and enough
lead to finish all primed work. A positive delay even with unlimited lead
means that no amount of early preparation alone meets this cadence. Leave
the corresponding minimum lead blank. The scaled columns multiply each
busy interval by the observed second group's first-dot-to-publication time
divided by its dot floor. They test sensitivity to service loss and do
not predict how stalls change with shape or hardware. The period is a
fixed-window assumption, not a new measurement of attention latency.
Rows outside the simulator's compact tag limit are analytical only.
