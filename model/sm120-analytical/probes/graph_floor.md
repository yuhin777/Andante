# Where does a short CUDA graph node start?

The [independent CUDA calibration](independent.cu) divides the event time of
256 consecutive empty grids by 256. This estimates an empty grid's **total
increment** in a chain. [The engine](../engine.py) charges that value once
before each launched grid. [Kernel scoring](../kernels.py) retains this
increment. The alternative of removing the full charge would attribute all
of an empty grid's service to an unobserved gap. The diagnostic checks both
interpretations against independent work.

## Collection

Use the isolated Python environment and device selection in the
[probe instructions](README.md). Run on an otherwise idle RTX 5090. Keep
the GPU UUID, clocks, load, revision and invocation with the run. The probe
uses only PyTorch, Triton and NVML. It opens no workload or timing fixture.

```bash
source sm120-analytical/probes/env.sh
python sm120-analytical/probes/graph_floor.py graph_floor01
```

Copy the new directory into the local E4 run. On ICT 32, from
`model/sm120-analytical`, use the existing independent hardware database
and a new report path.

```bash
python3 graph_floor_check.py "$DATA/graph_floor01" "$DB" "$NEW_REPORT"
```

Each CTA updates 32, 128, 256 or 512 contiguous int32 elements. Each grid
loads the preceding grid's values through a Triton `.cg` load and adds
`1 + (index & 15)` before storing to the same addresses. For 1, 85, 169,
170, 171, 340 and 341 CTAs, capture separate single-stream graphs of 1, 8,
32 and 64 identical grid launches. The geometry sweep crosses multiples
of the 170 SMs. Multiple CTAs can reside on one SM, so crossing these
multiples need not start another resident wave.

Check every element against the initial index plus the accumulated updates
after warmup, event measurement and activity profiling. The five warmup
replays and the initial compilation launch are included in these checks.
For each geometry, take nine event samples per length, rotating length order.
A device delay precedes each start event to give the host time to enqueue
both events and the replay. No timing node occurs inside the graph. Collect
nine more replays per length under CUPTI on the same stream without events.
The two passes may experience different clocks, scheduling or profiler
overhead. The NVML sample after the event pass is a snapshot only.

`events.csv` stores total replay microseconds. `activity.csv` stores relative
start and end nanoseconds in launch order, with a separate origin per
geometry. `run.json` binds both CSVs to the probe source, environment and
validation checks. The checker requires 1,008 event intervals and 26,460
kernel records. Keep all samples, including outliers.

## Accounting and interpretation

For each replay, compute the sum of kernel durations, interval union,
first-start to last-end span, uncovered gap (span minus union) and overlap
(sum minus union). Exclude all gaps between graph replays. Retain per-position
medians across the nine replays to match native kernel scoring.

For a geometry, use three independent views of the boundary.

- **Event increment** is the median paired difference of the 64- and 8-node
  totals divided by 56. This cancels a constant per-replay event or launch
  cost. Also contrast 64 with 1 and 32 to expose length dependence.
- **CUPTI service** is the median of the nine 64-node duration sums divided
  by 64. The direct **CUPTI gap** uses uncovered time divided by 63. If any
  overlap is reported, the simple serial interpretation needs review.
- **Effective gap** subtracts CUPTI service from the unprofiled event
  increment. Its difference from the direct gap is the closure error.
  A large error means the two passes cannot support a precise additive split.

Use median plus or minus three median absolute deviations for each sample
series. The gap envelope spans both the direct gap interval and all three
event slope intervals minus the service interval, subtracting opposite
endpoints. Preserve negative endpoints as evidence of uncertainty. This
is a sensitivity range with no statistical coverage guarantee. For each
geometry, `launch_minus_gap` gives the range of service time potentially
removed by subtracting the entire calibrated launch increment. A positive
lower endpoint puts that subtraction above both estimates of the gap.
`compatible_geometries` counts envelopes containing the nominal launch
value at the database clock. Agreement alone cannot identify a physical
dispatch latency.

The checker also evaluates a warm [engine](../engine.py) grid with the
marker's load and store footprint, one independent request stage, a
32-register occupancy scenario and five issue slots per warp for the
load, mask, two additions and store. This is an algorithmic proxy. It
does not measure register allocation or exact instruction scheduling.
Compare its full duration with the event increment and its duration less
one launch with the median of the 64 position medians. Report absolute
errors in microseconds for the full and subtracted estimates. Neither comparison supplies a model parameter.
This control cannot establish the boundary for concurrent grids,
programmatic dependent launches, memory fills or target-specific work.
