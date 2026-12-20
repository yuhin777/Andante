# Contention impact at 512 Ki

Compare the same nine [selected E5 requests](../README.md#selected-512-ki-comparison)
under four contention assumptions. Use a measured RTX 5090 pipeline denominator
at B=8. The predictions cover one synthetic cached-prefill layer, from recurring
preparation through the last latent output and any required LSE. Keep conversion,
all 1,024 rows, all offsets, one 128-tile join per request and dispatch.

The [seven-profile replay](../sram-cim/expanded.md) applies the same controls
to all B=8 cases. A.X-K2 at 256 Ki and dots3-note-prev at 512 Ki each supply
independent pause sequences per tile and offset. Both transfer the H64 CSA
parameters across workloads. Their attention penalties remain assumptions.

## Reproduce

Use the archived service JSON and checked score stream from the
[selected comparison](../README.md#selected-512-ki-comparison). Supply the two
scored JSON files from the [calibration paired study](../../e04-validation/rtx5090/indexer/contention.md#paired-replays)
with the publication network. H64 needs `random` and `sync`. H32 needs `random`
and `private`. Each needs its own matched solo, joint and Q85 controls in the
format emitted by `study.py`. Keep the capture, observer and timing reference
fixed within each pair. The importer checks their identities, the held Q1
grid and the native and simulated Q85 output hashes against the control.
No forecast, packet replay or new hardware samples are required. Use the
existing nine-row nominal schedule and per-offset report as independent
references. The replay checks each client's external bytes separately because
moving bytes between clients can preserve the aggregate bandwidth floor.

Run from the checkout root on the RTX 5080 host with Python 3.10+, Make and a
C++17 compiler. Set `RUN` to a new output directory, `INPUTS` to the service JSON,
`REPLAY` to the directory with `scores.bin`, `H64` and `H32` to the calibration JSON files
and `REF` to the earlier directory with `selected.csv` and `by-offset.csv`.

```bash
set -euo pipefail
export PYTHONPATH=.
e7=experiments/level2-sm120/e07-design-space
sel="$e7/sram-cim"
exp="$e7/contention"
mkdir "$RUN"
export IMPACT_ENGINE="$RUN/e7-impact"
make -C sm120/model/runtime -j2 test
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -I. "$exp/service.cpp" -o "$IMPACT_ENGINE"
python3 -B "$exp/test_impact.py" -v
python3 -B -m unittest discover -s sm120/test -t . -v
python3 -B -m unittest discover -s "$sel" -v
python3 -B "$sel/compare.py" --inputs "$INPUTS" --replay "$REPLAY" \
    --save-schedule "$RUN/selected.csv"
cmp "$RUN/selected.csv" "$REF/selected.csv"
python3 -B "$sel/compare.py" --inputs "$INPUTS" --schedule "$RUN/selected.csv" \
    --csv > "$RUN/rates.csv"
cmp "$RUN/rates.csv" "$REF/by-offset.csv"
python3 -B "$exp/impact.py" --inputs "$INPUTS" --scores "$REPLAY/scores.bin" \
    --selected "$RUN/selected.csv" --h64 "$H64" --h32 "$H32" \
    --engine "$IMPACT_ENGINE" --out "$RUN/study"
```

## What changes

The [v4 scheduler](../../../../sm120/model/runtime/prefill.hpp) owns all queues,
admission decisions and wall-clock publication and join events. Its default
policy still runs preparation, scan bodies and attention on a common virtual
clock. The [experimental policy](service.cpp) changes progress between events.
It splits the same tile body at the [actual group stops](../../../../sm120/model/frontend/prefill.py).
Startup and selector pauses use one clock, useful K frames another, and native
work a third. All clocks retain the v4 byte offers per unit of work. A producer
may overlap another request's grid. Its own grid must wait for every writer.

| Case | Service during overlap |
| --- | --- |
| A · Ideal overlap | Give scan and consumer separate L2 and DRAM budgets. Retain each solo limit, normal preparation versus scan competition, and all fixed work. Apply the memory floor to the larger client on each link plus preparation. |
| B · Nominal | Run the original driver first. Check the segmented zero-penalty replay against its period, demand, overlap and scheduling counters. Use the original period for ratios. |
| C · Evidence-based sensitivity | Use shared keys with random skew inside one frame for each index head count. This is a proxy for decorrelated issue phases, with matched solo service and no router change. |
| D · Adverse sensitivity | Stress H64 with synchronized shared starts and H32 with disjoint streams. Each uses a single paired condition. Keep the long-context traffic fractions unchanged. |

Only the simulated CSA consumer in the calibration study has a measured paired effect in these windows.
Both head counts use that consumer. Applying H64 to ERNIE and H32 to Kimi is
a transfer assumption. Simultaneous tile admission does not establish simultaneous
packet injection. The study neither assigns probabilities to phases nor fits
the E5 predictions. D supplies no bound on performance.

### Service calculations

[calibration inputs](evidence.py) must have simultaneous release and a scan fully
contained in one Q85 wave. Define `p` as the attention time increase over
the matched solo wave divided by joint overlap. This assigns the increase to
the intersection and leaves the remaining tail at solo speed. Define `q` as
the change in summed recurring waits across producers divided by summed useful
frame clocks. Initial fill, injection retries and the slowest producer's ratio
are not added. For synchronized H64 the anomalous isolated scan is unsuitable
as a reference. Retain the signed observation but use joint recurring waits
over useful work as absolute stress relative to gap-free v4. Transfer only
dimensionless quantities across clock domains.

During simultaneous useful K and native consumer work, use

```text
a = 1 / (1 - p × min(active K sites / 128, 1))
k = 1 + q × active CTAs / SM count
R = fixed scan offer + active K offer / k
G = consumer offer / a
r = max(1, (R + G) / L2 capacity,
           (scan spill × R + consumer spill × G) / DRAM capacity)
```

Advance fixed work, K and consumer by wall time divided by `r`, `r × k` and
`r × a`, respectively. This normalizes the **reduced** offers once. It can
redistribute service on a saturated link. Elsewhere retain common v4 pressure
including preparation, subject to A's separate budgets. Linear occupancy
scaling and saturation at the observed producer count are assumptions.
The native service combines mapping and attention. E5 has no finer boundary.
Short waits may be transient, and other phases, multiple owners and skewed
tails may behave differently. No claim separates fabric costs by component.

The CTA waves in v4 are an equivalent distribution of the measured service.
The [E4 Kimi path](../../e05-operator/prefill/native/dispatch.py) runs three
sequential 32-head calls with layout copies. At one CTA per SM, three separate
grids would have three partial waves. The equivalent grid has only one.
Keep the measured aggregate duration, including those copies, exactly once.
The traffic proxy omits separate copy traffic. Neither the Kimi dispatch nor
ERNIE's two-dimensional grid establishes the [proposed adjacent head groups](../../../../doc/sm120/programming-model.md#from-ready-tiles-to-native-attention)
or their KV reuse. Report the [cold, all-pass and clock controls](../README.md#scheduling-and-traffic-assumptions)
alongside C and D. Both sensitivities retain nominal locality and exclude
additional stalls during preparation or isolated K service.

### Read the outputs

- `parameters.csv` records raw intervals, signed ratios, recurring waits, `p`
  and `q`. Keep these inputs and the schedules local.
- `selector.csv` compares normal watermark sampling with every pending append
  visible before each possible launch. This diagnostic changes no timing
  inputs. The service model stretches useful work and never appends a DMA
  stall trace. It cannot reconstruct queue-dependent selector feedback.
- `service.csv` reports wall times per completed request in microseconds.
  `producer_us` integrates scan-body SM time in the measured window divided
  by completions and SM count. `producer_excess_us` counts lost progress on
  the same basis. Publication is a separate fixed capacity cost. Boundary
  tiles may be partial. `body_joint` and `key_joint` divide intersections
  with the consumer by scheduler wall time before dispatch. Coverage uses
  consumer time or K SM-time as indicated. `aligned_first_k` counts the share
  of first K starts with all 128 tiles of their request on one scheduler edge.
  Owner and site statistics are conditional on useful K overlap.
- `by-offset.csv` retains paired rates, speedups and signed losses. In order,
  nominal, additional, total and adverse loss use 1 minus B/A, C/B, C/A and
  D/B. `medians.csv` takes the median of each paired statistic.
- For each of C and D, `_no_k` holds the consumer rule fixed and sets only
  `q` to zero. The signed period change includes rescheduling and bandwidth
  feedback. Compare it with `gross_k_us`, the integral of active K sites
  times `dt × (1 - 1/k)` divided by SM count, clock and completed requests.
  `hidden` is one minus that quotient of period change and gross delay.
  This capacity comparison can fall outside [0,1]. It cannot identify the
  fate of individual stalls.

Use the [run record](../../../run-record.md) for inputs, revisions, checks,
limitations and results. Keep measured values, reports and figures outside Git.
