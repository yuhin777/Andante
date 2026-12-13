# Conditional Andante-SM120 prefill study

Use the [cached-prefill workload](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/workloads.md),
[datapath](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-sm120/datapath.md) and
[publication contract](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-sm120/programming-model.md)
from `905e720`. This is an E05 development study on prepared inputs.
For the current SRAM-CIM design and request scheduler, see the
[E7 study](../../e07-design-space/README.md#request-throughput).
A stock RTX 5090 can supply native measurements. P2 and P3 are simulated.
The archival estimates here cannot qualify a complete operator or establish
throughput on modified silicon. Use the [measurement protocol](native/protocol.md)
for the separate synthetic hidden-to-latent operator, replacement windows,
input-matched pressure diagnostics, native policy selection and confirmation.

## Reproduce a development run

Run from the repository root with Python 3.10+ and a C++17 compiler.
Set `MAIN` to the main checkout with the local E01, E04 and E05 results.
Use a fresh local `RUN` under E05 results. The [native setup](native/README.md)
uses CUDA on the RTX 5080 for untimed checks. Follow the [layout check](native/layout.md)
and [resident graph controls](native/active.md) for separate functional tests.

```sh
e=experiments/level2-sm120/e05-operator/prefill
python3 -B -E -S "$e/archives.py" stage --experiments "$MAIN/experiments" --out "$RUN/archive"
make -C model/sm120/runtime -j2 test
python3 -B -E -S -m unittest discover -s model/sm120/tests -t . -v
python3 -B -E -S -m unittest discover -s "$e" -v
python3 -B -E -S "$e/native/test_capture.py"
```

`archives.py` validates the archived raw digests, stage metadata and sample pairs,
checks the frozen board profile, and splits calibration inputs from scoring targets.
Send only `calibration.json`, the untimed capture tree (`CAP`) and its staged
`sources.json` to the CPU prediction job. Keep `targets.json` off that path.
Include the shared Level 1 baseline and `e04-validation/native/eval_stage2_csa.py`
when staging tests. `CAP` contains one folder per final length. `PACKAGE` is the
source directory created by `native/stage.py`.

```sh
python3 -B -E -S "$e/footprints.py" --captures "$CAP" --sources "$PACKAGE/sources.json" \
  --out "$RUN/footprints.json"
python3 -B -E -S "$e/offline.py" --calibration "$RUN/archive/calibration.json" \
  --footprints "$RUN/footprints.json" --workers 4 --out "$RUN/predictions.json"
shasum -a 256 "$RUN/footprints.json" "$RUN/predictions.json" > "$RUN/prediction-sha256.txt"
```

Finish the test suite before prediction. Some legacy tests rebuild the engine
using the build script. Keep the binary hash stable from prediction start
through completion. To separate the effects of scan latency, external traffic
and the number of KV reads, run the follow-up sweep on the same input files.

```sh
python3 -B -E -S "$e/factors.py" --calibration "$RUN/archive/calibration.json" \
  --footprints "$RUN/footprints.json" --workers 4 --out "$RUN/factors.json"
```

The follow-up crosses the two values of each of the three factors at B=32.
It also repeats the coupled cases at virtual B=64 to check convergence.
The maximum external scan fraction at the serial reference rate is
`(native_us × DRAM_GB_per_s × 1000 − consumer_bytes) / producer_bytes`.
This is a necessary condition under the stated payload assumptions.
A negative value means the consumer offer alone exceeds the external
budget. A value above one leaves headroom even for the full scan offer.
Both values are retained without clipping. This test does not recover a
hardware hit rate or establish that the histories fit on a physical card.

After sealing predictions, run the evaluator with the original local targets.

```sh
python3 -B -E -S "$e/archives.py" score --targets "$RUN/archive/targets.json" \
  --predictions "$RUN/predictions.json" --out "$RUN/scores.json"
```

Retain a [run record](../../../run-record.md) with hashes, runtime environment,
raw observations, exclusions and uncertainty. The archive IDs in `archives.py`
select an immutable development set. Reusing that set cannot yield blind results.

## What is measured and what is assumed

- **Native.** Interpolate the two endpoint medians independently for index and
  paired map plus attention. `total_us` is a serial estimate. The scorer compares
  the interior length with independent outer event totals. It also compares
  the same per-request estimate with the better of archived serial and dependent
  runs where available. Devices, kernels, clocks and boundaries can differ.
  In particular the older CSA path did not explicitly verify the LSE return.
  Its times are a proxy. A fastest validated B1 on the same platform and
  boundary must be measured for the final denominator.
- **Functional data.** The independent selector in
  [prefill.py](../../../../model/sm120/frontend/prefill.py) operates on FP32 scores.
  The GPU fixtures check retained scores, exact lists and attention. The offline
  timing model reads those lists. It does not recompute every dot or simulate
  a physical arithmetic pipeline. Validate GLM expansion, ERNIE's local window,
  CSA page lookups and signed padding again when computing distinct physical
  records and total visits per tile. Kimi and Mistral share a seeded index fixture.
- **Producer.** The isolated [DMA reference](../../../../model/sm120/frontend/dma.py)
  replays the longest contiguous scan per service geometry. The end of any
  prefix g is its last frame start plus RH. This reuse requires ordered replies,
  fixed latency and no map lookahead. The separate tests cover mapping and skew.
  Use the frozen SM sector queue as a credit assumption and per-CTA launch as an
  admission proxy. Q and K share credits in sequence. Q sends one sector per
  clock when possible. Count Q writes, key startup, missed frames, arithmetic
  and pacer tail `31 + 15H/16`, selector drain, one output sector per clock,
  two visibility delays and the first legal reuse edge. Output and terminal
  service are reserved in the timing model. Abort and stale-generation behavior
  have separate functional tests. No extra grid launch is charged in a repeated
  prepared window.
- **Consumer.** Mapping, all head passes and output are bundled in the native
  remaining service. Normalize per-request service over `1024 × parts` units
  at one simultaneous unit per SM. Parts per row are two for CSA and four for
  ERNIE. GLM and Mistral each use one. Kimi combines three serial passes in one
  equivalent. This preserves average service capacity while explicitly charging
  underfilled waves. The last part completes a row. The same service is used in
  P2 and P3. Main inputs are ready and no native K64 fallback runs.
- **Memory.** Charge one logical Q/output payload per row, ID and terminal
  traffic, and KV visits. The reuse case offers each distinct record once per
  tile and serves scan reads at the L2 envelope. The stream case offers all
  visits per consumer head group and all scan traffic to external memory.
  Consumer offers see both limits. Record sizes are 584 B for CSA, 528 B for
  GLM, 1,152 B for ERNIE and Kimi, and 656 B for Mistral. Query/output payloads
  use BF16-equivalent widths. These offers cannot replace hardware counters.
  Producer stores are amortized over the scan body for aggregate pressure.
  For instantaneous scan and consumer rates S and C in bytes per service clock,
  elapsed clocks per service clock are
  `max(1,(S+C)/L2,(spill×S+C)/DRAM)`. Bandwidth uses the frozen read probes
  converted with the chosen MHz. A cold offer exceeding measured solo service
  also pays the bandwidth floor. Publication advances on wall time.
  This approximation preserves bytes at the price of common slowdown. Cache
  sharing across tiles, line fragmentation and relative arbitration are unknown.

## Timing implementation and reported quantities

The existing `sm120-engine prefill` command reads one versioned header followed
by one record per tile. Each line uses space-separated numbers.

```text
1 sms active_requests tiles_per_request rows_per_tile parts_per_row overlap warm epochs consumer_cycles l2_bytes_per_cycle dram_bytes_per_cycle spill
body_cycles publication_cycles producer_offer_bytes consumer_offer_bytes
```

P2 waits for its cohort to finish publication and then for all readers. P3
releases individual tiles to a shared FIFO, retaining two result slots per
producer until final consumption. Both assign requests round-robin. Completions
precede admission at the first legal edge. Resolve coincident returns by slot.
The engine treats worker events as continuous time in core-clock units.
For `warm=0, epochs=1`, drain the finite batch. Otherwise replace each request
when it finishes. The virtual sweep replicates a single measured footprint across
private requests. It cannot establish device capacity, actual cache reuse or
the effect of request diversity. A window begins after at least `warm × B × 1024`
rows and ends after at least `epochs × B × 1024` more. Use the actual completed
rows because simultaneous returns may overshoot either threshold.

`cycles`, `completed_rows`, overlap, pressure and blocked SM-clocks refer to
that window. Admissions, reuse, maximum slots and first/last timestamps include
warmup. `p3_over_serial_estimate` uses a batch-independent serial proxy. Compare
P3/P2 for the policy change only. The driver checks two window lengths at high B,
both reuse cases and one-factor stress points for credits, consumer time,
visibility and design clock. The clock scenario varies the proposed design's
clock and retains native microseconds and probe GB/s. These scenario differences
are conditional sensitivity tests. Keep all failing comparisons visible.

## Separate internal demand from external bytes

The original version 1 stream is retained for reproducing the coupled
stress. Version 2 replaces the producer spill switch with a fraction and
appends a consumer fraction and an integer number of tiles per ready group
to the first line. Keep all logical head-pass visits in the L2 offer.
For instantaneous rates `S` and `G` use one dilation
`max(1, (S + G) / L2, (s S + g G) / DRAM)`. This assumes common progress
under contention. It does not model independent priority or derive a cache
hit rate. Externalize all producer non-key bytes in the sensitivity study
and vary the key share separately.

```sh
python3 -B -E -S "$e/memory_budget.py" --calibration "$RUN/archive/calibration.json" \
  --footprints "$RUN/footprints.json" --out "$RUN/budget" --workers 4
```

Run both policies with a 128-row readiness gate. P2 admits the largest
whole-group cohort fitting the SM count. P3 can publish individual tiles
and begins a consumer group only when enough tiles are available. This
abstract gate allows mixed histories. Hardware support, rebasing and
dispatch for that mixed grid remain assumptions. Compare fractional capacity
and rounded wave counts at the same offered bytes. Each variant also tests
its own highest external share consistent with the peak solo tile at full
occupancy. An increase in misses during interference can exceed this
assumption. A ceiling from a standalone read probe is a scenario limit.

`thresholds.csv` gives the necessary aggregate break-even condition relative
to the prepared serial estimate. `grid.csv` retains the schedule outcomes.
Use [recheck.py](recheck.py) with the sealed operator pilot to rebuild the
eight footprints and directly substitute its same-execution, B=1 marked
index-to-output service. The optional stock-consumer scenario grants
all its observed read and write traffic and reserves producer non-key
bytes before solving for the remaining key share. It omits any extra
mapping traffic. Negative shares rule out a strict gain under this budget.
Above-one shares leave bandwidth headroom. Neither result demonstrates a
complete-operator speedup or identifies the proposed DMA's service.
