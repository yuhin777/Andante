# Joint replay for Andante on SM120

The paper model joins the [scan controller](../../hardware/andante/scan.h),
[wave controller](../../hardware/andante/wave.h), a native persistent consumer
trace and a [sector cache](../../hardware/cache.hpp).
The [replay driver](../../../../experiments/level2-sm120/e05-operator/andante/replay/)
runs on a CPU. Full-size timing consumes prevalidated IDs. Validate the
actual ranks, IDs, translation, BF16 output and FP32 LSE separately with
the [functional checks](functional.md). The trace measures only the native
software component. The model predicts Indexer timing. Small FlashGPU-Sim
runs exercise instruction behavior, admission, publication and wave
sequencing separately.

## Inputs and timing boundaries

Use the [CSA configuration](study.json) and a verified B32 capture for each
context. Keep the same ID and slot binaries, 25 × 170 native CTA records,
untimed output hashes, event samples and memory parameters across P2 and
P3. Preserve hashes of these inputs with the run. The full trace and the
median must come from the same implementation and placement. A traced
run provides relative map, pass and synchronization lengths. The
uninstrumented CUDA-event median provides total service. Let `T` be its
duration in core cycles. Scale each segment by

```text
(T − launch_credit) / sum over native waves of max_j(sync_j − start_j).
```

Round individual segments to the nearest cycle. This can introduce a few
cycles of residual error. The default launch credit removes 5,501 cycles
before placing the one sparse launch at time zero. It is an assumed split
of the event budget. The calibrated consumer already includes software
startup, count and mapping, attention, stores, CTA-local waits and the
exposed native grid barriers. Charge the measured barrier once per
consumer wave. The added scan-only fill gets a one-edge release.

Use 2,895,000 core cycles per millisecond. Match the [baseline endpoints](baseline.md)
as follows. Prefixes ending before wave 26 have no operator latency.

| Interval | Calibrated cycles | Raw cycles |
| --- | --- | --- |
| Complete through graph retirement | Common preparation + `calibrated_release` | Common preparation + `release` |
| Index launch to output completion | `calibrated_release` | `release` |
| First QK to last store proxy | `calibrated_last_output − calibrated_first_grant` | `last_output − first_grant` |

Only the internal interval drops the final grid release. The last CTA
completion proxies the store edge. The first admitted K64 grant marks the
first QK. The fill is identical in both trajectories. Keep the older
`compare.py` calculation through the last-store proxy distinct from the
graph-retirement comparison. Both raw and corrected replays use the
same measured consumer segments. Raw replay retains all modeled response
extensions, so it is a diagnostic for the correction, not an uncalibrated
whole-program simulation.

## Three controls for attribution

A full schedule has 4,096 tiles of eight rows. Two consecutive tiles share
a request. Pair `i` owns request `i mod 32` starting at row
`16 floor(i / 32)`. At most 85 pairs run at once. The CTA consumes only
the previous generation's tile on its own ordinal. The wave releases only
after all scans fence ID stores and all consumer CTAs drain. Every CTA
still joins the release. Peer feedback and follower delay are off.

- **P3** admits each scheduled scan after 1,336 cycles, then allows issue
  and consumption on the following edge. A CTA without a submission can
  start immediately. Wave 1 fills. Waves 2–24 have 170 scans and consumers.
  Wave 25 has 16 scans and 170 consumers. Wave 26 drains 16 consumers.
- **P2** uses `--no-overlap`. On each of the 24 mixed waves the latest
  publication gates **all** consumers until the following edge. This also
  gates the 154 consumer-only CTAs in wave 25. The last drain starts at
  release. The one-edge gate models an ideal additional dependency with no
  extra software collective. The cold start, warm cache across waves,
  launch, tile assignment, scan reservations, consumer segments and
  release rules otherwise match P3. Arbitration runs again with the
  serialized requests. Subtracting P3's geometric overlap from a sum of
  isolated stage lengths would lose the change in cache and queue state.
- **P1** uses a scoring proxy from P2. Each scan wave reports `score_end`,
  the latest rank write over all active readers. Its ordinal can differ
  from the latest ID fence. `score_sum` sums these edges relative to each
  scan start. Regular selector reservations fit between rank arrivals.
  Replacing `scan_sum` by `score_sum` removes the exposed selection and ID
  export tail. A software selector still needs access to the
  `score_elements` valid ranks, selection service and publication. Price
  those explicitly in the outer analysis. P2's memory trajectory includes
  ID writes and omits rank materialization. A transferred P1 estimate
  cannot predict the cache effects of a new software kernel. It is an
  attribution sensitivity.

[Diagnostics](../../../../experiments/level2-sm120/e05-operator/andante/replay/diagnostics.py)
reconcile the calibrated wall clock. With `S` the scan sum, `C` the consumer
sum, `O` the intersection of the two wave envelopes and `H` the exposed
control time, the duration is `S + C − O + H`. P2 exposes 25 admissions
and 24 gates. P3 exposes only 24 admissions because the earlier start at
wave 25 hides its submission. Both include launch and all releases.
P2 minus P3 therefore equals P3's overlap plus the signed changes in scan,
consumer and control time. The fill, drain and selector and export tails
are already inside the accounting. Never add them again.

## Memory and contention

The publication `sparse-5090` profile uses 128 L2 partitions, 256 sets of
24 lines, 128 B per line and 32 B sectors, for 96 MiB. The historical
integrated `nominal` preset has different geometry and clocks. Each replay
partition has 64 queued lookup opportunities, 192 miss records and a
96-reader merge limit. A retry consumes no request credit. A merged
sector avoids a new DRAM read but waits for the in-flight response.
Full-sector stores allocate without a read and count dirty sectors on
eviction. Report reads and writes separately at 32 B each. There is no
terminal flush. The raw accepted-request denominator for each stream is
`hit + merge + forward`, excluding retries.

Core and interconnect run at 2,895 MHz, L2 at 2,317 MHz and DRAM at
13,801 MHz. The transport model uses 260 core cycles to L2, 254 core
cycles to memory plus 24 DRAM ticks, and one 32 B transfer per four DRAM
ticks on each of 16 channels at peak. The independent E3 `dram_copy`
median in GB/s divided by `16 × 32 × 13.801 / 4` sets sustained efficiency.
The fixed delays and the sustained service rate are separate knobs.
The trace-level backend approximates fabric arbitration with fixed delay,
finite queues, ordered channel service and response serialization. It
does not simulate the full interconnect or DRAM command scheduler.

Each arm starts with two cold, independent caches. One sees both streams.
The second sees the same native consumers with no scan or ID stores. Both
retain state across waves. At a wave boundary the reference starts no
earlier than its previous release. Within a wave it applies the same
consumer opening rule as the joint run, including the P2 gate. For CTA
`j` let `N` be nominal service, `J` the raw duration and `R` the reference
duration. The corrected duration is

```text
N + (J − N) − (R − N) = J − (R − N).
```

Subtract before selecting the critical CTA. An improved cache hit can
make the signed change negative. Take the maximum of the corrected
consumer finish and scan fence, then apply the release. Scan timing and
all counters come from raw arbitration. Corrected epochs do not feed back
into cache ordering. The sum of per-CTA extensions uses SM-cycles and
differs from the change on the wall-clock critical path.

Synthetic aligned bases, one sector per CTA per cycle, a response tail of
up to 1,024 cycles and uniform spacing within each segment are model
assumptions. Captured slot indices select physical pages. Descriptor,
spill and translation traffic are incomplete. Native elapsed service
includes their isolated costs. The differential cannot reconstruct their
missing contention.

### Independent native pressure control

[The transfer analysis](../../../../experiments/level2-sm120/e05-operator/andante/replay/contention.py)
uses separate 512K RTX 5090 experiments with real mapping and one-panel
attention. Two I/O warps generate synthetic Key loads. Within each binary,
compare eight-row, two-recipient traffic with idle probes. Validate the
32 per-request output hashes against the common fixture and the two
probes' BF16 and LSE hashes against one another. Take the median of 15
**within-round** active/idle ratios after four warmups. The probe shuffle
seed differs from the workload seed.

For each mixed wave, multiply the nominal consumer envelope by this ratio,
replace the old response extension and take the maximum with the original
scan finish. Preserve the fill, drain and releases. Apply this stress even
to the entire partially populated mixed wave. The adjacent layout uses
continuous loads. The framed layout separates per-frame scale reads and
adds native issue and synchronization costs. The latter is an adverse
case. The panel count, CTA layout and load issuer differ from P3, so
neither ratio estimates hardware DMA latency. These controls reveal
sensitivity to consumer interference. They cannot validate per-slot
deadlines, the replay's L2 counters or the scanner's response to sustained
backpressure. Use a fresh joint replay for changed hardware parameters.

## Capacity and service limits

During a scan, the Indexer owns all four K64 paths. Its grant budget is
one per partition every 16 cycles. `native_k64_grants = 0` follows from
the supported consumer's K16 and K32 instruction mix. It is a design
constraint. A native K64 client during indexing is unsupported. Preserving
concurrent K16 and K32 service may require duplicate dispatch, operand
and writeback stages. Account for these in addition to the
[private storage and logic budget](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md#per-sm-allocation).
No area, power or frequency parity follows from the grant count.

An eight-row scan issues 128 grants per 16-Key group, including padding.
The minimum service is 512 cycles per group. Divide four times the grant
count by `scan_sm_cycles` for the fraction of active-reader capacity used.
The denominator `170 × release` instead includes idle SMs, launch and drain.
Attention needs at least 11,520 K16 and 4,480 K32 instructions per query,
or `(11,520 × 32 + 4,480 × 16) / 4 = 110,080` dispatch cycles per row.
Dispatch demand divided by raw attention SM-cycles is a lower bound on
occupancy of those ports. It is not a hardware utilization counter.

Diagnostics derive a per-ordinal lower bound with independent dispatch
using the maximum of the two demands. A shared dispatcher instead needs
their sum on each SM. Take the maximum over SMs **within** each wave and
sum over waves. Both floors ignore setup, dependencies, memory and
release. The reported shared-floor excess sums positive differences
between the shared floor and each P3 active wave's elapsed cycles. It
shows how much of the original schedule fails that resource test. Actual
rescheduling, overlap and memory response remain unknown.

The private return FIFO has eight sectors and the pending table holds 204
requests. The replay integrates depth and time at capacity over each
reader's active interval, including skipped idle edges. Divide entry-cycles
and full SM-cycles by `scan_sm_cycles` for mean depth and full fraction.
`blocked_replies` counts attempts the controller rejected, including a
single-port FIFO pop conflict. Time at capacity alone does not prove a
stall. Distinguish staging misses, retry attempts, response handoff stalls
and exposed scan overrun. A zero denominator is unavailable.
