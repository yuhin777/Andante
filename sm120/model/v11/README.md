# V11 Ports shared L2 and DRAM service

V11 Ports projects prepared sparse prefill on a hypothetical 170-SM
GPU with one dedicated Indexer per SM. The [shared heap](../heap.md)
supplies computation and publication timing. The only memory path uses
a KV map, frozen auxiliary traffic, shared cache replay and a joint
progress limit.

* [Quick start](../README.md#run-the-model)
* [Mapping and kernel evidence](mapping.md)
* [Modeling sources](../../../doc/sm120/v11-sources.md) and [validation methods](../../../doc/sm120/v11-validation-sources.md)

## From a tile to a sector request

[`heap.trace_tiles`](../heap.py) generates 128 eight-row tiles and
leaves the native traffic field empty until the engine expands the
requested map. The [scheduler](../runtime/prefill.hpp)
owns producer admission, heap timing, launch, clear, sort, visibility, the
last-writer join and native grid retirement. V11 supplies a phase deadline
and the joint grant limit to the [same service loop](../runtime/grid.hpp).
Service remains nonpreemptive at task boundaries.

[feedback.hpp](feedback.hpp) records launch edges, K-ready times, native grid
starts and eight noncontiguous ID publication windows. The Indexer preload
issues one 32 B sector per edge with 136 credits and a one-cycle release gap.
K has a command edge and 17-sector bursts every 8P cycles. Within each group
of 16 keys it fetches 0–15, 32, 16–31, 33. For physical sector s, [issue](trace.hpp)
inverts this permutation to burst ordinal b. Relative to the K-ready edge,

```text
t = 1 + floor(b/17) × 8P + b mod 17
      + floor(b/136) × max(0, L + 21 − 57P)
```

P is 16 or 32, L follows the frozen reply latency. Coincident readers are
stored as a run and expanded individually at tag lookup. Causal lengths
determine the active reader count at every sector. Only readers of the
same request share K addresses. Writers export one 32-bit ID every two
cycles. Cache allocation occurs at the final ID of a 32 B sector.

Each KV template is the mapped byte-offset stream of one request. Count
all 32 B sectors touched by each load envelope. A 656 B visit touches
672 B. A CSA visit has a 576 B part and a separate 8 B scale access.
The CTAs advance through 16-, 32- or 64-ID chunks in waves. CSA interleaves
two CTAs per row. SGLang splits heads across distinct launches. Eight equal
fractions of *grid time* receive their own exact KV byte counts, including
the partial last wave. These counts set L2 offers. A separate calibrated
residual covers other reads, writes and writebacks. An ID read aliases the
producer's written ID range. The auxiliary scratch streams use disjoint,
cyclic address ranges to approximate pollution.

The 24 GiB stride between disjoint request arenas separates modeled tags.
Only the pool-relative offsets come from the fixture. Allocation bases, cache
slice hash and inter-warp ordering are assumptions. The historical sweep
translates the first request's map because its archive retains only hashes
for the other candidate streams. Per-request maps use the same disjoint
arenas. Changing the sample seed also changes the abstract set hash.

## Which read reaches memory?

[cache.hpp](cache.hpp) is a finite-way tag simulator. It samples **whole
sets** for all clients together, including requests that will later hit.
Each 128 B line has four independent 32 B validity bits, dirty bits, fill
times and waiter counts. Use a cold cache at batch entry and keep it across
requests, including idle intervals. For every sampled read, enforce

```text
offered sectors = resident hits + new fills + joined waiters + retry observations
```

A pending hit avoids a new read. Merge-list overflow is an ideal retry
after fill. It increments the retry count with zero additional transfer.
A full global miss table or a set with all ways reserved defers tag service
until the earliest completion. Pending capacity scales with sampled sets.
Only resident lines can be evicted. Whole-sector writes allocate without
read-for-ownership. Track dirty victims separately. The legacy `evicted` counts
victim sectors displaced by K and KV accesses. Use `evicted_all` with
`dirty` for totals across all streams. The schedule already
charges ID stores at export and the fitted background writes at the native
range boundary. Adding dirty victims again would charge those writes twice.

The service clock does not receive a second stall term from waiters, tag
retries or the sampled blocking queue. This approximation captures changes
to reuse and link traffic. It does not identify warp-level waiting time,
partition queues, bank contention or the latency of a retry. The disabled
merge control can produce unstable feedback. Inspect the residuals.

The alternative `rd` counts distinct intervening sectors with a Fenwick
tree and applies a fully associative LRU threshold at sampled capacity.
It has no pending table. `fifo` changes victim choice with sector and
pending state intact. These controls test different simplifications.
They are local implementations, independent of the code in the cited
projects.

## Progress and wall time

On the first pass every requested read is cold for **scheduling**. Replay
the issue traces against empty initial tags on each iteration. The next pass
uses the resulting fills, normalized by sampled offers in a K launch cohort
or a native time bin and expanded by the corresponding exact byte counts.
K demand sums the products of active per-tile rates and their cohort fractions.
The main offer in bin j uses eight times that bin's KV bytes plus the
uniform background, divided by the measured whole-grid duration. The same
calculation with KV fill fractions, fitted residual reads, estimated ID
misses and writebacks sets the DRAM offer. Both clocks map virtual issue
times onto the wall timeline via the previous interval grants.

For each interval, reserve live writer bytes on both ports. The V10
per-source grant allocates the remaining capacities subject to

```text
f × scan_L2   + g × Main_L2   ≤ available_L2
f × scan_DRAM + g × Main_DRAM ≤ available_DRAM
0 < f, g ≤ 1
```

### Hard grants and the Ports correction

Each active ID writer reserves 2 B per wall cycle on both links. Let
`(x,y)` be the Indexer L2/DRAM offers divided by the respective remaining
capacities. Define `(a,b)` likewise for Main. Each client has one progress
rate shared by its two links. With spare capacity both hard grants are
one. Otherwise the nominal policy raises the two L2 allocations in
proportion to active Indexer sources and native SMs. Stop at the first
link limit. If a client reaches its demand earlier, assign the remaining
capacity to the other. This yields `(hI,hA)` in `GridService::grants`.

For simultaneous requests,
[ports.hpp](ports.hpp) bounds them by a second constraint.

```text
u = 1 / max(1, x, y)                  v = 1 / max(1, a, b)
C = max((x u)(a v), (y u)(b v))       s = 1 + 0.5 C
f = min(hI, u / s)                    g = min(hA, v / s)
```

The [frozen protocol](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e5-projection/v11-contention/protocol.md)
assumes independent busy slots at each client's feasible solo rate.
It charges half a service quantum per collision under symmetric ties
at the more exposed link. The 0.5 is a prespecified modeling assumption.
No fit used concurrent observations or final speedups. The cap can bind
below saturation. For example, L2 offers 0.4 and 0.5 with no DRAM pressure
give `C = 0.2` and `f = g = 1/1.1`. If both clients offer a full link with
equal weights, the hard 0.5 shares still win. A lone client pays no
collision charge. Both grants can only decrease, preserving both budgets.

The next event includes the next Main bin edge in **work cycles**.
Advance each clock by its grant times elapsed wall cycles. Recompute
future wall issue times and cache residency. The measured Main grid
floor already contains isolated memory service. The scheduler charges
only the extra time to deliver the same work. For a grant `f` and solo
reference `r` it records `dt f (1/r − 1)` as solo pressure and
`dt (1 − f/r)` as joint pressure. For this split, Indexer owns its ID
writes and Main's solo reference has the full links. The Ports cap above
uses residual capacity for both. Client delays can overlap and must not
be added to batch latency a second time.

Three feedback updates give four schedules including the cold bootstrap.
`wall_cycles` records all four. `relative_change` compares the last two
schedules and `max_bin_residual` tracks changes in predicted fractions.
Neither measures hardware error. `kv_fraction` counts sampled sectors.
`effective_kv_fraction` weights fills by exact bin bytes. `mixed_cycles`
includes Q or K alongside Main traffic. `overlap` counts K during Main
execution and `full` additionally requires all 170 K producers. Those
intervals do not establish physical CTA occupancy.

## Calibration and paper configuration

The historical 5080 fit used **two** isolated requests per profile at
offset 200000, lengths 128 Ki and 256 Ki. The per-profile mean of measured
L2 reads minus rounded KV and one ID sweep, floored at zero, gives `READ`.
Mean L2 writes give `WRITE`. Mean external writes capped at `WRITE` give
`WB`. Replay KV with that workspace, subtract modeled KV fills and cold IDs
from observed DRAM reads and clip the mean remainder to `[0, READ]` for
`COLD`. The 70 remaining known offsets are diagnostic. The archived
`frozen/calibration.csv` supplies these four byte counts without refitting.

The [driver](../replay.py) binds SHA-256 digests for the archived nominal
service table, Native comparator, fit and AM11 map manifest. It also checks
the selected map bytes. Under `e07-design-space/results` the inputs are
`20261221-model-audit/study/batches.csv` (B=1 service and B=8 dispatch),
`20261221-serial-sweep/tables/by-offset.csv` (B=8 Native only) and
`20261224-v11/{maps,frozen}` (V11). The driver ignores the historical proxy bytes
and K share. It never uses measured joint traffic or time.

Use 170 SMs and 170 dedicated Indexers at 2730 MHz with 6241.524 and
1669.707 GB/s L2 and DRAM service, using the unrounded table values.
The target prior is 96 MiB, 16 ways, LRU, 1/256 sets, seed 13, 16384
pooled pending sectors, 32 waiter positions, 852-cycle fills and one
resident CTA per SM. The separate 5080 Main validation used 64 MiB,
84 CTA slots and 1/64 sets. Neither configuration identifies the real
slice hash, replacement policy, compression, warp issue order or miss
queue latency.

The [paper commands](../README.md#run-the-model) use eight prepared
requests of 1024 rows, one finite epoch, no warmup or conversion, ID
visibility, join and drain through the last native reader. Add dispatch
once outside the batch. `index_us` is the per-request mean from first scan
to visibility. `attention_us` averages consume through completion including
mapping and gather. The two `*_joint_us` fields are integrated delays on
the batch clocks. `l2` and `dram` include ID stores once per link. The
dispatch-inclusive ratio is request-serial Native / simulated Andante.
The archived Ports shape mean is **1.7197×**. See the [historical
comparison](../README.md#historical-reproduction) for prior models. A hypothetical 15% loss of mixed progress gave
1.6271× in the sensitivity sweep. It can reverse the ordering against V10.
The 15% is a stress assumption with fixed comparators, never an observed
model error or a confidence bound.

### Engine API

Build with `make -C sm120/model/v11`. The target driver invokes
`sm120/model/v11/build/main` with one of these argument lists.

```text
prefill MAP READ WRITE WB COLD [MAP1 ...]
solo MAP READ WRITE WB COLD
```

`prefill` reads a prepared heap record on stdin. The scheduler's wire
version 10 describes the tile layout. It does not select a memory model.
Use B=1–16, 170 SMs and the shared, non-priority grid. Each tile must
leave the Main traffic field at zero for the engine to fill from the map.
The engine rejects V9 exposure flags, mismatched scan lengths and
incompatible geometry. Use the [driver](../replay.py) to verify the map
digest because AX and Mistral share the same AM11 header geometry.

Supply one AM11 file to broadcast it across the batch or append the
remaining B−1 map paths in request order. All maps must agree on shape,
context, visit count and rounded bytes in every time bin. Only the KV
address stream varies. The scheduler still uses one isolated service
duration and one set of auxiliary byte counts for all requests.

`solo` reads a duration in cycles and runs only the 5080 isolated Main
counter check. It uses the same trace and tag implementation.

## Validation boundaries

These are historical GPU measurements and model errors on proxy tasks.
The dedicated 170+170 architecture has **no direct hardware validation**.

* On the 5080, seven new isolated Main ranges at 512 Ki and offset 500000
  gave total L2/DRAM byte MAPE of 0.238%/6.582%. DRAM reads were low in
  all seven. Controlled scanner panels gave 2.93% and 3.33% DRAM read
  MAPE. A fully separated 68 MiB case was 28.40% high. Low K fill ratios
  depend on cohort timing, reuse distance and other clients' pollution.
* The 5080 disjoint-SM CUDA test separated resource placement from link
  pressure. Over 126 pairs the extra cap reduced wall MAPE from 1.70%
  to 1.13%. CUDA admission and SM occupancy can dominate a shared-SM
  experiment. Neither effect is imported into dedicated Indexer service.
* The transfer study uses device-local solos and three relative starts.
  Its primary 168 native timing conditions gave wall MAPE of 2.51% on
  5080 and 2.59% on 5090. No primary 5090 condition met the strong
  threshold. The separate 5090 reader pressure panel gave 2.15% over 63
  trace conditions, 3.20% over 12 strong trace conditions and **17.31%**
  over 24 uncapped challenges. These pressure readers substitute for
  Attention. The 5090 supplied timings only.
* In the supplementary 24 matched high-pressure native conditions per
  board, wall MAPE was 3.97%/4.33% and Attention MAPE was 6.72%/6.20%
  on 5080/5090. The prediction underestimated Attention in all 24 on
  each device. On 5090 the mean slowdown shortfall was **7.01 percentage
  points**. These conditional timings provide no per-client attribution
  of concurrent DRAM bytes.

## Regression and provenance

The CPU workflow runs the C++ suites and Python discovery on synthetic
inputs. Python 3.11+ with NumPy is recommended for map generation and
the additional archive checks. Use the full local experiment archive
for the following offline checks. Each output path must be new.

```sh
export ANDANTE_EXPERIMENTS="$PWD/experiments"
ARCHIVE="$ANDANTE_EXPERIMENTS/level2-sm120"
OUT=$(mktemp -d)
make -C sm120/model/runtime -j2 test
make -C sm120/model/v11 -j2 test
python3 -B -m unittest discover -s sm120/test -t .
python3 -B -m unittest discover -s sm120/model/tests
python3 -B -m sm120.model.tests.regression "$ARCHIVE" "$OUT/matrix" --workers 4
python3 -B sm120/model/tests/ports_replay.py "$ARCHIVE" "$OUT/device"
```

[Matrix regression](../tests/regression.py) compares 84 asynchronous
and 84 serial schedules against the signed-off Ports outputs under
`20261224-v11-integration/{validated,serial}/v11-ports`. It verifies
the original SHA-256 manifest, raw JSON events, byte ledgers and CSV
summaries. The reference supplies expected outputs only. Neither this
test nor the device check builds an older simulator.
`cases.csv` and `comparisons.csv` retain every comparison. Counts are exact.
Use the larger of a relative tolerance of 1e−12 and an absolute tolerance
of 1e−6 µs for times, 0.001 B for link bytes or 1e−10 for other scalars
including raw cycles. This accommodates platform rounding well below one
cycle or sector. Host CPU simulation cost is excluded.

[Device regression](../tests/ports_replay.py) checks 642 archived final
grant pairs against `20261224-v11-integration/device-final/conditions.csv`
and reconstructs 36 score rows from paired event timestamps.
It reuses frozen traffic predictions and solo service, without rerunning
GPU captures or claiming a new holdout. The optional Python archive
suite also replays the seven 5080 isolated Main maps and compares each
predicted direction to its locked prediction and both observed repeats.

Original studies live in the local `20261224-v11`, `-validation`,
`-contention` and `-transfer` run records under E05 and E07. The
[historical source tree](https://github.com/yuhin777/Andante/tree/2773c1191fd21ef7e71d3d7df07e2d946e7da142)
preserves those exact protocols, probes and staging scripts. To recover
them without changing an existing checkout, use
`git worktree add --detach ../sm120-v11-original 2773c1191fd21ef7e71d3d7df07e2d946e7da142`
in a clone with the research history. The standalone model and its
regressions never patch source text.
