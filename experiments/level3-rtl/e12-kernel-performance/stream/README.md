# E6 continuous OpenBPU4 replay

Use the [E6 driver](../../e6-verilator/README.md) for the paired six-request comparison.
This reference covers the stream generators, evidence and optional checks. The [workload contract](../../../../doc/openbpu4/workload-contract.md)
and the [device families](../../../../doc/workloads.md) define the boundary.
The E6 workload uses one four-row causal suffix over a separate prepared
history per request. For a single request with 1,024 query rows sharing
one history, use the [Q1024 driver](q1k/README.md).
All active heads use the same selected lists within each row. All Indexer heads
execute even when Main is restricted.

| Family | Profile | Index heads | Selection | Full Main heads |
| --- | --- | ---: | --- | ---: |
| csa | csa | 64 | 512 compressed entries and local window | 64 |
| [fp8](fp8/) | glm | 32 | 512 groups expanded to tokens and visible tail | 64 |
| [token](token/) | ernie | 64 | 2,048 remote IDs and 128 recent tokens, sink | 64 |
| token | kimi | 32 | 2,048 tokens | 96 |
| fp8 | mistral | 32 | 2,048 tokens | 64 |
| token | dots3 | 64 | 2,048 tokens | 128 |
| fp8 | axk2 | 64 | 2,048 tokens | 64 |

* [Index-only](index/) uses a separate bounded input distribution and publishes
  the entire list to DDR on **both** arms. Kimi and Mistral share one shape,
  as do dots3 and A.X-K2. Use one representative per identical input and image.
* A partial run uses the indicated Main heads. The measured rate counts those
  diagnostic requests. No multiplication by a head ratio is valid.
* Full coverage denotes one freshly indexed sparse-attention layer at its
  prepared operand boundary. Projection, rotation, quantization, original
  history construction, model loading, inter-layer sharing and downstream
  operators are outside timing. No time for a transformer block, complete
  model or checkpoint inference is inferred. The FP8 profiles document
  the paired OpenBPU4 arithmetic, including its differences from GPU kernels.

## Four-row histories through 1 Mi tokens

With [streaming RTL](../../../../doc/openbpu4/streaming.md) the generators
accept up to 1,048,576 original tokens. CSA and GLM expose up to 262,144
compressed keys. ERNIE excludes the last 128 tokens from the remote index.
The [U250 preflight](../../e14-fpga/stream/) lists the per-request storage
and batch limits. Keep request counts equal across arms and use the actual
batch in rate calculations. These bounds do not extend any frozen matrix.

Above 512 Ki tokens the replay watchdog allows two billion ticks per launch
or four billion ticks per request in a [single command](one/). Replays
through 512 Ki retain their original limits. Both reducers check exact per-hart
work. A row with `v` live keys issues `2 × ceil(v/2) × H` score beats. Each
group contributes another 56 ticks to summed service even when it overlaps
the next group. Through 512 Ki tokens the checkers also recognize the
frozen schedule with 32 × H beats per group across the two rows.
Run `python3 -B experiments/level3-rtl/e12-kernel-performance/stream/check_reducer.py`
to test this accounting without a capture.

## Matched hardware

Build both images from the same RTL revision. Both use the [synchronous L2](../../../../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md) with one Tag read per admission. The Andante image shares its two K64 lanes per core with the [FP4 scorer](../../../../doc/openbpu4/folded/proposal.md#digital-sram-cim-fp4-scorer). Frozen C2 captures use eight banks of 51-bit candidates per core. The streaming selector uses two banks of paired 52-bit candidates per core. Record the actual implementation and revision alongside each result. Compare live score issues with concurrent K16/K32 beats. Check native K64 traffic separately before drawing conclusions about contention.

<details>
<summary>Engineering controls and manual replay commands</summary>

## Stage balance

Use the [balance matrix](matrices/balance.txt) and an independent
`--requests 4` control to study stage overlap with
the minimum complete group in each Main schedule. CSA processes two M8
batches per gathered cohort. The other profiles process one M8 batch.
Keep all four rows and all Indexer heads. This changes the number of
independent Main outputs and leaves the work per active head unchanged.
The resulting rates belong only to the stated partial-head operator.

Choose contexts using earlier measured index windows and measured Main
windows to locate candidate crossings. Recheck each candidate on hardware
simulation with both stages actually running. Report the ratio of the
Andante engine envelope to the concurrent Main issue window, and separately
the Baseline score and selection share. Near unity indicates a balanced
pair of stages. Busy-time balance and simultaneous useful issue measure
different effects. The tested contexts need not maximize speedup over all
possible schedules and lengths. Repeat the [second sweep](matrices/refine.txt)
with the same request counts to refine a working point.
Retain every tested context in the sensitivity analysis, including cases
where the sweep stays on one side of the crossing. The archived 18 Ki CSA
duration control used `case.sh` arguments `csa csa 18432 12 16`. These
simulation controls are separate from the [U250 protocol](../../e14-fpga/stream/README.md).

## Build and run

Use Linux, GNU coreutils, Python 3.10+, C++17, GNU RV64 bare-metal tools,
Verilator with assertions and the pinned Vortex preparation described in E6.
Use a fresh output tree outside tracked files. Run from the repository root.

```sh
st=experiments/level3-rtl/e12-kernel-performance/stream
out=$(mktemp -d)
export OB4_BUILD="$out/build"
bash openbpu4/tools/prepare-fpu.sh
JOBS=6 bash "$st/build-rtl.sh" "$OB4_BUILD" >"$out/build.log" 2>&1
bash "$st/case.sh" "$OB4_BUILD" "$out/one" csa csa 18432 6 16
python3 -B "$st/reduce.py" --out "$out/one/analysis" "$out/one/evidence"
python3 -B "$st/ddr.py" capture "$out/one/pages.gz" --case "$out/one"
python3 -B "$st/ddr.py" inspect "$out/one/pages.gz" --input "$out/one/input/input.bin"
```

The last five arguments to `case.sh` are family, profile, original token
length at the last row, request count and active Main heads. Use 1–26
requests, zero heads for Index-only and the head multiples documented by
each consumer. CSA supports 16, 32 and 64 heads. The base publication
protocol always charges code, selection and memory service. Default cases
run the two binaries consecutively. Set `PARALLEL=1` on two reserved CPUs.
Simulation wall time never enters the measured cycle ratios.

Start matrices from the repository root. Reserve two CPUs per simultaneous
pair and use a new `--out` path for every run. The build directory can be
shared read-only. Keep the raw `cases/` tree or its hashes, DDR changes,
sources and checks along with `evidence/`. Its `matrix.txt` records the
effective cases including any request-count override.

```sh
python3 -B "$st/matrix.py" "$OB4_BUILD" "$st/matrices/smoke.txt" --pairs 2 --out "$out/smoke"
python3 -B "$st/reduce.py" --out "$out/index" "$out/smoke"/evidence/index-*
```

[Smoke](matrices/smoke.txt) and [contexts](matrices/contexts.txt) cover the
index. [Consumers](matrices/consumers.txt), [partial](matrices/partial.txt)
and [full](matrices/full.txt) separate the two non-CSA families by scope.
[Streams](matrices/streams.txt) and [reuse](matrices/reuse.txt) specify CSA
controls. Use `--requests 4` on the reuse matrix for the shorter comparison.
Use `case.sh` arguments `csa csa 90112 6 64` for the 88 Ki full-head case.
A matrix entry is a plan. Only a successful archived pair qualifies as evidence.

## Physical and software controls

Build the two production XRT variants once. The difference is
`ENABLE_FOLD`. Both have two cores, four warp contexts per core, eight
lanes, DOT_P=2, K32, Direct Fetch, vector operations and a 128 KiB shared
L2. Generate just the six passive SMEM probes needed to check the local
scores. Timing includes all preloads, transfers, fences, cache effects,
contention, outstanding writer acknowledgments and host status reads.
[Service specialization](service.py) expresses time in thirds of a
picosecond, with 10,000 units per core tick and 15,000 units per
[absolute service slot](../../../../openbpu4/sim/absolute_service.h).
Preserve all admission masks, response delays, edge ordering and
backpressure. Keep the same calendar through the entire arm.

Use the E7 R-B two-row K reuse producer at 24 Ki CSA. At 18 Ki,
the rows hold 4,608 entries each with a gap before the second plane.
The K slots alternate without overlapping the score planes and the
last packet skips prefetch. At 24 Ki the last packets share a K slot
and the checker verifies the overlap with the second score tail. The second local list moves to the common Main ABI
after the first Main. Charge the move and verify both lists and every
alternating K64 block. Set `CSA_VARIANT=u` to repeat this shape with
two helpers, resident scores and a four-vector histogram. Other short
shapes use that U schedule with per-row selection. The Top-2048 extension
puts the compacted rank and ID planes below the histogram. The tiled DDR
selector handles histories beyond the resident limit. Qualify each
schedule in its actual layout. A global optimality claim would require
additional implementations and measurements.

</details>

## Interpreting the evidence

The [host overlay](host.patch) applies only to a private copy of the
simulator. Both arms read the same hashed input, generated before either
submission. [Audit](audit.py) checks legal device encodings, launch counts
and byte equality of each linked Main. Inputs are hashed again after
replay. Ordered CPU oracles check intermediate arithmetic, every selected
ID, physical memory accesses, mass and output words, CSA LSE and arena
guards. Separate dense references apply the family-specific tolerances.
Every consumer and every active head must pass. The reducer checks measured
K16/K32/K64 work, completion, vector retirement, writer strobes, local and
DDR score placement and key trace hashes before computing timing.

Baseline executes one complete launch per request. Andante runs scan A,
then Main A with scan B, Main B with scan C and so on, ending with
Main alone. Both jobs in each mixed launch must join. There is one reset
and configuration per arm. No host idle interval, queueing model or
interpolation is inserted. Index-only runs one publishing launch per request.

* A launch runs from its request register programming through the observed
  status. The total includes the initial configuration. Each request runs
  from the start of its indexing launch to the status of its consuming launch.
  Two Andante lifetimes may overlap. The sum of these latencies exceeds the
  stream time in that case.
* Let C[i] be the status tick completing request i, starting at i=1. The
  first-completion interval is C[1], including the standalone scan on Andante.
  The interior is C[N−1] − C[1] and drain is C[N] − C[N−1]. For Andante the
  final scan is already part of the previous launch. Also retain the exact
  standalone scan end tick. The symmetric exclusions on Baseline and Index-only
  are measurement cuts. An isolated run and a two-request pair have no
  interior rate.
* Divide N−2 by interior seconds. Speedup divides Andante throughput by Baseline
  throughput. The finite speedup separately divides total Baseline ticks by
  total Andante ticks. Record every interval, min, max, and rates for increasing
  measured prefixes. Compare separately generated runs at different N
  using matching request hashes. These tests change duration at fixed
  scheduling depth. They do not establish saturation for arbitrary queue depths.
* For each launch choose the hart finishing Main last, or selecting last
  without Main. Sum that hart's issue-PC windows, using csa_native to
  csa_selected, csa_attention to csa_attention_done, and selection, handoff
  or reload to Main entry. R-B counts its shared producer once through the
  second selection. Andante index spans the first through last busy edge of
  either engine inclusive. These internal windows have different boundaries
  from isolated DDR publication. Mixed windows can overlap. Their sum
  cannot replace launch time.
* Utilization counts observed per-core events over two times the measured
  launch intervals. Tensor utilization uses K16/K32/K64 beat cycles.
  Live overlap counts Main beats coinciding with a live D128 issue **on
  the same core** divided by all Main beats. A second ratio uses all live
  D128 issues as denominator. Busy overlap includes waits and merge.
  External bytes count preload, reads and whole write beats. Enabled
  strobe bytes identify payload. The clock is a simulated service condition,
  independent of synthesis and physical timing closure.

The standalone [reducer](reduce.py) writes `metrics.json` with all launch windows and `arms.csv`
with one record per arm. The optional `--archives` argument expects
`<directory>/<run suffix>/<case or pilot>.gz` for managed receipts under
`ob4-stream-<run suffix>/artifacts/evidence`. Each [DDR archive](ddr.py)
stores changed pages, the initial and final hashes and individual input
arena hashes. Supply the regenerated input and `--dest` with an empty
directory to reconstruct and verify both final images.

Check the reducer on a verified consumer capture with at least four requests.
The test rejects corrupt service, timeline, publication, submit, marker,
overlap, head-count, trace, oracle and completion evidence in disposable
copies.

```sh
python3 -B "$st/check_reducer.py" "$out/one/evidence"
```
