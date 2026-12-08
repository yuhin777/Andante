# SM120 analytical model

**Development only.** This model has not passed the [preregistered
acceptance gates](protocol.json). It must not be used to claim an Andante
speedup. The software path covers uniform cached prefill on a 170-SM RTX
5090 with the [pinned H64 implementation](software.md). The proposed units
are architectural scenarios. Results and measured parameters live outside
this directory in the main checkout's local E4 run.

## Scope and prior work

The [evaluation plan](../../experiments/README.md) separates operator
work, selection, hardware calibration, prediction accuracy and architecture
experiments. E1 supplies the historical development shapes and event labels.
E2 provides a way to force a selector path. E3 supplies independent primitive
observations. E4 evaluates transfer. E5 can follow a successful independent
validation. An E5 result or a retrospective paper measurement cannot serve
as calibration evidence.

| Source reviewed | Information retained | Excluded from prediction |
| --- | --- | --- |
| [PR 34](https://github.com/yuhin777/Andante/pull/34) | Causal alignment, class masks, chunking and launch boundaries checked against the actual binding | Workload-calibrated stage rates, timings and small simulator replays. Its paper-only shape contract leaves the new development families unsupported. |
| [PR 33](https://github.com/yuhin777/Andante/pull/33) | Design questions about ownership and ordered handoffs, reconciled with the [architecture](../../doc/andante-sm120/rtx5090.md) | Runtime patches, event traces, cache state, clocks, private-unit implementation and simulator calibration |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee) and [Andante fixture](../../experiments/level1-rtx5090/shared-baseline/) | Arithmetic, data layout, route predicates, resource declarations, untimed launch and winner metadata | All operator and kernel time labels, opened only by evaluators |

[LLMCompass](https://arxiv.org/abs/2312.03134) motivates separating a mapping
from tile service and the schedule. [SOLAR](https://arxiv.org/abs/2606.26383)
motivates checking iteration domains, intermediate traffic and reuse when
changing fusion. [AIConfigurator](https://arxiv.org/abs/2601.06288) and its
[implementation](https://github.com/ai-dynamo/aiconfigurator) motivate
explicit backend applicability and traceable performance data. Here only
primitive measurements can populate the hardware database. A timing lookup
or interpolation over the operators being evaluated would violate the
prediction contract.

## Run a prediction

Use Python 3.10 or later and the standard library on ICT 32. Set `DB` to a
[generated hardware database](hardware.md) and `RUN` to a new staging
directory outside the code tree. The following case belongs to development.

```bash
python3 -B -m unittest discover -v
printf '%s\n' '{"batch":2,"rows":64,"length":24576,"design":"B0","seed":27031}' > "$RUN/work.json"
python3 predict.py "$RUN/work.json" --hardware "$DB" > "$RUN/prediction.json"
```

The two inputs are an untimed [workload](schema.py) and a checked database.
The default runs a warm-up and measures the next modeled replay. `--cold`
starts with an empty cache. `length` includes the appended `rows` at each
request. All counts are raw tokens. The output distinguishes wall time of
the prediction from modeled device time. Unsupported inputs return exit
code 2 and a reason.

- Static work uses the declared tiling, the ordinary selection scenario and a
  winner-set expectation. A seed labels the fixture and cannot introduce a
  time adjustment. Static linear winners describe a clustered logical subset.
  They cannot isolate an effect of physical page order.
- Input-driven work uses `gemm` from [a projection](extract_grids.py) of
  untimed launch geometry, `candidates` for every sampled row, `fallback`
  mapping forced or observed row IDs to four or seven score passes, and
  `addresses` with the ordered physical slots of the valid compressed winners.
  Supply JSON arrays and canonical decimal row keys. The native fixture
  permutes physical pages while preserving the logical inputs. Its sidecar
  gets the separate GEMM projection in [development.py](development.py).
  The model consumes selected IDs through their address consequences. It
  does not execute all numerical arithmetic to discover winners.
- B0 is the stock graph. B1 fuses count and mapping while retaining the native
  attention entry. This is one optimization candidate. No search establishes
  it as the fastest legal implementation. P1 spills scores to software
  selection. P2 publishes hardware-selected IDs before consumption. P3
  overlaps adjacent waves. The three P designs accept `mode` equal to
  `native`, `remap` or `persistent`. Prefer `native` when testing whether
  the compiled consumer can be retained. The remap and persistent cases are
  proposed schedules, with no measured implementation equivalence.
- The profile fixes 64 heads, Top-512, a 128-token window, page size 64
  and compression by four. Feedback is disabled. Unsupported paths include
  automatic small-grid decode, mixed request lengths, other head counts,
  unsupported launch specializations and unproven private SRAM configurations.
  Static timings omit data-dependent refinements described in [software.md](software.md).

## Common scheduler

[engine.py](engine.py) executes a dependency DAG. Each node is a grid or a
phase of a fused grid, with work measured in warp instructions, CTA barriers,
bytes and cycles. One native stream, the autonomous engine and a controller
may run concurrently. All three share one cache and the same link budgets.
Within a grid, a wave admits up to `SMs × resident_blocks` CTAs. With `W`
warps per CTA, `r` registers per thread and `s` shared bytes, the capacity is

```text
reg_block = 256 W ceil(32 r / 256)
shared_block = 256 ceil(s / 256)
resident_blocks = min(CTA limit, floor(warp limit / W),
                      floor(registers / reg_block), floor(shared / shared_block))
```

Omit absent resource demands. The packing quantum is a modeling assumption.
A short wave uses a prefix of the SMs. Work totals are partitioned by CTA
fraction. Explicit longest-CTA and dependency bounds handle uneven service
where the source supplies them. A grid launch and unavoidable serial work
precede service. Fused phases do not acquire another launch.

For a wave of fraction `f` on `m` active SMs, native tensor demand is
`T = f/m × sum(instructions_i / grant_rate_i)`. Scalar issue demand is
`U = f × scalar_instructions / (m × issue_rate)`. The dispatch bound includes
`T + U`. Take a maximum with individual ALU pipes, shared bytes, barriers,
CTA and warp admission, outstanding memory and explicit critical paths.
A private scan uses the reassigned K64 budget. The scheduler rejects a graph
that also issues native K64 work. BF16 and FP8 attention still consume native
grants. Equal throughput is not evidence of the physical cost of separating
these units.

Dense streams occupy 32-byte sector intervals. [Physical gathers](gather.md)
use ordered panels in the same fully associative cache. Reads partition
into hits, merges and misses. Stores allocate and charge their outbound
bytes immediately. Writebacks, TLBs, set conflicts, L1 residency and
partition skew have no independently validated state transitions here.
A mixed-latency estimate uses the miss fraction to interpolate between L2
and end-to-end DRAM latency. Service demands include

```text
L2 and fabric bytes = 32 (reads + stores)
DRAM bytes = 32 (misses + stores)
credit cycles = (reads + stores) × latency / (m × per_SM_credits)
```

Scattered sectors incur separate sustained link limits. Two concurrent
waves share the injection limit of the common active SM prefix. For each
live job `j`, let `r_j` be the fraction of a wave served per cycle, `C_j`
its local cycle bound and `D_jk` its full-rate cycle demand on link `k`.
Progressive filling finds max-min fair normalized rates subject to

```text
r_j C_j <= 1
sum_j r_j D_jk <= 1  for every shared resource k
```

Advance to the earliest end of a launch, serial interval or active wave.
Reallocate after each event. Cache changes occur at wave admission. The
[private calendar](indexer.md) has finite slots, credits, queues, handoffs
and publication barriers. External contention stretches wave completion.
It does not feed per-sector return times back into that calendar. Queue peaks
and missed grants therefore describe the stipulated service scenario.
[The cycle reference](reference.py) tests that private protocol separately.
There is no validated end-to-end trace for the proposed hardware.

## Timings and evaluation

`complete_us` ends at the modeled final attention completion. `graph_us`
also covers any remaining release. `index_to_output_us` starts at the index
stage. `first_qk_to_output_us` starts at a modeled arithmetic grant. Overlap
makes sums of stage service times exceed elapsed time. GPU graph events
measure complete replay or marked boundaries. CUPTI measures a kernel
interval that can include a wait for a predecessor. The kernel estimate
retains the empty-grid increment exactly once. The [independent marker
contrast](probes/graph_floor.md) tests the assumption that this increment
belongs inside the interval. Neither instrument identifies the exact first
multiply or last acknowledged store. The [attention phases](phases.md)
and [selection work](software.md) describe additional approximations.

The ideal baseline sums per-grid maxima of peak arithmetic and compulsory
bytes at sustained DRAM rate with perfect within-grid reuse. It assumes no
reuse between grids, ignores launch and dependency delays and is not a
universal lower bound on warm-cache execution. The linear baseline scales
the first historical development measurement by appended row count.
The ordinary-case diagnostic excludes that anchor from linear error.
The full development inventory includes it and flags this explicitly.
This is the only comparator that consumes an
operator time. PR 34 is explicitly unsupported off its declared family.
No simulator is called by a comparator.

## Reproduce development

1. Follow the [probe guide](probes/README.md) and [E3 evidence contract](hardware.md).
   Stage the E1 `context-sweep` directory with its JSON records and
   `profiles/*.sqlite.gz`, the raw E3 archive and the development GPU
   directory on ICT 32. Keep the original files immutable.
2. Run the following in this directory. The optional fifth argument names a
   separate E1 profile directory. Set `ANDANTE_REVISION` to the source commit
   when using a Git archive. The destination must be new.

```bash
WORKERS=6 bash reproduce.sh "$E3" "$E1" "$GPU_DATA" "$NEW_OUTPUT"
(cd "$NEW_OUTPUT" && sha256sum -c SHA256SUMS)
```

3. Return the run to the main checkout under
   `experiments/level2-sm120/e04-validation/results/<run-id>/`.
   [The wrapper](reproduce.sh) runs tests, rebuilds calibration, projects
   geometry and scores every available development observation. It also
   records [independent loop](dependency.md), [control](controls.md) and
   [sensitivity](sensitivity.md) diagnostics. A second control capture in
   `repeat/ctrl01` enables an unchanged-parameter repeatability check.
4. Inspect `development/audit.json` and the full per-sample error files.
   The ordinary-case [diagnostic audit](audit.py) excludes the separate
   numerical replays and full fallback measurements. To include them, run
   [the full development suite](suite.md). Choose the stock binary or the
   threshold intervention explicitly. Keep their reports separate.
   The [custody program](custody.md) is the sole path to a freeze. It requires
   complete functional, launch, comparator and timing evidence. Independent
   blind collection and the paper sweep remain gated. The development
   probes do not implement the blind address and launch recipes.

[Isolation tests](test_independence.py) constrain the import graph, file
reads and input fields. They complement source review. They cannot prove
absence of every possible timing correction. No target time is read by the
prediction path. Uncertainty sweeps are scenario bounds, with no assigned
confidence level. No RTL, energy, area or silicon-accuracy claim follows
from the tests.
