# Andante evaluation

[Experiment inventory](#experiment-inventory) · [Workloads](../doc/workloads.md) · [Run record](run-record.md) · [Archive IDs](archive-ids.md)

![Four levels of evidence from workload measurements to serving sensitivity.](evaluation-framework.svg)

Use experiment IDs to find a method and the run record to identify its
revision, inputs and measurement boundary. The [archive ID map](archive-ids.md)
retains earlier numbering and control paths.

## Prepared-input Sparse Attention Batch Speedup

Compare elapsed time for one **finite batch** on each platform. At entry
all requests have ready Indexer and Main operands, page tables and KV
caches. At exit all attention outputs and any required log-sum-exp values
are visible and the batch has retired. Include startup, device launches,
data movement and conversion required at execution, contention, waits,
fill and drain. Count overlapping work once.

```mermaid
flowchart TB
    P["Preparation complete for all requests<br/>Inputs and KV resident"] --> S
    subgraph T["Timed sparse batch · Async example"]
      S["Launch and required layout conversion"] --> IA["Score and select A"]
      IA --> WA["Write IDs and wait for visibility A"] --> MA["Map and gather A"] --> AA["Attention A"]
      S --> IB["Score and select B"]
      IB --> WB["Write IDs and wait for visibility B"] --> MB["Map and gather B"] --> AB["Attention B"]
      AA --> D["Final drain and completion"]
      AB --> D
    end
    D --> O["Output Projection"]
```

Edges show data dependencies. Hardware capacity and scheduling still
constrain concurrency. OpenBPU4 pairs Attention A with indexing B and
waits for both at the shared launch boundary. SM120 overlaps scanning
with one native consumer grid. Each consumer waits for its own list.

Input projections, normalization, RoPE, compression, quantization and
preparing and writing new KV entries precede the timer. Only independent
requests may overlap. No arm overlaps Preparation with timed work.

Use the same three schedules for the device studies and the eligible
sparse window in the serving projection. Here I includes exact selection
and ID visibility. A includes mapping, gathering and attention. Both
serial arms follow I1, A1, I2, A2 through the last request. Only the
Indexer implementation and its required handoff change. Within-request
parallelism is allowed. Async can admit indexing for another independent
request before the previous A finishes.

| Ratio of matched batch times | Interpretation |
| --- | --- |
| Native / Andante Serial | Dedicated hardware with its kernel, layout and handoff costs |
| Andante Serial / Andante Async | Cross-request overlap and any launch savings on identical hardware |
| Native / Andante Async | Combined effect |

Compute all three from the same triple before aggregation. Separately
divide the minimum complete time over eligible Native policies by the
Async time. Identify the winning policy and the candidate set. Never
substitute this minimum for the request-serial Native baseline. Values below
one are slowdowns. Retain first completion, steady throughput and stage
timings as diagnostics. Keep the original preparation-inclusive operator
runs as deployment sensitivity. A replenished window or a duration
obtained by subtracting Preparation cannot supply a finite Native time.

## Level 1. What makes indexing expensive?

The [RTX 5090 experiments](level1-rtx5090/README.md) use the same cached-prefill
fixtures. E1 measures how key reuse affects scoring time. E2 measures the cost
of exact Top-K selection through publication of the ordered IDs. E3 compares
a full batch with serial and overlapped query groups, including the impact
on time to the last attention output.

## Level 2. How does projected Andante performance compare with RTX 5090?

[E4](level2-sm120/e4-operator/README.md) measures request-serial Native
directly. Retain Native Pipeline (two streams), Native Barrier (all
single-request producers before all consumers) and Native Batched
(segmented cross-request kernels) as additional controls. Take the
minimum of the four unmarked medians at each matched anchor for the
competitive comparison. Preserve the earlier two-policy minimum with
its original run. [E5](level2-sm120/e5-projection/README.md) uses separate
consumer and layout probes on the same card to project Andante Serial
and Andante Async. Pair seven profiles at 128, 256 and 512 Ki and 1 Mi.
Use only nominal traffic in the [V7 replay](level2-sm120/e5-projection/README.md#v7-replay). Preserve slowdowns,
the assumed clock and bandwidth limits, and the trace origin.
The [E5 batch-size sweep](level2-sm120/e5-projection/measured-sweep.md)
pairs measured Native Serial with the two V7 predictions separately
for every profile, length and batch size from 1 to 16. Preserve missing
offsets, preparation and execution memory failures, and the prior
interpolation and extrapolation records. Restrict the four-policy
minimum to the original paired sizes.

## Level 3. How do Baseline and Andante compare on OpenBPU4?

The [Vortex comparison](../openbpu4/tools/vortex/README.md) and
[Allegro subsystem](../doc/openbpu4/allegro/proposals/microarch_brief.md)
provide independent engineering controls. The paired denominator runs on
OpenBPU4.

Both implementations run one [sparse attention layer](../doc/openbpu4/workload-contract.md)
from identical prepared operands. Each uses a kernel optimized for its
architecture. Within a pair, match the workload, precision, active heads,
clock and memory service. Both kernels link the same Main Attention binary.

### Hardware configuration

| Parameter | Baseline | Andante |
| --- | --- | --- |
| OpenBPU4 cores | 2 | 2 |
| SIMT lanes / warp contexts per core | 8 / 4 | 8 / 4 |
| Tensor Core per core | 2 dot lanes, K16/K32/K64 | 2 dot lanes, K16/K32/K64 |
| Peak MXFP4 products per core per cycle | 128 | 128 |
| SMEM / TMEM per core | 64 / 64 KiB | 64 / 64 KiB |
| Shared L2 / AXI data width | 128 KiB / 512 bits | 128 KiB / 512 bits |
| Digital SRAM-CIM Indexer per core | — | 1 two-row engine sharing both K64 lanes |
| Query banks per core | — | 4 × 128 × 128 bits |
| Metadata / key slots per core | — | 1 KiB / 2 × 17 × 64 B |
| Top-K banks / mask storage per core | — | 8 × 640 × 51 bits / 640 B |
| [Additional logical storage per core](../doc/openbpu4/folded/analysis.md#private-storage) | — | 43.625 KiB |

### Kernel implementations

- **Baseline** computes scores on the Tensor Core and selects exact Top-K
  IDs in software. For the 18 and 24 Ki CSA cases, the R-B kernel interleaves
  two query rows, reuses keys and keeps scores and IDs on chip. Longer
  contexts use tiled selection when the scores exceed local capacity.
- **Andante** reuses each query read across two adjacent keys and streams
  scores into exact Top-K selection. Main waits for its own IDs to reach
  memory. It can then run while the Indexer scans the next independent request.

For E6 and E7, both [CSA kernels](../doc/openbpu4/csa.md) process four causal rows per request
with 64 D128 MXFP4 index heads, signed FP32 weights, exact Top-512 selection
and a 128-token local window. They use the same BF16 queries and FP8/BF16
KV layout for Main. Check ordered IDs, BF16 outputs and FP32 log-sum-exp
values against the reference. Include launch costs, transfers, waits and
drain. Count overlapping work once.

Both E7 maps use a continuously running clock without dedicated gates.
For each cluster subtract its own clock-running Idle Power from Total Power
and multiply by its pair duration to obtain Active Energy. Keep both
the raw and idle-subtracted pair energies and divide each by two for
per-request reporting.

### Evaluation

| Experiment | Matched workload | Report |
| --- | --- | --- |
| [E6 · Kernel performance](level3-rtl/e6-verilator/README.md) | CSA, 18 Ki, 6 requests, 16 of 64 Main heads | Verilator cycles and complete sparse batch speedup |
| [E7 · ASIC PPA](level3-rtl/e7-asic/README.md) | CSA, 24 Ki, 2 requests, 16 of 64 Main heads | Two-core cluster area, pre-layout timing, active and total energy per request, active, idle and total power |
| [E8 · FPGA evaluation](level3-rtl/e8-fpga/README.md) | 7 profiles, 128/256/512 Ki, 6 requests, all heads | U250 resources, routed timing and observed board performance |

E6 and E8 compare Native, Andante Serial and Andante Async using
complete sparse-path batches. E6 uses multiple host commands. For E8 use
[one command per arm](level3-rtl/e8-fpga/README.md), with a single final
status. Keep the multi-command board protocol as a separate control.
Count program loading, synchronization,
fill and drain. Compare Serial and Async on identical hardware. Use
per-request timestamps only where the host sees them. No RTL
result includes Preparation. Keep representative timing and power
windows separate from full-head measurements. Tie each result to its
actual RTL, kernel and image. Report FPGA power only with matching
board measurements.

## Level 4. How sensitive is serving latency to prefill speed?

[E9](level4-serving/e9-serving/README.md) applies the matched schedules
to fresh sparse work for compatible local batches. Keep the original
system service model and hypothetical factor sweep as separate controls.
Include queueing and the remaining layer and communication costs in time
to first token. Report time per output token only for runs with decode.
These are conditional projections.

## Experiment inventory

| ID | Experiment | Platform |
| --- | --- | --- |
| [E1](level1-rtx5090/README.md#e1) | FP4 Scoring | RTX 5090 |
| [E2](level1-rtx5090/README.md#e2) | Exact Top-K Selection | RTX 5090 |
| [E3](level1-rtx5090/README.md#e3) | Asynchronous Query-Group Pipeline | RTX 5090 |
| [E4](level2-sm120/e4-operator/README.md) | RTX 5090 Prepared Sparse Batches | RTX 5090 |
| [E5](level2-sm120/e5-projection/README.md) | Projected Andante Performance on SM120 | SM120 model |
| [E6](level3-rtl/e6-verilator/README.md) | Verilator Kernel Performance | OpenBPU4 |
| [E7](level3-rtl/e7-asic/README.md) | ASIC Power, Performance and Area | Two-core OpenBPU4 cluster |
| [E8](level3-rtl/e8-fpga/README.md) | FPGA Implementation and Performance | Alveo U250 |
| [E9](level4-serving/e9-serving/README.md) | Serving Latency Sensitivity | LLMServingSim 2.0 |

## Repository layout

Use each experiment directory for its driver and protocol. Shared implementations
live under [SM120](../sm120/README.md) and [OpenBPU4](../openbpu4/README.md).
Keep each local archive at `<level>/<experiment-id>/results/<run-id>/` in
the main checkout, including its [run record](run-record.md), input hashes,
commands and raw outputs. Use the [archive ID map](archive-ids.md) and the recorded revision for older runs.
[Engineering checks](../doc/openbpu4/folded/verification.md) and
[archived GPU controls](level1-rtx5080/) retain their original paths.
