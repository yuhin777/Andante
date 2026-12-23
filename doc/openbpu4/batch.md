# Prepared-input Sparse Attention Batch Speedup

[Cluster drain](rtl_specs/top/openbpu4_cluster_top.md) · [C2 pipeline](folded/proposal.md) · [Submission](folded/supported_instructions.md)

Time a finite batch of independent requests for one sparse attention layer.
All query and KV operands, descriptors and page tables are resident when
timing begins. Stop after every attention output is visible and the final
global status has been checked. A scan that produces IDs alone completes
no request.

**Include** the Indexer and Top-K, ID writeback, handoff and visibility
waits, Mapping of the selected IDs, KV Gather and Sparse Attention.
Charge all required data movement and format conversion during execution,
program loads, launches, synchronization, contention, pipeline fill and
drain. Measure the elapsed interval once, including concurrent work.

**Exclude** Preparation (input projections, normalization, RoPE, compression,
quantization and preparing and writing new KV cache entries) and Output
Projection. OpenBPU4 consumes prepared operands. Attention still performs
its own softmax and output writes. Record initial bulk input upload and
final host readback in a separate transfer-inclusive interval.

## Three schedules, two implementations

Let I be indexing through Top-K and A be Main, including mapping, gather
and attention. **Native and Andante Serial both finish one request before
starting the next** (`I1 A1 I2 A2 …`). This order applies across requests.
Within a request both cores, helper warps, tensor operations and memory
transfers can work in parallel. Each Native core fences its local lists
before Main. The R-B kernel selects both rows assigned to a core before
starting its first Main. Other kernels can process one row at a time.
Neither requires a global launch boundary between selection and Main.

### One command per batch

[E8](../../experiments/level3-rtl/e8-fpga/README.md) uses one program
upload, launch and final completion for every schedule. The two serial
programs use a two-core rendezvous between requests. Async fills, overlaps
the next scan with Main and drains within one program. Each Andante core
publishes its own ordered lists to DDR and reloads them after the scan CTA
retires its writes. Native keeps IDs local. See [CTA ownership and
visibility](../../experiments/level3-rtl/e12-kernel-performance/stream/one/README.md).
The final status gives no per-request host timestamps.

### Multi-command control

E6 and the original board software use these launch sequences.

| Schedule | Execution | Launches for B requests |
| --- | --- | ---: |
| Native | One Baseline launch per request. Score on the original tensor paths, select in software and pass local IDs to the common Main. | B |
| Andante Serial | Launch the dedicated Indexer, wait for global completion, then launch Main and wait again. | 2B |
| Andante Async | Scan the first request. Pair each Main with the next request's independent scan. Drain with the last Main. | B+1 |

For two requests the Async schedule runs as follows.

```mermaid
flowchart LR
  P[All operands ready] --> S[Scan A]
  S --> J[Global join]
  J --> M[Map and gather A]
  M --> T[Attention A and LSE]
  J --> I[Warp 2 submits B]
  I --> F[Q banks and two K slots]
  F --> D[Shared FP4 scorer]
  D --> R[Exact Top-K and ID writes B]
  R --> G[Global join]
  T --> G
  G --> C[Map and attend B]
  C --> E[Final write responses and status]
```

Both Andante schedules reduce to scan then Main for a single request.
Neither can dispatch a fresh CTA while the current pair holds SMEM,
TMEM, SIMT state and a shared instruction image. The two-core join waits
for all expected submissions, local work, cache queues and accepted AXI
responses. It publishes one success or failure. A failed launch authorizes
no reader. Wait for quiescence before retrying or recycling either arena.
An earlier result signal alone cannot advance the next launch.

Each Main consumes a complete ordered list. Its warp scratch, list,
descriptor, output and page ownership are disjoint from the concurrent
scan. Shared prefix pages must remain immutable through their last reader.
A local fence cannot transfer ownership between harts. Separate dependent
chunks until the preceding KV updates are visible. When no successor is
ready, drain the current Main without inventing another request.

## Compare elapsed batch times

Hold input bytes, request order, heads, causal masks, Top-K, arithmetic,
Main code and service conditions fixed within a comparison. Verify the
ordered IDs where visible and the attention outputs against the same
reference. Native can keep IDs local and use different scratch. Require
identical final DDR contents across both Andante schedules.

| Ratio of elapsed times | Interpretation |
| --- | --- |
| Native / Andante Serial | Effect of the dedicated path including different kernel, launch and ID handoff costs. |
| Andante Serial / Andante Async | Scheduling effect on the same hardware, including fewer launches and contention. |
| Native / Andante Async | Overall Prepared-input Sparse Attention Batch Speedup. |

The first two ratios multiply to the third for the same batch. E6 and E8
cover all three schedules. E7 prices only Native and Andante Async.

Report **Fastest Native / Andante Async** separately. Take the shortest
verified Native batch time for the same work, implementation revision,
platform, service and timing boundary. Each current OpenBPU4 comparison
includes one eligible Native schedule, so this ratio equals the primary
Native / Andante Async ratio. That equality describes the available
controls and does not establish a global optimum.

The [24 Ki CSA controls](../../experiments/level3-rtl/e12-kernel-performance/diagnostics.md#native-controls-for-24-ki-csa)
vary score placement and histogram code within the same request order.
The [stream kernels](../../experiments/level3-rtl/e12-kernel-performance/stream/README.md#physical-and-software-controls)
also support alternative key reuse. Native Pipeline, Native Barrier and
Native Batched are supplementary SM120 schedules only. Keep earlier
first-completion and interior throughput results as diagnostics. Their
windows cannot replace a complete finite batch. Complete-operator time
includes additional stages and answers a separate question.
