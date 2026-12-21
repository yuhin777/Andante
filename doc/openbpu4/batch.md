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

| Schedule | Execution |
| --- | --- |
| Native | For each request, score and select in software with the original tensor paths, then run the common Main kernel. |
| Andante Serial | For each request, launch the Indexer, wait for completion, launch Main and wait again. |
| Andante Async | Fill with the first scan. Mix Main of the previous request with the next independent scan. Drain with the last Main. |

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

One request executes scan then Main in both Andante schedules. For a
batch of B independent requests, Serial takes 2B launches and Async takes
B+1. Neither can dispatch a fresh CTA while the current pair holds SMEM,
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

The first two ratios multiply to the third for the same batch. Keep
first completion and interior throughput as diagnostics. Complete-operator
time includes additional stages and answers a separate question.
