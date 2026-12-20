# Finite batches with prepared inputs

[Cluster drain](rtl_specs/top/openbpu4_cluster_top.md) · [C2 pipeline](folded/proposal.md) · [Submission](folded/supported_instructions.md)

All request operands, descriptors, mappings and immutable prefix pages are
ready before timing begins. OpenBPU4 implements the sparse path. It does
not implement the model's Preparation stage. The result is elapsed time
for one finite batch, from common setup through the last output and status
read. Include every program upload, tile submission, ID reload, barrier,
launch, pipeline fill and drain inside that boundary. Keep initial input
upload and final host readback in a separate transfer-inclusive record.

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

The hardware comparison divides Native time by Serial time. This includes
the required kernel and list-movement differences. The scheduling comparison
divides Serial time by Async time on the same Folded image. Their product
is the complete sparse-path batch speedup. Interior rate and first output
are diagnostics only.
