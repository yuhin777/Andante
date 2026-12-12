# Andante-SM120

**Every SM has the same asynchronous indexer.** All 170 SMs in the reference configuration can score eight queries at a time, perform exact Top-512 or Top-2048 selection and publish the resulting IDs. The native SM pipelines can prepare or consume another request while the indexer is busy.

```mermaid
flowchart LR
    PREP["Native preparation and append"] --> Q["Queries and shared index keys"]
    Q --> DMA
    subgraph IDX["One identical engine on every SM"]
        DMA["DMA and 40 KiB input SRAM"] --> DOT["16 D128 MXFP4 dots per clock"]
        DOT --> RED["Ordered FP32 reduction"]
        RED --> RANK["Eight rank planes"]
        RANK -->|"Live bits and digits"| CAM["Single SRAM-BCAM"]
        CAM -->|"32 prefix matches"| HIST["16-lane histogram"]
        HIST -->|"Chosen digit"| CAM
        CAM -->|"Suppress empty lines"| RANK
        HIST -->|"Cutoff and tie skip"| PACK["Stable compaction"]
        RANK --> PACK
        PACK <--> WIN["19-bit winner IDs"]
        PACK -->|"Retained ranks"| RANK
    end
    WIN --> PUB["Store IDs and publish a tile generation"]
    PUB -->|"Acquire all 128 tiles of one request"| ATTN["Native mapping, gather and attention"]
```

The in-memory operation is **prefix equality** in a single SRAM-based binary content-addressable memory (BCAM). For 32 candidates at once, the selected memory row compares each stored live bit and radix digit against the chosen prefix extension. Only the 32 matches leave the bank. They gate subsequent rank-plane reads and histogram updates. Every nontrivial merge uses this operation on all five workloads. The ordered MXFP4 dot and FP32 reduction stay digital to preserve score bits. The bank interface is behavioral RTL. Silicon area, energy and search-to-write timing require a characterized macro.

## Workload boundary

The [matched cached-prefill workloads](../workloads.md) append 1,024 causal rows per request through 512 Ki original tokens. At visible length n the runtime computes the exclusive bound V separately for each row.

| Accelerated layer | Heads | k | V | Native consumer |
| --- | ---: | ---: | --- | --- |
| GLM-5.3-Flash pooled DSA | 32 | 512 | floor(n/4) | Expand each group to four tokens and append the tail |
| DeepSeek-V4-Flash CSA | 64 | 512 | min(prepared, floor(n/4)) | Gather compressed entries plus the local window with one sink and FP32 LSE |
| ERNIE-5.5-Flash-Preview DSA | 64 | 2,048 | max(0, n−128) | Gather remote tokens and append the excluded window |
| Kimi K3.1 Pro DSA | 32 | 2,048 | n | Share one token list across 96 BF16 attention heads |
| Mistral Large 4 DSA | 32 | 2,048 | n | Gather FP8 latent KV for a full-index layer |

All five use the same submission, scoring, in-memory selection and publication path. Hardware sees two head counts, two budgets and a bound per row. Software owns all model-specific packing, mappings, local windows, sink handling and output semantics. Every row returns exactly min(k,V) distinct winners in ascending logical ID order, with larger IDs winning ties and −1 for padding.

## Hardware choices

| Resource | Fixed choice | Reason |
| --- | --- | --- |
| Issue | One descriptor and one live tile per SM | Independent release and refill without command forwarding or a second scorer context |
| Compute | 16 columns with two dependent K64 stages each | Sustain one query head per clock and retain native K16/K32 service |
| Input | 40 KiB, 160 sector credits | Five key slots for H32 and three for H64 cover the two frame periods |
| Selection | 109 KiB ranks, 38 KiB IDs, one 2,080 B matching bank | Reuse the same radix path for both budgets, one 1,280-entry run per row plus one spare |
| Output | Direct stores into the native ID array | No on-chip second output tile or per-tile attention launch |

The total is **193,568 B (189.03125 KiB) of logical arrays per SM**, or about 31.38 MiB for 170 SMs. Eight rows of 2,048 retained 32-bit ranks and 19-bit IDs alone require 102 KiB. A four-row tile reduces that storage but doubles the number of index-key traversals. E7 compares both at the same compute ceiling. The design also needs local registers, control, arithmetic, distribution, access circuitry, macro rounding and routing.

The single-bank selector processes each 32-candidate line in two cycles through 16 lanes. The [merge bound](sram-cim.md#selector-service-bound) leaves 29 clocks before the earliest conflicting ingress at H32 and k=2,048. This is the smallest uniformly staggered run on 16-entry boundaries that meets that calendar. Wider comparisons, more memory ports and speculative selection are unnecessary under the specified service.

## Scheduling for throughput

Issue adjacent tiles of a ready request in order. A request supplies 128 tiles. With two prepared requests, 128 engines can start one and the remaining 42 can start the next. No SM waits at a scan barrier. Each requester retains its own permissions, data, masks, DMA replies and generation. Adjacent tiles can benefit from the normal L2 path without a multicast network or a shared on-chip queue.

Run one full native preparation or attention grid at a time, overlapping other requests' scans. For short scans, software can limit outstanding work to protect native bandwidth. The limit can range up to 170 and applies to the number of live producers. It imposes no placement mask. [E7](../../experiments/level2-sm120/e07-design-space/README.md#request-throughput) compares this policy with unrestricted issue, checks simultaneous scan residency and separately charges both memory links.

- [Datapath](datapath.md) specifies input ownership, deadlines, arithmetic and local state.
- [Selection](sram-cim.md) fixes the bank schedule, ties, packing and spare reuse.
- [Programming model](programming-model.md) specifies submission, visibility, abort and request lifetime.
- [Evaluation](sram-cim-ppa.md) defines the ideal interval, traffic assumptions and matched physical controls.

The [persistent-wave CSA simulator](rtx5090.md) retains a separate instruction interface. The [archived E5 model](../../experiments/level2-sm120/e05-operator/prefill/) keeps the earlier geometry. Use `CIM_PROFILES` and the request-local schedule for this design.
