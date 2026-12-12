# Andante-SM120

**Equip 128 of 170 active SMs with one local asynchronous indexer each. Each tile holds eight queries and uses one SRAM-based associative selector for exact Top-512.** This is the implementation target for cached prefill. The indexer owns a tile from admission to publication. Native warps prepare a different request or consume previously published IDs while indexing continues. All arithmetic uses the matched [MXFP4 workload contract](../workloads.md#ranking-and-output-format).

```mermaid
flowchart LR
    PREP["Native preparation and append"] --> Q["Packed queries and key history"]
    Q --> DMA["Tagged DMA and 40 KiB input SRAM"]
    subgraph IDX["One local engine per equipped SM"]
        DMA --> DOT["16 D128 dots per clock"]
        DOT --> RED["Ordered FP32 reduction"]
        RED --> RANK["Eight rank planes"]
        RANK -->|"Seed or refine"| CAM["Single SRAM-BCAM"]
        CAM -->|"32 prefix matches"| HIST["16-lane histogram"]
        HIST -->|"Chosen digit"| CAM
        HIST -->|"Cutoff and tie skip"| PACK["Stable compaction"]
        RANK --> PACK
        PACK <--> WIN["17-bit winner IDs"]
        PACK -->|"Retained ranks"| RANK
    end
    WIN --> PUB["Device release after all tile stores"]
    PUB -->|"Acquire all 128 tiles"| ATTN["Native gather and attention"]
```

The in-memory operation is **prefix equality**. Each search directly compares 32 stored live bits and digits against one chosen digit. Only the 32 matches leave the array. They determine which lanes participate in the next histogram and which rank lines can stay off. No scores leave the engine. The two dependent K64 operations and ordered FP32 reduction stay digital to preserve exact cutoff behavior. The SRAM-BCAM has a behavioral RTL interface. A physical cell, its timing and its energy remain to be characterized.

## Workload boundary

| Accelerated layer | Heads | Exclusive bound at visible length n | What a winner means |
| --- | ---: | --- | --- |
| GLM-5.3-Flash pooled DSA | 32 | floor(n/4) | Expand four original tokens, then add the unpooled tail |
| DeepSeek-V4-Flash CSA | 64 | min(prepared, floor(n/4)) | Gather one compressed vector, attend jointly with the separate 128-token local window and return sink-inclusive LSE |

Both profiles use one shared history per request and a 1,024-row causal suffix through 512 Ki original tokens. The largest valid ID is 131,071. The runtime chooses the layer and arithmetic before it submits. Model identity never enters the hardware.

**ERNIE, Kimi and Mistral stay native.** Their matched profiles need 2,048 winners. At eight rows, 32-bit ranks and 19-bit IDs for those winners alone cost 102 KiB. Even halving the rows doubles the number of history scans for the same number of keys. That trade would also introduce a second merge geometry and a more demanding refill schedule. Never truncate the requested budget or count these fallbacks as offload gains. The [five-profile control](https://github.com/yuhin777/Andante/tree/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-sm120) remains available for comparisons.

## Hardware choices

| Resource | Fixed choice | Reason |
| --- | --- | --- |
| Issue | One tile, one command snapshot, no command FIFO | A free output slot lets software overlap generations without a second scorer context |
| Compute | 16 columns of two K64 stages, one head per clock | Keeps native K16/K32 available. Halving the columns doubles the useful dot interval |
| Input | 40 KiB, five key slots for GLM and three for CSA, 160 sector credits | Accommodates 36 KiB of live CSA queries and three refills. The shorter GLM frame needs more lookahead |
| Selection | 34 KiB ranks, 8.5 KiB IDs, one 640 B matching bank | One 512-entry run per row, one spare, no ID array for incoming runs |
| Placement | 128 local engines, 170 SMs for native work | One 1,024-row request fits in 128 tiles. Software limits competing scans without any cross-SM forwarding |
| Scheduling | Direct stores to the native ID array, one attention grid per complete request | Preserves the full consumer grid and avoids per-tile gather launches. No peer barrier, multicast or shared hardware queue |

The total is **85,120 B (83.125 KiB) of logical arrays per equipped SM**, before local registers, access circuitry, bank rounding and routing. The 128 active engines use 10.390625 MiB in total. Each live request uses its 2 MiB native ID array plus 1 KiB of completion words in device memory. This count excludes disabled sites and any extra replicas for product binning. The 32 K64 stages, query distribution, FP32 arithmetic, wide local compaction paths and small custom bank must all be costed. Logical capacity alone cannot establish a minimum physical area.

## Scheduling for throughput

At 128, 256 and 512 Ki tokens, enable at most **16, 32 and 64** simultaneous GLM scans or **32, 64 and 128** CSA scans. Only the software launch width changes. For a full suffix, useful dot work per request is approximately `16LH` engine clocks. Dividing by `X = HL/262144` gives about 2²² clocks per request at all six points. A shorter scan therefore consumes less aggregate bandwidth instead of occupying every engine for a short burst. All six limits divide the 128 tiles of one request evenly. A smaller deployed array can miss the long CSA deadline. The [ceiling comparison](sram-cim-ppa.md#throughput-ceiling) keeps the ideal at all 170 SMs, even for the smaller design.

Run the next ready preparation or consumer grid on the native SMs while earlier requests scan independently. An equipped SM needs only its own issue path and local state. Software retains all output storage until the final reader retires. This choice targets throughput over independent requests. A single isolated request still pays all three stages in order.

- [Datapath and memory service](datapath.md) specify input ownership, deadlines, operation order and local state.
- [In-memory selection](sram-cim.md) fixes the bank schedule, ties, packing and first legal spare reuse.
- [Programming model](programming-model.md) specifies submission, visibility, fault drain and request scheduling.
- [Evaluation and physical controls](sram-cim-ppa.md) define the ceiling, traffic sensitivities and matched area comparison. [E7](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) contains the RTL prototype and reproduction commands.

The [earlier persistent-wave CSA simulator](rtx5090.md) has a separate instruction interface. The [E5 model](../../experiments/level2-sm120/e05-operator/prefill/) retains the PR #56 parameters for reproducibility. Select `CIM_PROFILES` and the request-local schedule for this design.
