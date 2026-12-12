# Exact Top-K with SRAM in-memory matching

Keep the [streaming indexer](datapath.md) through score pacing. Replace the flat threshold search with eight ordinary rank planes and a small SRAM-based binary content-addressable memory (BCAM). Each candidate keeps its previous digit and a live bit in the BCAM. The array compares those records against the chosen digit and returns one match bit per candidate. A line with no matches can turn off its remaining reads.

This puts **prefix equality** inside storage. The MXFP4 multiply, FP32 reduction, histogram and stable compaction remain digital logic outside the array. It preserves the 48 KiB input store, key prefetch window and native arithmetic order. The cost is an extra search and write path with a tight timing budget. The [E7 prototype](../../experiments/level2-sm120/e07-design-space/README.md#sram-in-memory-top-k) implements the threshold pipeline and two functional bank models. It runs independently of the SM120 simulator and the cluster RTL.

```mermaid
flowchart LR
    DMA["Query tile and key ring"] --> SCORE["D128 MXFP4 and ordered FP32 scoring"]
    SCORE --> PLANES["Eight 4-bit rank planes"]
    PLANES -->|"Current digit"| HIST["16-bin histogram"]
    PLANES -->|"Current digit"| CAM["SRAM-BCAM working set"]
    HIST -->|"Chosen digit"| CAM
    CAM -->|"32 lane matches"| HIST
    CAM -->|"Enable nonempty line"| PLANES
    HIST -->|"Threshold and tie skip"| PACK["Stable compaction"]
    PLANES -->|"All digits"| PACK
    ID["24-bit winner IDs"] <--> PACK
    PACK -->|"Ascending 32-bit IDs"| OUT["Publish once"]
```

## Software contract

Keep [submission and scheduling](programming-model.md), including the 96 B descriptor, optional 16-key map, per-row eligible bound V, generation, device release and acquire, and abort drain. One tile still owns the indexer until retirement. Software retains the immutable inputs and consumer metadata, overlaps adjacent tiles with two output slots, and handles the model-specific gather after successful publication.

| [Matched MXFP4 profile](../workloads.md#cached-prefill) | Heads H | Budget k | Tile rows R | Eligible prefix at visible length n | Consumer |
| --- | ---: | ---: | ---: | --- | --- |
| GLM | 32 | 512 | 8 | floor(n/4) | Expand each group into four tokens and append the visible tail |
| ERNIE | 64 | 2,048 | 4 | max(0,n−128) | Add the disjoint local window and include the sink once |
| Kimi | 32 | 2,048 | 4 | n | Share the list across 96 MLA heads |
| Mistral | 32 | 2,048 | 4 | n | Use the matched index-producing layer with FP8 latent KV |
| DeepSeek CSA | 64 | 512 | 8 | min(prepared,floor(n/4)) | Gather compressed entries and the local window under one softmax, preserving sink and LSE |

Preserve [the two K64 operations and ordered epilogue](datapath.md#tandem-fp4-dot-and-ordered-epilogue), including eligible numeric faults before ReLU and before ranking. Normalize both zeros to +0. For a finite binary32 score, complement negative bit patterns and flip the sign bit of nonnegative patterns. Higher unsigned ranks win. Publication still returns exactly k signed 32-bit words per valid row, with ascending winning IDs followed by −1 padding. Empty and short rows bypass threshold search. A local controller reset cannot revoke a data transaction or a committed publication.

## Per-SM storage and ownership

| Array | Organization | Capacity |
| --- | --- | ---: |
| Query, metadata and key ring | Original 128 B port, 34 / 26 / 10 key slots at RH = 128 / 256 / 512 | 48 KiB |
| Ranks | Eight independently enabled 384 × 128-bit planes | 48 KiB |
| Winner IDs | Three 256 × 256-bit byte slices | 24 KiB |
| Match working set | Four single-port banks of 24 rows × 32 lanes × 5 bits | 1.875 KiB |
| **Logical array capacity** | Before macro rounding and periphery | **121.875 KiB** |

Each rank line holds 32 candidates. Plane p holds bits `31−4p : 28−4p` with lane i at `4i +: 4`. Reserve the first Rk/32 lines for the winners and the next (R+1) × 24 for runs. At most 376 rank lines and 256 ID lines are used. On ingress enable the appropriate 16-lane half in every plane and preserve the other half. Only winners need explicit IDs. The maximum legal ID is 524,287. Three byte slices simplify half-line writes, each holding one byte of 32 IDs. Zero-extend valid IDs on export and synthesize padding from the count.

Keep the [staggered 768-entry runs and sole spare](datapath.md#layout-and-run-ownership). Seed the first min(k,V) ranks and IDs. Row r closes its first run after at most `768 − r × (768/R)` additional ranks. Swap a spare on a regular close. Retain final runs for the post-ingress drain. For a merge of k old winners and b new ranks, visit old winners then the sealed run in ascending logical ID order. The plane address generator translates the first k/32 relative line indices to that winner row and the rest to the sealed run. Use `N = k/32 + ceil(b/32)` for 1 ≤ b ≤ 768.

## In-array operation

One bank operation selects one row. Each of its 32 lanes stores a five-bit record `{live, digit}`. Search compares each record against `{1, key}` and returns **32 independent matches**. The circuit target uses SRAM storage nodes and parallel mismatch pulldowns sharing a short precharged match line per lane. A mismatch discharges the line. The constant live-bit test needs only the invalid branch. Precharge and drive search lines selectively, isolate unselected rows and capture results statically before restoring the lines. Count the row gating, drivers, sense circuits, output latches and selection wires. [BCAM circuit background](https://www.pagiamtzis.com/cam/camintro/) and [BP-SCIM](https://ieeexplore.ieee.org/document/10040239) motivate the primitive. The proposed row segmentation needs its own characterization.

1. On pass 0 ignore all previous state. For each line use the valid-lane mask to count the most significant nibble. Seed the line flag and write the mask and digit to the working set. Invalidate unused lanes of a partial last line.
2. On passes 1–7 search each still-active line with the preceding winning digit. A nonempty match enables the next plane read. Count only hit lanes and replace the row with the hits and current digit on passes 1–6. Pass 7 consumes the last matches without updating the array.
3. On zero hits, clear the line flag even though no replacement is written. Suppress all later operations on that line while reserving its issue slots. Otherwise an old B digit eliminated by an A prefix could reappear when the next chosen digit is B. Pass 0 always reseeds every line in the next merge.
4. Start with need = k. Walk the sixteen 12-bit counts in descending order. Subtract counts smaller than need until a bin covers it. Append that digit, preserve residual need and clear every bin during the walk. By induction each live lane agrees with every chosen higher digit. At the end skip the earliest `last_count − need` threshold ties. Keep later ties and all strictly greater ranks.

The [stable packer](datapath.md#radix-threshold-and-stable-compaction) reads all eight planes together and the old ID slices, or generates run IDs. Keep its read-before-overwrite rule, eight-lane beats and six-edge line period. The input order gives larger IDs priority on cutoff ties. Survivors remain in ascending ID order.

## Pipeline and service contract

The [threshold controller](../../experiments/level2-sm120/e07-design-space/sram-cim/radix_match.sv) accepts a merge at `start && !busy && step` outside synchronous reset. The first issue follows on the next active edge. Priority ingress deasserts step, freezing every issue, valid, walk and writeback stage. A pending external read still returns on the next **physical** edge. Save it once until consumed. A bank holds its static response until another search. Completion and payload remain valid until `done && step`. On a simultaneous new launch the consumer samples the old threshold and tie skip before the controller replaces them.

| Active edge | Work for relative line j |
| --- | --- |
| e | Issue a search or inject validity on pass 0 |
| e+1 | Select the registered response, reduce the hits and update the line flag |
| e+2 | Request the current plane only if any lane survives |
| e+3 | Capture the returned digit line or the saved response |
| e+4 | Classify live digits and update the working row unless this is the last pass |
| e+5, +6, +7 | Count groups of 4, 16 and 32 lanes |
| e+8 | Add increments to the histogram, including consecutive hits to the same bin |

Select bank `j[2:1]` and address `{j[6:3], j[0]}`. Simultaneous j and j−4 access opposite banks. With continuous hits on passes 1–6, each bank handles two consecutive searches, two idle slots, two consecutive writes and two idle slots per period. Two 48-row banks selected by j[2] are a smaller-periphery control if immediate direction changes meet timing.

The final increment lands at N+7. Walk from N+8 through N+23. The next pass starts at N+24 even if every line survives. The [service bound](datapath.md#selector-service-bound) assumes launch and completion handoff fit in the original eight dispatch and retirement edges.

| k | Maximum N | Threshold edges | Complete merge budget A | First spare reuse at H=32 | Post-ingress bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 40 | 512 | 780 | e+806 | 7,020 |
| 2,048 | 88 | 896 | 1,452 | e+1,499 | 7,260 |

These are design budgets. `A = 8(N+24) + 6N + 20 + 8`. After a regular close at e, the first legal reuse is bounded by `e + A + floor((A−1)/(H−1)) + 1`. In the tight case the next close can occur at e+1,504. One extra edge per pass moves reuse to e+1,508. If a macro requires more latency, recompute the bank mapping and service bound and throttle admission before losing the spare. After ingress allow (R+1)A before export.

See [comparison and physical validation](sram-cim-ppa.md) for the ordinary controls and acceptance criteria.
