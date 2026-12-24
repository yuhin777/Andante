# Andante-SM120

**The model adds one asynchronous indexer per SM.** RTX 5090 measurements supply native service times. Use matched finite sparse measurements for Native speedups. The projected extension programs eight queries into a digital SRAM compute array once, then streams keys through them. Every MXFP4 score uses the resident query bits to form products and signed partial sums inside the array. Only those partials and a flag per 32 dimensions reach the alignment logic. Finish preparation for the entire batch first. During a scan the SM can execute native mapping and attention for another request. The [OpenBPU4 RTL](../openbpu4/folded/README.md) implements a separate two-row organization.

The diagram below describes the watermark selector used by the frozen
experiments. [V10](../../sm120/model/heap.md) replaces candidate partitioning
with eight heaps and a shared update pipeline. Its grid accounts for clear,
ordering and each ID export separately. [V11 Ports](../../sm120/model/v11/README.md)
keeps that selector and replays the shared L2 and DRAM service on the
same timeline. See [replay instructions](../../sm120/model/README.md#run-the-model)
before comparing schedules.

```mermaid
flowchart LR
    SW["All inputs and KV ready"] -->|"Direct packing or charged conversion"| C["Canonical queries and key suffix"]
    C -->|"Program once"| Q["32 KiB Q SRAM-CIM"]
    C --> K["Contiguous index keys"]
    K --> DMA["Four direct-fill slots"]
    DMA -->|"One held key"| Q
    Q -->|"16-term partial sums"| FP["Scale, K64 feedback and weighted reduction"]
    FP -->|"One candidate at a time"| F["Cutoff filter"]
    F -->|"52-bit record"| RAM["Candidate SRAM-CIM: partition, count and copy"]
    RAM -->|"6-bit count per group"| RAD["Choose one cutoff bit"]
    RAD -->|"Selected branch"| RAM
    RAD -->|"Resume with new cutoff"| F
    RAM -->|"Ordered IDs"| OUT["Request ID array"]
    OUT -->|"All writers retired"| JOIN["One launch completion event"]
    JOIN -->|"Acquire success"| ATTN["Native mapping, KV gather and attention"]
    SW -->|"Published KV"| ATTN
    ATTN --> DONE["All final outputs and readers retired"]
```

One key serves all eight rows. A beat addresses one pair of heads in each row, giving 16 D128 dots. The array replaces the separate query store and digital dot columns. There is no second scorer or prefix CAM. The arithmetic after the in-array reductions stays digital and preserves the two native K64 rounding boundaries.

The second compute array stores candidates. When a row reaches k+480, stop launching new groups of 16 keys. Let every issued key finish. Merge all rows at or above that threshold, then resume. Each array operation partitions 32 candidates by one rank bit and counts the active ones. The controller chooses the winning prefix bit. After 32 passes the array copies survivors in place. A long scan with few scores above the current cutoff spends most of its time scoring. A rising or tied stream can spend most of its time selecting. Both return the same IDs as an exhaustive sort.

## Workload boundary

The [matched cached-prefill workloads](../workloads.md) use 1,024 prepared causal rows per request. The model accepts final contexts of 128 Ki, 256 Ki, 512 Ki and 1 Mi original tokens. These synthetic lengths describe operator inputs. They do not establish a checkpoint's supported context or quality. At visible length n the runtime computes the exclusive bound V separately for each row.

| Accelerated layer | Heads | k | V | Native consumer |
| --- | ---: | ---: | --- | --- |
| GLM-5.3-Flash pooled DSA | 32 | 512 | floor(n/4) | Expand each group to four tokens and append the tail |
| DeepSeek-V4-Flash CSA | 64 | 512 | min(prepared, floor(n/4)) | Gather compressed entries plus the local window with one sink and FP32 LSE |
| ERNIE-5.5-Flash-Preview DSA | 64 | 2,048 | max(0, n−128) | Gather remote tokens and append the excluded window |
| Kimi K3.1 Pro DSA | 32 | 2,048 | n | Share one token list across 96 BF16 attention heads |
| Mistral Large 4 DSA | 32 | 2,048 | n | Gather FP8 latent KV for a full-index layer |
| A.X-K2 | 64 | 2,048 | n | Share one token list across 64 FP8-KV attention heads |
| dots3-note-prev | 64 | 2,048 | n | Read BF16 latent KV in four passes of 32 heads |

All seven use the same submission, scoring, in-memory selection and request completion path. Hardware sees two head counts, two budgets and a bound per row. Software owns all model-specific packing, mappings, local windows, sink handling and output semantics. Every row returns exactly min(k,V) distinct winners in ascending logical ID order, with larger IDs winning ties and −1 for padding.

## Per-SM hardware

| Storage | Logical size | Purpose |
| --- | ---: | --- |
| Q SRAM-CIM | 32 KiB | 16 columns × four slices × 32 addresses × 128 bits |
| Q scales and weights | 4 KiB | 512 heads × 8 bytes |
| Key ring | 4.25 KiB | Four independently enabled slots of 34 sectors |
| Candidate SRAM-CIM | 130 KiB | Eight rows × 2,560 records × 52 bits |
| Shared branch masks | 0.625 KiB | Two 80 × 32-bit local masks for one merging row |
| **Total** | **170.875 KiB** | **174,976 bytes per SM** |

Extending the logical ID from 19 to 20 bits costs 2,560 additional bytes per SM. The rank width, number of records, [merge schedule](sram-cim.md#selector-service-bound) and 32-bit output words stay fixed. The model assumes unchanged issue rates and clock for the wider storage. Physical timing requires a separate check.

The same circuit serves both budgets. It uses one record port, one 12-bit running sum, a local population counter and a scalar copy cursor. The last 32 of the 512 extra records per row absorb in-flight candidates. There are no staggered runs, rotating spare, separate winner-ID store, wide packer or cross-SM multicast. Storage counts exclude registers, arithmetic, DMA state, peripheral circuits and physical macro rounding.

## Scheduling for throughput

A prepared request supplies 128 tiles. Issue neighboring tiles first. As soon as the last tile is assigned, any idle engine can start another prepared request. All 170 sites are eligible throughout. Each request has one ID array and one [launch completion event](programming-model.md#output-and-completion). Release each SM after its stores retire. Launch one native attention grid after the entire request succeeds. Complete the batch after the final output and all readers retire. No new inputs enter that batch.

The design targets prepared cached prefill with contiguous index history. Paged histories need software packing or native execution. Selection work depends on the actual scores. Use the [request experiment](../../experiments/level2-sm120/e07-design-space/README.md#request-throughput) for the sampled, full-admission and memory-stress cases. Charge any required conversion.

- [Scoring](datapath.md) covers the array, ordering, key slots and stalls.
- [Exact Top-k](sram-cim.md) covers in-memory counting, service and tie handling.
- [Programming model](programming-model.md) covers the descriptor and visibility.
- [Evaluation](sram-cim-ppa.md) defines the ideal interval and physical controls.

The [V7 grid model](grid-service.md) for the [prepared sparse batch](../../experiments/level2-sm120/e07-design-space/sram-cim/grid_batch.py)
uses `CONTINUOUS_PROFILES` with eight logical half groups in four banks and [these service assumptions](datapath.md#continuous-issue-model).
Compare finite times across Native, Andante Serial and Andante Async at
the [prepared input boundary](sram-cim-ppa.md#prepared-sparse-batch).
Native and Andante Serial both finish the current request's indexing,
mapping and attention before indexing another request. Only Andante
Async overlaps independent requests in the core comparison. Report
speedup against the fastest available Native policy separately.
The [V8 contention study](contention.md) adds separate Q preloads, a source-count
variant of max-min arbitration and a disjoint-SM validation protocol.
The [full operator](../../experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py)
includes preparation and has its own comparator. The
[historical four-length matrix](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md#full-matrix)
uses a replenished population and a different measurement window.
