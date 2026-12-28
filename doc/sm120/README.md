# Andante-SM120

[V11 Ports](../../sm120/model/v11/README.md) models one asynchronous
Indexer per SM. The [shared heap](../../sm120/model/heap.md) updates
eight query rows through one replace-min pipeline. A sampled sector
cache and the scheduler share one timeline for indexing and native
mapping plus attention. [Run the model](../../sm120/model/README.md#run-the-model)
to compare Serial and Async with the same prepared Native batch.
[OpenBPU4](../../openbpu4/README.md) implements its own two-row organization.

```mermaid
flowchart LR
    SW["Prepared queries, keys and KV"] --> Q["Resident query SRAM-CIM"]
    SW --> K["Contiguous index keys"]
    K --> DMA["Eight half groups in four banks"]
    DMA --> Q
    Q --> FP["K64 feedback and ordered reduction"]
    FP --> F["16-entry score FIFO"]
    F --> H["Eight heaps, one update pipeline"]
    H --> RAD["Four stable ID passes"]
    RAD --> OUT["Ordered ID writes"]
    OUT --> JOIN["Request join after visibility"]
    JOIN --> ATTN["Native mapping, KV gather and attention"]
    SW --> ATTN
    ATTN --> DONE["Last reader and final outputs"]
```

One key serves all eight rows. Each enabled compute edge processes two
heads per row, giving 16 D128 dots. The digital SRAM-CIM array forms
products and partial sums using the resident query bits. The scorer
preserves the two native K64 rounding boundaries. The selector compares
the resulting rank and logical ID as one unsigned 52-bit record.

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

Software owns packing, mappings, local windows, sink handling and
output semantics. Every row returns exactly min(k,V) distinct winners
in ascending logical ID order. Larger IDs win ties. Padding uses −1.

[E9](../../experiments/level4-serving/e9-serving/README.md) also supplies
a Lite-DSA consumer. The scanner pads eight logical heads through the
32-head physical path. Its KV map uses 16 Main heads. Only this separate
campaign adds 32 Ki and 64 Ki cases to the H32 scheduling interface.

## Per-SM hardware

| Storage | Logical payload |
| --- | --- |
| Q SRAM-CIM | 16 columns × four slices × 32 addresses × 128 bits |
| Scales and weights | 512 heads × 8 bytes |
| Direct-fill banks | Four banks × 34 sectors × 32 bytes |
| Heaps including roots | Eight rows × k × 52 bits |
| Score FIFO | 16 × 55 bits |
| ID scratch | k × 20 bits |
| Ordering histograms | Four × 32 bins × 12 bits |

[Config.storage_bits](../../sm120/model/frontend/heap.py) counts these
arrays for a given budget. The physical head count is 32 or 64. Macro
rounding, control, arithmetic registers, ports and wiring need a separate
physical evaluation.

## Scheduling for throughput

Each prepared request has 128 tiles of eight adjacent rows and private
ID storage. Issue neighboring tiles first. An SM is free after its
own writes retire. The [request event](programming-model.md#output-and-completion)
waits for all writers. Each native grid consumes an entire request,
including the last partial wave.

Serial starts the next scan after the previous grid finishes. Async
can refill any free site after admitting all earlier tiles and can
overlap scanning with another request's grid. Both finish after the
last reader and all required outputs retire. No requests enter after
batch start. Charge any recurring layout conversion when the direct
packing assumption fails.

- [Scoring and key delivery](datapath.md) specify issue, arithmetic and reuse.
- [Selection and publication](../../sm120/model/heap.md) specify FIFO service, ties and ordering.
- [Programming model](programming-model.md) specifies submission, visibility and fault handling.
- [Memory and scheduling](../../sm120/model/v11/README.md) define the shared service and calibration.
- [Earlier studies](../../sm120/model/README.md#historical-reproduction) use the recorded revisions and local archives.
