# An asynchronous sparse-attention indexer inside SM120

Give each SM an independently issued path from packed index queries and keys to exact selected IDs. Native warps still run projections, selected-KV gathers, attention and the rest of the model. Once software submits a ready query tile, the indexer fetches its operands, computes scores, reduces heads and maintains winners without issuing another warp instruction per candidate. Its dot array, operand buffers, accumulators and selector are additions to the SM. A native warp can issue even the same low-precision MMA format while the indexer is busy.

For one query, the last eligible key can displace the current Kth winner. Attention that reads the selected KV therefore depends on completion of that query's ranking. In cached prefill the next query tile's index Q and the causally visible part of its key cache can already be available. Submit that tile while native warps consume the preceding tile. Independent requests provide the same opportunity in decode. In a finite batch the first list, the last attention output and any period with no ready successor remain visible in elapsed time.

The primary comparison measures completed query tokens per second in large-batch cached prefill at 128–512 Ki tokens. Compare the native and augmented paths at the same request concurrency after both pipelines reach steady state. Keep the single-request latency and the 1 Mi context as controls. [Workload shapes](workloads.md) · [Throughput and saturation criteria](evaluation.md#large-batch-steady-state-prefill)

```mermaid
flowchart TD
    Ready["Published index Q, keys and scales"] --> Issue["Submit ready row tile"]
    Issue --> Scan["Private fetch, dot and reduction"]
    Scan --> Rank["Exact Top-K and list publication"]
    Rank --> Gather["Native selected-KV gather"]
    Main["Main query and layer-local KV ready"] --> Gather
    Gather --> Attn["Native attention output"]
    Mem["Shared translation, L2, fabric and DRAM"] --> Scan
    Mem --> Gather
```

In an ideal two-stage pipeline, let `I` be the time to produce a usable ID list and `A` the time to gather and attend. For `N` equal, ready tiles with independent service, elapsed time is `I + A + (N − 1) max(I,A)`. With one tile there is no next-tile overlap. With many tiles the slower stage sets the output interval. Hardware can separately shorten `I` and relieve native resource pressure. The complete speedup uses the fastest legal native schedule, including its own fusion, overlap and prefetch. [Bounds and comparison arms](evaluation.md)

**What can be guaranteed.** An augmented SM that can execute every stock schedule at the same clock, capacity and service rates, with a cost-free native bypass, has an optimum at least as fast as the stock optimum. An enabled schedule can still lose time to shared bandwidth, cache eviction, dispatch, reduced reuse or a lower clock at the same board power. Software chooses between the original native graph and hardware schedules before allocating offload resources. Both latency and throughput count work through its final output.

| Design decision | Contract |
| --- | --- |
| How much compute, local storage and memory service does the producer need? | [Datapath, selector and sizing example](datapath.md) |
| Who owns a row, and when can another SM read or reuse it? | [Submission, scheduling and publication](programming-model.md) |
| What must each model score, select and consume? | [Six primary workloads, the CSA reference and controls](workloads.md) |
| How close can software get to the ceiling? | [Finite schedules, resource bounds and acceptance tests](evaluation.md) |

This is a proposed SM120 extension. The earlier warp-fed reducer provides a partial-offload comparison because its scorer consumes native MMA issue. The separate, fixed 64-head V4 CSA simulator profile uses its own issue, storage and wave protocol. Its service times apply to that profile. [Warp-fed proposal at its original revision](https://github.com/yuhin777/Andante/blob/c37d57839b579dbeea6855f30ffdd1fc169c074e/doc/andante-sm120/README.md) · [V4 CSA design](rtx5090.md) · [Simulator interface](supported_ptx.md) · [Model scope](../../model/hybrid/workloads/csa/README.md)
