# Andante-OpenBPU4 architecture

[Revision 2 target and implementation status](README.md) · [Programming model](supported_instructions.md) · [Service and area](analysis.md) · [Acceptance](verification.md)

A single resident CTA owns a row. It submits **one complete logical prefix** of at most 524,288 D128 keys. The indexer uses the core's K64 lanes, reduces H heads in a fixed order and retains up to k winners. It writes the IDs into the destination that the next attention call will read. Workload policy ends at the software boundary.

```mermaid
flowchart LR
    L2["Shared L2"] --> F["Four 64 B read tags"]
    F --> O["Q and two 16-key slots"]
    O --> I["Head chunks"]
    W["Owner warp"] --> M["Native MMA"]
    M -->|"Native priority"| X["Existing K64 mux"]
    I --> X
    X --> K["P K64 lanes"]
    K -->|"Low FP32 feedback"| I
    K -->|"Final dots"| R["Ordered FP32 reduction"]
    R --> S["Scalar radix and stable packing"]
    S <-->|"128 B rows"| B["Core SMEM"]
    B -->|"Last ID write ACK"| A["Locked phase"]
    A --> W
    L2 --> D["DXA and LSU"]
    D --> B
    B -->|"Attention operands"| M
    M --> T["P K16 lanes"]
    T --> Y["Native assembler and TMEM"]
    K -->|"Native only"| Y
```

## What transfers from SM120

Use the [streaming datapath](../andante-sm120/datapath.md) and [tile interface](../andante-sm120/programming-model.md) as the numerical and software references. The [RTX 5090 wave model](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md) has its own CSA scheduling and memory assumptions.

| Invariant | OpenBPU4 choice | Cost |
| --- | --- | --- |
| A tile covers contiguous causal prefixes | One row per job. Software supplies `H∈{32,64}`, `k∈{512,2048}` and `V`. | Read a group per row. There is no guaranteed 4- or 8-row reuse. |
| Two dependent K64s with low bits preserved | Reuse P existing units, P=4 on each of four Sim cores or P=2 on each of two FPGA cores. Issue the halves in time. | Native K64 wins arbitration. Native K16 and the SIMT FPU stay available for attention. |
| Exact on-chip selection, IDs ordered by position | One scalar engine scans fixed runs in the existing 64 KiB SMEM. | Extra local traffic and 40 KiB reserved during overlap. |
| Publish once after complete writes | Alternate two local destinations. Join the last write ACK through a locked CTA phase. | No detached submitter, peer consumption, device atomics, generation memory or scan surviving teardown. |
| Same logical inputs and outputs | Software packs half planes, supplies contiguous index blocks, maps main KV and implements the consumer. | Charge conversions, including any software FP8 operations. |

The 128 KiB SM120 store, dedicated 16-column tandem array, staggered 768-rank runs and wide compactor depend on SM120's score rate. OpenBPU4 produces at most 16 ranks in a burst separated from the next burst by hundreds of clocks. This permits a single rank per selector step. A row owner can launch the next scan before consuming the current list. There is no overlap between a row's dependency and its own attention.

## Data path

1. **Acquire.** Probe one fenced descriptor in SMEM row 511. Recheck [phase ownership](supported_instructions.md#ordering) when accepting the snapshot. No provisional request owns a lock. Hold a stalled command or response stable without replay.
2. **Fetch.** If `V=0` skip *all* operands. Otherwise load Q once and stream `G=ceil(V/16)` groups in order from the [two packed input arrays](../openbpu4/sparse-attention.md#prepared-index-data). Store 72 Q and metadata lines at maximum plus two 17-line key slots in one synchronous 106 × 512-bit 1R1W store. Overlap filling the alternate slot with use of the current one. A delayed response never changes the logical key number.
3. **Reserve.** On registered readiness reserve all live ranks of the group, a ready key slot and uncontested use of the issue sequence. Start any successor fetch only into a free slot. No dot or FP result may depend on a future SRAM grant for its sink. Block a group start while a flush is pending or when neither the current filling run nor a free run can accept the group.
4. **Score.** Finish all 16 positions, including masked ones, before starting the next group. Feed only live ranks to the reserved destinations. The next group can issue after completion and release, even if a merge is still reading a different run.
5. **Select.** Seal a run on its last acknowledged write, merge it in logical order, and fill the other run in parallel. A short final run can wait behind a full one. Retain IDs in the active output slot between merges. Hardware never writes the preceding consumer's slot.
6. **Publish.** Drain all sources, issue the final destination line and publish exactly once on its ACK. Neither a partial result, a full last-line register, nor the final grant is a notification.

<a id="3-score-and-selection-semantics"></a>
<a id="csa"></a>

## Scoring

Follow the [bit and list contract](../openbpu4/sparse-attention.md#bit-and-list-contract) in both paths. For chunk `c=0..H/P−1`, lane p carries query head `Pc+p` on A. Broadcast key t on B. Issue low halves for t=0..15 followed by high halves in the same order. Each low response at `l+5` supplies that lane and key's high C, available from `l+6`. The earliest high issue is `l+16`. Use the same operand and scale pairing as the transposed native schedule. Verify both orientations against the numerical reference.

The [issuer](rtl_specs/openbpu4_idx_issue.md#revision-2) advances on accepted beats only. Reserve a high bank and its weights on the first high fire. Every accepted K64 carries source, key slot, chunk, half and key position through the five stages. Route a native result to the assembler and an IDX result only to its reserved sink, including simultaneous K16 and IDX K64 returns. The [reducer](rtl_specs/openbpu4_idx_reduce.md#revision-2) issues P/2 odd multiplies or even FMAs and one separate add per clock at peak. The final chunk triggers exactly one ordered tree. Returns and arithmetic keep advancing across issue stalls.

## Selection and publication

The [selector](rtl_specs/openbpu4_idx_select.md#revision-2) uses the existing full-row SMEM client. Two 2,048-rank runs alternate. One plane holds retained ranks and the active destination holds retained IDs. Each merge reads the old winners and the new run in increasing logical ID order. Each new ID is its run base plus its offset. Walk eight descending radix digits over the score only. Count ties exactly and skip the earliest surplus equals. Stable compaction gives the required ascending list without an ID sort, another winner array or a DDR score spill.

The output cursor can never pass the current source cursor. Capture both old fields before permitting the first overlapping write. The final merge needs only ID output. Finish the scan even if all winners came from its first source line or prefix. A known list length avoids a separate count transfer. Padding replaces every unused word up to k. The [SMEM service bound](analysis.md#merge-service) specifies when two runs suffice for uninterrupted merge overlap. Longer stalls retain correctness by throttling the producer.

<a id="drain"></a>

## Drain and failure

All interfaces sample pre-edge valid and ready. A release on edge e first permits reuse at e+1. Use synchronous active-low local reset for ownership, valid bits, counts and tags. Bulk payloads may stay stale behind invalid state. A pending SRAM response is captured once even during a stall. Retrying a blocked operation must never advance a count.

Keep [native wait and teardown semantics](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control). Ordinary RV64 memory serialization includes IDX. A pause must leave autonomous fetch, computation, selection and publication runnable. Every IDX SMEM write invalidates local LR reservations. Normal teardown requires an idle probe, no pending status, locks, accepted memory work, shared dot returns, FP stages, live selection or SMEM operation. There is no reader acknowledgement needed by hardware to close after publication. Software must finish all promised consumers.

An eligible numeric fault or failed access cancels work under the [cluster first-error rules](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper). Raw detection, including due results, is independent of cancellation. Suppress acceptance, publication and teardown on the fault edge, discard local work, cancel waiters, preserve first-error metadata and drain accepted external AXI obligations through R or B. Discard all outputs of a failed launch. Restart only after drain with a fresh launch and cache invalidation. Ordinary stalls require eventual memory service, finite higher-priority traffic and correctly supplied software arrivals.
