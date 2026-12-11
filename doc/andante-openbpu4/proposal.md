# Andante on OpenBPU4

The [baseline](../../rtl/openbpu4/baseline/) and [Indexer](../../rtl/openbpu4/andante/) share the same native execution paths. The [integration contract](rtl_specs/openbpu4_idx_top.md#enable-idx-delta) describes the difference between the two builds. Operator timing and resource estimates are predictions.

One resident CTA per core submits a bounded, asynchronous scan. While it consumes the previous list on K16, the scan streams index Keys through the **existing** K64 port, reduces scores and publishes a sorted list into private SMEM. Only the next independent list can overlap. A decode query still waits for its own selection. No cross-core broadcast, global selector, persistent context across CTA teardown or second dot array is required.

| Profile | Cores `N` | Per-core `P` K16 + `P` K64 | Shared L2 | New SRAM payload/core | Concurrent scans/core |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OpenBPU4SimConfig` | 4 | 4 + 4 | 256 KiB | 12,928 B | 1 |
| `OpenBPU4FPGAConfig` | 2 | 2 + 2 | 128 KiB | 12,928 B | 1 |

Read the [instruction and kernel contract](supported_instructions.md) for byte layouts, ordering and software, the [sizing and performance analysis](analysis.md) for service conditions, worked predictions and sensitivity, the [implementation and validation plan](verification.md) for RTL ownership, U250 estimates, baseline issues and acceptance tests, and the [module specifications](rtl_specs/openbpu4_idx_top.md#module-index) for per-module RTL ports, timelines, and `ENABLE_IDX` deltas. The [model listing](model.md) reproduces the scenario tables.

## 1. What carries over from SM120

The [SM120 architecture](../andante-sm120/rtx5090.md), [analysis](../andante-sm120/analysis.md) and [PTX contract](../andante-sm120/supported_ptx.md) motivate all three decisions below. The [hybrid model](../../model/hybrid/workloads/csa/joint.md) and its [service model](../../model/hybrid/workloads/csa/service.md) separate functional work, finite resources and consumer feedback. Keep that separation when moving to a much smaller machine.

| Decision | OpenBPU4 consequence |
| --- | --- |
| Reuse low-precision execution while higher-precision attention runs | One beat computes `P` scalar dot results against a broadcast B. Use the [K64 mux](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-types) directly. Native instructions keep priority. The consumer uses BF16 K16 throughout. |
| Keep intermediate scores near the producer | A row belongs to one core. A 16-Key group feeds signed maxima or a weighted head reduction in registers. One local selector retains only winners and one incoming batch plus its alternate. |
| Bound lookahead by actual consumer storage | Two 2 KiB SMEM destinations, a single producer and software release after the last read replace SM-wide slots, peer feedback and global waves. A slow consumer throttles the next submission. |

The B32/Q1024 study uses SM120 instruction shapes, cache sectors, CTA resources and FP8 consumption specific to that target. Neither its issue rate nor its measured timing enters this design. OpenBPU4 has eight lanes per warp, at most eight warps, 64 KiB each of private SMEM and TMEM, one native MMA issuer, a 64 B L2 line and a single physical DDR port. A whole M3 block already needs 64 KiB of BF16 KV. Stream it in panels. Each M3 selection addresses a 128-token block. Each V4 CSA selection addresses one compressed vector. [M3 block mapping](../andante-vortex/proposal.md#1-workload-mapping) · [V4 CSA entry mapping](../workloads.md#compressed-kv)

## 2. Core and cluster

```mermaid
flowchart TB
    DDR["DDR 0 · 512 bits"] <--> L2["Cluster L2 · 16 MSHRs"]
    L2 --> F
    L2 <--> CPU
    L2 --> DXA
    subgraph Core["One OpenBPU4 core"]
        F["Four read tags<br/>106 × 512 operand SRAM"] --> I["Indexer sequencer"]
        CPU["SIMT, router and L1D"] -->|"submit"| I
        CPU <-->|"FP issue and writeback"| FP["SIMT FPU · 8 shared tags<br/>native scoring and attention"]
        DXA["DXA"] --> S["SMEM panels"]
        S --> M["MMA engine"]
        CPU -->|"native commands"| M
        I -->|"IDX"| X{"Native K64 first"}
        M -->|"MXFP4"| X
        M -->|"BF16 or FP16"| K16["P K16 dots"]
        X --> K64["P K64 dots"]
        K64 -->|"IDX return"| R["Dedicated max or weighted sum<br/>FP32 · 7 stages · II 1"]
        K64 -->|"native return"| D["Assembler and D FIFO"]
        K16 --> D
        R --> W["Retained selection"]
        W --> O["SMEM ID slots"]
        O -->|"last ACK"| B["Local barrier"]
        D --> T["TMEM results"]
    end
```

The [native warp FPU](analysis.md#scalar-service) is common to both builds. Native scoring reads TMEM windows and runs maxima or weighted reduction on that FPU, then uses integer instructions for Top-K. In the enabled schedule IDX supplies the next list while SIMT performs softmax and BF16 output processing for the current list. The dedicated reducer has no path through the SIMT tag table or register write ports. Native K64 beats retain strict priority over IDX.

The diagram follows forward data flow. The panels, descriptor and ID slots occupy the same SMEM. The native engine also reads TMEM for old C, scales and optional A. Run `N` copies with the same clock, [physical map and lifecycle](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#common-protocol). A transfer samples pre-edge `valid && ready` on a rising edge. Hold a stalled offer and all fields stable. A level check uses registered state. Unless explicitly inherited from the baseline, an object freed on `e` is available at `e+1`. Synchronous active-low core reset clears control, live CTA counters, valid masks and ownership. Saved counters and fault metadata survive local cancellation. Bulk data can remain stale behind invalid state. Pack structs high to low, array element zero in low bits and bytes little-endian.

### Work ownership

- **MiniMax M3 MSA.** For each KV stream `g = 0..3`, assign all its index rows and 16 BF16 attention heads to `mhartid = g mod N`. Traverse streams then increasing positions, splitting consecutive rows at 32 and every 128-token boundary. At final context `H`, the [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) prefill covers `[H−128,H)`. This gives four 32-row jobs/core on Sim and eight on FPGA. A decode at `H−1` gives one or two one-row jobs/core. An index Key load is shared across the job. Selected KV is charged separately per row.
- **DeepSeek V4 Flash CSA.** Assign original query ordinal `i` to `i mod N`. One job scores one query over 64 index heads, then computes all 64 attention heads. This is within E12's limit of four rows. There are 32 or 64 jobs/core for prefill. Single-sequence decode uses one core. Other cores execute a no-work CTA if a uniform release count is required. Identical Key lines can hit or coalesce in L2. Each requester still needs its own transfer.
- **E14.** Use one diagnostic job per CTA, two CTAs per core in case order. The [reduced M3 fixture](verification.md#e14) has its own geometry and counts. Test both shared and private inputs.

Use one CTA/core for a stream of jobs in the performance schedules. The runtime assigns non-overlapping output, stack and spill ranges. Within-launch consumers never require another core's progress. Use the maximum core completion time for the request, including any extra jobs on the slowest core. Report throughput from independent sequences separately.

## 3. Score and selection semantics

### Two K64 steps

Use the native [MXFP4 datapath](../allegro/rtl_specs/dot/blackwell_fp4_dot.md) including its [FP32 packer](../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract) in **both** arms. For dimension 128, decode successive low then high nibbles as E2M1 with sign and magnitudes `{0, .5, 1, 1.5, 2, 3, 4, 6}`. One UE8M0 byte per consecutive 32 coordinates gives `2^(byte−127)`. Byte 255 is invalid. Each K64 uses two scale bytes per operand, first block in the low byte.

```text
u = R_DOT64(Q[0:64],   K[0:64],   qs[0:2], ks[0:2], +0)
d = R_DOT64(Q[64:128], K[64:128], qs[2:4], ks[2:4], u)
```

`R_DOT64` includes alignment with discarded low bits, fixed-point reduction and the native FP32 truncation, including signed underflow. Carry the exact 32-bit result across the boundary. The double-precision helper in the [SM120 score model](../../model/hybrid/hardware/andante/score.h) is insufficient as a bit oracle here. Treat nonfinite **live** input weights, illegal live scales and nonfinite intermediate or final FP32 results as data faults. Inactive lanes, invisible keys and padding never raise numeric faults or contribute ranks. Supply safe zeros and unit scales on masked lanes. Canonicalize both zero signs to +0 for score comparisons and diagnostic maxima.

### MSA and diagnostic MSA

For zero-based query position `q` let `b = floor(q/128)`. Score tokens `0..128b−1`. Reduce each complete block to the maximum **signed** dot over its 128 tokens, initialized from the first live token. Rank by greater maximum then **smaller** logical block ID. Keep `min(15,b)` historical winners. Emit their IDs in ascending order followed by `b` exactly once. The consumer masks local tokens greater than `q`. When `b=0` publish only block zero. No index input reads are needed. In diagnostic mode use `q=383`, score all three blocks, keep one winner among blocks 0 and 1, append 2 unconditionally and also return all three raw maxima.

### CSA

Let `V = min(C, floor((q+1)/4))` where `C` is the resident compressed count. For each `j < V` compute 64 dots against the same Key. The following operations use IEEE binary32 round-to-nearest-even (RN), gradual underflow and signed FP32 weights. Only `fma` contracts. Iterate in increasing `g` for each lane.

```text
s[0..3] = +0
for g in 0..7, l in 0..3:
    h = 8*g + 2*l
    odd = RN(max(+0, d[h+1]) * w[h+1])
    p   = fma(max(+0, d[h]), w[h], odd)
    s[l] = RN(s[l] + p)
score[j] = RN(RN(s[0]+s[1]) + RN(s[2]+s[3]))
```

This follows the [fused SM120 order](../../model/hybrid/workloads/csa/functional.md). Use a native RV64 `FMUL.S`, `FMADD.S` and `FADD.S` in exactly that order in the software control. [E10's Vortex v1](../../experiments/level3-rtl/e10-verification/README.md) uses separate multiplies. Keep that reference versioned separately. Prefer larger score then **larger** logical ID, retain `min(512,V)`, export ascending IDs, and pad with `−1`. For `V=0` publish all padding without any index reads. The consumer adds its separate local window even in this case.

## 4. Command and data movement

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Probe: static pass and free
    Probe --> Idle: rejected decision
    Probe --> Setup: admission with visible Keys
    Setup --> Fill: Q complete
    Probe --> Export: admission with empty history
    Fill --> Scan: first group ready
    Scan --> Scan: next group and capacity
    Scan --> Finish: last group retired
    Finish --> Export: selector drained
    Export --> Publish: final line granted
    Publish --> Idle: final ACK and arrival
```

The [submission protocol](supported_instructions.md#submit) reads one frozen 128 B SMEM descriptor. A provisional probe owns no completion. Final admission promotes that same snapshot and claims the barrier. With an immediate descriptor grant, the earliest decision is nine edges after the first router visit. The SIMT core can accept the reply before it can retire the status write. A held status is independent of scan execution. Initialize job progress and winner lengths at admission. Preserve CTA counters across jobs. Setup loads Q values, scales and optional weights. Fetch group 0 after setup, group `i+1` when `i` starts. A group starts only with all required words present, a free reduction destination and an available alternate Key slot for any successor. For the final group omit the successor requirement. Scan in logical order. Finish waits for every response, reduction and retained merge. Export uses acknowledged SMEM stores. Abort from any state takes [cluster fault priority](#drain).

### Cluster read client

Add `idx_rd_req[c] = {line_addr:58, burst_tag:3}` and `idx_rd_rsp[c] = {burst_tag:3, data:512, err:1}`, 61 and 516 bits respectively. Reuse DXA wire shapes on independent channels. Physical line address is `paddr[63:6]`. Tags 0..3 are local to the Indexer. The fetcher reserves a free tag and destination word before offering, stores the mapping through response, advances the source cursor only on request transfer and frees a tag only after the corresponding transfer back. No tag bypass. Count held offers as busy. Four tags suffice for the [reference service trace](analysis.md#service). Fewer credits or long memory latency slow the stream safely.

Extend [L2](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing) round robin with one read client per core, under returned-MSHR priority and the same line hazards as DXA. Replace `dest_t.dxa` in **both** primary and secondary with `src[1:0] = L1D, DXA, IDX, reserved` (codes 0..3). Preserve requester core and tag. Keep one secondary per core per MSHR, a separate return register for each `(core,src)` and at most one enqueue per such register per grant. A full secondary for a core stalls any further coalescing request from that core. Distinct destinations can enqueue together. Use [independent tag selection](rtl_specs/openbpu4_idx_top.md#l2-integration) for DXA and IDX even when a single core receives both. A collision serves the primary first, retaining the data for the next fanout grant even after eviction. A successful read transfers once, in any tag order. The reserved SRAM word makes IDX ready unconditionally during normal execution. Failed AXI reads enter cluster abort before delivery. Keep 16 shared MSHRs and 16 write slots, all existing [AXI hazards](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering), and the same external port.

### Local operand storage

One 106-word × 512-bit, synchronous 1R1W store supports one return write and one read each edge to distinct words. Word indices are local. A read granted at `a` captures at `a+1` and feeds an offer at `a+2`. Write on response transfer, mark present then, permit reads next edge. Track presence by reserved destinations and completed counts per phase/slot. Use the [plane layout](supported_instructions.md#planes) to map offsets.

| Words | Payload | Address within region |
| --- | --- | --- |
| 0..63 | 64 Q vectors at maximum | `8 floor(v/8) + 4 z + floor((v mod 8)/2)` |
| 64..67 | Q scales | `floor(v/16)` |
| 68..71 | CSA weights | `floor(v/16)` |
| 72..88, 89..105 | Key slots 0, 1 | `8 z + floor(t/2)` for local key `t=0..15` and half `z=0,1`, word 16 for scales |

A group fetch issues eight lines from each half and one scale line. Diagnostic mode reads only the 16 value lines and supplies constant scales. Reserve all destinations by slot, never by response order. Keep a full logical group number and length with each slot. Use 16 bits for the group cursor including end, 20 bits for original-token counts, 18 bits for compressed counts including 131,072 and 32 bits for logical IDs. Reset the slot only when the last beat's response has been consumed and all dependent data copied out. The conservative schedule holds it through group finish. A stalled fetch cannot overwrite the in-use slot.

## 5. Dot issue and reduction

### Schedule and credit

One chunk covers `P` consecutive Q vectors (MSA rows or CSA heads). A group uses `G = ceil(R/P)` MSA chunks or `64/P` CSA chunks. Keep the Key on broadcast B. MSA decode has only lane zero live. A CSA decode still processes all 64 heads. Define edge 0 as the edge after `grp_exec_start`. The first chunk uses the following read schedule. Diagnostic constants replace absent metadata reads.

| Relative edges | Action in the absence of stalls |
| --- | --- |
| 0..6 | Read Key scales, Q scales, optional weights and up to four Q lines into latches. `P` divides 8 and 16. |
| 8 | Read the first adjacent pair of low Key halves. |
| 10..25 | Launch 16 low beats in Key order with `C=+0`. |
| 26..41 | Launch 16 high beats in the same order with the registered low results. |
| 42 onward | Repeat 32-edge issue for the next chunk or drain. |

Two 64 B latches alternate for operand B. An even-indexed **fire** reads the next pair, including the next half or chunk wrap, except on the final pair. An odd fire releases the current pair. On the first six odd fires of a chunk, read Q scales, optional weights and up to four Q lines for its successor into the alternate `P × 72 B` latch set. Current weights needed beyond issue are copied into the reducer. Decode the SRAM read address from registered chunk, beat and slot state and gate only the read enable on fire, keeping BRAM address setup independent of native K64 arbitration. No speculative read depends on a stalled beat advancing. Carry read responses into their reserved latches even when issue stops. This schedule uses at most one SRAM read per edge.

Use [`dot_fp4_beat_t`](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_dot_array.md#dot-types) unchanged, `289 + 304P` bits comprising 17 tag bits, `P` A vectors of 256 bits, one 256-bit B, `P` 16-bit A scales, one 16-bit B scale and `P` FP32 accumulators. Interpret the 17 opaque IDX bits high to low as `{zero:6, key_slot:1, chunk:5, high:1, t:4}`. Registered group state supplies the mask. There is only one issuing group and it cannot roll over with a response pending.

- A native K64 offer wins. Use [raw native priority and leaf capacity](rtl_specs/openbpu4_idx_top.md#raw-arbitration) to determine `idx_fp4_beat_ready` before applying abort. Native K16 can fire on the very same edge. A stalled IDX beat holds tag, operands and accumulator unchanged. Progress assumes finite native FP4 traffic. The timed consumer issues none.
- Check the target partial or high-result register and downstream capacity before offering. The sole issuer holds that capacity through a stall and takes ownership on transfer. Capture `{tag:17, data[P]:32P}` at `l+5` for every fire at `l`, without a ready input. The internal `is_idx_q[4]` bit excludes that response from the native assembler, D FIFO, TMEM, dependency tracking and commit masks. A simultaneous K16 return proceeds normally.
- Low results occupy `16P` FP32 registers. The high for the same Key issues at least 16 edges later, safely beyond `l+6`. Issue the next chunk's low only after all prior highs have sampled their own partials. A 32-beat chunk has no internal feedback bubble. Do not infer native completion from combined dot emptiness.

### MSA reduction

Update the `P` addressed signed maxima on each live high response. A block spans eight groups. Use two 32-word FP32 banks, alternating by block. The last response writes the final maximum before the selector reads the frozen bank. Track live rows and block number. Backpressure the next block if a free bank is unavailable. Last issue is at `10+32G−1` and the final response at `10+32G+4`. Reserve one further handoff edge, giving **`T_M = 16+32G`** per group. Diagnostic block 2 writes only the raw maximum.

### CSA reduction

Use `P/2` pipelined FP32 units able to multiply or fuse, and one FP32 adder. Use dedicated [patched Vortex FP32 leaves](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline) with II 1, capture at `s+7` and first use at `s+8` for a launch at `s`. Six stages leave zero multiply stages at this revision. Keep the native SIMT FPU available for attention. Implement exact multiplication for the odd term, including its sign of zero. Low beats need no high bank. Check the bank selected by chunk parity before offering beat 16. While native K64 stalls that offer the bank remains free and the issuer holds the weights stable. On the first high transfer, claim the `16 × P` bank and latch all `P` weights together. Each group reserves one consecutive rank position per live Key (1 to 16) on its start edge.

Let `t` be one edge after capture of a chunk's last high return, six edges after its fire. Consecutive `t` values are at least 32 edges apart. The following offsets each iterate across 16 Keys in order.

| Offset from `t` | Use |
| --- | --- |
| 0..15 | Multiply odd terms into `16 × (P/2)` registers. |
| 16..31 | Fuse even terms with the saved odd terms. Release the chunk bank after the last read. |
| 24..39 | Add the first pair's term to its lane accumulator. |
| 40..55 | On Sim, add the second pair's term to its own lane. |
| 63..78, 79..94, 95..110 of the **last** chunk | Compute the two lane-pair sums then their final sum, one add per edge. Reuse dead accumulator entries for intermediates. |
| 103..118 of the last chunk | Write one ordered rank per edge from the registered results for live Keys. |

Store fused terms in `16 × (P/2)` registers with independent per-Key write enables. The second pair reads at `t+40..55` while the next chunk writes at `t+55..70`, always at different Key indices on overlapping edges. Lane `(floor(h/2) mod 4)` is revisited no sooner than 64 edges. The last pre-tree lane accumulator write is at most `t+62`. Launch the tree one edge earlier than in the six-stage schedule, once all sums are readable. Its last result lands at `t+117` and the group retires at `t+119`. No next group uses the adder during the tree. A stall only increases spacing. With no stalls and a ready successor, [group starts](rtl_specs/openbpu4_idx_reduce.md#csa-reduction) are `136 + 32G` edges apart (648 Sim, 1,160 FPGA). Budget **`T_C = 10+32G+128`** for the model, including two edges of slack. The budget includes no concession for native K64 interference. Reprice contention and any change to the arithmetic schedule in both the derivation and the executable model.

## 6. Bounded selection and publication

One single-read, single-write `512 × 64` winner SRAM W stores `{rank:32, id:32}` in logical ID order. Convert a canonicalized finite float with bits `x` to an unsigned ascending rank by complementing all bits for negative values and flipping bit 31 for nonnegative values. Compare larger ranks first. Keep lengths separately so every rank is usable. A read samples the address at `a`, captures at `a+1` and can drive a compacted write at `a+2`. Single-writer arbitration is by exclusive phase. Never require read and write to the same word on one edge.

### MSA block update

Row `r` owns W words `16r..16r+15`. With space, append the incoming historical block. At capacity, stream the retained 15 to find the worst (lowest score, largest ID). Reject an inferior or equal new score. Otherwise stream again, writing survivors forward in order, and append the new, larger ID. Two 15-word scans with two drain edges each and two control/append edges cost at most **36 edges/row**. The diagnostic capacity is one. The raw score triplet lives in registers. The local ID and padding are synthesized during export. The bound `36R < 8 T_M` holds for every supported row count. Since the update has no external stalls, the previous frozen bank is released before the next handoff. No extra block queue is required. An unhidden final update still costs up to `36R`.

### CSA retained merge

Two 256-word regions in a `512 × 32` 1R1W rank SRAM accept new scores and supply a concurrent merge from the other region. Each region tracks its starting ID, valid count and state `free → filling → queued → merging → free`. Close on 256 entries or the last live Key. Merge in order, one region at a time. Refuse a new group if its entire live range cannot be reserved. Only one ordered stream writes W.

1. Concatenate the current W prefix and new ranks with implicit successive IDs. This stream is already in increasing ID order. For `n ≤ 512` append directly. Otherwise find the 512th largest **score rank**, counting duplicates.
2. For eight passes from most to least significant nibble, scan all `n ≤ 768` entries, increment one of 16 ten-bit counters for matching prefixes and walk bins 15 down to 0. With one-based target `k`, skip bins while their count is smaller than `k` and subtract those counts. Extend the prefix with the first covering bin. Clear each bin during the fixed 16-edge walk, including after the covering bin. Initialize bins to zero before the first pass. At the final nibble save the covering count `m` and residual `k`.
3. Stream once more. Keep every greater rank and discard the first `m−k` cutoff equals. This retains the **largest** tied IDs. Compact to W in increasing order. The write index never overtakes the input index. Delaying writes by two edges protects unread W even with no discards. Once reading new ranks there are no more W reads.
4. A full merge costs at most `8(768+2+16)+768+2 = 7,058` edges plus state transitions. Allocate 7,168 edges including these transitions. The fastest full arrival interval is `16 × 648 = 10,368` edges. A short final region can queue behind an earlier merge. Drain both before export. No assumptions about score distribution or sparsity enter correctness.

### Delivery

The [SMEM fabric](../openbpu4/rtl_specs/smem/openbpu4_smem_fabric.md#arbitration) receives one additional full-row client. Read the descriptor or write a complete result row, never both on one edge. Arbitrate work-conservingly after TC and DXA and before LSU. Same-direction full-row requests contend for all 32 bank ports regardless of row (`TC_RD` blocks `IDX_RD`, and an accepted `DXA_WR` blocks `IDX_WR`). Opposite-direction full-row requests run `1R + 1W` concurrently on distinct rows and defer the entire lower-priority row on a same-row conflict (`IDX_RD` yields to `DXA_WR` on the same row; `IDX_WR` grants whenever `DXA_WR` does not grant, including when `DXA_WR` is same-row-blocked by `TC_RD` on a different row, and yields to `TC_RD` only on `IDX_WR`'s own row). `LSU` uses a direction only when no full-row client grants in that direction and applies per-bank same-word deferral against any opposite-direction full-row grant on the same row. A 9-bit row request reads 1,024 bits. A write carries `{row:9, data:1024}`. Each held request transfers on grant, with a non-stalling registered read return or write ACK at `g+1`. Keep at most one outstanding SMEM operation. Accumulate 32 IDs per 128 B row from W, inserting synthesized words at the correct indices. Budget 32 reads, two drain edges, one grant and one ACK per row under immediate grant. Hold the assembled row until accepted.

On the last ACK deliver exactly one non-stalling arrival on the locked slot, in the barrier's same-edge aggregate. No completion FIFO or TX bytes are needed. The final grant alone cannot publish. Clear scan busy and the lock after the ACK edge. The next probe may start on the following edge, subject to [software ownership](supported_instructions.md#ordering). Early visible SMEM bytes have no meaning before publication.

<a id="drain"></a>

## 7. Drain, progress and failure

- `WAIT_MMA` still drains only native records and commits. `WAIT_DXA` still drains only DXA. Neither waits for this producer. `FENCE.ASYNC.SMEM` orders LSU stores, and `FENCE.GMEM` drains and invalidates the calling core's L1D. A scan is joined by its assigned phase. Ordinary RV64 FENCE and cluster AMO serialization include outstanding IDX memory work. Pause leaves the producer running. Each granted IDX write invalidates local LR/SC reservations through the existing registered path. Native SMEM, TMEM and window interlocks are unchanged.
- Keep the [normal close sequence](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#drain-control). Stop new ingress on final `END_WARP`. Finish buffered work. Extend the drain predicate with no probe, decision or held status, no active command, pending tag, held request or reply, SRAM read in flight, reserved group, live IDX dot, reduction, merge, unacknowledged store or arrival lock. Use the array’s combined `empty_o` for teardown. Use `native_empty_o` for native-only assertions in the tensor wrapper and MMA engine. A completed list needs no consumer ACK to close. The router registers a successful drain at `d` and releases the CTA at `d+1`. Capture the [last CTA snapshot](rtl_specs/openbpu4_idx_top.md#storage-and-counters) on that release, including the release itself. Run totals count each enabled event even between CTAs. Clear all local ownership, lengths and masks, even on an unconsumed list. Do not invalidate L2 or reset run totals on CTA change.
- A forward-progress argument requires eventual external responses, return acceptance, finite higher-priority native work, and software that supplies all promised producers. L2 replies never wait on a dot, selector or SMEM grant. Dot results have reserved sinks. The selector can retire without new input. Export has a guaranteed arrival. A parked warp holds none of these resources. There is no guarantee against an infinite higher-priority stream or a program waiting for an unsubmitted job.
- Add `ERR_IDX_DATA = 8` in the **core-fault tier** for detected live numeric errors, recording descriptor physical address `0x0800_ff80`. Check live scales and weights on the [issue decision before cancellation](rtl_specs/openbpu4_idx_issue.md#live-fault-checks) (`would_fire`). Native priority, missing data or missing credit postpones this check. Prefetched replies alone cannot trigger an input fault. Check due live `dot` and `reduction` results [at capture](rtl_specs/openbpu4_idx_reduce.md#live-fault-checks) independently of abort. Resolve faults before enabling transfers and state writes. Latch `{cookie:32, group:16, lane:6, field:3}` (`57` bits) outside local core reset on the first detection edge. Only platform reset or `launch_clear_i` clears the record. Here `lane` is the live Q-vector or CSA-head index `v` (`0..63`) for `Q scale` (`0`), `weight` (`2`) and `dot` (`3`), and the local Key index `t` (`0..15`) for `K scale` (`1`) and `reduction` (`4`). Resolve simultaneous numeric errors by lowest logical `group`, then lowest `lane`, then `field` (`0..4`). Descriptor rejection is a local status. AXI errors keep their original codes and line address. Follow [cluster tier priority](rtl_specs/openbpu4_idx_top.md#fault-priority). Preload wins, then the lowest faulting core with SIMT ahead of IDX within that core, then L2 read, L2 write and timeout. Capture the winning numeric tuple on the detection edge. Cancel internal transfers, publication, retirement and release. Reset core-local ownership, cancel waiters and discard replies. Drain every L2 obligation, including unsent reads and independently accepted AW/W halves through B. Preserve the first error, reject busy restart, discard failed output and require a drained fresh launch with cache invalidation. A timeout cannot manufacture a response.
