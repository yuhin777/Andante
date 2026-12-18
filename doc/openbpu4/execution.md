# V2 core execution

[Architecture](README.md) · [ISA](isa.md) · [Kernel ordering](csa.md)

All edges below are rising edges. A grant accepts a request. Hold valid, payload and ownership stable through denial. Reserve space for every nonstallable response before grant. An acknowledgement (ACK) settles the associated write. A released resource first becomes available on the **following** edge unless a specific V1 interface permits bypass.

## Admission and ownership

Extend the [command router](rtl_specs/top/openbpu4_cmd_router.md) with a native vector class. Check masks, full descriptors and enabled features before allocating state. Capture the warp ID, destination, inputs and a response credit together. Register the immutable Window or Vector query fields. Recheck live eligibility and use one admission order for conflicting requests. See the [pipeline contract](pipeline.md) for the exact ownership edges. A blocked offer holds no partial set of resources needed by its predecessor.

The [MMA engine](rtl_specs/tensor_core/openbpu4_tc_mma_engine.md) retains four ordered records. Admission makes D logically valid for a dependent MMA, with the pending writer interlock still active. Preserve the [commit tracker](rtl_specs/tensor_core/openbpu4_tc_commit_tracker.md). A commit covers only the issuer's older unfinished, uncommitted records. Subtract completions on the snapshot edge and exclude new admissions on that edge. Deliver an empty snapshot one edge later. A nonempty snapshot delivers one arrival on the edge after its last completion. Commit admission alone cannot release operands.

The vector unit serializes with `READ`, `LD16` and `ST16` on the [window port](rtl_specs/tmem/openbpu4_tmem_window.md). Keep at most one vector command live. Park its warp and let other warps issue. Save its response until accepted and retire once after both response and wake, in either order. Independent SIMT floating-point results can still retire into a parked warp. Serialize same-warp CSR observations and termination against scalar and vector flag writes.

Reserve TMEM source and destination intervals before the first access. Include future reads of every admitted MMA, including A, old C and MXFP4 scales. Check in **both** directions on subsequent admissions.

| Existing access | Conflicting access | Release condition |
| --- | --- | --- |
| MMA source | Younger writer | Last overlapping source capture, including any deferred read |
| MMA D | Younger read or write | Last relevant D ACK |
| Vector input or output | Overlapping writer, or reader of vector output | Last vector ACK and publication |
| Window transfer | Conflicting vector or MMA | Window completion including any final store ACK |

Allow shared readers and disjoint regions in one group. In particular, a correction of columns 384–447 can run beside rotary accumulation in 448–511. Do not lock all 512 columns. Reserve the entire PACK destination, including the half it can invalidate. Merge simultaneous disjoint validity updates from MMA, ST16 and vector publication. Prohibit conflicting sets and clears on one edge. Check the post-publication validity of a blocked operand when it becomes eligible.

## B operand supply

Use the existing [SMEM fabric](rtl_specs/smem/openbpu4_smem_fabric.md). Traverse admitted records using a separate cursor for record, generation, stripe, row and subblock. Start reads only after admission. Block record reuse with outstanding tagged returns and recheck generation on capture. Keep older A and C progress independent of speculative work on younger admitted records. Direct records suppress the legacy contiguous B requests.

1. **Fetch.** Reserve a free 512 B buffer. Advance one row selection at most per SMEM grant. Tag raw B separately from A and contiguous B, for example with the low tag bit qualified by `is_b`. Match the response at grant + 1 to its saved coordinates. Route a raw return only to the collector. Suppress legacy B sent and received updates, direct B writes and the same-edge bypass. Include footer requests and held row data in ownership.
2. **Fill.** One buffer fills while the other drains. Track received rows, outstanding conversions and the four copied slices per buffer. The K32 buffer has 32 rows of four 4 B groups. For BF16 reinterpret the same bits as 16 × 16 halfwords. Convert or copy eight halfwords per step. Complete all selected elements before drain.
3. **Drain.** Select four logical B columns and copy 128 B into the matching one of the two existing B slots per edge at most. For K32 take one 4 B group across all rows and transpose the bytes into four 32 B columns. Track command and slice ownership separately from the fill cursor. The slot must be free before capture and becomes usable on the next edge. Hold each slot through its last accepted dot beat. Release the stripe buffer after its fourth accepted copy, even if the slots are still active.

| Layout | Stripe contents | SMEM selections per stripe, excluding footer |
| --- | --- | --- |
| 1 or 2, QK | 16 token columns × 16 components, one stripe | 16 rows. Hold a 16 B E4M3 row or a 32 B BF16 row for two steps. Layout 1 also reads one shared footer line |
| 3, comparison | 16 tokens × 16 features, two stripes | 16 rows of 16 unscaled E4M3 bytes per stripe |
| 4, rotary PV | 16 tokens × 16 features, two stripes | 16 rows with two separate 16 B selections each |
| 5, ordinary PV | 32 tokens × 16 features, two stripes | 32 rows of 16 E4M3 bytes per stripe |

The two stripes in PV cover the low and high 16 feature columns of a single N32 command. Each stripe feeds four consecutive slices. First use registered slot data. Never clear a newly assigned slot on an older last-use edge. A transition to a different B source must drain or distinguish every pending tag and preserve command order.

Budget 1,024 B for the two stripe buffers, four 128 B allocations for line capture, footer, staging and control, and 128 B for tags, masks and cursors. Together with the vector storage below, the design reserves 3,456 B of new state per core. This budget excludes arithmetic pipeline registers. Account for the dot leaves, vector logic, selectors and interconnect separately.

## Dot issue and retirement

Decode formats 0/1, 2 and 3 explicitly. At each accepted beat send two packed 256-bit A rows, one broadcast 256-bit B column and two C words to one family. For K32 use two [low-only leaves](../../openbpu4/rtl/allegro/dot/blackwell_f4f6f8_dot.sv). Decode 32 bytes per operand using `low_decode(raw,3,0)`, share B decode and set both decoded scale adjustments to `{nan=0,e=0}`. Keep wide decoded requests local. Both positions fire together.

With `ENABLE_DIRECT`, capture SMEM A and contiguous B on grant + 1. Use each line no earlier than grant + 2, after the corresponding received flags and data have been stored. Retain completed slots through stalls. This may delay a cold first beat. Adjacent ready beats can still issue on consecutive edges. Raw B follows the collector protocol above. No return may bypass initial credit reservation.

Use a single tagged native return path. K16 and native K64 return five clocks after acceptance. K32 returns after six. A K32 accepted at e followed by a short beat at e+1 would put **both returns at e+6**. Inhibit short acceptance and its outgoing request valid on that next edge. Hold the pending short beat, cursor and operands. One idle edge satisfies the guard. Consecutive K32 and short-to-long transitions need no bubble. In Andante at `DOT_P=2`, a [scan reservation](folded/proposal.md#what-changes-at-the-core-boundary) also blocks native K64 acceptance. The MMA engine holds the beat without advancing its cursor or reserving a new credit. K16 and K32 remain eligible under the usual issue rules. Only accepted native beats create tagged D returns.

Reserve one of two D FIFO credits on the first beat of each four-column slice. Require one-hot native returns. Include the last result in the assembled slice on the capture edge and never stall a reserved return. Retry only ungranted banks. Restore the credit on the final write grant, independently of ACK tracking.

| Earliest event for a final beat at e under free service | K16 or K64 | K32 |
| --- | --- | --- |
| Capture final D slice in FIFO | e+5 | e+6 |
| Grant last write | e+6 | e+7 |
| Receive last ACK and signal engine completion | e+9 | e+10 |
| Retire head and deliver a covering commit if ready | e+10 | e+11 |
| Reuse record | e+11 | e+12 |

Delayed grants or older records can postpone these edges. Preserve all six stages of K32 valid and tag state in native drain. An unrelated Indexer result cannot complete a native operation.

## Vector and memory timing

Share the existing full-line SMEM read path between TC and vector traffic. Use a registered selector with round-robin service on contending eligible requests. Save the owner, line offset and tag at grant g and deliver the g+1 response only to that owner. Preserve same-row write exclusion, LSU replay and outstanding-response drain. Charge four aligned lines per MULMAX and one per coefficient-reading PACK or UPDATE. Extract the selected mailbox within its line. No extra SRAM port is assumed.

The vector unit borrows the [TMEM fabric](rtl_specs/tmem/openbpu4_tmem_fabric.md) window client. For lane r, group G and column c select `bank=8*(bit2(c) XOR bit0(G))+r` and `word=64*G+floor(c/8)`. A block of four aligned columns uses eight 16 B bank words. Preserve TC priority and same-word read deferral. Record partial grants per bank and tag each return with its block ordinal. Prevent starvation by bounding competing work in software and test progress under fair memory service.

- Reserve two 128 B input blocks, sixteen columns of eight FP32 rounded priors (512 B), four 128 B write blocks and 96 B of alpha and sigma storage. Budget another 160 B for control and 256 B for transient data, flags and tags. Count this 1,792 B vector allocation separately from the two operand buffers and their staging and metadata.
- For a read granted on g, capture the TMEM response on g+2 and use the registered data from g+3 under free service. Require every relevant bank before consuming that block. For UPDATE run four chunks. In each chunk launch sixteen eight-lane multiplies followed by sixteen eight-lane FMAs. Wait for each matching rounded prior and PV word. With a 12-clock arithmetic pipeline and staggered prior and PV reads, target multiplies from g+3 through g+18 and FMAs from g+19 through g+34 under free service. Stall on a late operand or result. Never spill the rounded prior to TMEM. Scale-only mode skips the FMA. Reuse local storage for partial maxima in MULMAX.
- Reserve an output block before launching its first result. Stall new launches before exhausting space. Once launched, arithmetic and memory returns have reserved destinations. Free a write data block after its final grant and track ACKs independently of that storage. With a final grant on g and ACK on g+3, dependent access is legal at g+4 at the earliest. MULMAX needs 17 distinct block ordinals including the maximum. Use five bits of the six-bit window tag, with the lane implied by bank. Publish only after **all** writes settle.

In the production Tensor, TMEM has fixed three-edge write service and always accepts the returning response. Scalar Window and Vector never overlap. The final block advances when every bank has granted. Delay that event by three edges to identify the last ACK, including split grants. No earlier grant can return later. Use the raw delayed pulse only inside the synchronously cleared validity map. Qualify external completion with reset and CTA state. On the detection edge a previously committed physical write can still finish. Reset discards publication and pending responses. A clean launch must never observe an old valid bit or wake.

A variable-latency or backpressured fabric requires the tagged tracker. The standalone Vector uses that tracker by default. Simulation checks both the per-bank return times and tags in Tensor and the equality of both completion predicates inside the fixed unit.

## Quiescence and recovery

Retain the core-wide LSU store drain on `FENCE.ASYNC.SMEM` and order those stores before vector and direct reads. This fence cannot complete TMA transfers. Software keeps source rows, footers and mailboxes immutable until their last user completes. Neither an intermediate fence nor `WAIT_MMA` waits for retained sigma slots to empty. Such a wait between PACK and UPDATE could prevent the only operation able to consume the slot.

Keep retained sigma live across unrelated windows, commits and work on the other slot. Require the owner to consume its slots before `END_WARP`. A stranded slot at owner exit raises `ERR_ILLEGAL_INSTR` at the offending PC. On final exit drain held offers, captured responses, dot tags, D credits, vector writes, waits, TMA, commits and any enabled Indexer work before CTA clear. Invalidate ownership, phase, slot and validity state on clear or reset. Prevent returns from a previous launch publishing into a new one.

Follow the [cluster first-fault protocol](rtl_specs/top/openbpu4_cluster_top.md) on abort. For a fatal software rejection with a peer waiting, branch to a deliberately illegal instruction. On fault edge e suppress new commitments and publication. On e+1 reset local engines, tags, vector state and parked waits. Do not wait for discarded internal replies or synthesize missing arrivals. Keep L2 and external paths alive to drain every accepted transaction, including partial write handshakes. All output of the failed launch is unusable.
