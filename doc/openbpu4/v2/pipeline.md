# Attention pipeline and ownership

[Workload contract](workload-contract.md) · [Tensor and Vector execution](execution.md) · [Directed tests](../../../test/openbpu4_v2/README.md)

## Scope and design budget

Use the same pipeline and attention profile for Native and Andante. Only the Folded producer differs. The generic profile keeps the eight-warp execution resources. Use 2,000 ps for exploration. Deduct launch, setup, uncertainty and distribution costs before assigning a combinational budget. Screen both directions of a boundary including minimum delay, electrical limits and the range of the timing tables. Treat a shorter measured simulation time, a shorter logic path and a lower elapsed hardware time as separate claims.

## Design references

The comparison uses the [pinned Vortex RTL](https://github.com/vortexgpgpu/vortex/tree/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl) from the [integration](../../../integration/vortex/README.md). The source locations below are relative to that tree. Only the existing [standalone FP preparation](../../../integration/openbpu4/baseline/prepare-fpu.sh) supplies Vortex code to this core.

| Reference | Dependency and capacity | Choice for OpenBPU4 |
| --- | --- | --- |
| `core/VX_scheduler.sv` 423–516, `VX_fetch.sv` 57–124 | Select unstalled warps with instruction space. Register scheduling before fetch. Track the selected warp and the request context until return | Keep the tag and PC check. The one-port synchronous IRAM has deterministic return latency. Sequential fetch can get ahead of a single running warp without independent cache miss entries |
| `core/VX_issue_slice.sv` 41–100 and `VX_ibuffer.sv` 40–92 | Per-warp elastic storage, optional sequencing, scoreboard, operands and dispatch | Use a return tag and one instruction slot. A dropped fetch has no ownership and can be repeated. A denied external offer does have ownership |
| `core/VX_scoreboard.sv` 129–232 and arbitration below it | Stage acceptance reserves a destination. Final packet writeback releases it. Registered readiness must also see the incoming reservation and congestion | Retain the existing FP transaction tags, Window busy sets, LSU blocking and per-warp command ownership. Variable completion latency makes an instruction-distance schedule unsafe |
| `core/VX_operands.sv` 55–102 and `VX_opc_unit.sv` 102–212, 284 onward | Collect by warp, replay bank conflicts, tag registered RAM returns and buffer complete packets | Keep asynchronous multi-read X and F files for now. Each lane needs two integer or up to three FP operands. A single-read SRAM substitution would require collection cycles, conflict replay and more state |
| `core/VX_dispatcher.sv` 39–60, `VX_execute.sv` and `VX_alu_unit.sv` 47–119 | Route by execution type, hold work until that unit fires and gather PE results | Qualify each execution class independently. Keep the FP request register. Use shifts and adds for the selected integer products |
| `core/VX_commit.sv` 40–131 | Buffered arbitration per issue slice and one-hot warp bookkeeping on final packets. The downstream interface always accepts | Keep independent X and F grants. A returning Window, FP result or load can be backpressured. Retain its destination, data and flags until acceptance |
| `core/VX_lsu_slice.sv` 181–216 and `VX_lsu_scheduler.sv` 94–180 | Fence drain, store completion, response arbitration and tagged client selection | Use the existing two apertures, vector validation and explicit publication. Retain the custom fences that order asynchronous stores |
| `libs/VX_elastic_buffer.sv`, `VX_skid_buffer.sv` and `VX_stream_buffer.sv` | Zero depth is transparent. A single pipe can propagate ready. A spill slot permits registered backpressure | Use a holding register only where there is outstanding ownership. Add a second slot only when a nonretryable extra beat can arrive after stopping the source |
| `libs/VX_reset_relay.sv` and `VX_fanout_buffer.sv` | Registered reset distribution changes response latency. A combinational replica preserves the detecting edge | Suppress visible effects at their destinations on the fault edge. Keep synchronous clearing separate. Charge replicated drivers and retime only after proving the cancellation contract |

## Fetch, issue and commit

The [SIMT core](../../../rtl/openbpu4/baseline/openbpu4_simt_core.sv) owns the architectural PC, active mask and transaction state. In free service, fetch, return and execute can work on three different instructions in one cycle.

| Edge | New owner | Rejection and recovery |
| --- | --- | --- |
| F | Round-robin choice and speculative 13-bit word address. Schedule from active, pending, wait and LSU state. If there is no eligible warp, the SMEM owner can get a speculative read | Ignore data from a request whose tag was invalidated. No resource is reserved by the read |
| R | One synchronous return with saved warp and word index. Capture the selected instruction into X | A held X discards the younger return and restores next selection priority. The younger PC has not advanced |
| X | Compare the tag with the committed PC. Check the full PC, ownership, operands and destination. Read RF, execute a local operation or offer one instruction to its destination | A redirect discards mismatched words. A misaligned or out-of-aperture architectural PC still faults. Younger tags never authorize a transfer. Advance architectural state only on acceptance |
| Completion | A delayed result owns its warp, destination and mask through actual writeback. One X and one F write can coexist | The first normal read of a released register is the next edge. There is no combinational writeback bypass |

The prediction can step over the current X and R tags for the chosen warp. Both must match in order. This lets a sequential single-warp integer stream issue on consecutive edges. The prediction never uses the current IRAM word, live FP readiness or a writeback winner. For shared FP service, if the selected successor is already returning for the same warp, repeat that successor once. A denied instruction then has an immediate retry. A successful intervening integer issue makes the duplicate stale. Most shared FP units use two batches, division uses eight. If repeated denial breaks the sequential tag match, a waiting instruction falls back to fetching the current PC until its admission turn. A blocked warp cannot issue on the edge its load returns. A paused SIMT holds its slot, while a previously presented command can drain through that pause.

Memory address faults and port readiness qualify memory issue only. Preserve the first failing lane, the full fault address, alignment checks and the mixed-aperture rule. The masked-off case needs no transfer. The generic atomic path still drains ordinary requests before exclusive access. The paired profile rejects atomics and standard FENCE. Keep both custom fences.

Round-robin fetch cannot by itself guarantee access to a port with intermittent capacity. A denied ordinary load or store keeps its PC. Record one bit per warp at the target aperture only after operand, mask, address and instruction validation. Include denials due to an older reservation. While any bit is set, reserve the next issue for the first set bit strictly after the port's last accepted warp, wrapping once. The existing destination register retains that index until a new issue. An empty port starts ready, so its uninitialized destination never selects a first owner. Prefer the current PC on a waiter retry. Live aperture readiness does not select an instruction address.

The waiting instruction has not transferred data or allocated a drain credit. It cannot acquire a new dependency while it owns its warp's PC. Pause preserves the reservations and lets accepted traffic drain. Clear a waiter on issue or reset. A new contender can get ahead in cyclic order, but each successful grant to another warp strictly shortens the distance to an existing waiter. This bounds interference in grants assuming eventual service, eventual unpause and recurring fetch opportunities. No wall-clock bound follows under arbitrary backpressure.

The FP scoreboard reserves on start and clears only on result acceptance. Reuse starts on the following edge. A write to x0 can still own FP flags. END and FP control operations observe all pending effects. An X writer losing the port holds X and receives retry priority. The generic nonretryable AMO and reserved MUL beat retain priority. No acceptance, speculative data or denied response may create a second architectural result.

## Asynchronous commands

1. A stalled offer retains the full request and warp. At Router acceptance allocate the pending command and its return credit together. Keep one pending operation per warp.
2. The [Router](../../../rtl/openbpu4/baseline/openbpu4_cmd_router.sv) stores one compact Window or Vector query. It holds immutable fields and static validation. The original full request stays in its source slot. Rotate away from a blocked query. Hold an eligible arbitration loser until it can compete again. Recheck hazard, validity, descriptor and capacity at grant. An intervening MMA must be visible to a retry.
3. Resolve ordinary contenders and the priority of the single possible query winner in parallel. A ready winning query overrides the ordinary grant. The two candidate sets are disjoint. Only actual wins move the main cursor. Malformed requests can consume a response opportunity but cannot write an engine.
4. Preselect the earliest TMA Issue in ordinary round-robin order, including potential rejects. A successful Issue requires FIFO capacity, so every earlier Issue would have competed. A later rejection under backpressure cannot use that payload. Only a checked, line-aligned offset can reach the address adder. Retain all high coordinate rejection checks.
5. Park and response may complete in either order. A synchronous nonzero destination competes for X from the edge after the last required token. Retain the status, destination and wake through denial. Clear ownership on grant. A no-write response can retire on the last token itself. An asynchronous Window still owns its register in the independent Window scoreboard until actual writeback.
6. Prepare the speculative reply and drain kind at each fixed warp port before late arbitration. The shared source and barrier checks are meaningful only for the actual grant. A held response overrides speculative data. Only a hit may deliver or capture a new answer, and only a hit may arm a new drain. Invalid ports can toggle. Compare every valid decision with the grant-dependent reference in simulation.

## Cancellation and drain

The [SMEM fabric](../../../rtl/openbpu4/baseline/openbpu4_smem_fabric.sv) steers rows from producer intent. Only the local qualified grant owns a transaction. A TC or Vector read admitted on g uses the selected return on g+1. Folded descriptor fetch keeps its standalone cancellation semantics. Suppress accepted reads, writes and physical bank enables on reset or abort. Clear held responses, replay and pending ACKs before a new launch. No change to the Folded scoring datapath, ordered writer join or memory service follows from this split.

Program exit may inspect barrier state without an incoming request only when SIMT is idle. A pending or held command precludes that condition. The core asserts the ownership implication and equivalence with full idle. Keep live barrier requests in engine status and CTA drain. The cluster still checks both cores, memory and preload drain, Folded completion, target count, timeout and error priority. Preserve the detecting edge for peer cancellation. No false path or multicycle exception implements this separation.

## Evaluation

Use [the workload audit](workload-contract.md) before changing decode, storage or software. Exercise consecutive issue, redirects, held commands, intermittent FP capacity, simultaneous wake and response, arbitration denial, malformed younger requests, descriptor replacement, same-row conflicts, abort and restart. Check conservation at acceptance, retirement and ACK. Compare Main and the full finite pair separately. Use [fixed absolute service](../../../experiments/level3-rtl/e12-kernel-performance/v2/absolute-service.md) for every clock scenario. A change to the selected clock requires a new replay at that period.
