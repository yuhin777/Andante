# Supported PTX and simulator interface for the V4 CSA profile

The controls on this page belong to the fixed V4 CSA simulator target. The [multi-workload interface](programming-model.md) specifies descriptor submission, rank publication and native consumption for the proposed SM120 extension.

The [SM120 architecture](rtx5090.md) assigns the current scan to an autonomous indexer and the preceding tile's attention to a persistent CTA. The proposed FlashGPU-Sim interface adds two controls, `idx.submit` and `idx.wave.sync`. Both are simulator operations outside NVIDIA PTX. The indexer generates its own DMA, K64, reduction, Top-512 and publication events. Peer progress and final reports are optional. Software issues no instructions per Key group.

## 1. Execution model

Use the [RTX 5090 publication build](../../tools/flashgpu-sim/rtx5090/README.md#build-the-publication-runtime) with the `sparse-5090` profile. Register the persistent entry, participant count, wave assignments, dispatch settings `(R,d)` and panel count `N` before launch. The kernel receives the same schedule or derives it from the same parameters. Kernel arguments supply the cache epoch, input planes, ID ranges, page tables, KV caches, sink, mapping workspace and output ranges. Account for all device accesses to this metadata.

The launch manifest boolean `peer_feedback` defaults to false. Use `--peer-feedback` when generating the manifest to enable [peer progress and final reports](rtx5090.md#optional-peer-feedback) for all paired scans. By default readers issue independently after admission with no peer reports, holds or final waits. Singletons always bypass feedback. The setting leaves pair assignments, descriptor fields, follower delay and collective wave release unchanged.

Launch a one-dimensional grid with one 384-thread CTA per participating SM. Threads 0–255 perform math and 256–383 handle I/O. Bind `blockIdx.x` to logical ordinal `j` and keep the assignment fixed through drain. Reserve the [CTA allocation](rtx5090.md#per-sm-allocation) and registers for the entire grid before starting any CTA. Reject a launch that cannot guarantee simultaneous residency. The [native attention control](../../experiments/level2-sm120/e04-validation/rtx5090/sparse/attention.cu#L16-L42) launches two CTAs per query with mapped slots. Persistent replay must map the selected IDs and execute both head passes on the same CTA.

Identify a tile by launch, wave generation and `j`. Number waves from one through the consumer drain without wrapping. The [B32 mapping](analysis.md#2-finite-wave-model) assigns 170 ordinals. At ordinal `j`, consume only the tile produced by that ordinal in the immediately preceding wave. Missing work has no descriptor, memory accesses or completion to await.

## 2. Native PTX coverage

Use the [registered attention image](../../experiments/level2-sm120/e04-validation/rtx5090/sparse/verify-images.sh#L7-L20) as the starting point for PTX 9.2, `sm_120a`, 64-bit addressing. The table identifies the required execution paths. Inventory the actual persistent image separately, including its ordinary control flow, integer, floating-point, conversion and memory instructions.

| Path | Required forms and behavior |
| --- | --- |
| Attention tensor operations | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` and `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` use native warp issue, operands and scoreboarding. |
| Fragments and reduction | Preserve `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`, `shfl.sync.bfly.b32`, `atom.shared.max.s32`, packed BF16 and `cvt.rn.satfinite.e4m3x2.f32` conversions, FTZ and approximate math as emitted. Indexer [ordered reduction](rtx5090.md#ordered-reduction) has its own rounding rules. |
| Query staging | Preserve the 16-byte global loads and shared stores on aligned rows. Retain the scalar path on unaligned rows. Both paths publish the same BF16 operands at the math barrier. |
| Panel fill | `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint` with `createpolicy.fractional.L2::evict_first.b64`. Each issuing lane copies 448 B. Count only active transfers. Exercise [proxy ordering and partial masks](../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/bulk-read-lanes.cu#L20-L45). |
| Panel synchronization | `mbarrier.init.shared::cta.b64`, `mbarrier.arrive.expect_tx.shared::cta.b64`, `mbarrier.try_wait.parity.shared::cta.b64` and `fence.proxy.async.shared::cta`. Follow [panel phase and release rules](rtx5090.md#kv-panel-lifetime). |
| CTA coordination | Preserve named `barrier.cta.arrive` and `barrier.cta.sync` participant counts. Check register allocation and spills independently of `setmaxnreg.dec.sync.aligned.u32` and `setmaxnreg.inc.sync.aligned.u32`. |
| Native indexer control | Use [block-scaled MXFP4 K64](../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/mxf4-fragments.cu#L16-L26) for native comparisons. Check both intermediate and final FP32 bits. The [functional patch](../../tools/flashgpu-sim/rtx5090/patches/artifact-mma-mxf4-k64.patch#L196-L212) uses double intermediates. Native bit equivalence needs separate evidence. |

## 3. Simulator controls

| Form | Issuer and operands | Result |
| --- | --- | --- |
| `idx.submit status, [desc]` | One elected I/O lane, thread 256. `desc` is a u32 byte offset in this CTA's shared memory. | Write u32 `0` to the issuing lane on acceptance or `1` on rejection or abort before acceptance. |
| `idx.wave.sync status, generation` | All 384 threads, once per wave at a converged site with the same u64 generation. | Write u32 `0` to every thread on successful grid release or `1` after failed-wave quiescence. |

Publish descriptor writes with a CTA barrier. Validate the shared offset before reading any descriptor byte. Keep the descriptor immutable until the submit result is available. Snapshot once and charge the 128 B read to the CTA shared port. A scheduled singleton validates locally. For a pair, [validate both descriptors](rtx5090.md#tile-ownership) and accept both on the same edge or neither.

While busy or awaiting the paired descriptor, park the issuing warp and keep the destination register pending. Other CTAs and accepted work continue. A retry of the same dynamic instruction cannot enqueue twice. Resolve submission only when no descriptor reads remain outstanding. A decision at edge `e` permits status use and scratch reuse from `e+1`.

A zero submit result confirms admission while the scan runs asynchronously. Store the result at the designated scratch offset, overwriting the first released descriptor word. Synchronize the CTA before testing it. A successful mixed submission commits the preceding consumer at the acceptance edge. A consumer-only CTA receives this commitment at the successful release opening its wave. Idle CTAs skip directly to wave sync.

### Loader binding

Compile the simulator kernel with volatile inline PTX markers and a compiler memory clobber. Use `mov.u32 status, desc` for submission and `cvt.u32.u64 status, generation` for sync. Supply the scratch offset and initial generation as runtime parameters. Keep the operands live. Only the simulator may launch this entry. Require a launch manifest binding each marker to the PTX and cubin hashes, entry, original PTX byte offset, operation, predicate and typed operands. Reject missing, mismatched or ambiguous sites before issuing the kernel.

Promote only registered sites during decode, before folding or reordering. Preserve register dependencies and ordering across each site. Execute and charge the control once in place of its marker. Check the assembled image for both attention passes, the persistent loop and the status-dependent paths. Constant folding of a marker can remove live work. Reject resource and timing results if the compiler eliminated a required path. Use the original images for resource accounting and [native issue verification](../../tools/flashgpu-sim/rtx5090/patches/artifact-k64-native-issue.patch#L81-L90).

PTX overrides and reordering disable that guide. The [tensor mapper](../../tools/flashgpu-sim/rtx5090/patches/artifact-typed-tensor-handoff.patch#L57-L75) rejects a function with unanchored MMA instructions, including K16. Report uncovered issue gaps as unknown and identify the timing model used. Run the native control through its original launcher.

## 4. Submission descriptor

The descriptor starts at the [scratch offset](rtx5090.md#per-sm-allocation) for `N`. Fields are little-endian unsigned integers. Addresses are global byte addresses. Each list below gives fields in increasing offset order.

| Byte offsets | Type | Fields |
| --- | --- | --- |
| 0, 8, 16, 24 | u64 | Wave generation, request ID, layer ID, immutable cache epoch |
| 32, 40, 48, 56 | u64 | Key group-zero base, index Q base, Q scale base, head weight base |
| 64, 72, 80 | u64 | ID output base, output row stride in bytes, first absolute query position |
| 88, 92 | u32 | Scheduled pair ID, peer logical ordinal |
| 96, 100, 104, 108 | u32 | Prepared compressed count `C`, valid rows, `R`, active slots `d` |
| 112, 116 | u32 | Follower start delay in frames, role |
| 120 | u64 | Reserved, write zero and reject nonzero |

Encode singleton, leader and follower as `0`, `1` and `2`, respectively. Only a singleton uses peer `0xffffffff`. In B32 the pair ID is the global pair index `i`, including a final singleton. The lower ordinal leads. The follower may select 0 or 32 frames of delay. Other roles require zero. Use the [input layouts](rtx5090.md#input-layout) and [legal settings](rtx5090.md#dispatch-parameters). Reject a wrong scratch offset, invalid encoding, range overflow or disagreement with the scheduled assignment before indexer memory issue. An explicitly scheduled zero-row scan still submits. An omitted scan never submits.

## 5. Ordering and failure

Wave sync parks each arriving warp. Count one CTA report per ordinal after every local thread arrives, the scan publishes fenced IDs and the preceding consumer's stores complete. Only paired scans with `peer_feedback` enabled also require peer final before reporting. Omit prerequisites for absent work. Keep DMA, control traffic and independent warps progressing. Release only after every scheduled ordinal reports. Hold the sync destination registers pending until the collective resolves. A successful release at `e` makes status and the next wave's accesses eligible at `e+1` with device-scope acquire of the released stores.

Use coherent loads for IDs, counts and mapped slots written during the launch. Restrict `ld.global.nc` to immutable inputs under the [PTX memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/#scope-and-applicability). Order mapped-slot stores before other warps read them. Retain the preceding tile's metadata separately when reusing descriptor storage.

Failure wins over same-edge admission, publication and release. Resolve pending and later submissions with failure without waiting for a paired descriptor, an optional peer final or the grid. Preserve earlier admissions even if the status has yet to reach other warps. Finish all admitted consumers and discard their outputs. Apply the [wave abort protocol](rtx5090.md#wave-completion). Count already parked CTAs once toward quiescence after local drain. Every CTA still executes wave sync. A failure result is usable one edge after collective quiescence.

A wrong lane or mask, duplicate control, unexpected or missing submit, or wrong sync generation is a malformed launch. A generation mismatch inside the descriptor follows the submission rejection path. Check for omissions when the submitting warp reaches sync. Fail through the runtime on malformed participation, premature exit or a native trap. Break stranded waits and require confirmed quiescence before reuse.

## 6. Kernel and validation

The following pseudocode uses a CTA-uniform schedule. `consume` counts and maps IDs, runs both head passes and stores output and log-sum-exp.

```text
initialize panel barriers once
for each generation including drain
    admit = 0
    if scan assigned
        build descriptor at scratch
        CTA barrier
        if threadIdx.x == 256
            status = idx.submit [scratch]
            store status to shared word at scratch
        CTA barrier
        admit = load shared word at scratch
    if previous tile exists and admit == 0
        consume previous tile
    status = idx.wave.sync generation
    if status != 0
        exit with failed launch
```

- Check one singleton and one pair with reversed submission order, prolonged busy, a replayed instruction and a false singleton. Require one scan per accepted descriptor and no rejected-pair traffic. Test a missing submit, a divergent sync and a stale marker manifest.
- At eight rows, wave 25 issues 16 submissions and runs 170 consumers. Drain issues none and runs 16 consumers. Both need 170 CTA reports. Check 4,096 submissions and 4,420 reports over the full B32 launch.
- Inject a fault before, at and after acceptance, during a panel fill and at final release. Check that no failed generation feeds a consumer and no armed transfer is stranded.
- Record decoded, functionally checked, timed and hardware-validated forms separately. Reject silent substitutions. Check [numerics and service](rtx5090.md#acceptance-criteria) and the [full operator boundaries](../../experiments/level2-sm120/e05-operator/README.md) on a common model revision. Charge submission, waits, control traffic and drain once.
