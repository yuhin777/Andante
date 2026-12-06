# SM120 submission and supported PTX

Andante extends the simulator's global address space with a command interface. The executable PTX uses standard loads, stores, synchronization and tensor instructions. There is no custom opcode encoding. The addresses below have device semantics only in the [Andante runtime](../../model/andante-sm120/). Never execute the doorbell or release path on a physical GPU. Native modes use ordinary allocations.

## Command sequence

The [ABI](../../model/andante-sm120/mailbox.h) defines the layout. The [CUDA helpers](../../experiments/level2-sm120/e05-operator/csa-pipeline/csa_abi.h) implement the following operations. The caller must keep the descriptor and input ranges immutable until completion, supply disjoint output and completion records, and initialize completion to a generation other than the one awaited.

| Producer or reader operation | PTX form | Model observation |
|---|---|---|
| Fill a 96-byte v2 record | `st.global.cg.u32`, `st.global.cg.u64` | One owning thread writes all fields, including mode, base ID, reader count and tag. |
| Order descriptor stores | `membar.gl` | The warp waits for outstanding stores before ringing the doorbell. Other contributing warps would require a separate handoff. |
| Submit a descriptor address | `st.global.cg.u64` to `0x60008000 + 8 * slot` | The LSU and interconnect carry the store through the configured ROP path. L2 accepts the whole sector only when all addressed queues have space. |
| Poll an aligned completion | `ld.global.cg.u64` | A matching high 32-bit generation makes the low 32-bit valid count usable. Ignore prior generations. |
| Read winner IDs | `ld.global.cg.u32` or aligned vector loads | Only the first valid-count entries are meaningful for a final result. A mapper can copy them to independently owned physical slots. |
| Finish CTA reads | `bar.sync` via `__syncthreads()` | All participating threads must finish their ID loads before the elected reader releases the tag. Each independent CTA reader owes its own release. |
| Release a tag | `st.global.cg.u32` of the generation to `0x60010000 + 64 * domain + 16 * pair + 4 * tag` | A matching publication loses one reader. The last reader releases output storage. |

The simulator models this ordering with explicit store acknowledgments and publication to its functional memory. Cache operators alone are not a general CUDA release/acquire protocol. A physical implementation would need coherent device-scope notification semantics. The software trace registers starting at `0x60020000` are diagnostic. Writes to those registers still consume modeled instructions and requests.

## Mapping and refilling in one CTA

The [fused mapper](b.md#refilling-from-the-mapper) uses the existing
doorbells. After the final ID read barrier, lane zero stores the release
and executes `membar.gl`. All threads execute `bar.sync 0` before incoming
descriptor writers diverge. Each writer then performs the normal descriptor
stores, device fence and ring store. This CTA barrier protects only its
assigned pairs. A later attention kernel in the same stream observes all
mapped slots. Neither barrier grants access to another CTA's descriptor.

## Capacity, identity and progress

Each warp store has a single writer per addressed doorbell. A full command FIFO leaves the sector payload staged and the acknowledgment pending. The request retries through the ready ROP queue without consuming a second payload. Independent older memory traffic can drain. Between accepted submissions to the same slot, software must maintain the intended ordering. The endpoint removes the oldest accepted pointer when that executor becomes idle. A row that retires in a domain tick can be replaced on the next core tick.

The four slots of domain `slot / 4` map to pairs `(slot % 4) / 2`. Each pair has two tags by default. With four tags the same release address field selects 0 through 3, at four-byte offsets within the pair’s 16-byte range. Bits 7–0 of `slot_tag` select a tag, bits 15–8 identify the row within the group, and bits 31–16 identify the group. Admission locks the tag even for a zero-reader command. When every ID or tuple store has acknowledged, the model issues a separate completion write. Its acknowledgment publishes the count and generation. A zero-reader tag then releases automatically. Early, excess or stale releases fail the run. A slot executor can move on while a previously published tag still has readers. A subsequent command for that tag waits until release.

Software must keep a path to release work runnable. In particular a producer must not fill the FIFO while waiting readers are queued behind it in the same stream. The packed schedule submits a bounded group, maps its results, submits the next group and lets the endpoint work independently of the attention CTAs. Merge commands may consume only completed, immutable shards with disjoint logical ranges. Count records do not wait on behalf of the submitter.

## Formats and compatibility

For CSA the software path uses block-scaled MXFP4 `mma.sync` with shape `m16n8k64` and FP32 accumulation. The pinned sparse MLA path uses BF16 `m16n8k16` for QK, FP8-weighted PV, and BF16 output. These use the base model's tensor paths. The endpoint performs its own D128 arithmetic and exact selection outside the SM. Supported mode values, scratch sizes and configurable resource limits are in the [model guide](../../model/andante-sm120/README.md).

The 80-byte v1 mailbox at `0x60000000` retains kernel-boundary sampling for `andante_b_submit` and `andante_b_enqueue`. V2 allows work from a running kernel. Neither kernel naming convention is required to issue a v2 command. Avoid mixing legacy and live submission in a run.

## Matched CSA runtime extensions

The optional `rtx5090-csa` and `andante-sm120-csa` targets apply the same
[compatibility series](../../model/andante-sm120/compat/) on top of the
publication source. Only the latter installs the endpoint. The original
build targets retain their original series. Pin both the source and the
ordered patch digests for a paired comparison.

The series imports the SM120 compatibility patches from Andante revision
`14cf903e6354e74d28cae31022ebff649bbb0de2` and adds a shared-load fix.
It covers the ragged indexer's reduction, barrier, shuffle, shift amount,
ReLU, shared atomic, FP32 FMA and block-scale operand forms. The schedule
guide also recognizes the MXF4NVF4 spelling of K64 MMA. These patches
affect simulated instructions and scheduling, so a run with only one
side patched cannot establish speedup.

A register-relative `ld.shared` using an explicit 32-bit address adds
its byte displacement modulo 2^32. For example, the reverse histogram
read at base `0xffffffe0` with displacement 1020 reads byte 988.
Keeping the carry selects a different address and can corrupt the rank
cutoff even when all dot products and histogram votes are correct.
Generic pointers, 64-bit registers, immediate and PTXPlus operands do
not use the narrowing path.

The extended launch entry point uses the ordinary stream queue.
It rejects nontrivial cluster dimensions. It does not model programmatic
dependent launch overlap or provide a cooperative residency guarantee.
The [ragged adapter](../../experiments/level2-sm120/e05-operator/csa-pipeline/shipping.cu)
rejects a fused cooperative scan in simulation. For an unfused scan it
checks the fallback and overflow counters before every exact launch,
so only an empty exact path is eligible. This extra host read can
synchronize the stream. Preserve it as a simulation qualification and
report the launch-policy difference when calibrating against hardware.

The cooperative guard in the scan image also contains a `trap`.
The optional runtime predecodes it as an untyped instruction with no
destination. Reaching the trap still fails execution. Decoding a branch
that contains it grants no support for executing a grid barrier.

### Grid-constant device arguments

The optional CSA runtimes keep parameter bytes in each call frame by
value. Parallel workers serialize the callee's initial reconvergence
analysis. `cvta.param.u64` maps kernel parameters into a reserved 64 KiB
window below the generic local range. The window distinguishes a forwarded
pointer from a static global at the same byte offset. It does not enlarge
the kernel argument limit. The reverse conversion removes the tag.
Generic loads through this pointer use the kernel's parameter memory and
constant-read path. Embedded tensor maps use the same translation before
descriptor validation. Untagged descriptors retain their original lookup.

This path covers read-only kernel parameter pointers and homogeneous
address spaces within a warp. It does not extend generic stores or change
the stack-relative handling of local call arguments. Use the
[threshold and score probes](../../experiments/level2-sm120/e04-validation/csa/)
to test argument forwarding and embedded descriptors separately.

### Warp votes in the optional CSA runtimes

For a dynamic vote, snapshot the source predicates and member masks within
the issued warp before writing any destination. Each participating lane
uses its own mask intersected with the participating active lanes. Ballot
retains lane bit positions. Any, all and uniform votes write the predicate
register with the simulator's inverted zero flag. Decode a destination
dependency for the vote. Concurrent warp workers share no pending ballot
or list of lane pointers. The probe covers full and disjoint half-warp
ballots at one converged instruction. This implementation does not add
rendezvous across separately issued divergent paths.

Paired Key issue and compact rank storage add no instruction or descriptor
fields. Use the [B configuration restrictions](b.md#paired-key-issue).

### Tracing variable groups

The diagnostic `TRACE_GROUP_BYTES` register normally gives a constant
byte stride. A 64-bit store of `ANDANTE_B_TRACE_BY_GENERATION` (all ones)
selects contiguous output rows with unequal group widths. In this mode set
`TRACE_ROW_BYTES` to the actual row stride. Publish generation r + 1 for
absolute row r exactly once within the registered output range. Register
the range once before any publication and retain it through the last write.
Writing `TRACE_OUT_BEGIN` starts a new registration and clears the old map.

On completion publication the observer records the event index for that
generation. A global output sector updates only its covered, published rows.
This map is simulator instrumentation. It does not store winners, permit
early reads or affect scheduling. Descriptor group and within-group fields,
result tags and completion checks retain their normal meanings. Zero and
ordinary nonzero group strides retain the prior tracing behavior.
