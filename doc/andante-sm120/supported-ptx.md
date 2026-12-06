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

## Capacity, identity and progress

Each warp store has a single writer per addressed doorbell. A full command FIFO leaves the sector payload staged and the acknowledgment pending. The request retries through the ready ROP queue without consuming a second payload. Independent older memory traffic can drain. Between accepted submissions to the same slot, software must maintain the intended ordering. The endpoint removes the oldest accepted pointer when that executor becomes idle. A row that retires in a domain tick can be replaced on the next core tick.

The four slots of domain `slot / 4` map to pairs `(slot % 4) / 2`. Each pair owns tags 0 and 1. Bits 7–0 of `slot_tag` select a tag, bits 15–8 identify the row within the group, and bits 31–16 identify the group. Admission locks the tag even for a zero-reader command. When every ID or tuple store has acknowledged, the model issues a separate completion write. Its acknowledgment publishes the count and generation. A zero-reader tag then releases automatically. Early, excess or stale releases fail the run. A slot executor can move on while a previously published tag still has readers. A subsequent command for that tag waits until release.

Software must keep a path to release work runnable. In particular a producer must not fill the FIFO while waiting readers are queued behind it in the same stream. The packed schedule submits a bounded group, maps its results, submits the next group and lets the endpoint work independently of the attention CTAs. Merge commands may consume only completed, immutable shards with disjoint logical ranges. Count records do not wait on behalf of the submitter.

## Formats and compatibility

For CSA the software path uses block-scaled MXFP4 `mma.sync` with shape `m16n8k64` and FP32 accumulation. The pinned sparse MLA path uses BF16 `m16n8k16` for QK, FP8-weighted PV, and BF16 output. These use the base model's tensor paths. The endpoint performs its own D128 arithmetic and exact selection outside the SM. Supported mode values, scratch sizes and configurable resource limits are in the [model guide](../../model/andante-sm120/README.md).

The 80-byte v1 mailbox at `0x60000000` retains kernel-boundary sampling for `andante_b_submit` and `andante_b_enqueue`. V2 allows work from a running kernel. Neither kernel naming convention is required to issue a v2 command. Avoid mixing legacy and live submission in a run.
