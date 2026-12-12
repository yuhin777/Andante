# SM120 indexer submission and scheduling

The runtime submits a whole-prefix scan for one tile of adjacent queries. The SM scores the union of their histories once per group of 16 keys, applies each row's causal mask and returns ascending logical IDs. A native attention CTA on any SM can consume the result. Pooling, compression, local windows and attention heads are software concerns.

The interface covers the [five cached-prefill profiles](../workloads.md#cached-prefill). It has one operation, `aidx.try_submit`, outside NVIDIA PTX. The [datapath](datapath.md) defines the hardware service conditions. The [RTX 5090 CSA simulator](rtx5090.md) retains its separate `idx.submit` and `idx.wave.sync` [wave protocol](supported_ptx.md).

## Tile descriptor and operation contract

A submitting warp passes one 96 B descriptor by value. One elected lane observes the result. The caller supplies the same address space and launch context for the entire operation. Instruction encoding and the transfer of the three 32 B chunks are implementation details. The SM snapshots a complete descriptor on acceptance. The caller keeps it stable until it observes an admission result. All fields and memory payloads use little-endian byte order.

| Byte offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | u64 | `Q_base` | 128 B aligned packed query blocks |
| 8 | u64 | `K_base` | 32 B aligned pool of 1,088 B key blocks |
| 16 | u64 | `map_base` | Zero for contiguous keys, otherwise a 64 B aligned array of u32 block indices |
| 24 | u64 | `output_base` | 128 B aligned, one contiguous `k × 4 B` row per valid query |
| 32 | u64 | `ready_addr` | Dedicated 8 B aligned atomic completion word |
| 40 | u64 | `generation` | Unique nonzero 62-bit generation for this output slot, upper bits zero |
| 48 | u32 | `pool_blocks` | Number of physical key blocks starting at `K_base` |
| 52 | u32 | `control` | Bit 0 selects k=2,048, bit 1 selects H=64, bits 5:2 give `valid_rows`. Other bits zero. |
| 56 | u32[8] | `V` | Exclusive per-row bound, 0 through 524,288 inclusive. Unused entries zero. |
| 88 | u64 | `reserved` | Zero |

With bits 0 and 1 clear the defaults are k=512 and H=32. Set `R = 4` for k=2,048 and `R = 8` for k=512. Require `1 ≤ valid_rows ≤ R`. For row `r` the eligible range is `[0,V[r])`. Scan `G = ceil(max_r V[r] / 16)` blocks. The known result count is `min(k,V[r])`. The operation exports only IDs. Split ranges, score export, decode-specific scheduling and alternative arithmetic profiles stay on the native path.

### Admission

The runtime first checks the arithmetic profile, buffer sizes, mappings, lifetime and permissions. Resolve unsupported profiles before issuing a command. Output rows and the completion word must be writable and disjoint from each other, all inputs and any other live writer or reader. Shared inputs stay immutable. Reserve the slot and release-publish operands, map entries and tile metadata at device scope before submission.

| Result | Effect |
| --- | --- |
| `BUSY` | The SM already owns a scan. Retry from a ready producer or assign the tile elsewhere. No ownership transfer or DMA. |
| `UNSUPPORTED` | An idle SM rejects invalid control, generation, bounds, alignment or address span. No ownership transfer or DMA. Correct the request or dispatch a supported native path. |
| `ACCEPTED(generation)` | The idle SM acquires the published inputs, snapshots the descriptor, retains the launch and owns its private state through retirement. The submitting warp may exit. |

Validate the control and reserved fields, row bounds, generation and required non-null pointers before acceptance. Check spans with widened arithmetic, including the last byte. For `G > 0` require `pool_blocks > 0` and, in contiguous mode, `G ≤ pool_blocks`. In mapped mode validate each fetched live block index before forming a pool address. A bad entry is an accepted-scan fault. Allocation extent and aliasing remain runtime responsibilities. With `G = 0`, input pointers may be null, all operand and map reads are skipped and the valid output rows are entirely padding.

## Prepared inputs

Pack two E2M1 values per byte, low dimension in the low nibble. Each D128 vector has 64 value bytes and four UE8M0 scale bytes in increasing groups of 32 dimensions. Scale codes 0 through 254 mean `2^(code−127)`. Use finite FP32 weights with any shared query, head and score scaling folded in according to the matched native scorer. Preserve the source quantization bytes during layout conversion.

**Queries.** Block `(r, b)` starts at `Q_base + 1152 × (r × (H/16) + b)`. Within the block, head `j = 0..15` has 64 value bytes at `64j`, four scale bytes at `1024+4j` and one FP32 weight at `1088+4j`. Reserve `valid_rows × (H/16) × 1152` bytes if G is nonzero. Rows with `V[r]=0` need no query read. Padded rows reserve time only and cause no reads or stores.

**Keys.** Logical group `g` holds IDs `16g .. 16g+15`. Choose physical block `p = g` when `map_base=0`, otherwise `p = map[g]`. Require `p < pool_blocks`. Widen p before multiplying. For lane `i` use the following byte addresses.

```text
block  = K_base + 1088 × p
values = block + 64 × i
scales = block + 1024 + 4 × i
```

Every accessed block, including the last partial block, must be fully mapped and readable. In mapped mode allocate and initialize `16 × ceil(G/16)` entries for 64 B fetches. Ignore indices at or beyond G. Numeric masks suppress calculations on invalid lanes. Every byte requested by DMA remains subject to access checks.

**Cache writer.** A software page of P canonical blocks at physical block q supplies entries `q .. q+P−1`. Expand pages into this map during allocation or append. Address translation in the indexer always uses 16-key units. A cache that stores all values before all scales across a larger page needs a layout adapter. In a 64-key page the first scale would be at byte 4,096, while the canonical first block expects byte 1,024. [Kimi writer](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/kimi_k3/nvidia/ops/dsa_indexer_mxfp4.py#L94-L105) · [ERNIE writer](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py#L839-L848)

Build the canonical history once and pack new keys on append. Finish partial-block updates before publication or use copy-on-write while a reader owns the old version. A native fallback must read these bytes correctly or convert them to its own layout. Charge recurring packing, mapping, duplicate updates and conversions to the path that needs them. Report one-time history preparation separately.

## Output and completion

For each valid row, write k signed 32-bit words at `output_base + 4 × k × r`. The first `min(k,V[r])` words are distinct winning IDs in ascending order. Fill every other word with `−1`, including all positions in an empty row. Mask uninitialized SRAM lanes during export. Keep the DMA transfer line stable until every store fragment has been accepted or withdrawn on abort.

Each output slot has one `TILE_READY` word. Initialize it to zero before first use. The low two bits encode 0 for uninitialized, 1 for success, 2 for error and 3 for cancellation. The upper 62 bits carry the generation. Assign a fresh generation on every reuse. Never wrap onto an observable prior generation. Retire the slot and initialize a fresh one before exhaustion.

1. On success, drain the [selector](datapath.md#selector-service-bound) and all data transactions. Wait for device-scope visibility acknowledgements for every output store and resolve all data errors.
2. Publish `(generation << 2) | status` in **one aligned 64-bit device-scope atomic release** at `ready_addr`. Wait for a reserved store-queue entry before deciding status. At the handoff edge, fault and cancellation take priority over success. That handoff is irreversible. Hold the committed word stable through any downstream stall. Never issue a second terminal publication for a committed generation.
3. Consumers use an atomic acquire of the same word. Ignore prior generations. On a matching success, read the row IDs and derive counts from the retained V and k. Other terminal states forbid reading any result. A launch failure also ends a wait.
4. After terminal acknowledgement and local quiescence on edge `e` the SM can accept another scan on `e+1`. Slot reuse requires both writer retirement and release by the last reader or waiter. Keep the operands, maps, owner launch and translations live through writer retirement. Retain consumer metadata and main KV through the last consumer.

Returning from a submit kernel does not join its asynchronous work. Associate accepted scans with the launch until retirement. Stream events that promise completion must join those scans, including terminal errors. This join also provides a writer-retirement fence when reclaiming a slot. When using launch joins, submit finite batches that fit the available slots. A launch must never wait for a slot whose reuse depends on its own completion.

### Faults and abort

Fault on invalid mapped indices, access errors or eligible numeric faults. An illegal scale, nonfinite weight, nonfinite pre-ReLU dot or nonfinite final score on a live candidate invalidates the whole tile. Masked lanes and padded rows cannot trigger a numeric fault.

Before irrevocable publication, stop new work on fault or cancellation. Withdraw offers still unaccepted after the abort edge. Include every same-edge data acceptance in the drain. Invalidate local pipeline outputs and retire accepted requests, buffered replies, translations and acknowledgements exactly once. Suppress success and publish error or cancellation after quiescence. Error wins over simultaneous cancellation. Late cancellation cannot overwrite a committed result.

Pin the completion word through retirement. A failed or ambiguous terminal store, or loss of its address space, must signal an independent launch failure that wakes all waiters. Do not retry an ambiguous atomic or depend on another store to the faulting address. Quiesce and invalidate affected launch outputs before retry or fallback. A retry uses a fresh generation and validated inputs.

## From ready tiles to native attention

Group up to R adjacent rows of the same immutable request and layer. For a 1,024-row suffix this gives 256 complete tiles at R=4 or 128 at R=8. Use two output slots per pipeline. Submit the next ready tile while consumers work on the preceding one. If both slots are owned, apply backpressure. Keep producer capacity available and dispatch ready consumers so polling cannot block submission. There is no device-wide wave barrier or same-SM consumer requirement.

Let n be the visible original-token count from the [workload definition](../workloads.md#cached-prefill). Software supplies the following prefixes and maps only valid IDs, panel by panel. Acquire main Q, KV and their mappings independently of the index completion.

| Profile | H | k | V[r] | Consumer |
| --- | ---: | ---: | --- | --- |
| GLM FP32 weights | 32 | 512 | `floor(n/4)` | Expand b to tokens 4b through 4b+3 and append the last `n mod 4` tokens. Allow up to 2,051 valid tokens. |
| ERNIE all heads | 64 | 2,048 | `max(0,n−128)` | Append the disjoint local window of up to 128 tokens and include the sink once. Preserve native BF16 attention order. |
| Kimi | 32 | 2,048 | `n` | Share one list across all 96 BF16 MLA heads. The current token competes normally. |
| Mistral, matched MXFP4 | 32 | 2,048 | `n` | Use the same full index-producing layer and FP8 latent KV layout on both paths. |
| DeepSeek CSA | 64 | 512 | `min(prepared_entries,floor(n/4))` | Map each ID to one compressed vector. Gather the 128-token local window separately and preserve [sink and LSE semantics](rtx5090.md#kv-panel-lifetime). |

Skip padding before any lookup. Use the same consumer arithmetic and output convention on both paths. Count an original row only after all heads and required log-sum-exp values are ready. No intermediate device-side index expansion or sorting is required. Serialize native FP4 K64 fallback with any active indexer on the same SM.
