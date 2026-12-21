# SM120 indexer submission and scheduling

The runtime submits a whole-prefix scan on any SM for one tile of adjacent queries. The SM scores the union of their histories once per group of 16 keys, applies each row's causal mask and returns ascending logical IDs. A native attention CTA on any SM can consume the result. Pooling, compression, local windows and attention heads are software concerns.

The interface covers [the DSA and CSA workloads](README.md#workload-boundary). It has one operation, `aidx.try_submit`, outside NVIDIA PTX. The [datapath](datapath.md) defines the hardware service conditions. The [RTX 5090 CSA simulator](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md) retains its separate `idx.submit` and `idx.wave.sync` [wave protocol](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/supported_ptx.md).

## Tile descriptor and operation contract

A submitting warp passes one 64 B descriptor by value. One elected lane observes the result. The caller supplies the same address space and launch context for the entire operation. Instruction encoding and the transfer of the two 32 B chunks are implementation details. The SM snapshots a complete descriptor on acceptance. The caller keeps it stable until it observes an admission result. All fields and memory payloads use little-endian byte order.

| Byte offset | Type | Field | Meaning |
| ---: | --- | --- | --- |
| 0 | u64 | `Q_base` | 128 B aligned packed query blocks |
| 8 | u64 | `K_base` | 32 B aligned pool of 1,088 B key blocks |
| 16 | u64 | `output_base` | 128 B aligned, one contiguous `k × 4 B` row per valid query |
| 24 | u32 | `pool_blocks` | Number of physical key blocks starting at `K_base` |
| 28 | u32 | `control` | Bit 0 selects k=2,048. Bit 1 selects H=64. Bits 5:2 give `valid_rows`. Bits 31:6 must be zero. |
| 32 | u32[8] | `V` | Exclusive bound per row, up to 262,144 for Top-512 or 1,048,576 for Top-2048. Unused entries zero. |

The launch identifies one request. Each tile writes a distinct output slice. The runtime must repack [earlier 96 B descriptors](https://github.com/yuhin777/Andante/blob/0f5c6577b4da86de5f9c7dba948d63d2b246acff/doc/andante-sm120/programming-model.md) for this interface. It has no per-tile status pointer, generation or map pointer.

Fix R=8 for both budgets. Clearing bits 0 and 1 selects k=512 and H=32 respectively. Require `1 ≤ valid_rows ≤ R`. For row `r` the eligible range is `[0,V[r])`. Scan `G = ceil(max_r V[r] / 16)` blocks. At 1 Mi the maximum valid ID is 1,048,575 and the final group index is 65,535. Use 20-bit IDs and 16-bit group tags. Use 21-bit exclusive bounds and 17-bit group counts to represent 1,048,576 and 65,536 respectively. The known result count is `min(k,V[r])`. The operation exports only IDs. Split ranges, score export, decode-specific scheduling and alternative arithmetic profiles stay on the native path.

### Admission

The runtime first checks the arithmetic profile, buffer sizes, mappings, lifetime and permissions. Resolve unsupported profiles before issuing a command. Output rows must be writable and disjoint from each other, all inputs and any other live writer or reader. Shared inputs stay immutable. Reserve the request buffers and release-publish operands and tile metadata at device scope before submission.

| Result | Effect |
| --- | --- |
| `BUSY` | The SM already owns a scan. Retry from a ready producer or assign the tile elsewhere. No ownership transfer or DMA. |
| `UNSUPPORTED` | An idle SM rejects invalid control, bounds, alignment or address span. No ownership transfer or DMA. Correct the request or dispatch a supported native path. |
| `ACCEPTED` | The idle SM acquires the published inputs, snapshots the descriptor, retains the launch and owns its private state through retirement. The submitting warp may exit. |

Validate control bits, row bounds and required non-null pointers before acceptance. Check spans with widened arithmetic, including the last byte. Require `G ≤ pool_blocks`. Reject indirect addressing before any DMA. Allocation extent and aliasing remain runtime responsibilities. With `G = 0`, input pointers may be null, all operand reads are skipped and the valid output rows are entirely padding.

## Prepared inputs

Pack two E2M1 values per byte, low dimension in the low nibble. Each D128 vector has 64 value bytes and four UE8M0 scale bytes in increasing groups of 32 dimensions. Scale codes 0 through 254 mean `2^(code−127)`. Use finite FP32 weights with any shared query, head and score scaling folded in according to the matched native scorer. Preserve the source quantization bytes during layout conversion.

**Queries.** Block `(r, b)` starts at `Q_base + 1152 × (r × (H/16) + b)`. Within the block, head `j = 0..15` has 64 value bytes at `64j`, four scale bytes at `1024+4j` and one FP32 weight at `1088+4j`. Reserve `valid_rows × (H/16) × 1152` bytes if G is nonzero. Rows with `V[r]=0` need no query read. Padded rows reserve time only and cause no reads or stores.

**Keys.** Logical group `g` holds IDs `16g .. 16g+15`. Use physical block g. Widen g before multiplying. For lane `i` use the following byte addresses.

```text
block  = K_base + 1088 × g
values = block + 64 × i
scales = block + 1024 + 4 × i
```

Every accessed block, including the last partial block, must be fully mapped and readable. Numeric masks suppress calculations on invalid lanes. Every byte requested by DMA remains subject to access checks.

**Cache writer.** Expose a contiguous virtual range in logical order. Software handles any page indirection or copying before release. A cache that stores all values before all scales across a larger page needs a layout adapter. In a 64-key page the first scale would be at byte 4,096, while the canonical first block expects byte 1,024.

Build the canonical history once and pack new keys on append. Finish partial-block updates before publication or use copy-on-write while a reader owns the old version. A native fallback must read these bytes correctly or convert them to its own layout. Charge recurring packing, mapping, duplicate updates and conversions to the path that needs them. Report one-time history preparation separately.

## Output and completion

For each valid row, write k signed 32-bit words at `output_base + 4 × k × r`. The first `min(k,V[r])` words are distinct winning IDs in ascending order. Fill every other word with `−1`, including all positions in an empty row. The selector sends a word every two clocks when unstalled. Assemble eight words per 32-byte store and consume padding for unused rows locally. Keep the DMA transfer line stable until every store fragment has been accepted or withdrawn on abort.

Give each request one asynchronous launch and one completion event. The submitting warp can return as soon as its scan is accepted. The launch tracks all accepted work until retirement. Returning from the submitting kernel alone cannot authorize reads.

1. Admit each of the request's 128 tiles exactly once, including retries after `BUSY`. Keep a disjoint ID slice per tile. Hold inputs, translations and the launch context through retirement.
2. After the last ID, drain all data transactions and resolve errors. Require device-scope visibility acknowledgements for every output store before retiring a successful writer. When retirement completes on edge e, that SM can admit work on e+1, even if other writers or the completion event are pending.
3. Join the launch once. Success requires closed admission, all tiles submitted, all accepted writers retired and no failure. Commit one device-scope release event with the request outcome. The event service must order all writer stores before an acquire by the consumer. A matching successful acquire allows the consumer to use all ID slices. Other outcomes forbid reading any slice.
4. Hold the request's ID storage and completion object through all readers and waiters. Retain KV and consumer metadata through the last consumer. Reuse the request only after both retirement and last use. Keep other requests independent, including during a join.

The [functional launch reference](../../sm120/model/frontend/dma.py) checks admission, duplicate returns, data visibility and aborts. Its set of pending tile IDs is a software assertion aid. The [timing model](../../sm120/model/runtime/prefill.hpp) uses successful launches and charges one event delay per request. Internal simulator generations detect stale events. No tile writes or polls a separate completion word. This design requires a launch service that can track asynchronous writers, order stores and propagate failures.

### Faults and abort

Fault on access errors or eligible numeric faults. An illegal scale, nonfinite weight, nonfinite pre-ReLU dot or nonfinite final score on a live candidate invalidates the entire request. Masked lanes and padded rows cannot trigger a numeric fault.

Before event commitment, an error or cancellation stops new submissions and withdraws unaccepted offers. Include all same-edge acceptances in the drain. Invalidate unused pipeline outputs and retire buffered replies, translations and acknowledgements exactly once. Join all accepted writers even on partial admission. Never wait for an unsubmitted tile. Signal error in preference to cancellation and cancellation in preference to success, including on the commitment edge. A committed event cannot be overwritten.

An unsupported command after partial admission invalidates that request. A failed join or loss of its address space must signal launch failure and wake waiters. Quiesce all writers before discarding buffers or falling back. Retry in a fresh launch.

## From ready tiles to native attention

One request owns a contiguous 1,024 × k signed 32-bit ID array (2 MiB or 8 MiB) in the native attention layout. Reserve a distinct array for each live request. The producer keeps no second on-chip command or output context.

1. Prepare hidden rows, new keys and KV appends. Pack canonical operands and publish them at device scope. Wait until every request in the batch is prepared and published before starting a scan.
2. Let any free SM take a [ready tile](README.md#scheduling-for-throughput). Dispatch neighboring tiles in increasing row order. Fill remaining sites from the next prepared request once all tiles of this one have been assigned. No reader waits for another SM to reach the same block.
3. Acquire the request event and main inputs before launching the original 1,024-row attention grid. A later ready request may pass an incomplete one. Run one attention grid at a time, through its final partial wave. Reserve submission capacity so a pending launch or native grid cannot block the only issuer.
4. Publish batch completion after all output heads, required LSE and readers finish. Never recycle a request inside this batch.

Let n be the visible original-token count from the [workload definition](../workloads.md#cached-prefill). Software supplies each V and maps only valid IDs.

| Profile | H | k | V[r] | Consumer |
| --- | ---: | ---: | --- | --- |
| GLM FP32 weights | 32 | 512 | `floor(n/4)` | Expand b to tokens 4b through 4b+3 and append the last `n mod 4` tokens. Allow up to 2,051 valid tokens. |
| DeepSeek CSA | 64 | 512 | `min(prepared_entries,floor(n/4))` | Map the 128-token window and selected vectors through [separate page tables](../workloads.md#csa-page-layout). Preserve the [shared softmax, sink and LSE](../workloads.md#csa-consumer-arithmetic). |
| ERNIE | 64 | 2,048 | `max(0,n−128)` | Append the last min(n,128) tokens without ranking them. Preserve the sink and BF16 main attention arithmetic. |
| Kimi | 32 | 2,048 | `n` | The current token competes. Share one ordered list across 96 attention heads. |
| Mistral | 32 | 2,048 | `n` | Include the current token on a full-index layer and map the list to FP8 latent KV. |
| A.X-K2 | 64 | 2,048 | `n` | Share IDs across 64 main heads using FP8 KV. |
| dots3-note-prev | 64 | 2,048 | `n` | Use the same IDs for all four BF16 passes and wait for every output copy. |

Skip padding before any lookup. For ERNIE, place the four 16-head CTAs of a row next to each other in issue order. For Kimi, group its three 32-head CTAs in the same way. They may reuse recent KV lines. Preserve arithmetic, output order and strides. Apply consumer changes to both execution paths and keep the previous native dispatch as a control.

Native FP4 K64 work and indexing serialize on the same SM. A runtime can choose native execution when service is unfavorable. The offload study always schedules all profiles through the indexer, including cases where that choice loses.

## Finite batch dispatch

The [batch scheduler](../../sm120/model/runtime/README.md#prepared-grid-v7)
uses the existing launch event as an internal dependency. A separate
per-request host completion path would add ownership and fault handling
without advancing the final output. The host waits for one batch outcome.
A failed join blocks that consumer. Drain outstanding users before
returning failure and discard any partial batch output.

```mermaid
flowchart LR
  P["Prepare and publish all inputs"] --> B["Batch barrier"]
  B --> IA["Index A"]
  B --> IB["Index B on free sites"]
  IA --> JA["A writes visible and joined"]
  IB --> JB["B writes visible and joined"]
  JA --> MA["Map and attend A"]
  JB --> MB["Map and attend B"]
  MA --> MB
  MB --> F["Final reader and batch output"]
```

The diagram assumes A joins first. In Async any idle engine can begin B
after all A tiles have been assigned. A later request that joins first can
run its consumer first. Serial waits for all A readers before indexing B.
Both use the same full device, ID layout, consumer work and bounded number
of requests. FIFO admission and finite service guarantee progress without
a consumer-priority policy. For B=1 the two schedules coincide.

A cache hit is usable only after the packed K and all dependent KV bytes
are published. Keep shared prefixes read-only through the last dependent
reader. Dependent chunks belong to later batches after the predecessor has
published. Independent chunks may share one batch.
An acquire authorizes reading ID storage only. Consumer success and final
output visibility are still required for delivery. A timeout closes new
admission and follows the abort and drain rules above. Quarantine the slot
if forward progress is lost. A partially written prefix is never retry input.
