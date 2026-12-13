# Andante-OpenBPU4 programming model

This page proposes an RV64 binding of the [SM120 tile operation](../andante-sm120/programming-model.md). The [native ISA](../openbpu4/supported_instructions.md) stays unchanged. The [current image](../../integration/openbpu4/baseline/README.md#andante-option) uses the separate [revision 1 ABI](revision-1.md). The capability, launch field and instruction below require a new image and runtime.

## Capability and instruction

Use one cluster launch to index one prepared request. Let R be its number of original query rows, T = ceil(R/8) and C the number of cores. Cached prefill uses R=1,024 and T=128. Smaller inputs exercise a partial tile. Supply the same launch parameters to simulation and hardware.

| Proposed interface | Contract |
| --- | --- |
| Host AXI4-Lite `0x064[31:30]` | `00` native, `10` revision 1, `01` SRAM-CIM. Reserve `11` for the retired revision 2 proposal. Read both bits before choosing a binary. |
| Host `0x02c` | New idle-only launch setting. Bits 10:0 hold R in 0..1,024, upper bits zero. Reset to zero. Latch on accepted start and hold through drain. Zero selects a native-only run. |
| `AIDX_TRY_SUBMIT rd, rs1, rs2` | Proposed `.insn r 0x5b, 1, 3, rd, rs1, rs2`. Decode all function bits. The existing `funct3=0` CSA submission stays exclusive to revision 1. An unavailable encoding faults before reaching the router. |
| `rs1` | Physical address `0x0800_ff80` of SMEM row 511 |
| `rs2` | Tile number t in bits 6:0. Bits 63:7 zero. |
| `rd` | Uniform zero-extended u32. `0` accepted, `1` busy, `UINT32_MAX` unsupported. `x0` discards only the result. |

Assign tile `t = mhartid + C × j` to local submission ordinal j starting at zero. Each core keeps one launch-scoped count of accepted tiles and at most one active writer. Compute the expected t in widened arithmetic before checking `t < T`. An eight-bit count represents 128 even in a single-core test. The count advances only on acceptance and survives CTA clear. Ownership and order exclude duplicates without a tile bitmap.

### Admission

1. One issuer warp writes a 128 B row with the descriptor in its low 64 B and zeros above it. Execute `FENCE.ASYNC.SMEM`, submit at full mask with uniform 64-bit operands and keep the row immutable through the response. Reserve row 511 only for submission.
2. Reject a malformed command, a disabled scan at R=0 or a wrong ordinal as unsupported. A legal offer to a busy engine or occupied probe returns busy. Neither outcome starts DMA or a completion obligation. Retry the same unaccepted tile on busy.
3. On the first [router](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#router-types) win reserve the idle engine for the probe and offer the row read until grant. Capture once on the next edge, validate the snapshot and return to arbitration. At the second win either reject it or atomically transfer the snapshot and advance the count. Hold a blocked response without repeating the decision. A late rejection only incurred the local read.
4. On acceptance the warp may reuse row 511 after observing status, run independent work or leave. The scan owns its inputs and output slice through writer retirement. A final `END_WARP` drains local work. A rejection creates no ID stores, phase arrival or wait obligation.

## Descriptor

The low half follows the [64 B SM120 field layout](../andante-sm120/programming-model.md#tile-descriptor-and-operation-contract). Use little-endian fields and physical DDR addresses. Payloads use the [OpenBPU4 packing](../openbpu4/sparse-attention.md#prepared-index-data).

| Byte | Type | Field and validity |
| ---: | --- | --- |
| 0 | u64 | `Q_base` of this tile, 128 B aligned |
| 8 | u64 | `K_base` of this request's contiguous logical history, 64 B aligned for L2 |
| 16 | u64 | `output_base` of this tile, 128 B aligned |
| 24 | u32 | `pool_blocks` available from `K_base`, in blocks of 16 keys |
| 28 | u32 | `control`. Bit 0 selects k=2,048 over 512. Bit 1 selects H=64 over 32. Bits 5:2 hold `valid_rows = min(8,R−8t)`. Upper bits zero. |
| 32 | u32[8] | `V`. Each live row has an exclusive bound up to 131,072 for k=512 or 524,288 for k=2,048. Other entries zero. |

For `a = valid_rows` require `1 ≤ a ≤ 8`. Use 20-bit bounds and a 16-bit count for `G = ceil(max(V)/16) ≤ pool_blocks`. The largest ID fits 19 bits. A tile reads Q row r at `Q_base + 72 × H × r` and group g at `K_base + 1088 × g`. The live output occupies `4 × k × a` bytes at `output_base = request_ids + 4 × k × 8 × t`. Row r starts at `output_base + 4 × k × r`.

Check control, reserved bytes, alignment and every required span before acceptance. For G positive check `72 × H × a` Q bytes and `1088 × G` K bytes, including the entire last block. For G zero allow null operands, skip all Q and K reads and export all −1. Output is mandatory in both cases. Compute products and exclusive ends without wrap, using 65-bit end checks against the [DDR aperture](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#memory-map). An exact end is legal.

Software preflights all tiles together. Require the same H, k, history, layer and request, exactly the intended causal bounds, disjoint output slices and no alias with any live input, writer or reader. Reserve the actual allocations. Complete append, conversion and all producer stores before launching. A prior device launch must finish successfully. Preserve input mappings and the final partial block through the last reader.

## Writer retirement

The selector sends signed i32 logical IDs in [list order](../openbpu4/sparse-attention.md#bit-and-list-contract). Pack 16 words into a 64 B store with all byte enables set. Hold address and data through backpressure. Stall the selector before overwriting a full line. Write exactly `a × k/16` lines, including −1 padding within every valid row. Discard padded rows locally.

Extend the [L2 write tracker](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering) with the writer source in each slot. Arbitrate fairly with native clients. Preserve write-through update on hit, no allocation on miss, all same-line hazards and independent AW/W handshakes in FIFO order. Count each accepted indexer line once and retire it by BID on B, separate from native `FENCE.GMEM` accounting. One live tile per core makes source plus core sufficient to route returns. Update a five-bit pending count with both the admission and retirement on a coincident edge.

Retire a successful tile only after all inputs and internal work drain, the last line transfers and **every** store receives a successful B response. The last-issued line can return first. A failure on the retirement edge wins. Retirement at e first permits a new tile at e+1. No score spill, per-tile status write or local barrier flip is needed.

## Request completion

For a full request each of four cores accepts 32 tiles, or each of two accepts 64. Use one CTA per core, including cores without a tile in a short run. Set `expected_ctas_per_core=1` for this schedule. This is a CTA count, independent of the tile count. An issuer can submit its next tile as soon as its writer retires. It never waits for a peer tile. Use the [cluster completion gate](../openbpu4/rtl_specs/top/openbpu4_cluster_top.md#u250-wrapper) once for the request.

```text
for t in range(mhartid, T, C):
    write_descriptor_and_fence(t)
    repeat:
        result = AIDX_TRY_SUBMIT(0x0800_ff80, t)
    until result != BUSY
    if result != ACCEPTED:
        break  # Missing tile fails the join
finish_independent_native_work_and_close_CTA()
```

- Close admission at normal program exit. Require all expected ordinals on every core, no active probes, responses or writers, and the ordinary CTA, core, cache and AXI drains. At the all-core completion PC with the engines and memory drained, check for missing ordinals independently of the success gate. A short exit latches a nonzero `first_err` and takes the failed drain path. A partial request never publishes.
- Release one outcome at `cluster_done`. On U250 the host acquires `ap_done` and checks `first_err == 0` before scheduling any reader. The next launch uses the same backing storage and fresh L1D and L2 state. A local `FENCE.GMEM` invalidates only that core's L1D. Neither a fence nor a tile's last B response authorizes a peer read.
- Distribute the original 1,024 rows of native [attention](../openbpu4/sparse-attention.md#common-attention) across the next launch. Any core may load a joined list. Keep the ID array, KV, page tables and consumer metadata live through the last head and any LSE store.

To overlap requests, give one warp the submissions for prepared request B while another runs attention for already joined A on the same core. Keep their SMEM regions and DDR buffers disjoint. Both warps must make progress independently. The join for B waits for the complete launch, including A. The first launch can scan alone and the last can consume alone. This schedule pays for static imbalance, shared issue, launch and preload. It cannot dispatch a second scan request on an early-idle core as SM120 can.

## Faults and restart

Handle unsupported inputs before launch where possible. On a rejected descriptor, stop submitting on that core and exit cleanly so the missing ordinal fails the join. A numeric error on a live operand or result, an access error or a timeout follows the cluster first-error path. Capture raw faults before cancellation. Preserve core, tile, row and offending position for diagnosis. A masked numeric value has no effect. A fault on a fetched line still fails the launch.

Suppress new commitments and success on the detecting edge. Cancel local work and wake or reset blocked warps. Drain all accepted external work, including stalled AR and partially transferred AW/W pairs, through R or B exactly once. Hold the address space through drain. Failure invalidates every output of that launch, including any concurrent native output. Never wait for unsubmitted tiles. Retry or fall back only in a fresh launch after quiescence.
