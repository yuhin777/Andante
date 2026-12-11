# SM120 indexer submission and scheduling

The runtime prepares immutable MXFP4 inputs, submits one fused asynchronous tile scan (`async_index_topk`) per ready query tile via `aidx.try_submit(descriptor)`, and schedules native sparse attention once the tile's ascending logical IDs are published. There are no standalone Mem/Dot primitives, no epilogue bypass, no warp-register or CTA-SMEM readouts, and no SIMT score-streaming inputs. Instruction encodings and descriptor byte packing are implementation choices. [Minimal datapath and storage](datapath.md#hardware-organization-and-storage) · [Workload contracts](../workloads.md)

## Tile descriptor and operation contract

A single fused `async_index_topk` operation serves all five [cached-prefill workloads](../workloads.md#cached-prefill) (`GLM-5.3-Flash`, `ERNIE-5.5-Flash-Preview`, `Kimi K3.1 Pro`, `Mistral Large 4`, and `DeepSeek-V4-Flash CSA`) via profile parameters (`H ∈ {32, 64}`, `k ∈ {512, 2048}`, reduction profile, tiebreak policy, and per-row causal bounds). The hardware has zero awareness of four-token pooling, 4:1 KV compression, or local windows: software maps each row's visible prefix into `[start_id, V[r])` over the prepared canonical interleaved MXFP4 key stream, aligned to 16-Key `1,088 B` blocks and addressed either contiguously or through one key page table.

The proposed `aidx.try_submit(descriptor)` is a logical design operation outside NVIDIA PTX; the stock execution graph retains its native entry point. Descriptors use device addresses and carry the minimal fields below.

| Field group | Contents and contract |
| --- | --- |
| Identity | Address space, request, layer, immutable cache epoch, and unique attempt generation. |
| Inputs | Immutable packed index `Q`, scales, head weights, canonical interleaved `K` base (and optional key page-table base/length), `H ∈ {32, 64}`, reduction profile (standard FlashInfer FP32 ordered weighted-ReLU, or optional GLM cuDNN BF16 4-chain mode), and `0 ≤ valid_rows ≤ R`, where hardware frame width `R` is fixed by `(k, Config)` (`R = 3` in Config A or `R = 4` in Config B for `k = 2048`; `R = 8` for `k = 512`). `valid_rows = 0` issues no memory reads and publishes `TILE_READY` with zero counts; padded rows `valid_rows ≤ r < R` reserve schedule time only, generate no reads/stores, and never fault. |
| Scan range | 16-Key block-aligned `start_id` (default `0` for whole rows) and per-row exclusive upper bounds `V[0..valid_rows-1]`. Hardware scans `[start_id, max_r V[r])` and masks `id ≥ V[r]` per row. |
| Selection | Uniform tile budget `k ∈ {512, 2048}` and deterministic logical-ID tiebreak (`larger-ID` or `smaller-ID`, after `-0.0 → +0.0` canonicalization). |
| Outputs | Single tile `output_base`, uniform row stride `stride ≥ k × 4 B` (`export_scores = 0`) or `stride ≥ 2 × k × 4 B` (`export_scores = 1`), single tile completion record address (`TILE_READY`), and 1-bit `export_scores` flag (`0` = ascending 32-bit `win_ids[r]` at `output_base + r × stride` only; `1` = `win_ids[r]` at `output_base + r × stride` plus contiguous canonical FP32 `win_scores[r]` at `output_base + r × stride + k × 4 B` regardless of `count[r]`, for software-merged shards). |

### Admission, activation and compute isolation

`aidx.try_submit(descriptor)` returns one of three outcomes:

- `ACCEPTED(ticket)`: the validated descriptor becomes the active scan or occupies the SM's single optional shadow pending slot.
- `BUSY`: both the active scan and the single optional shadow pending slot are occupied; no ownership transfers and no memory is issued.
- `UNSUPPORTED`: profile, geometry, alignment, or budget falls outside hardware capabilities; no ownership transfers, no memory is issued, and the runtime falls back to native execution.

An SM runs **one active scan at a time** and may queue **at most one validated pending descriptor**. Pre-acceptance validation checks static fit against total SM private SRAM (`48 KiB` Input + `64/80 KiB` Selector), widened address bounds, alignment, and output capacity. The pending descriptor acquires private SRAM strictly on edge `e + 1` after the active scan's export reads and completion write retire on edge `e`—never splitting or halving the active scan's SRAM.

Indexer MXFP4 K64 runs concurrently with native **BF16 K16 and FP8 K32** attention without warp-RF or CTA-SMEM traffic. It does not promise concurrent native FP4 K64 while active; shared TLB, L2, interconnect, DRAM, and power limits still apply.

## Submission, visibility and lifetime

The caller release-publishes the descriptor, optional key page table, and prepared operands. Acceptance acquires the same device-scope dependency and retains the address space and cache epoch until retirement. Because inputs are pre-published in device memory and outputs target device memory only, submission is **unconditionally fire-and-forget**—the submitting warp may exit immediately after `ACCEPTED(ticket)`.

| Event | Ownership and visibility transition |
| --- | --- |
| Selection drain | After the final key beat, dot/epilogue pipelines, at most one active merge and up to `R` final partial survivor slices drain (up to `R + 1` final merges in Config B when a row holds a full `B_max = 384` slice plus non-empty coalescer entries, merging the full slice before flushing its residual coalescer entries). Short rows (`0 < V[r] − start_id < k`), exact-budget rows (`V[r] − start_id = k`), and empty rows (`V[r] ≤ start_id`) export their exact valid count directly without merges. |
| `TILE_READY` | After device-scope visibility acknowledgement for all row `win_ids` (and optional `win_scores`), the writer release-publishes one generation-tagged tile completion record carrying ticket, status, and `count[0..valid_rows-1]`. Any SM/CTA acquires `TILE_READY` before reading row IDs. |
| Reclamation | After all export reads and the `TILE_READY` store retire on edge `e`, private SM SRAM (`Q`, `K-ring`, `CF-BRS`) and `cutoff_valid[0..R-1]` (already cleared at row end-of-input) may be acquired by the next tile on `e + 1`. Device output buffers remain owned by readers until the tile's last consumer releases that generation. |

### Consumer-prologue formatting

Because `CF-BRS` already exports **ascending 32-bit logical IDs** ([flat-SRAM batch radix Top-K](datapath.md#exact-top-k-with-flat-sram-batch-radix)), the attention consumer's SMEM prologue directly acquires `TILE_READY`, reads `count[r]` and the valid ascending IDs, applies any workload-specific mapping in SMEM (GLM 4× group expansion plus `n mod 4` tail append; `-1` padding only if a fixed-length consumer expects it; page-table slot lookup for compressed or paged KV), and gathers main KV. This eliminates intermediate `IDS_READY` device buffers, extra device-memory round-trips, separate formatter scheduling, and resident-grid deadlock risks.

### Ordering, faults and abort quiescence

- **Stream and launch ordering**: associate accepted scans with their launch and address space until quiescence. Returning from a submit kernel does not complete the DMA; stream events promising tile readiness must join the corresponding `TILE_READY` records.
- **Fault precedence**: live-only numeric faults (reserved UE8M0 scale `0xFF`, nonfinite weight, pre-ReLU nonfinite dot, or nonfinite final score on eligible candidates) and DMA access faults win strictly over same-edge `TILE_READY` publication. Masked lanes (`id ≥ V[r]` or padded rows `valid_rows ≤ r < R`) never fault.
- **Abort and quiescence**: on fault, cancellation, or context-switch abort, stop new issue, cancel unaccepted DMA fragments, suppress success publication, drain all accepted backend transactions and replies (retiring credits once), clear `cutoff_valid[0..R-1]`, keep buffers and translations alive until quiescent, and publish a single error status in the tile completion record. An active-scan numeric or DMA fault is tile-isolated—after the failing tile drains and publishes error status in its `TILE_READY` record on edge `e`, an independent `ACCEPTED` pending descriptor in the shadow slot activates on `e + 1`; a context-wide cancellation or address-space abort affecting the pending descriptor aborts it without issuing scan reads or output stores and publishes error status in its own `TILE_READY` record so waiters never strand. No transitive hardware ticket-graph walker is needed because primitives are never chained across descriptors; after quiescence, software may relaunch into fresh generation-tagged buffers or run native execution.

The [RTX 5090 CSA simulation profile](rtx5090.md) and [simulator controls](supported_ptx.md) represent a fixed, single-workload DeepSeek-V4-Flash CSA persistent-wave simulator instantiation (`idx.submit` / `idx.wave.sync`, same-SM consumption, contiguous `Key_base`) rather than the multi-workload tile interface defined here.

## From ready tiles to native attention

1. **Row grouping**: mark rows ready once index `Q`, weights, appended `K` blocks, and cache epoch are published (main `Q` and main KV carry independent readiness edges). Group up to `R` adjacent rows of one immutable request, layer, and epoch (fixed hardware frame width `R = 3` in Config A or `R = 4` in Config B for Top-2048; `R = 8` for Top-512, padding partial tail tiles with `valid_rows < R`), passing per-row `V[r]`.
2. **Output double-buffering**: maintain a `2`-slot device output ring per consumer pipeline, submitting tile `j + 1` while native attention consumes tile `j`'s `TILE_READY` output. Backpressure submission or use an extra free slot if tile `j`'s consumer has not yet released its buffer.
3. **Cross-SM attention**: consumer CTAs on any SM acquire `TILE_READY` and main `Q`/KV readiness, run prologue mapping or expansion in SMEM, gather main KV (including separate page tables for compressed entries and the 128-token local window in DeepSeek-V4-Flash CSA), and execute native BF16/FP8 attention. Reserve execution capacity for tile submission and attention progress so waiting consumers cannot starve producers.
4. **Optional ERNIE local-window overlap**: because ERNIE's local window (`min(n, 128)`) and remote winners (`[0, max(0, n − 128))`) are disjoint, attention may overlap the local window while remote `TILE_READY` is pending and combine partial softmax states via exact rescaling: for local maxima `m₁, m₂`, denominator sums `l₁, l₂`, and unnormalized weighted value sums `u₁, u₂`, set `m = max(m₁, m₂)`, rescale each nonempty `lᵢ, uᵢ` by `exp(mᵢ − m)`, sum, and normalize once, counting any sink once (an empty set contributes zero mass).
5. **Decode cadence**: submit successive tokens of one request only after sampling and layer KV append complete; independent requests supply concurrent tiles.

## Shard-agnostic tail and decode splits

Cached prefill at steady-state large batch (`C = 1,024` queries per request) prefers whole rows (`start_id = 0`, `export_scores = 0`), where even a single request produces `128–342` independent tiles.

When idle SMs exist (for example, low-batch decode or finite-wave tail rows), software partitions `[0, V[r])` into disjoint 16-Key-aligned sub-ranges `[start_id_s, end_id_s)` (with each `start_id_s` aligned to a 16-Key block and the final `end_id_s = V[r]`) and submits each as an ordinary tile scan with `export_scores = 1`, computing **all index heads** per candidate. Because each sub-range retains `min(k, eligible_in_range)` winners under the exact global rank and tiebreak, any candidate discarded locally already has at least `k` strictly better predecessors in its own sub-range and cannot enter the global Top-`k`. Software merges the resulting ascending `(win_ids, win_scores)` arrays natively and releases the partial buffers after the merger's final read. Hardware maintains zero shard IDs, zero shard-tagged cutoffs, and zero merger logic.
