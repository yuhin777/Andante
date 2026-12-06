# Andante RTX 5090 (SM120) Instruction and Descriptor Support

## 1. Software interface on SM120

The [RTX 5090 Cluster Andante Engine (CAE) proposal](proposal.md) extends the NVIDIA SM120 (`sm_120a`) PTX execution model with **four asynchronous PTX primitives**, **two 64-byte aligned hardware descriptors**, and a **device-ring slot release helper**. Unlike datacenter SM100 (`tcgen05.*`) or the Level 3 two-core Vortex ABI ([`doc/andante/supported_instructions.md`](../andante/supported_instructions.md)), this interface runs on standard single-CTA SM120 launches (`ClusterShape_1x1x1`, no multi-CTA DSMEM or TMA multicast), retains `mma.sync.aligned` (`m16n8k16` BF16, `m16n8k32` E4M3; `m16n8k64` MXFP4 removed on SMs in `P1–P3` ablation builds), and publishes ordered logical IDs into device-memory result rings that persist across kernel boundaries.

| Operation | PTX / intrinsic form | Supported behavior |
| --- | --- | --- |
| **Index launch** | `andante.idx.async.launch.{l2\|gmem} [desc_idx], [q_src], [idx_ring_dst], [sync_obj], seq_len;` | Single elect-one warp (`elect_one_sync()`) enqueues a `SCORE_SELECT`, `SCORE_ONLY`, `SELECT_ONLY`, or `MASK_ONLY` tile onto an idle GPC-shared CAE. `.l2` / `.gmem` sets the result-ring write-allocate hint (`flags_resv[0]` selects CTA SMEM vs. GMEM/L2 for `[q_src]`); `seq_len` (`<= num_keys`) records the tile's active prefix span alongside `visible_count[R]`. Non-blocking; returns `ticket` (`UINT64_MAX` on invalid descriptor or busy queue with zero state mutation). |
| **Gather chain** | `andante.gather.async.chain.{l2\|smem} [desc_gather], [sync_idx], [dst_ptr], [sync_kv];` | Chains Engine 3 (`Sparse Gather-DMA`) onto `[sync_idx]`: initiates Tier-3 `P2` L2-only speculative prefetch once `prefetch_wm` is reached and performs deduplicated, page-coalesced `P0` delivery into L2 (`.l2`) or replacement CTA SMEM panels (`.smem`, issued per consumer CTA) after `[sync_idx]` publishes, then signals `[sync_kv]`. |
| **Wave-front control** | `andante.wave.ctrl [seq_group_id], JOIN \| LEAVE;` | Registers or retires a sequence group (`seq_group_id`) in the 48-slice L2 elastic wave-front multicast directory at kernel/group boundaries (individual CAEs also clear their active mask bits autonomously upon draining short causal prefixes). |
| **Completion wait** | `andante.sync.wait.{cta_mbar\|global_ticket} [sync_obj], phase_or_gen;` | Blocks the calling warp/CTA until `[sync_obj]` reaches `phase_or_gen` and all preceding 32 B result writes or KV panel writes are coherent at the target scope (interoperates with `mbarrier.try_wait.parity` for CTA-local waits). Returns `0` on success or non-zero status on NaN trap / cancellation. |
| **Result-ring release** | `andante.ring.release [ring_slot], gen_id;` | Releases device-memory result ring slot `ring_slot` for generation `gen_id` after the final consumer CTA and any dependent Gather-DMA transfers drain. Eligible for next-edge (`e+1`) reuse by group `g + 4` (or next TBO layer). |

<a id="descriptor-layout"></a>

## 2. Descriptor and operand layouts

### 2.1 Index descriptor (`andante_idx_desc_t`, 64-byte aligned)

| Word / bytes | Bits | Field | Meaning |
| --- | --- | --- | --- |
| `w0` (`0..7`) | `1:0` | `op_mode` | `0 = SCORE_SELECT` (`P2`/`P3`), `1 = SCORE_ONLY` (`P1`), `2 = SELECT_ONLY`, `3 = MASK_ONLY` |
| `w0` (`0..7`) | `3:2` | `fmt` | `0 = MXFP4_E2M1` (`K64` + `UE8M0`), `1 = FP8_E4M3` (`D=128` + `FP32` key scale), `2 = FP32_EXT`, `3 = reserved` |
| `w0` (`0..7`) | `5:4` | `epilogue_op` | `0 = RELU_WSUM_CSA_ORD`, `1 = RELU_WSUM_DSA`, `2 = BLOCK_MAX`, `3 = EXTERNAL` |
| `w0` (`0..7`) | `6` | `tie_rule` | `0 = LARGER_ID` (DSA/CSA), `1 = SMALLER_ID` (MSA) |
| `w0` (`0..7`) | `7` | `nan_policy` | `0 = TRAP_ABORT` (abort group on non-finite score), `1 = CANONICAL_LOW` (order NaN below `-Inf`) |
| `w0` (`0..7`) | `10:8` | `row_log2` | `0..5` -> `R = 1 << row_log2` (`1..32`; `R<=16` for CSA/DSA, `R<=4` for `K=4,096` `3K` mode, `R<=32` for `BLOCK_MAX`) |
| `w0` (`0..7`) | `13:11` | `head_log2` | `0..6` -> `H = 1 << head_log2` (`1..64`; `0` for `BLOCK_MAX` & external modes) |
| `w0` (`0..7`) | `20:14` | `block_log2` | `0..7` -> `B = 1 << block_log2` (`1..128`; `0` for CSA/DSA/external, `7` for MSA `B=128`) |
| `w0` (`0..7`) | `33:21` | `k_val` | Top-K count `K` (`1..2,048` at `B_q=16`/`8`, up to `4,096` at `B_q=4`; `0` in `SCORE_ONLY` / `MASK_ONLY`) |
| `w0` (`0..7`) | `35:34` | `l2_hint` | `0 = CLASS0`, `1 = CLASS1`, `2 = CLASS2_STREAM_CAP` (default `2` for `K_idx`) |
| `w0` (`0..7`) | `37:36` | `qos_tier` | `0 = P0`, `1 = P1` (default `1` for required scans), `2 = P2`, `3 = reserved` |
| `w0` (`0..7`) | `45:38` | `prefetch_wm` | Tier-3 speculative prefetch trigger watermark (`0..100`%; `0` disables; default `70`) |
| `w0` (`0..7`) | `46` | `reserved_w0` | Reserved, must be `0` (deduplication is controlled solely by `andante_gather_desc_t.w0[60]`) |
| `w0` (`0..7`) | `47` | `paged_k_en` | `0` = contiguous `K_idx` plane; `1` = paged `K_idx` via `uint64_t k_page_ptrs[]` at `k_idx_ptr` |
| `w0` (`0..7`) | `63:48` | `seq_group_id` | Sequence/wave-front group ID for L2 elastic multicast (`0` = unicast) |
| `w1` (`8..15`) | `31:0` | `num_keys` | Unsigned total index Keys (`SCORE_*`), or candidate scores per row (`SELECT_ONLY`/`MASK_ONLY`) |
| `w1` (`8..15`) | `47:32` | `page_size` | Keys per physical page when `paged_k_en = 1` (`0` otherwise) |
| `w1` (`8..15`) | `55:48` | `layer_id` | Layer ID for L2 multicast disambiguation and TBO ordering |
| `w1` (`8..15`) | `63:56` | `cache_epoch` | KV/index cache epoch tag |
| `w2` (`16..23`) | `63:0` | `k_idx_ptr` | Contiguous `K_idx` base (`[N][64 B]` MXFP4 or `[N][128 B]` FP8), `uint64_t k_page_ptrs[]` physical page pointers (`paged_k_en=1`), or `float scores[R][N]` (`SELECT_ONLY`/`MASK_ONLY`) |
| `w3` (`24..31`) | `63:0` | `k_scale_ptr` | `UE8M0` Key scales (`[N][4 B]`) for CSA/MSA, `FP32` Key scales (`[N]`) for DSA, `uint64_t k_scale_ptrs[]` when `paged_k_en=1` (`0` if inline at `page_base + page_size * vec_bytes`), or `0` in external modes |
| `w4` (`32..39`) | `63:0` | `q_scale_ptr` | `UE8M0` Q scales (`[R][H][4 B]`) for CSA/MSA; `0` when folded into head weights (DSA) or external modes |
| `w5` (`40..47`) | `63:0` | `weight_or_thresh_ptr` | `float weight[R][H]` (`RELU_WSUM_*`), `float threshold[R]` (`MASK_ONLY`), or `0` (`BLOCK_MAX` / `SELECT_ONLY`) |
| `w6` (`48..55`) | `63:0` | `vis_bounds_ptr` | `16`-byte-aligned `uint32_t visible_count[R]` array read at descriptor admission |
| `w7` (`56..63`) | `31:0` | `row_stride_words` | Output stride in `uint32_t` words per row in `[idx_ring_dst]` (`>= K` in Top-K) |
| `w7` (`56..63`) | `47:32` | `ring_slot_id` | Target result-ring slot index (`g mod 4` or TBO buffer index) |
| `w7` (`56..63`) | `63:48` | `flags_resv` | Bit `0`: `1` if `[q_src]` is CTA SMEM else GMEM/L2; bit `1`: `1` if `[sync_obj]` is CTA `mbarrier` else global ticket; bits `15:2`: `0` |

### 2.2 Gather descriptor (`andante_gather_desc_t`, 64-byte aligned)

| Word / bytes | Bits | Field | Meaning |
| --- | --- | --- | --- |
| `w0` (`0..7`) | `1:0` | `delivery_mode` | `0 = L2_TARGETED` (default, `0 B` CTA SMEM), `1 = SMEM_PANEL_DIRECT` (replaces CTA staging inside `101,376 B` cap), `2..3 = reserved` |
| `w0` (`0..7`) | `3:2` | `kv_fmt` | `0 = CSA_FP8_BF16_SPLIT` (`576 B` payload + `8 B` scale footer), `1 = DSA_MLA_FP8` (`576 B`), `2 = DSA_MLA_BF16` (`1,152 B`), `3 = GENERIC_CONTIGUOUS` |
| `w0` (`0..7`) | `9:4` | `rows` | Number of query rows (`1..32`; `0` and `33..63` invalid) |
| `w0` (`0..7`) | `22:10` | `k_val` | Top-K count `K` (`1..4,096`) |
| `w0` (`0..7`) | `23` | `reserved_w0` | Reserved, must be `0` |
| `w0` (`0..7`) | `35:24` | `page_slots` | Slots per physical KV page (`64` for CSA `37,376 B` pages) |
| `w0` (`0..7`) | `47:36` | `slot_payload_bytes` | Payload bytes per slot (`576` for CSA/DSA FP8, `1,152` for BF16) |
| `w0` (`0..7`) | `59:48` | `footer_slot_bytes` | Scale footer bytes per slot (`8` for CSA; `0` if unscaled/inline) |
| `w0` (`0..7`) | `60` | `dedup_en` | `1` enables 48 KiB intra-tile hash deduplication |
| `w0` (`0..7`) | `61` | `spec_l2_prefetch_en` | `1` enables Tier-3 `P2` L2-only prefetch (subject to 2-bit GDDR7 backpressure) |
| `w0` (`0..7`) | `63:62` | `reserved_w0_hi` | Reserved, must be `0` |
| `w1` (`8..15`) | `31:0` | `footer_base_offset` | Byte offset of scale footer from page base (`36,864 = 64 × 576` for CSA; `0` if none) |
| `w1` (`8..15`) | `63:32` | `page_stride_bytes` | Total physical bytes per KV page (`37,376 = 64 × 584` for CSA) |
| `w2` (`16..23`) | `63:0` | `kv_blk_tbl_ptr` | `int32_t page_table[num_logical_pages]` mapping `id / page_slots` to physical page ID |
| `w3` (`24..31`) | `63:0` | `pool_base_ptr` | Base pointer of physical KV pool (e.g., `pools[1]` in [`batch.py`](../../experiments/level1-rtx5090/shared-baseline/batch.py)) |
| `w4` (`32..39`) | `63:0` | `idx_ring_src_ptr` | Pointer to CAE result-ring slot (`header + ids[R][K]`) |
| `w5` (`40..47`) | `63:0` | `remap_out_ptr` | Optional `(unique_ids, local_remap[R][K])` metadata pointer (`0` when SM reads IDs from ring directly) |
| `w6` (`48..55`) | `31:0` | `panel_stride_bytes` | Stride between alternating SMEM panels in Mode 2 (`>= 9,344 B` for `16 × 584 B` CSA; `0` in L2 mode) |
| `w6` (`48..55`) | `47:32` | `coalesce_win` | Page-coalescing reorder window depth (`<= 128`) |
| `w6` (`48..55`) | `55:48` | `layer_id` | Layer ID for address-space/cache disambiguation |
| `w6` (`48..55`) | `63:56` | `cache_epoch` | KV cache epoch tag |
| `w7` (`56..63`) | `63:0` | `reserved_meta` | Reserved, must be `0` |

### 2.3 Operand alignment, validation, and result-ring memory layout

- **Alignment & 64-bit bounds**: `desc_idx`, `desc_gather`, and `k_idx_ptr` require `64`-byte alignment (`128`-byte recommended for L2/GDDR7 sector efficiency); `idx_ring_dst` and `idx_ring_src_ptr` require **`32`-byte alignment** (matching 32 B sector writes); `q_src`, `k_scale_ptr`, `q_scale_ptr`, `weight_or_thresh_ptr`, `vis_bounds_ptr`, `kv_blk_tbl_ptr`, `pool_base_ptr` (`64`-byte recommended), and `remap_out_ptr` require `16`-byte alignment. Hardware evaluates all byte spans in full `64`-bit unsigned arithmetic prior to admission, rejecting overlapping source/destination ranges or invalid `(op_mode, fmt, epilogue_op, R, H, B, K)` tuples.
- **Result-ring format**: Let `header_bytes = 4 * max(4, R)` bytes (`uint32_t valid_count[max(4, R)]`, zeroed for `r >= R`), followed by `R` rows spaced by `4 * row_stride_words` bytes. In `SCORE_SELECT` / `SELECT_ONLY`, row `r` holds `min(K, visible_count[r])` ascending `int32_t` IDs (`0 <= id < visible_count[r]`) and `-1` (`0xFFFFFFFF`) tail padding. In `SCORE_ONLY`, row `r` holds `num_candidates` FP32 scores with `-Inf` (`0xFF800000`) for invisible candidates. In `MASK_ONLY`, row `r` holds little-endian `uint32_t` bitmasks (`bit i mod 32` of word `floor(i/32)` set iff `i < visible_count[r]` and ordered `score >= threshold[r]`; NaN clears the bit).
- **Empty prefix (`V = max(visible_count[r]) == 0`)**: With `num_keys > 0` and all `visible_count[r] == 0`, the CAE skips all `Q`, `K`, scale, weight, and score memory reads, writes the zero header and full padding (`-1` IDs, `-Inf` scores, or `0` mask words) to the ring slot, and publishes the completion ticket normally.

<a id="issue-and-visibility"></a>

## 3. Issue, Event Chaining, Visibility, Error, and Cancellation

1. **Elect-one submission & atomic reservation**: `andante.idx.async.launch` issues from one elected lane per warp (`elect_one_sync()`). The device dispatcher reserves `(ring_slot_id, gen_id)`, a completion ticket, and an idle CAE atomically; if busy, no architectural state changes and the caller may retry or yield. Submitting CTAs may exit immediately after launch without waiting for CAE completion.
2. **Event chaining & memory coherence**: `andante.gather.async.chain` binds `sync_idx` to `sync_kv`. Confirmed result-ring writes flush across the GPC crossbar to L2/device-memory coherence before `sync_idx` advances; likewise, confirmed Mode-1 Gather reads settle in L2 (or Mode-2 CTA SMEM) before `sync_kv` advances.
3. **Independent progress & generation wrap protection**: Pending completions, `andante.sync.wait`, and `andante.ring.release` make forward progress independently even if new submissions stall. Generation tags prevent wrapping onto any live `ring_slot_id`. Every released credit, Key slot, line tag, and ring slot becomes reusable on **`e + 1`** after its final acknowledgment on edge `e`.
4. **Error handling & cancellation**: When `nan_policy = TRAP_ABORT`, any non-finite input or intermediate score sets the group fault bit, halts undispatched tiles in that group, cancels any chained `andante.gather.async.chain` before issuing `P0` gathers, drains already-issued memory transfers back to their original tag generation, settles accepted `[sync_idx]` and `[sync_kv]` tickets with a non-zero error code so `andante.sync.wait` wakes cleanly without hanging, and lets software run the fallback scorer.

## 4. Workload parameter mapping

| Workload | `op_mode` / `fmt` / `epilogue_op` | `R` / `H` / `B` / `K` | `tie_rule` / `kv_fmt` | Ring bytes per group (`G=128`) |
| --- | --- | --- | --- | --- |
| **DeepSeek-V3.2 DSA** | `SCORE_SELECT` / `FP8_E4M3` / `RELU_WSUM_DSA` | `R=16` (`B_q=8` fallback), `H=64, B=1, K=2,048` | `LARGER_ID` / `DSA_MLA_FP8` | `8 × (64 + 4×16×2,048) = 1.00 MiB/slot` (`4.00 MiB` 4-slot ring) |
| **DeepSeek-V4-Flash CSA** | `SCORE_SELECT` / `MXFP4_E2M1` / `RELU_WSUM_CSA_ORD` | `R=16, H=64, B=1, K=512` | `LARGER_ID` / `CSA_FP8_BF16_SPLIT` | `8 × (64 + 4×16×512) = 256.5 KiB/slot` (`1.00 MiB` 4-slot ring) |
| **MiniMax M3 MSA** | `SCORE_SELECT` / `MXFP4_E2M1` / `BLOCK_MAX` | `R=32, H=1, B=128, K=15` | `SMALLER_ID` / `GENERIC_CONTIGUOUS` | `4 × (128 + 4×32×15) = 8.0 KiB/slot` (plus 1 forced local block in SW) |
| **Qwen QSA / SALE / P1** | `SELECT_ONLY`, `MASK_ONLY`, or `SCORE_ONLY` | `R<=16` (`K<=2,048`); `R<=4` (`K=4,096` / `MASK_ONLY`) | Configurable / `0` (`MASK_ONLY`) | `SELECT_ONLY`: `H_grp + 4GK`; `SCORE_ONLY`: `H_grp + 4GN`; `MASK_ONLY`: `H_grp + 4G × ceil(num_candidates/32)` (`H_grp = (G/R) × 4 × max(4,R)`) |

## 5. Outer-coarse / inner-fine cross-layer TBO kernel skeleton

```cpp
// Outer-Coarse / Inner-Fine Cross-Layer Two-Batch Overlap (TBO) for RTX 5090 (SM120)
// Coarse halves: B0 = tokens[0 .. M_half-1], B1 = tokens[M_half .. 2*M_half-1] (e.g., M_half = 2048).
// Inner CAE tiles: 16 queries/tile (CSA/DSA fast path); Gather-DMA defaults to Mode 1 (.l2).
// Note: Mode 2 (.smem) requires each consumer CTA to launch gather.async.chain with its own SMEM dst_ptr.
__global__ void andante_tbo_layer_step(
    const andante_idx_desc_t* __restrict__ idx_descs,     // [2 halves][num_tiles_per_half]
    const andante_gather_desc_t* __restrict__ g_descs,    // [2 halves][num_tiles_per_half]
    void* __restrict__ q_idx_buf[2],                      // [2 halves] prepared index Q
    void* __restrict__ idx_ring_slots[2],                 // double-buffered half-level ID slots
    uint64_t* __restrict__ idx_tickets[2],                // [2 halves][num_tiles_per_half]
    uint64_t* __restrict__ kv_tickets[2],                 // [2 halves][num_tiles_per_half]
    uint32_t seq_group_id, int layer_l, int num_tiles_half) {

    // 1. Register this sequence group in the 48-slice L2 elastic wave-front multicast directory.
    if (elect_one_cta() && elect_one_sync()) {
        andante_wave_ctrl(seq_group_id, ANDANTE_WAVE_JOIN);
    }

    // 2. Stage A (Dense Prologue): SM Tensor Cores project QKV + Q_idx/K_idx for B0 & B1 at layer_l,
    //    appending K_idx and KV caches, and synchronizing grid-wide visibility per half.
    dense_prologue_qkv_and_kidx(layer_l, /*half=*/0);
    grid_publish_fence(layer_l, /*half=*/0);
    if (elect_one_cta() && elect_one_sync()) {
        for (int t = 0; t < num_tiles_half; ++t) {
            // Retry wrapper loops on UINT64_MAX when the CAE dispatch queue is momentarily full.
            idx_tickets[0][t] = launch_idx_retry_gmem(
                &idx_descs[0 * num_tiles_half + t], q_idx_buf[0], idx_ring_slots[0], seq_len_b0(t));
            kv_tickets[0][t] = andante_gather_async_chain_l2(
                &g_descs[0 * num_tiles_half + t], idx_tickets[0][t], /*dst=*/nullptr);
        }
    }
    dense_prologue_qkv_and_kidx(layer_l, /*half=*/1);
    grid_publish_fence(layer_l, /*half=*/1);

    // 3. Same-Layer Overlap: Launch B1 CAE tiles, wait for B0 L2 readiness,
    //    then run B0 Sparse Attention + O-Proj + full-batch SwiGLU MoE on SMs.
    if (elect_one_cta() && elect_one_sync()) {
        for (int t = 0; t < num_tiles_half; ++t) {
            idx_tickets[1][t] = launch_idx_retry_gmem(
                &idx_descs[1 * num_tiles_half + t], q_idx_buf[1], idx_ring_slots[1], seq_len_b1(t));
            kv_tickets[1][t] = andante_gather_async_chain_l2(
                &g_descs[1 * num_tiles_half + t], idx_tickets[1][t], /*dst=*/nullptr);
        }
    }
    wait_half_tickets(kv_tickets[0], num_tiles_half);
    sparse_core_attention_sm120(layer_l, /*half=*/0, idx_ring_slots[0]);
    oproj_and_moe_grouped_gemm_sm120(layer_l, /*half=*/0); // >= ~143 tok/expert compute-dense

    // 4. Cross-Layer Lookahead: B0 at layer_l+1 depends only on B0(layer_l), never B1(layer_l).
    //    Recycle B0 ring slot (eligible on e+1) and launch B0(layer_l+1) CAE scans behind B1(layer_l).
    dense_prologue_qkv_and_kidx(layer_l + 1, /*half=*/0);
    grid_publish_fence(layer_l + 1, /*half=*/0);
    if (elect_one_cta() && elect_one_sync()) {
        andante_ring_release(/*ring_slot=*/0, /*gen_id=*/layer_l);
        for (int t = 0; t < num_tiles_half; ++t) {
            idx_tickets_next[0][t] = launch_idx_retry_gmem(
                &idx_descs_next[0 * num_tiles_half + t], q_idx_buf_next[0], idx_ring_slots[0], seq_len_b0_next(t));
            kv_tickets_next[0][t] = andante_gather_async_chain_l2(
                &g_descs_next[0 * num_tiles_half + t], idx_tickets_next[0][t], /*dst=*/nullptr);
        }
    }

    // Consume B1(layer_l) Attn + O-Proj + MoE concurrently with B0(layer_l+1) CAE scans.
    wait_half_tickets(kv_tickets[1], num_tiles_half);
    sparse_core_attention_sm120(layer_l, /*half=*/1, idx_ring_slots[1]);
    oproj_and_moe_grouped_gemm_sm120(layer_l, /*half=*/1);
    if (elect_one_cta() && elect_one_sync()) {
        andante_ring_release(/*ring_slot=*/1, /*gen_id=*/layer_l);
        // 5. Retire causal group from L2 wave-front multicast at kernel/group completion.
        andante_wave_ctrl(seq_group_id, ANDANTE_WAVE_LEAVE);
    }
}
```
