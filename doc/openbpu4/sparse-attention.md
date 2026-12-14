# Sparse attention on OpenBPU4

[Workload contracts](../workloads.md) · [Baseline ISA](supported_instructions.md) · [Andante offload](../andante-openbpu4/proposal.md) · [Acceptance](../andante-openbpu4/verification.md)

The [native baseline](proposal.md) computes each row with MMA, SIMT arithmetic and software Top-k. [Andante-OpenBPU4](../andante-openbpu4/README.md) indexes two adjacent rows per core. The [paired CSA implementation](../../experiments/level3-rtl/e12-kernel-performance/folded/) shares prepared bytes and a paged mixed-precision consumer. The general five-profile schedule below also covers software outside that bounded fixture. The [revision 1 replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) has a different BF16 consumer.

## Jobs and causal bounds

Take R, final length L and the active profile from the [RTL performance protocol](../andante-openbpu4/experiments.md). The table below describes the original five profiles. The [BF16 token diagnostic](#bf16-token-consumer) uses the same interface. Suffix row `r` sees `n = L − R + r + 1` original tokens. Use absolute positions from zero. `H` counts index heads, `k` counts **logical** winners and `V` is an exclusive prefix bound. All key vectors are shared across the row's H index heads. Every head has dimension 128. The host chooses the profile, layer and numerical implementation. The scan needs H, k and one V per row, independent of model identity.

| Row | H | k | V | Ordered main KV visits after selection | Maximum visits |
| --- | ---: | ---: | --- | --- | ---: |
| [GLM-5.3-Flash](../workloads.md#four-token-groups) | 32 | 512 | `n//4` | Expand each group b into `4b..4b+3`, then visit `4V..n−1` | 2,051 |
| [ERNIE-5.5-Flash-Preview](../workloads.md#individual-tokens) | 64 | 2,048 | `max(0,n−128)` | Remote tokens, then `[V,n)` from the local path | 2,176 |
| [Kimi K3.1 Pro](../workloads.md#individual-tokens) | 32 | 2,048 | `n` | Tokens in the list, shared by all 96 attention heads | 2,048 |
| [Mistral Large 4](../workloads.md#individual-tokens) | 32 | 2,048 | `n` | Tokens selected by this same full-index layer | 2,048 |
| [DeepSeek-V4-Flash CSA](../workloads.md#compressed-kv) | 64 | 512 | `min(prepared_entries,n//4)` | Local `[max(0,n−128),n)` first, then **one** compressed vector per ID | 640 |

For Kimi and Mistral, token `n−1` competes normally. For GLM, the 513th complete group at `n=2052` competes with its predecessors. For CSA, a local position and compressed ID with equal integers are separate reads in different pools. At `V=0` run the remaining tail, window or sink logic. Never translate a padding word. Generate each visit as a (pool, logical position) pair while filling a panel. Apply the request's own page table and per-head KV sharing rule only then.

On the native path assign suffix row r to `mhartid = r mod core_count`. Its owner can consume the list locally as soon as selection finishes. On the offloaded path assign [tiles](../andante-openbpu4/supported_instructions.md#request-completion) the same way, with one tile covering suffix rows `2t` and `2t+1` if present. Use each row's own bound. A Kimi tile at n=2,049 and 2,050 reads 129 key blocks once. In the last block the first row sees only ID 2,048 and the second sees IDs 2,048 and 2,049.

Keep each request's Q, weights, history, bounds and page versions alive until their last reader. Publish the appended data before use. Use copy-on-write for a partial block with live readers. A producer on another core needs a join and consumer cache invalidation. A local phase never synchronizes peers.

## Prepared index data

Take the [SM120 prepared inputs](../andante-sm120/programming-model.md#prepared-inputs) after model preprocessing. Preserve the quantized bytes and signed FP32 weights, including the agreed scaling. In particular perform Mistral normalization, SSMax query scaling and prescribed interleaved RoPE before packing. Use the all-head ERNIE profile. Published FP8 index variants and alternate reduction orders require separate comparisons.

Use **one common layout** for native and offloaded readers. Software flattens a mapped index history into logical order at cache construction and maintains it on append. Align the query array to 128 B and the key array to 64 B. Each 16-vector block contains two planes of 16 K64 halves. A key block is 1,088 B. A Q block adds a 64 B weight line for 1,152 B total. All numbers are little-endian. For row r within the submitted tile, use the following offsets. A native row starts at the same Q row address. Let i be the index within a 16-vector block and `z = d//64` for dimension d.

```text
Q_row   = Q_base + 72 * H * r
base    = Q_row + 1152 * (head // 16)   or   K_base + 1088 * (id // 16)
value   = base + 512*z + 32*i + (d % 64)//2    # even d in low nibble
scale   = base + 1024 + 4*i + d//32
weight  = base + 1088 + 4*i                    # Q only
```

Source dimension `d` in SM120's value layout is at `64*i + d//2`. Copy each 32 B half intact to the new offset. For example, vector 1's high half moves from 96 to 544. An address reinterpretation would pair the wrong halves. Grouping by half gives both aligned M8 operands and two heads or keys per 64 B [indexer line](../andante-openbpu4/proposal.md#programming-q-and-streaming-k). Store one UE8M0 byte per 32 consecutive E2M1 coordinates, in order. Codes 0 through 254 denote `2^(code−127)`. Back the whole final block even for one visible key. Charge unpacking, page flattening, duplicate updates and swizzling whenever they recur. Keep one-time history creation separate.

## Bit and list contract

The [SM120 scorer](../andante-sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) defines the target for each eligible (ID, head). Feed the **FP32 bits** from the low K64 with C=+0 to the high K64 as C. Observe both low and high results. Fail the request on an invalid scale, nonfinite weight or nonfinite live dot before ReLU. In particular, a maximum instruction can hide a NaN. Check every subsequent live FP result. Suppress invalid lanes before checking or reducing. An all-qualifying row still needs these checks.

```text
s[0..3] = +0
for g in increasing 0..H/8-1:
    for l in 0..3:
        x = 8*g + 2*l
        odd  = mul_rn(max(d[x+1],+0), w[x+1])
        pair = fma_rn(max(d[x],  +0), w[x], odd)
        s[l] = add_rn(s[l], pair)
score = add_rn(add_rn(s[0],s[1]), add_rn(s[2],s[3]))
```

Use binary32 nearest-even with gradual underflow at each indicated operation. Normalize either final zero to +0. For unsigned bits `x` use `rank = sign ? (~x & 0xffffffff) : (x ^ 0x80000000)`. Compare unsigned ranks, then logical IDs, both descending. Return exactly `min(k,V)` distinct signed i32 IDs in **ascending ID order**, then `−1` through slot `k−1`. Derive the count from the saved bound. Zero is valid.

The shared [native array](../../rtl/openbpu4/baseline/openbpu4_tc_dot_array.sv) selects `MX_GROUPED=1` for both E12 hardware configurations. Each active 32-term group contributes its exponent even when nonzero products cancel. Align and truncate each signed 16-term partial separately. Include zero C at its specified exponent and interpret scale code zero as −127. The [legacy Allegro mode](../allegro/rtl_specs/dot/blackwell_fp4_dot.md) uses a different activity test. See the [cutoff witnesses](../andante-openbpu4/verification.md#arithmetic) and the [grouped reference](../../test/openbpu4_andante/mxfp4_contract.py).

For a matched run qualify each implementation independently against both K64 boundaries and the ordered score. Use a qualified native leaf in **both** builds or charge a validated software implementation of any missing native arithmetic. The SRAM-CIM scorer must implement the reference directly. Keep current local-only results separate from matched comparisons.

## Native row kernel

For the specific CSA pair, see [native execution and storage](rtl-review.md#native-row-ownership). E12 uses a 64-key double buffer, complete group score stores and an in-place resident selector for up to 12,288 keys. The general schedule and addresses below describe a lower-capacity streaming alternative.

Use one owner warp as the minimal schedule. Branch uniformly. Compute lane predicates as data, mask stores as needed and restore `SIMTMASK=0xff` before commands. Check all command statuses. Abort a failed job without parking on any unsatisfied expectation. A multi-warp variant must preserve the same bytes, arithmetic and reader release. All addresses below are core-local SMEM offsets. Add `0x08000000` only for LSU accesses.

### Direct score windows

1. For `V>0` copy H/16 Q blocks from `Q_row` to `0xa000` with [TMA](supported_instructions.md#3-banked-smem-and-64-bit-1d-tma). For group `g` copy 1,024 value bytes at `K_base + 1088*g` into `0xc800` and load the trailing 64 B scale line via LSU into `0xcc00`. A 1,088 B copy cannot be expressed in whole 128 B TMA lines. Rounding it up would overread the last block. Check `WAIT_TMA` after copies and before reading Q or K or patching any masked destination. Neutralize dead key rows with zero data and unit scales, then `FENCE.ASYNC.SMEM` to order the LSU stores. Finish the previous group’s MMA reads before overwriting this panel.
2. Prepare the scales for both key octets `i=0,1`, all Q blocks `j=0..H/16−1` and both halves `z=0,1`. Use `ST16` at column 0 of row groups 1 and 2 for A and B scales, respectively. Initialize unused cells. Lane `r` writes the two bytes for half z in each cell's low 16 bits. For A use column `2i+z` for key `8i+r`. For B use `4j+2z+u` for head `16j+8u+r`, `u=0,1`. Encode `sa_col=2i+z` and `sb_col=4j+2z`. Load Q scales once per row. Keep both complete windows disjoint from D.
3. In i, j, z order, issue [M8N16K64](supported_instructions.md#2-m8-mma-descriptors-and-operand-layouts). A at `0xc800 + 512z + 256i` contains eight keys. B at `0xa000 + 1152j + 512z` contains 16 query heads. D is `(rg=0,col=16j)`. Use overwrite for z=0 and accumulate for z=1. Both stages use the same D. Set `fmt=2, n_code=1, a_tmem=0`.
4. Commit and join before reading or reusing a completed tile. In a checked schedule read low D before overwriting it, or prove live nonfinite propagation and independently capture both stages in verification. For final D, `LD16` gives one complete head block per key lane in `f0..f15`. Keep the four sums in `f16..f19` across two or four windows. Apply `FMUL.S`, `FMADD.S` and `FADD.S` in the order above. Do not alias live sums with another scale window. Mask padding and zero-extend rank words for RV64. Finish all readers before reusing D for the next octet. A full 16-key group uses `H/4` MMA commands and `H/8` final windows.

### Bounded software selection

Keep a row's best k after each batch of at most 2,048 consecutive ranks. The native kernel uses the following SMEM offsets. They are software allocations within the existing 64 KiB, with no indexer reservation for ranks or winners.

| SMEM range | Native row kernel | Offloaded consumer |
| --- | --- | --- |
| `[0x0000,0x2000)` | Up to 2,048 ordered i32 IDs | One joined row of IDs |
| `[0x2000,0x4000)` | Available to software | Available to software |
| `[0x4000,0x6000)` | Retained ranks | Free |
| `[0x6000,0x8000)` | Incoming ranks with implicit IDs | Free |
| `[0x8000,0xa000)` | 256 bins × 8 lane-private u32 counters | Free |
| `[0xa000,0xff80)` | Score staging, then [attention panels](#bounded-panel-schedule) | Attention panels |
| `[0xff80,0x10000)` | Free | Descriptor if submitting an independent tile |

For `V=0` skip Q and K and write k padding words. Otherwise use the direct windows above and clear the lane-private bins before each pass.

Visit old winners followed by the batch. Append if they fit. Otherwise find the kth largest rank with four most-significant-byte passes. In each pass count only the chosen prefix, at word `8*digit+lane`. Reduce each bin with XOR shuffles at 1, 2 and 4. Walk descending bins with one-based residual need. At the last digit drop the earliest `bin_count−need` equal ranks. A final stable pass keeps all greater and the remaining equal ranks. Incoming IDs are implicit. Compute equal and survivor prefixes with `SHFL.UP` at 1, 2 and 4, zeroing missing predecessors. Carry totals between vectors, load a whole vector before compacting in place and mask the tail. Only the best k from a prefix can win later. Any discarded candidate already has k outrankers. After the final merge pad the ID slot, fence and call the common consumer.

## Common attention

The [bounded software selector](#bounded-software-selection) places its list at offset zero. Use the consumer-specific offset for [V2 CSA](v2/csa.md#local-storage) and the [BF16 token port](#bf16-token-consumer). The native owner reads the fenced local list. After [successful request completion](../andante-openbpu4/supported_instructions.md#request-completion), an offloaded row's consumer copies `4 × k` bytes from `request_ids + 4 × k × r` for suffix row r to the same consumer-specific location with TMA. This takes 16 or 64 SMEM lines. Issue the copy without a barrier binding. Check its status and join `WAIT_TMA` before using the list. In both cases retain it through all head batches and the last reader. Pass the saved `min(k,V)`, pool mappings and row metadata to the same routine.

Keep the same layer, scaled logits, masks, active head count, cache bytes, quantization, reduction order, normalization and output layout in both paths. Pin these with the input fixture. Use separate binaries per profile if necessary. The 32 KiB instruction store has no LSU port. Account for constants, spills, stacks and code size.

| Profile | Full Main consumer obligations |
| --- | --- |
| GLM | 64-head sparse MLA over FP8 latent KV with the pooled expansion and tail. Return BF16. |
| ERNIE | The [64-head configuration](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/config.json) uses BF16 attention. Combine remote and local entries in one softmax and include the sink once in its denominator. |
| Kimi | BF16 sparse MLA. Reuse one selected list through all twelve eight-head batches. |
| Mistral | Use the [64-head full layer](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/9bc535781e2938f0cc827614ba863070ccf44591/config.json) with its configured FP8 latent KV and the same main-attention arithmetic. |
| CSA | 64 heads, 512 components, local then compressed, one softmax, denominator-only sink once, BF16 output and FP32 base-2 LSE per head. |

### Bounded panel schedule

Eight heads × 2,176 FP32 logits require 69,632 B, exceeding the entire 64 KiB TMEM. Process one eight-head group at a time over its shared KV stream. Split or mask groups with different KV. Stream logical tiles in the consumer's prescribed order, retaining only current logits, running state and output accumulators. Keep the logical reduction boundaries even when staging a tile in smaller pieces. The following working set leaves room for an issuer warp to submit tiles of another request.

| SMEM byte interval | Live contents |
| --- | --- |
| `[0xa000,0xc800)` | 40 aligned Q tiles, each 8 heads × 16 BF16. Use `0xa000+256j+32r+2t` for element t of row r in tile j. |
| `[0xc800,0xe800)` | 64 raw stripes of 128 B each. Stage up to 64 BF16 or 128 FP8 components per entry on each visit. |
| `[0xe800,0xe900)`, `[0xe900,0xed00)` | One 256 B A tile and up to 1,024 B of B columns for K16. |
| `[0xed00,0xf000)`, `[0xf000,0xff80)` | Packing scratch, then 3,968 B for 64 addresses, scales, masks and per-head state. Stream page entries. |

Use `rg=0` columns 0..63 for four transient M8N16 QK windows. When staging BF16 K16, pack B column t from the corresponding key stripe, issue increasing reduction slices and accumulate into the same D after the first. Mask invalid logits before max and sum. Use `rg=1` columns 0..511 for PV, `rg=2,3` for weight fragments or partials. Pack A from the tile's weights and B from transposed values, preserving the pinned accumulation order. Reload Q in slices beyond 640 components. For more than 512 result dimensions, replay the same logical tiles from the identical initial softmax state per output slice and write LSE once. Within each pass, staging boundaries cannot reset live state or introduce a new rounding point.

For an online consumer, combine a tile at the prescribed running maximum, rescale the prior denominator and numerator together, add the new weights and weighted values, then apply any sink and normalize once. Preserve the implementation's actual tree and rounding. A consumer requiring a global maximum can instead replay the list for the prescribed passes. A mapping or staging split must never normalize two lists independently.

Use 64 B aligned DDR coordinates and 128 B aligned SMEM destinations for whole TMA lines. Use LSU for exact residuals, scales and unaligned fragments. Only issue copies for live sources. On a fresh panel phase, `ARRIVE_EXPECT_TX` the total TMA bytes once, then issue the disjoint bound copies. With no TMA, omit that phase. Join their last ACKs, complete any LSU staging and execute `FENCE.ASYNC.SMEM` before MMA. Check the issuing warp's `MMA_COMMIT` and join its phase before overwriting operands. A commit covers writes to D. Also finish the last window or helper read before repurposing D. Use different phase slots for panel copies and MMA commits. End with `FENCE.GMEM` for output stores.

### Mixed precision

For CSA follow the [shared page layout](../workloads.md#csa-page-layout) and [consumer arithmetic](../workloads.md#csa-consumer-arithmetic). For each pool map the logical page and use slot `x=position%64` within it. A page holds `64*576` payload bytes followed by `64*8` footer bytes. Payload `576x` contains 448 E4M3 values and 64 BF16 rotary values. Footer `36864+8x` holds seven UE8M0 scales for groups of 64 and one ignored byte. One legal gather uses three 128 B TMA stripes at offsets 0, 128 and 256, 64 B via LSU at 384, and one 128 B rotary TMA at 448. Read footers via LSU. Revisit stripes for PV after QK. Treat the local and compressed lists as separate sequences of 64-entry tiles. Preserve dequantized BF16 QK, `1/sqrt(512)`, the `−1e30f` running base-2 maximum floor, tile-local FP8 weights and FP8 PV for the first 448 dimensions, and BF16 PV for the rotary 64. If all token weights vanish return zero and the sink logit in base two.

The V1 instruction set has no FP8 K32 command. Keep FP8 cache storage, decode E4M3 and scales in software, and perform the required conversions at their original boundaries. For exact K32 emulation group 32 products, unpack significands and signed exponents, align and reduce in the reference fragment order with incoming C and reproduce the reference pack before the next group. Use integer limbs where the SIMT FPU would introduce an extra rounding. Validate against native fragments, including scale application, saturation, subnormals and feedback. Two rounded K16 calls, or silently widening the whole consumer to BF16, do not establish this equivalence. The same rule applies to FP8 latent consumers and to any divergent K16 or softmax primitive. Charge emulation, replay and conversion to both paths. Until the consumer and its outputs pass differential tests this is a porting specification.

The [V2 CSA kernel](v2/csa.md) specifies the same workload on a proposed K32-capable core. It uses a different local memory map and a two-warp handoff protocol.

### BF16 token consumer

For the [dots3 diagnostic](../andante-openbpu4/experiments.md#bf16-diagnostic), use `H=64`, `k=2048` and `V=n`. Keep the [fixture's preparation](../workloads.md#additional-sm120-fixtures) and per-request token mapping. Charge any layout conversion. One 1,152 B record contains 576 BF16 values. V aliases the first 512. A 32-token slab fits the [V2 direct layouts](v2/isa.md#direct-b) with pitch nine, layout 2 for QK and layout 4 for PV. Retain the 32-token numerical boundary even if transfers are split.

One possible SMEM map after selector drain reserves `[0000,4800)` for queries, `[4800,d800)` for the 36 KiB slab, `[d800,f800)` for IDs and `[f800,10000)` for offsets, state and control, including the reserved submission row at `ff80`. The historical Native selector writes `[e000,10000)`. If retaining that destination, save the row outside SMEM, finish and fence selection, copy the overlapping list downward in ascending address order, fence, then restore control. Folded reloads directly into the new list. Wait for all ID transfers before reading them.

With one M8, keep logits and packed A, the running numerator and the independent PV result in separate TMEM groups. Initialize unused masses to valid zeros if using the 64-element BF16 PACK. Reduce each PV tile from +0 before correcting the running numerator. A mode-1 PACK allocates no sigma slot for UPDATE. Use a verified correction sequence and charge it in both arms. This port needs numerical and storage checks before timing.

## Capacity and comparison

Preflight each physical image with widened byte arithmetic. Include index blocks, each live `4 × R × k` byte ID array, the main pools and page tables, live Q and output heads, required LSE, metadata and lane-private spills. The U250 aperture is at most 4 GiB. Even CSA Q and BF16 output alone for 32 requests × 1,024 rows × 64 heads × 512 components consume 4 GiB. Stream suffix chunks, reclaim pages only after the last reader and retain isolated request histories. If the resident set still exceeds the aperture, run smaller functional cases or charge host transfers and launches explicitly. A capacity-limited sample cannot establish plateau throughput.

For [full evaluation](../andante-openbpu4/experiments.md#full-architecture-evaluation) use the [finite pair](../andante-openbpu4/experiments.md#paired-replay). Include recurring preparation through final visibility of all heads and any required LSE for **one fresh-index layer**. Count each original row once. Charge the offloaded path for ID writes, the request join, relaunch and ID reads. Retain native local consumption as the baseline. A separate native control can write and reload the same DDR array to isolate handoff costs. Report pair latency with identical inputs and a common consumer within each version. For a later sustained-throughput comparison replenish requests at the same active count and demonstrate a plateau on every path before reporting a throughput ratio. Keep isolated scan cycles, overlap counters, cold starts, one-time history construction, and reduced FPGA diagnostics separate.
