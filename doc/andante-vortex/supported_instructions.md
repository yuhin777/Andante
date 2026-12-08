# Andante instruction support

## 1. Software interface

The [Andante cluster architecture](proposal.md) extends the RV32F Vortex kernel ABI across a two-core cluster (`Core 0`, `Core 1`). Each core serves one active CTA, retains its private `64 KiB` local memory (SMEM) and `64 KiB` tensor memory (TMEM), and narrows its local Tensor Core to **BF16-only M32N64K16** with two command records per core. Both cores share one cluster-level sparse indexer and streaming Top-K engine backed by a 4-record cluster command queue and per-core 2-entry join FIFOs.

| Operation | Encoding or kernel interface | Supported behavior |
| --- | --- | --- |
| Cluster index submit | CUSTOM-0 (`0x0b`), funct7 `0x35`, funct3 `0`, integer `rd, rs1, rs2` (`vx_andante_submit`) | Converged 32-lane warp submits `SCORE_SELECT`, `SCORE_ONLY`, `SELECT_ONLY` or `MASK_ONLY` as a unicast or cluster broadcast. Lanes `0..7` of `rs1` and `rs2` supply the 16-word base descriptor. Extended `BLOCK_MAX` uses additional lanes for causal counts. Returns `0` in `rd` on valid acceptance, `UINT32_MAX` on malformed launch. |
| Cluster broadcast join | Same opcode and funct7, funct3 `1`, integer `rd, rs1, rs2` (`vx_andante_join`) | Converged 32-lane warp on the peer core registers `(dst_smem_offset, expected_bytes)` in `rs1` lanes `0..1` and `bar_id` in `rs2` lane `0` to receive a paired broadcast command's SMEM writeback and barrier event. Returns `0` in `rd` on valid acceptance, `UINT32_MAX` on locally malformed parameters. |
| Dense BF16 MMA | Same opcode and funct7, funct3 `3`, integer `rd, rs1, rs2` (`vx_blackwell_mma`) | BF16 M32N64K16 only (2 records per core). `VX_BLACKWELL_MXFP4` (`flags[0] = 1`) is unsupported and rejected with `UINT32_MAX`. |
| TMEM window load | Same opcode and funct7, funct3 `5`, `x0, rs1, x0` (`vx_blackwell_tmem_ld`) | Load 16 consecutive 32-bit cells per lane into `f0..f15`. |
| TMEM window store | Same opcode and funct7, funct3 `6`, `rd, rs1, x0` (`vx_blackwell_tmem_st`) | Store `f0..f15` per lane; return `0` in integer `rd` after all writes are acknowledged. |
| Indexer capacity query | CSR `0xCCE`, `vx_andante_config()` | The default configuration returns `(2048 << 16) + (4 << 8) + 64` (`0x08000440`, `[7:0]` = 64 K64 dot lanes paired into 32 D128 lanes, `[15:8]` = 4 cluster queue records, `[31:16]` = 2,048 winner pool entries). |
| TMEM capacity query | CSR `0xCCF`, `vx_blackwell_columns()` | Returns `512` columns (`64 KiB` per core). The CTA acquires TMEM on first use and releases it after outstanding work drains at retirement. |
| Descriptor packing | Vortex `WGATHER`, R4 opcode `0x2b`, funct3 `0`, funct2 `0` | Pack four words supplied by lane `0` across lanes `0..3` of one integer register (used by `vx_blackwell_mma`). |
| Global-to-local panel copy | Vortex DXA, `vx_dxa_issue_1d_wg` | Programmed descriptor slot, CTA barrier ID, SMEM destination pointer, and starting element coordinate. One completed copy settles one registered event. |
| Transaction synchronization | Vortex `barrier::expect_tx`, `arrive`, `wait` | Register expected events per issuing warp before launch. Each participating warp arrives once and waits on the phase returned by its own arrival. |

Each core dispatches funct3 `0` and `1` through a decoupled single-beat channel separate from the per-core Tensor Core issue path, so a warp waiting for a cluster command record, Top-K result slot, or join FIFO entry never blocks `vx_blackwell_mma`, TMEM windows, DXA, LSU, or ALU instructions from other warps on that core. Other funct3 encodings (`2, 4, 7`) under CUSTOM-0/funct7 `0x35`, per-core MXFP4 MMA, upstream WMMA/WGMMA, and PTX `tcgen05.*`, TMA, `mbarrier.*`, or `idx.*` forms are outside this ISA. See [Vortex Blackwell-style instruction support](../vortex_blackwell/supported_instructions.md) for unchanged BF16 MMA and TMEM register-window details.

<a id="descriptor-layout"></a>
## 2. Indexer descriptor and operand layout

`vx_andante_submit` issues one R-type instruction (`funct3 = 0`) from a converged 32-lane warp (`tmask == 0xFFFFFFFF`). The base descriptor occupies 16 words (`64 B`). Lanes `0..7` of `rs1` supply words `0..7`, and lanes `0..7` of `rs2` supply words `8..15`. In the extended geometry the same instruction uses additional lanes for the remaining row bounds. All fields are available at acceptance. Active lanes receive the uniform launch status in `rd`.

| Word | Register lane | Field | Meaning |
| --- | --- | --- | --- |
| `0` | `rs1[0]` | `cfg` | Operation mode, score reduction, broadcast, and geometry flags. |
| `1` | `rs1[1]` | `num_keys` | Unsigned total Keys (`SCORE_SELECT`, `SCORE_ONLY`), or total candidate scores per row (`SELECT_ONLY`, `MASK_ONLY`). |
| `2` | `rs1[2]` | `q_addr` | GMEM byte address of packed E2M1 Q `[R][H][64 B]`; must be `0` in `SELECT_ONLY` and `MASK_ONLY`. |
| `3` | `rs1[3]` | `q_scale_addr` | GMEM byte address of UE8M0 Q scales `[R][H][4 B]`; must be `0` in `SELECT_ONLY` and `MASK_ONLY`. |
| `4` | `rs1[4]` | `weight_addr` | GMEM byte address of FP32 head weights `float weight[R][H]`; used by `WEIGHTED_RELU` in `SCORE_*`. In `MASK_ONLY` it addresses FP32 thresholds `float threshold[R]`. All other uses require zero. |
| `5` | `rs1[5]` | `k_addr` | GMEM byte address of packed E2M1 Keys `[num_keys][64 B]` (`SCORE_*`), or row-major `float scores[R][num_candidates]` (`SELECT_ONLY`, `MASK_ONLY`). |
| `6` | `rs1[6]` | `k_scale_addr` | GMEM byte address of UE8M0 Key scales `[num_keys][4 B]`; must be `0` in `SELECT_ONLY` and `MASK_ONLY`. |
| `7` | `rs1[7]` | `dst_smem_offset` | Issuing core unsigned local SMEM byte offset from `VX_CSR_LOCAL_MEM_BASE`. |
| `8..11` | `rs2[0..3]` | `visible_count[0..3]` | Unsigned causal candidate bound per row `r = 0..3`; must be `0` for `r >= R`. |
| `12` | `rs2[4]` | `bar_id` | Issuing core packed 32-bit CTA barrier value returned by `barrier.id()`. |
| `13..15` | `rs2[5..7]` | `reserved[0..2]` | Reserved, must be `0`. |

For `R <= 4`, hardware ignores lanes `8..31` in both operands. For `R > 4`, lane `i` of `rs1` (`8..31`) supplies `visible_count[i - 4]` and lane `i` of `rs2` (`8..11`) supplies `visible_count[i + 20]`. Thus row 4 uses `rs1[8]`, row 27 uses `rs1[31]`, and rows 28 through 31 use `rs2[8..11]`. Each represented inactive row must supply zero. Hardware ignores `rs2[12..31]`. The intrinsic zeroes ignored lanes.

Word `0` (`cfg`) encodes the command mode and problem dimensions `R = 1 << row_log2`, `H = 1 << head_log2`, `B = 1 << block_log2`, and `K = k_select`:

| Bits | Field | Meaning |
| --- | --- | --- |
| `1:0` | `op_mode` | `0` = `SCORE_SELECT` (`P2`/`P3`), `1` = `SCORE_ONLY` (`P1`), `2` = `SELECT_ONLY`, `3` = `MASK_ONLY` (threshold externally supplied scores). |
| `2` | `reduce_mode` | `0` = `BLOCK_MAX` (`H` must be `1`), `1` = `WEIGHTED_RELU` (`B` must be `1`; must be `0` in `SELECT_ONLY` and `MASK_ONLY`). |
| `3` | `broadcast` | `0` = unicast to issuing core `c`, `1` = broadcast to `Core 0` and `Core 1` (pairs with one `vx_andante_join` on peer core `1 - c`). |
| `5:4`, `25` | `row_log2` | Low two bits in `cfg[5:4]`, high bit in `cfg[25]`. Values `0..5` encode `R = 1, 2, 4, 8, 16, 32`. Values `6..7` are invalid. `R > 4` requires `SCORE_SELECT` or `SCORE_ONLY` with `BLOCK_MAX`, `H = 1` and `B = 128`. |
| `8:6` | `head_log2` | `0..6` -> `H = 1 << head_log2` (`1..64`; must be `0` in `BLOCK_MAX` and both external-score modes), `7` -> invalid. `R * H <= 256` holds for all legal `(R, H)`. |
| `11:9` | `block_log2` | `0..7` -> `B = 1 << block_log2` (`1..128`; must be `0` in `WEIGHTED_RELU` and both external-score modes). |
| `23:12` | `k_select` | Unsigned Top-K count `K`. For `R = 1, 2, 4`, `SCORE_SELECT` and `SELECT_ONLY` support `1 <= K <= 2048 / R` (limits `2048, 1024, 512`). For `R = 8, 16, 32`, `SCORE_SELECT` supports `1 <= K <= 15`. `SCORE_ONLY` and `MASK_ONLY` require `K = 0`. |
| `24` | `prefer_small_id` | Top-K tie preference in `SCORE_SELECT` and `SELECT_ONLY`. On equal scores, `0` prefers the larger candidate ID and `1` prefers the smaller candidate ID. Must be `0` in `SCORE_ONLY` and `MASK_ONLY`. |
| `31:26` | `reserved` | Reserved, must be `0`. |

`vx_andante_join(dst_smem_offset, expected_bytes, bar_id)` issues `funct3 = 1` from a converged 32-lane warp (`tmask == 0xFFFFFFFF`) on the peer core:

| Register lanes | Field | Meaning |
| --- | --- | --- |
| `rs1[0]` | `dst_smem_offset` | Peer core unsigned local SMEM byte offset from `VX_CSR_LOCAL_MEM_BASE`. |
| `rs1[1]` | `expected_bytes` | Expected byte size `result_bytes` of the paired broadcast writeback. |
| `rs1[2..7]` | `reserved` | Reserved; must be `0`. |
| `rs2[0]` | `bar_id` | Peer core packed 32-bit CTA barrier value returned by `barrier.id()`. |
| `rs2[1..7]` | `reserved` | Reserved; must be `0`. |
| `rs1[8..31]`, `rs2[8..31]` | `ignored` | Ignored by hardware; set to `0` by the wrapper. |

Hardware evaluates all address and size bounds in 64-bit unsigned arithmetic before truncating addresses. Let `num_candidates = num_keys >> block_log2` and `header_bytes = 4 * max(4, R)`. The contiguous SMEM result occupies `result_bytes = header_bytes + 4 * R * words_per_row` bytes. Each row uses `K` words in the two Top-K modes, `num_candidates` words in `SCORE_ONLY`, and `(num_candidates + 31ULL) / 32` words (integer division) in `MASK_ONLY`.

| Operand or region | Units, layout and legal range |
| --- | --- |
| Candidate and causal counts | Require `num_keys > 0` and `(num_keys & (B - 1)) == 0`; for either external-score mode with `R > 1`, also require `(num_keys & 15) == 0` (`num_candidates` a multiple of `16`). Active rows (`0 <= r < R`) require `visible_count[r] <= num_candidates`; unused count fields require zero (through row 3 for `R <= 4`, through row 31 for `R > 4`). |
| MXFP4 Q and Key vectors (`q_addr`, `k_addr` in `SCORE_*`) | `64`-byte aligned (`(addr & 63) == 0`). Each D=128 vector occupies `64 B` in increasing `K = 0..127` order, with even `K` in bits `3:0` and odd `K` in bits `7:4` of byte `K / 2`. `Q` spans `64ULL * R * H` bytes and `Keys` span `64ULL * num_keys` bytes, each satisfying `(uint64_t)addr + bytes <= (1ULL << 32)`. `q_addr` must be `0` in `SELECT_ONLY` and `MASK_ONLY`. |
| UE8M0 scales (`q_scale_addr`, `k_scale_addr` in `SCORE_*`) | `16`-byte aligned (`(addr & 15) == 0`). Each vector uses four consecutive `UE8M0` bytes where byte `g` (`0..3`) scales `K = 32g .. 32g + 31`. `Q` scales span `4ULL * R * H` bytes and `Key` scales span `4ULL * num_keys` bytes, each with `(uint64_t)addr + bytes <= (1ULL << 32)`. Both must be `0` in `SELECT_ONLY` and `MASK_ONLY`. |
| Head weights or thresholds (`weight_addr`) | For `SCORE_*` with `WEIGHTED_RELU`, `16`-byte aligned row-major `float weight[R][H]` (`4ULL * R * H` bytes) with `(uint64_t)weight_addr + bytes <= (1ULL << 32)`. For `MASK_ONLY`, use a 16-byte-aligned FP32 `threshold[R]` with `(uint64_t)weight_addr + 4ULL * R <= (1ULL << 32)`. Otherwise must be `0`. |
| Candidate scores (`k_addr` in `SELECT_ONLY` and `MASK_ONLY`) | `64`-byte aligned row-major IEEE-754 `float scores[R][num_candidates]` (`4ULL * R * num_candidates` bytes) with `(uint64_t)k_addr + bytes <= (1ULL << 32)`. When `R > 1`, `(num_keys & 15) == 0` keeps every row base `k_addr + 4 * r * num_candidates` `64`-byte aligned for the `64 B` burst loader. |
| SMEM output (`dst_smem_offset`) | `16`-byte aligned (`(dst_smem_offset & 15) == 0`) with `(uint64_t)dst_smem_offset + result_bytes <= min(LOCAL_MEM_BYTES, 65536ULL)`. The first `header_bytes` hold `int32_t valid_count[max(4,R)]`, equal to `min(K, visible_count[r])` in Top-K modes or `visible_count[r]` in `SCORE_ONLY` and `MASK_ONLY` for `0 <= r < R`, and `0` for `R <= r < 4`. Bytes `header_bytes .. result_bytes - 1` hold row-major `int32_t ids[R][K]` with selected candidate IDs (`0 <= cand_id < visible_count[r]`) in ascending `cand_id` order and `-1` (`0xFFFFFFFF`) tail padding (`SCORE_SELECT`, `SELECT_ONLY`), or row-major `float scores[R][num_candidates]` with `-Inf` (`0xFF800000`) for `cand_id >= visible_count[r]` (`SCORE_ONLY`), or row-major little-endian `uint32_t mask[R][words_per_row]` (`MASK_ONLY`). |

A well-formed descriptor may have `visible_count[r] == 0` in every row even though `num_keys > 0`. Validate the declared ranges as usual. In that case no mode reads any GMEM operand. For each enabled target, write the zero header and the full per-row payload of padding IDs, −Inf scores or zero mask words before delivering its event. When there are no declared candidates (`num_keys == 0`), software handles the empty history directly and skips the command, matching join and event registrations.

In `MASK_ONLY`, candidate `i` maps to bit `i % 32` of word `i / 32` in its row. Set the bit exactly when `i < visible_count[r]` and the ordered FP32 comparison `scores[r][i] >= threshold[r]` holds. Either operand being NaN clears the bit. Write zeros for invisible candidates and unused high bits in the last word. With an empty visible prefix every payload word in that row is zero. The header counts eligible candidates before thresholding. Mask width follows the declared candidate count and SMEM bound independently of winner-pool capacity.

Top-K applies the tie preference to equal numeric scores (including signed zeros) and to pairs of NaNs. Numeric scores outrank NaNs. The output IDs remain in ascending ID order for either preference. For the MiniMax M3 MSA fixture with a total budget of 16 blocks, set `visible_count[r]` to the number of historical blocks preceding row `r`'s local block. P2/P3 select up to 15 historical blocks with `k_select = 15` and `prefer_small_id = 1`. P1 uses `SCORE_ONLY` with both fields zero and applies the same historical selection in software. If every active row has empty history, both cores skip the historical command and its `SUBMIT`, `JOIN` and barrier registrations, and use each row's local block directly. Otherwise append the local block ID in software after each participating core's result barrier, including for a row with zero historical winners. Each row then has `min(15, visible_count[r]) + 1` selected blocks. Attention applies the causal token mask within the local block so the query sees only its prefix through the current token.

For small K, the selector time-multiplexes the update logic across independent row states. For large K, two shared merge engines service up to four logical rows in the 2,048-entry winner pool. Software uses the row and K limits in the descriptor table for either schedule. For example, an MSA group of 32 independent query rows at `K = 15` writes 32 counts and 480 ID words (2,048 B). CSA with four rows at `K = 512` writes four counts and 2,048 ID words (8,208 B). Broadcasting duplicates the complete result on each enabled core. The kernel assigns rows or attention heads to consumers according to the workload.

Each SMEM output transfer covers enabled words in one aligned 128-byte DMA line. A result that crosses a line boundary takes separate transfers on each side, independently for the leader and peer destination offsets. Only words in the result interval are written.

<a id="issue-and-visibility"></a>
## 3. Issue, broadcast rendezvous, rejection and visibility

Register one completion event per accepted command on the participating core's CTA barrier before issue. On the submitting core `c`, the issuing warp calls `expect_tx(1)` and non-blocking `arrive()` before executing `vx_andante_submit`. For a broadcast command (`cfg.broadcast == 1`), the participating warp on peer core `1 - c` likewise calls `expect_tx(1)` and `arrive()` on its own CTA barrier before executing `vx_andante_join`. Other warps participating in the same local phase arrive once and register only events they themselves issue. Each warp waits on the phase returned by its own arrival, and software must wait for all participants to leave a barrier phase before reusing that barrier slot.

Before issuing `vx_andante_submit`, software must complete and fence (`vx_fence()`) any prior device stores to the referenced GMEM buffers (`Q`, `Q` scales, head weights, `Key` vectors and `Key` scales, external candidate scores or mask thresholds) and keep those GMEM inputs immutable until barrier completion (on both cores for a broadcast). Keep all external SMEM readers and writers (`DXA`, `LSU`, and `vx_blackwell_mma`) out of `[dst_smem_offset, dst_smem_offset + result_bytes)` from `vx_andante_submit` through barrier wait on the submitting core, and out of `[dst_smem_offset, dst_smem_offset + expected_bytes)` from `vx_andante_join` through barrier wait on the peer core. Once `barrier.wait(phase)` returns, the SMEM header and payload are directly visible to `LSU` loads on that core. The kernel owns that local copy through its final reader. Give overlapping commands disjoint local result ranges, or finish every reader of the old contents before posting a new local `SUBMIT` or `JOIN` for the same range.

Accepted `vx_andante_submit` descriptors enter the shared 4-record Cluster Command Queue. Accepted `vx_andante_join` requests on core `p` enter `join_fifo[p]` (2 entries). A fifth `SUBMIT` stalls its issuing warp while all four records are occupied. A statically valid Top-K `SUBMIT` also needs one of two internal 8,208-byte result slots, reserved atomically with its record. With two occupied slots, a third valid Top-K command waits even if a record is free. `SCORE_ONLY`, `MASK_ONLY` and statically malformed commands need only a record. After selection, the indexer copies the counts and sorted IDs for all rows into the reserved slot. A unicast whose last SMEM write is granted on edge `w` makes its slot reusable on `w + 1`. A broadcast with two writable targets uses the later of their final grants for `w`. If pairing on edge `p` suppresses the peer, the first reuse edge is `max(p, w_leader) + 1`. A stalled barrier or an active software reader holds no internal ID slot.

A third `JOIN`, including a locally malformed one, stalls its issuing warp while both FIFO entries are occupied. A broadcast from core `c` pairs with the peer FIFO on core `1 - c` in broadcast acceptance order, consuming one FIFO head per broadcast. Pairing uses FIFO position alone. Neither a barrier ID nor an output size identifies the intended group. If the peer posts Y's 80-byte join before X's for two 80-byte broadcasts submitted X then Y, both joins can return success and each peer buffer receives the other group's IDs. Either side may be accepted first. Pairing on rising edge `e` transfers the peer SMEM offset, expected size, CTA barrier ID and local-validity state to the cluster record and pops the FIFO head. That FIFO entry becomes reusable on `e + 1`. Unicasts bypass the join FIFOs. A cluster record becomes reusable on `e_retire + 1`, where `e_retire` transfers its last required barrier event after the corresponding writes.

At `SUBMIT` acceptance, a unicast reserves its leader's position in completion order, and a broadcast reserves positions for **both** cores, including the peer of an unpaired broadcast. A target's event can transfer on the edge after its last SMEM write grant at the earliest. A suppressed peer's event becomes eligible on `p + 1` after pairing on `p`. Each target holds its event until accepted, after the events of all earlier records targeting that core. For example, a peer unicast accepted after an unpaired broadcast must wait to deliver its barrier until the broadcast pairs and delivers its peer barrier. A `JOIN` alone reserves no cluster completion position. The peer CTA attaches when its `JOIN` is accepted, with ownership passing from its FIFO entry to its paired record.

For a valid broadcast `SCORE_SELECT` or `SELECT_ONLY`, the leader may select and finish its writeback and event before the peer joins. Hardware retains the result for the peer. Both `SCORE_ONLY` and `MASK_ONLY` use bounded row-line buffers to stream their output to SMEM without an ID slot or rank scratch. A broadcast in either mode waits for its matching `JOIN` before fetching any input, processing scores, staging a header or writing output. These actions become eligible on the edge following pairing. At pairing, the command determines which destinations will receive the stream. Each participating core receives its event after its own required writes. See the [issue and overlap traces](proposal.md#issue-traces) for cycle examples.

Rejection preserves barrier accounting when software follows the cooperative issue rules below, supplies a valid registered CTA barrier (`rs2[4]` for `SUBMIT`, `rs2[0]` for `JOIN`), and supplies a defined `cfg.broadcast` bit (`rs1[0][3]` for `SUBMIT`).

- **Malformed unicast `SUBMIT` (`cfg.broadcast == 0`)**: Any `SUBMIT` failing `tmask == 0xFFFFFFFF`, reserved-zero checks, mode/geometry cross-checks (including `(num_keys & 15) == 0` in either external-score mode with `R > 1`), causal bounds, pointer zeroing, alignment, or 64-bit GMEM/SMEM range bounds waits for a free cluster record, returns `UINT32_MAX` in `rd`, performs no GMEM or SMEM accesses, and settles the submitting core's barrier in Cluster Command Queue acceptance order.
- **Malformed broadcast `SUBMIT` (`cfg.broadcast == 1`)**: Returns `UINT32_MAX` in `rd` on submitting core `c`, occupies a cluster record, still pairs in FIFO order with and pops one `vx_andante_join` from `join_fifo[1 - c]`, performs no GMEM reads and no SMEM writes on either core, and settles both the leader's barrier and the peer's join barrier in Cluster Command Queue acceptance order.
- **Locally malformed `JOIN` or `expected_bytes != result_bytes`**: A `JOIN` failing `tmask == 0xFFFFFFFF`, reserved-zero checks (`rs1[2..7]`, `rs2[1..7]`), `16`-byte `dst_smem_offset` alignment, `expected_bytes >= 20`, `4`-byte `expected_bytes` alignment, or `(uint64_t)dst_smem_offset + expected_bytes <= min(LOCAL_MEM_BYTES, 65536ULL)` returns `UINT32_MAX` in `rd` at acceptance and enters `join_fifo[p]` marked invalid until paired and popped. A locally malformed `JOIN`, or a locally valid `JOIN` (`rd == 0`) with a size mismatch at rendezvous, suppresses peer SMEM writes. A valid leader still writes its full result. Each target receives its event at its reserved position, so the leader can finish independently of peer suppression.

Each core `c` tracks `andante_busy[c]` alongside `blackwell_backend_busy` in `VX_cta_dispatch`. The busy signal covers an unaccepted local ingress entry, an accepted local `JOIN` in the FIFO, and pending local writes or barrier transfer on a record owned by the local CTA. A submitting CTA owns its side at `SUBMIT` acceptance. A peer CTA owns its side from `JOIN` acceptance through peer barrier delivery. An unpaired broadcast reserves peer completion order without attaching a peer CTA or asserting peer busy by itself. Once a CTA has drained all its local obligations, it may retire while the peer finishes the broadcast.

For a cooperative epoch, choose one broadcasting core and its peer. Before CTA exit, issue exactly one peer `JOIN` per broadcast, including malformed launches, in the same logical order and wait for every local result barrier. Drain all epoch commands, matching joins and barrier phases on both cores before exchanging roles. Use distinct local barrier IDs for concurrent phases. When the peer mixes `JOIN` with unicast `SUBMIT`, it must issue the joins needed for progress before any potentially blocking `SUBMIT` or barrier wait. A sufficient schedule posts all planned joins in FIFO order before peer unicasts or waits, with the leader able to issue the corresponding broadcasts independently and peer writeback able to release result slots. A peer may instead join and wait one group at a time if the matching broadcast is independently reachable and completing that wait cannot require a later join. Otherwise a full command queue or an older unpaired broadcast's reserved peer completion can strand the issuing warp before its required `JOIN`.

## 4. Per-core BF16 Tensor Core and TMEM windows

Relative to [Vortex Blackwell-style instruction support](../vortex_blackwell/supported_instructions.md), each core keeps its two-record asynchronous MMA queue and private `64 KiB` TMEM (`32 rows × 512 columns`, `vx_blackwell_columns() == 512` via CSR `0xCCF`), but narrows `vx_blackwell_mma` (`funct3 = 3`) to **BF16 M32N64K16** (`VX_BLACKWELL_BF16`, `flags[0] = 0`). `VX_BLACKWELL_ACCUMULATE` (`flags[1]`), `VX_BLACKWELL_N64` (`flags[3:2] = 0`), and `VX_BLACKWELL_A_TMEM` (`flags[4]`) retain their baseline encodings and `Δ`-slice TMEM RAW rules, and `scale_a` and `scale_b` are ignored.

Block-scaled MXFP4 dot products execute exclusively on the shared cluster indexer. Any per-core `vx_blackwell_mma` launch with `VX_BLACKWELL_MXFP4` (`flags[0] = 1`) is rejected as malformed: it waits for a free per-core MMA record, returns `UINT32_MAX` in `rd`, performs no SMEM or TMEM operand access, and settles its one registered CTA barrier event in per-core MMA acceptance order. `vx_blackwell_tmem_ld` (`funct3 = 5`) and `vx_blackwell_tmem_st` (`funct3 = 6`) are unchanged.

## 5. Kernel example

### Mapping winner IDs to KV data

The returned ID is the zero-based candidate index in the submitted range. Read each row's valid prefix, then apply its causal and forced-local rules. Rows may have different lists.

Native scoring consumes two dense GMEM Key planes in logical order, with vector `j` at `k_addr + 64*j` and its scales at `k_scale_addr + 4*j`. A paged, scattered, interleaved or differently quantized index cache requires software to expose both planes in the specified layout before submit. Use an existing compatible logical view, or translate, pack and fence a staging buffer. Include any preparation, traffic and storage in the comparison. The later gather of **selected attention KV** uses the attention cache's own maps.

Alternatively, process contiguous, aligned scoring subranges with `SCORE_ONLY` and merge their scores in software. A tile starting at candidate `o` with `n` candidates starts at Key `o * B`, contains `n * B` Keys and uses row bound `min(n, max(0, visible_count[r] - o))` in mathematical integers. Preserve whole blocks and the base alignments of both planes, staging a tile if necessary. For external multi-row scores, pack each tile at its own declared row stride, padding the stride to 16 candidates and excluding padding with the row bounds. Rank visible pairs by score and **global ID** `o + i` using the command's tie rule. Keep the global K and sort their IDs in ascending order for attention. Tile Top-K IDs alone lose the cross-tile score order. At K=1 two one-candidate tiles both return local ID 0 whether their scores are (1,2) or (2,1), but the global winner changes.

| Workload | Logical item and kernel mapping |
| --- | --- |
| MiniMax M3 MSA | Batch a supported power-of-two row count from one sequence and GQA group sharing the same index Keys. Historical ID `b` expands to the 128 original tokens `[128*b, 128*(b+1))`. Append each row's own local block and mask tokens after its query. The kernel may invert row lists to reuse a physical KV tile across rows while preserving each row's eligible set and accumulation order. |
| Qwen QSA | A selected compressed index key `b` names the four original K/V tokens `[4*b, 4*(b+1))`. For a visible prefix of `n` tokens, select up to 512 complete blocks, then include `[4*floor(n/4), n)` when nonempty. A candidate-ID replay can use `SELECT_ONLY` on supplied scores. Replaying FP8-derived scores requires the software producer to provide them as FP32. |
| DeepSeek V4 CSA | For the 4:1 `WEIGHTED_RELU` fixture at zero-based query position `q`, set `visible_count = min(num_keys, floor((q+1)/4))`, `K = 512` and `prefer_small_id = 0` (larger ID wins a tie). Each selected ID `b` addresses **one compressed KV vector**. Separately gather original tokens in `[max(0,q+1-128), q+1)` through the local cache's own map. |

For a SALE-style replay, software supplies final FP32 tile scores from its INT4 scorer and one threshold per row. `MASK_ONLY` compares those scores and packs the surviving tile bits. The kernel applies any mandatory local or causal tile rules and maps bits to KV tiles. Alternatively, `SCORE_ONLY` exposes the indexer's D128 MXFP4 reduction results for software processing. For a reference scorer with a different width, packing or reduction, software can replay its FP32 candidate scores through `SELECT_ONLY` when the row, K and layout limits above apply. This tests selection on that source arithmetic.

For a paired native baseline/P1/P2/P3 comparison, use the same two-pass K64 dot, specified FP32 reduction order, visibility and tie rule throughout. A source scorer with different intermediate rounding or head reduction can change a cutoff even with identical quantized inputs. [Native score arithmetic](proposal.md#3-dot-and-score-production)

For a paged cache with `P` entries per page in the chosen KV domain, logical entry `u` maps to `page_table[u / P]` and in-page entry `u % P`. Add the KV group, plane (K or V), and panel offsets using the cache's actual byte strides. Split ranges at page boundaries. Coalesce runs only when their translated sources and destination layout are contiguous and a programmed DXA descriptor covers the transfer. Convert each aligned byte displacement from the descriptor base to a starting **element** coordinate. Software owns page translation, run construction, and the row-to-output association. The indexer writes plain candidate IDs.

### DXA copy barrier batches

Count one completion event for each `vx_dxa_issue_1d_wg` the kernel will issue on the local CTA's copy barrier. Count after page splits, K/V plane and panel expansion, reuse and coalescing. A selected ID can require several issues, and one issue can serve several IDs or rows.

The pinned Vortex configuration sets `VX_CFG_MAX_BAR_EVENTS = 32`. For the Andante geometry the five-bit `size_m1` field encodes a single `expect_tx(n)` as `n - 1` for `1 <= n <= 32`. Passing 0 encodes 32 events and passing 33 encodes one. Registrations from all issuing warps add to the same barrier slot's pending count. Keep the total outstanding at or below the configured limit of 32, including when each individual call fits. [Vortex configuration](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/VX_config.toml#L50) · [Field width](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/VX_gpu_pkg.sv#L86) · [Count encoding](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_wctl_unit.sv#L142-L160) · [Pending count and phase update](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_bar_unit.sv#L86-L114)

Batch the issue list to fit the copy barrier's configured event limit. On a dedicated v1 copy barrier, a full batch contains 32 copies. For each nonempty batch, each issuing warp registers its own positive copy count once before its arrival. Every participating warp, including one with no copies assigned, calls `arrive()` once. Each issuer launches its assigned copies with that barrier ID after its arrival. Every participant calls `wait()` with the phase returned by its own arrival. Reuse the slot for the next batch only after all participants have left that phase. An empty list skips the copy phase entirely. With full batches, 33 copies take two phases (32 and 1) and 512 copies take 16 phases of 32.

Keep each copy's GMEM source stable and reserve its SMEM destination through the batch wait. Keep result IDs live until their last reader and release a staged panel for overwrite only after its last consumer finishes, including an asynchronous MMA reading it. Batches may overlap on distinct local barrier slots with independently owned destination buffers. A consumer that needs data from several batches waits for each contributing phase.

### Two-core cooperative QK example

The synthetic `P3` example uses one 32-lane warp per CTA, with `Core 0` handling attention heads `0..31` and `Core 1` heads `32..63`. Each candidate has one D128 MXFP4 index Key and names one prepacked 64-token BF16 K panel group. One query row has 64 index heads (`WEIGHTED_RELU`, `R = 1, H = 64, B = 1, K = 16`). The broadcast supplies both CTAs with the same selected group IDs. The example computes `Q · K^T` logits, which are the input to subsequent softmax and value accumulation. During group `g`, it posts only group `g + 1` into the other SMEM slot.

The caller reserves 4,096 bytes of 128-byte-aligned SMEM per CTA. Slots 0 and 1 of each core's DXA are preprogrammed with **4-byte elements** at the bases of contiguous packed BF16 arrays `Q[num_groups][2][8][32][16]` and `K[num_blocks][8][64][16]`. The innermost axis contains BF16 numbers in increasing depth order, two per DXA element. A Q panel (`group, core, K16 slice`) is 1,024 B or 256 elements. A K panel (`block ID, K16 slice`) is 2,048 B or 512 elements. These are the respective fixed DXA transfer sizes. Both arrays fit the programmed descriptor bounds, including the largest coordinate plus its transfer. The caller also supplies the immutable, aligned scoring inputs, `visible_blocks[num_groups]`, writable `logit_bits[num_groups][16][64][64]` and `status_out[2]`. All byte addresses and coordinate calculations below must fit their 32-bit operands. The example's identity block mapping uses contiguous panels. The paged mapping above generalizes its coordinate calculation.

```cpp
#include <stdint.h>
#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include "vx_blackwell.h"

#define VX_CSR_ANDANTE_CONFIG 0xCCEu
#define VX_ANDANTE_INVALID    UINT32_MAX

enum vx_andante_op_mode : uint32_t {
    VX_ANDANTE_SCORE_SELECT = 0u,
    VX_ANDANTE_SCORE_ONLY   = 1u,
    VX_ANDANTE_SELECT_ONLY  = 2u,
    VX_ANDANTE_MASK_ONLY    = 3u
};

enum vx_andante_flags : uint32_t {
    VX_ANDANTE_BLOCK_MAX       = 0u << 2,
    VX_ANDANTE_WEIGHTED_RELU   = 1u << 2,
    VX_ANDANTE_BROADCAST       = 1u << 3,
    VX_ANDANTE_PREFER_SMALL_ID = 1u << 24
};

static inline constexpr uint32_t vx_andante_cfg(
    uint32_t op_mode, uint32_t flags, uint32_t row_log2,
    uint32_t head_log2, uint32_t block_log2, uint32_t k_select) {
    return (op_mode & 3u) | flags | ((row_log2 & 3u) << 4) |
           ((row_log2 & 4u) << 23) |
           ((head_log2 & 7u) << 6) | ((block_log2 & 7u) << 9) |
           ((k_select & 0xFFFu) << 12);
}

static inline uint32_t vx_andante_config(void) {
    return (uint32_t)csr_read_nv(VX_CSR_ANDANTE_CONFIG);
}

struct vx_andante_desc_t {
    uint32_t cfg;
    uint32_t num_keys;
    uint32_t q_addr;
    uint32_t q_scale_addr;
    uint32_t weight_addr;
    uint32_t k_addr;
    uint32_t k_scale_addr;
    uint32_t dst_smem_offset;
    uint32_t visible_count[4];
    uint32_t bar_id;
    uint32_t reserved[3];
};

static_assert(sizeof(vx_andante_desc_t) == 64u, "Andante base descriptor size");

// For R > 4, extra_counts[i] describes row 4+i. A null pointer supplies zeros.
static inline uint32_t vx_andante_submit(const vx_andante_desc_t* desc,
                                         const uint32_t* extra_counts = nullptr) {
    const uint32_t lane = vx_thread_id();
    const uint32_t row_log2 = ((desc->cfg >> 4) & 3u) | ((desc->cfg >> 23) & 4u);
    const uint32_t rows = 1u << row_log2;
    uint32_t w0 = 0u, w1 = 0u;
    if (lane < 8u) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(desc);
        __builtin_memcpy(&w0, bytes + 4u * lane, 4u);
        __builtin_memcpy(&w1, bytes + 4u * (lane + 8u), 4u);
    } else if (extra_counts && rows <= 32u) {
        if (lane - 4u < rows)
            w0 = extra_counts[lane - 8u];
        if (lane < 12u && lane + 20u < rows)
            w1 = extra_counts[lane + 16u];
    }
    uint32_t status;
    __asm__ volatile (
        ".insn r 0x0b, 0, 0x35, %[status], %[w0], %[w1]"
        : [status] "=r"(status)
        : [w0] "r"(w0), [w1] "r"(w1)
        : "memory");
    return status;
}

static inline uint32_t vx_andante_join(uint32_t dst_smem_offset,
                                       uint32_t expected_bytes,
                                       uint32_t bar_id) {
    const uint32_t lane = vx_thread_id();
    const uint32_t w0 = (lane == 0u) ? dst_smem_offset
                      : ((lane == 1u) ? expected_bytes : 0u);
    const uint32_t w1 = (lane == 0u) ? bar_id : 0u;
    uint32_t status;
    __asm__ volatile (
        ".insn r 0x0b, 1, 0x35, %[status], %[w0], %[w1]"
        : [status] "=r"(status)
        : [w0] "r"(w0), [w1] "r"(w1)
        : "memory");
    return status;
}

template <typename F>
__attribute__((noinline)) static void from_issuer(F issue) {
    if (vx_thread_id() == 0u)
        issue();
}

struct p3_args_t {
    uint32_t num_groups, num_blocks;
    uint32_t idx_q_addr, idx_q_scale_addr, idx_weight_addr;
    uint32_t idx_k_addr, idx_k_scale_addr;
    const uint32_t* visible_blocks;
    uint32_t* logit_bits;
    uint32_t* status_out;
};

void p3_cooperative_qk(uint8_t* local, const p3_args_t* args) {
    constexpr uint32_t kSelect = 16u;
    constexpr uint32_t kResultBytes = 16u + 4u * kSelect; // 80 B (16 B header + 16 IDs)
    const uint32_t core = csr_read_nv(VX_CSR_CORE_ID);    // 0: heads 0..31, 1: heads 32..63
    const uint32_t lane = vx_thread_id();
    const uint32_t base = uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
    const uint32_t idx_off[2] = {base + 0u, base + 512u}; // 16-byte-aligned ping-pong slots
    const uint32_t a_off = base + 1024u, b_off = base + 2048u; // 128-byte-aligned Q/K panels
    uint8_t* const a_ptr = local + 1024u;
    uint8_t* const b_ptr = local + 2048u;

    vortex::barrier idx_bar[2] = {vortex::barrier(1), vortex::barrier(2)};
    vortex::barrier copy_done(3), mma_done(4);
    uint32_t idx_phase[2] = {0u, 0u};
    uint32_t err = 0u;

    auto issue_index = [&](uint32_t g, uint32_t slot) {
        auto* count = reinterpret_cast<volatile int32_t*>(local + slot * 512u);
        if (lane == 0u)
            *count = -1;  // Suppressed writeback leaves this sentinel in place.
        vx_fence();
        idx_bar[slot].expect_tx(1);
        idx_phase[slot] = idx_bar[slot].arrive();
        if (core == 0u) {
            const vx_andante_desc_t desc = {
                vx_andante_cfg(VX_ANDANTE_SCORE_SELECT,
                               VX_ANDANTE_WEIGHTED_RELU | VX_ANDANTE_BROADCAST,
                               /*row_log2=*/0u, /*head_log2=*/6u,
                               /*block_log2=*/0u, kSelect),
                args->num_blocks,
                args->idx_q_addr + g * 4096u,      // 64 heads * 64 B (64 B aligned)
                args->idx_q_scale_addr + g * 256u, // 64 heads * 4 B  (16 B aligned)
                args->idx_weight_addr + g * 256u,  // 64 heads * 4 B  (16 B aligned)
                args->idx_k_addr,
                args->idx_k_scale_addr,
                idx_off[slot],
                {args->visible_blocks[g], 0u, 0u, 0u},
                idx_bar[slot].id(),
                {0u, 0u, 0u}
            };
            err |= vx_andante_submit(&desc);
        } else {
            err |= vx_andante_join(idx_off[slot], kResultBytes, idx_bar[slot].id());
        }
    };

    if (args->num_groups > 0u)
        issue_index(0u, 0u);

    for (uint32_t g = 0u; g < args->num_groups; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t nxt = cur ^ 1u;
        idx_bar[cur].wait(idx_phase[cur]);

        if (g + 1u < args->num_groups)
            issue_index(g + 1u, nxt);

        const auto* hdr = reinterpret_cast<const int32_t*>(local + cur * 512u);
        const int32_t count = *reinterpret_cast<const volatile int32_t*>(hdr);
        if (count < 0 || count > int32_t(kSelect)) {
            err |= VX_ANDANTE_INVALID;
            continue;  // Any planned next broadcast or join is already posted.
        }
        const uint32_t valid = uint32_t(count);
        const int32_t* ids = hdr + 4;
        auto* mma_status = reinterpret_cast<volatile uint32_t*>(local + 768u);

        for (uint32_t t = 0u; t < valid; ++t) {
            const uint32_t blk = uint32_t(ids[t]);
            if (blk >= args->visible_blocks[g] || blk >= args->num_blocks) {
                err |= VX_ANDANTE_INVALID;
                break;
            }
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                copy_done.expect_tx(2);
                const uint32_t copy_phase = copy_done.arrive();
                from_issuer([&] {
                    vx_dxa_issue_1d_wg(0, copy_done.id(), a_ptr,
                                       ((g * 2u + core) * 8u + ks) * 256u);
                    vx_dxa_issue_1d_wg(1, copy_done.id(), b_ptr,
                                       (blk * 8u + ks) * 512u);
                });
                copy_done.wait(copy_phase);

                mma_done.expect_tx(1);
                const uint32_t mma_phase = mma_done.arrive();
                from_issuer([&] {
                    *mma_status = vx_blackwell_mma(
                        a_off, b_off, 0u,
                        VX_BLACKWELL_BF16 | VX_BLACKWELL_N64 |
                            (ks ? VX_BLACKWELL_ACCUMULATE : 0u),
                        0u, 0u, mma_done.id());
                });
                vx_fence();
                mma_done.wait(mma_phase);
                if (*mma_status != 0u) {
                    err |= VX_ANDANTE_INVALID;
                    break;
                }
            }
            if (*mma_status != 0u)
                break;

            uint32_t* dst = args->logit_bits +
                            ((g * kSelect + t) * 64u + core * 32u + lane) * 64u;
            for (uint32_t col = 0u; col < 64u; col += 16u) {
                vx_blackwell_window_t win;
                vx_blackwell_tmem_ld(col, &win);
                for (uint32_t j = 0u; j < 16u; ++j)
                    dst[col + j] = win.words[j];
            }
        }
    }

    if (lane == 0u)
        args->status_out[core] = err;
}
```

`issue_index` runs converged across all 32 lanes (`core` is CTA-uniform, keeping `tmask == 0xFFFFFFFF` in both branches), while `from_issuer` reconverges lane-0 DXA and BF16 MMA launches before each barrier wait and TMEM window load. On each core the loop finishes reading group `g - 1` before it posts group `g + 1` to the same local range. A fast leader can post the later broadcast while the peer still reads the old IDs. Peer writeback waits for the later group’s matching `JOIN`, which that peer issues only after its own readers finish.

Before each launch, lane 0 initializes that slot's local count to `-1` and the converged warp fences the store. After the local result barrier, a valid result replaces the sentinel even when its count is zero. A rejected leader leaves the sentinel on both cores. A rejected or size-mismatched peer leaves it on that peer even when the `JOIN` initially returned zero. Each affected CTA records failure in its own `status_out[core]`, skips the failed group's gathers and MMAs, and continues issuing and draining all planned broadcasts and joins.
