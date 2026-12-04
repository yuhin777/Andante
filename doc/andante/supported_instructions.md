# Andante instruction support

## 1. Software interface

The [Andante cluster architecture](proposal.md) extends the RV32F Vortex kernel ABI across a two-core cluster (`Core 0`, `Core 1`). Each core serves one active CTA, retains its private `64 KiB` local memory (SMEM) and `64 KiB` tensor memory (TMEM), and narrows its local Tensor Core to **BF16-only M32N64K16** with two command records per core. Both cores share one cluster-level sparse indexer and streaming Top-K engine backed by a 4-record cluster command queue and per-core 2-entry join FIFOs.

| Operation | Encoding or kernel interface | Supported behavior |
| --- | --- | --- |
| Cluster index submit | CUSTOM-0 (`0x0b`), funct7 `0x35`, funct3 `0`, integer `rd, rs1, rs2` (`vx_andante_submit`) | Converged 32-lane warp submits a 16-word descriptor across `rs1` lanes `0..7` and `rs2` lanes `0..7` (`SCORE_SELECT`, `SCORE_ONLY`, or `SELECT_ONLY`, unicast or cluster broadcast). Returns `0` in `rd` on valid acceptance, `UINT32_MAX` on malformed launch. |
| Cluster broadcast join | Same opcode and funct7, funct3 `1`, integer `rd, rs1, rs2` (`vx_andante_join`) | Converged 32-lane warp on the peer core registers `(dst_smem_offset, expected_bytes)` in `rs1` lanes `0..1` and `bar_id` in `rs2` lane `0` to receive a paired broadcast command's SMEM writeback and barrier event. Returns `0` in `rd` on valid acceptance, `UINT32_MAX` on locally malformed parameters. |
| Dense BF16 MMA | Same opcode and funct7, funct3 `3`, integer `rd, rs1, rs2` (`vx_blackwell_mma`) | BF16 M32N64K16 only (2 records per core). `VX_BLACKWELL_MXFP4` (`flags[0] = 1`) is unsupported and rejected with `UINT32_MAX`. |
| TMEM window load | Same opcode and funct7, funct3 `5`, `x0, rs1, x0` (`vx_blackwell_tmem_ld`) | Load 16 consecutive 32-bit cells per lane into `f0..f15`. |
| TMEM window store | Same opcode and funct7, funct3 `6`, `rd, rs1, x0` (`vx_blackwell_tmem_st`) | Store `f0..f15` per lane; return `0` in integer `rd` after all writes are acknowledged. |
| Indexer capacity query | CSR `0xCCE`, `vx_andante_config()` | Returns packed geometry `(2048 << 16) | (4 << 8) | 64` (`0x08000440`: `[7:0]` = 64 K64 dot lanes, `[15:8]` = 4 cluster queue records, `[31:16]` = 2,048 winner pool entries). |
| TMEM capacity query | CSR `0xCCF`, `vx_blackwell_columns()` | Returns `512` columns (`64 KiB` per core). The CTA acquires TMEM on first use and releases it after outstanding work drains at retirement. |
| Descriptor packing | Vortex `WGATHER`, R4 opcode `0x2b`, funct3 `0`, funct2 `0` | Pack four words supplied by lane `0` across lanes `0..3` of one integer register (used by `vx_blackwell_mma`). |
| Global-to-local panel copy | Vortex DXA, `vx_dxa_issue_1d_wg` | Programmed descriptor slot, CTA barrier ID, SMEM destination pointer, and starting element coordinate. One completed copy settles one registered event. |
| Transaction synchronization | Vortex `barrier::expect_tx`, `arrive`, `wait` | Register expected events per issuing warp before launch. Each participating warp arrives once and waits on the phase returned by its own arrival. |

Each core dispatches funct3 `0` and `1` through a decoupled single-beat channel separate from the per-core Tensor Core issue path, so a warp stalled on a full cluster command queue or join FIFO never blocks `vx_blackwell_mma`, TMEM windows, DXA, LSU, or ALU instructions from other warps on that core. Other funct3 encodings (`2, 4, 7`) under CUSTOM-0/funct7 `0x35`, per-core MXFP4 MMA, upstream WMMA/WGMMA, and PTX `tcgen05.*`, TMA, `mbarrier.*`, or `idx.*` forms are outside this ISA. See [Vortex Blackwell-style instruction support](../vortex_blackwell/supported_instructions.md) for unchanged BF16 MMA and TMEM register-window details.

<a id="descriptor-layout"></a>
## 2. Indexer descriptor and operand layout

`vx_andante_submit(const vx_andante_desc_t* desc)` issues one R-type instruction (`funct3 = 0`) from a converged 32-lane warp (`tmask == 0xFFFFFFFF`) to submit a 16-word (`64 B`) descriptor. Lanes `0..7` of `rs1` supply words `0..7`, and lanes `0..7` of `rs2` supply words `8..15`. Hardware ignores lanes `8..31` of `rs1` and `rs2`, which the intrinsic zeroes. Active lanes receive the uniform launch status in `rd`.

| Word | Register lane | Field | Meaning |
| --- | --- | --- | --- |
| `0` | `rs1[0]` | `cfg` | Operation mode, score reduction, broadcast, and geometry flags. |
| `1` | `rs1[1]` | `num_keys` | Unsigned total Keys (`SCORE_SELECT`, `SCORE_ONLY`), or total candidate scores per row (`SELECT_ONLY`). |
| `2` | `rs1[2]` | `q_addr` | GMEM byte address of packed E2M1 Q `[R][H][64 B]`; must be `0` in `SELECT_ONLY`. |
| `3` | `rs1[3]` | `q_scale_addr` | GMEM byte address of UE8M0 Q scales `[R][H][4 B]`; must be `0` in `SELECT_ONLY`. |
| `4` | `rs1[4]` | `weight_addr` | GMEM byte address of FP32 head weights `float weight[R][H]`; must be `0` unless `WEIGHTED_RELU` in `SCORE_*`. |
| `5` | `rs1[5]` | `k_addr` | GMEM byte address of packed E2M1 Keys `[num_keys][64 B]` (`SCORE_*`), or row-major `float scores[R][num_candidates]` (`SELECT_ONLY`). |
| `6` | `rs1[6]` | `k_scale_addr` | GMEM byte address of UE8M0 Key scales `[num_keys][4 B]`; must be `0` in `SELECT_ONLY`. |
| `7` | `rs1[7]` | `dst_smem_offset` | Issuing core unsigned local SMEM byte offset from `VX_CSR_LOCAL_MEM_BASE`. |
| `8..11` | `rs2[0..3]` | `visible_count[0..3]` | Unsigned causal candidate bound per row `r = 0..3`; must be `0` for `r >= R`. |
| `12` | `rs2[4]` | `bar_id` | Issuing core packed 32-bit CTA barrier value returned by `barrier.id()`. |
| `13..15` | `rs2[5..7]` | `reserved[0..2]` | Reserved; must be `0`. |

Word `0` (`cfg`) encodes the command mode and problem dimensions `R = 1 << row_log2`, `H = 1 << head_log2`, `B = 1 << block_log2`, and `K = k_select`:

| Bits | Field | Meaning |
| --- | --- | --- |
| `1:0` | `op_mode` | `0` = `SCORE_SELECT` (`P2`/`P3`), `1` = `SCORE_ONLY` (`P1`), `2` = `SELECT_ONLY`, `3` = invalid. |
| `2` | `reduce_mode` | `0` = `BLOCK_MAX` (`H` must be `1`), `1` = `WEIGHTED_RELU` (`B` must be `1`; must be `0` in `SELECT_ONLY`). |
| `3` | `broadcast` | `0` = unicast to issuing core `c`, `1` = broadcast to `Core 0` and `Core 1` (pairs with one `vx_andante_join` on peer core `1 - c`). |
| `5:4` | `row_log2` | `0` -> `R = 1`, `1` -> `R = 2`, `2` -> `R = 4`, `3` -> invalid. |
| `8:6` | `head_log2` | `0..6` -> `H = 1 << head_log2` (`1..64`; must be `0` in `BLOCK_MAX` and `SELECT_ONLY`), `7` -> invalid. `R * H <= 256` holds for all legal `(R, H)`. |
| `11:9` | `block_log2` | `0..7` -> `B = 1 << block_log2` (`1..128`; must be `0` in `WEIGHTED_RELU` and `SELECT_ONLY`). |
| `23:12` | `k_select` | Unsigned Top-K count `K`. Requires `1 <= K <= 2048` and `R * K <= 2048` in `SCORE_SELECT` and `SELECT_ONLY`; must be `0` in `SCORE_ONLY`. |
| `31:24` | `reserved` | Reserved; must be `0`. |

`vx_andante_join(dst_smem_offset, expected_bytes, bar_id)` issues `funct3 = 1` from a converged 32-lane warp (`tmask == 0xFFFFFFFF`) on the peer core:

| Register lanes | Field | Meaning |
| --- | --- | --- |
| `rs1[0]` | `dst_smem_offset` | Peer core unsigned local SMEM byte offset from `VX_CSR_LOCAL_MEM_BASE`. |
| `rs1[1]` | `expected_bytes` | Expected byte size `result_bytes` of the paired broadcast writeback. |
| `rs1[2..7]` | `reserved` | Reserved; must be `0`. |
| `rs2[0]` | `bar_id` | Peer core packed 32-bit CTA barrier value returned by `barrier.id()`. |
| `rs2[1..7]` | `reserved` | Reserved; must be `0`. |
| `rs1[8..31]`, `rs2[8..31]` | `ignored` | Ignored by hardware; set to `0` by the wrapper. |

Hardware evaluates all address and size bounds in 64-bit unsigned arithmetic before truncating addresses. Let `num_candidates = num_keys >> block_log2` and `result_bytes = 16 + 4 * R * ((op_mode == SCORE_ONLY) ? num_candidates : K)`.

| Operand or region | Units, layout and legal range |
| --- | --- |
| Candidate and causal counts | Require `num_keys > 0` and `(num_keys & (B - 1)) == 0`; when `op_mode == SELECT_ONLY` and `R > 1`, also require `(num_keys & 15) == 0` (`num_candidates` a multiple of `16`). Active rows (`0 <= r < R`) require `visible_count[r] <= num_candidates`; inactive rows (`R <= r < 4`) require `visible_count[r] == 0`. |
| MXFP4 Q and Key vectors (`q_addr`, `k_addr` in `SCORE_*`) | `64`-byte aligned (`(addr & 63) == 0`). Each D=128 vector occupies `64 B` in increasing `K = 0..127` order, with even `K` in bits `3:0` and odd `K` in bits `7:4` of byte `K / 2`. `Q` spans `64ULL * R * H` bytes and `Keys` span `64ULL * num_keys` bytes, each satisfying `(uint64_t)addr + bytes <= (1ULL << 32)`. `q_addr` must be `0` in `SELECT_ONLY`. |
| UE8M0 scales (`q_scale_addr`, `k_scale_addr` in `SCORE_*`) | `16`-byte aligned (`(addr & 15) == 0`). Each vector uses four consecutive `UE8M0` bytes where byte `g` (`0..3`) scales `K = 32g .. 32g + 31`. `Q` scales span `4ULL * R * H` bytes and `Key` scales span `4ULL * num_keys` bytes, each with `(uint64_t)addr + bytes <= (1ULL << 32)`. Both must be `0` in `SELECT_ONLY`. |
| Head weights (`weight_addr`) | When `op_mode != SELECT_ONLY` and `reduce_mode == WEIGHTED_RELU`, `16`-byte aligned row-major `float weight[R][H]` (`4ULL * R * H` bytes) with `(uint64_t)weight_addr + bytes <= (1ULL << 32)`. Otherwise must be `0`. |
| Candidate scores (`k_addr` in `SELECT_ONLY`) | `64`-byte aligned row-major IEEE-754 `float scores[R][num_candidates]` (`4ULL * R * num_candidates` bytes) with `(uint64_t)k_addr + bytes <= (1ULL << 32)`. When `R > 1`, `(num_keys & 15) == 0` keeps every row base `k_addr + 4 * r * num_candidates` `64`-byte aligned for the `64 B` burst loader. |
| SMEM output (`dst_smem_offset`) | `16`-byte aligned (`(dst_smem_offset & 15) == 0`) with `(uint64_t)dst_smem_offset + result_bytes <= min(LOCAL_MEM_BYTES, 65536ULL)`. Bytes `0..15` hold `int32_t valid_count[4]`, equal to `min(K, visible_count[r])` in Top-K modes or `visible_count[r]` in `SCORE_ONLY` for `0 <= r < R`, and `0` for `R <= r < 4`. Bytes `16 .. result_bytes - 1` hold row-major `int32_t ids[R][K]` with selected candidate IDs (`0 <= cand_id < visible_count[r]`) in ascending `cand_id` order and `-1` (`0xFFFFFFFF`) tail padding (`SCORE_SELECT`, `SELECT_ONLY`), or row-major `float scores[R][num_candidates]` with `-Inf` (`0xFF800000`) for `cand_id >= visible_count[r]` (`SCORE_ONLY`). |

<a id="issue-and-visibility"></a>
## 3. Issue, broadcast rendezvous, rejection and visibility

Register one completion event per accepted command on the participating core's CTA barrier before issue. On the submitting core `c`, the issuing warp calls `expect_tx(1)` and non-blocking `arrive()` before executing `vx_andante_submit`. For a broadcast command (`cfg.broadcast == 1`), the participating warp on peer core `1 - c` likewise calls `expect_tx(1)` and `arrive()` on its own CTA barrier before executing `vx_andante_join`. Each warp waits on the phase returned by its own arrival, and software must wait for all participants to leave a barrier phase before reusing that barrier slot.

Before issuing `vx_andante_submit`, software must complete and fence (`vx_fence()`) any prior device stores to the referenced GMEM buffers (`Q`, `Q` scales, head weights, `Key` vectors and `Key` scales, or `SELECT_ONLY` candidate scores) and keep those GMEM inputs immutable until barrier completion (on both cores for a broadcast). Keep all external SMEM readers and writers (`DXA`, `LSU`, and `vx_blackwell_mma`) out of `[dst_smem_offset, dst_smem_offset + result_bytes)` from `vx_andante_submit` through barrier wait on the submitting core, and out of `[dst_smem_offset, dst_smem_offset + expected_bytes)` from `vx_andante_join` through barrier wait on the peer core. Once `barrier.wait(phase)` returns, the SMEM header and payload are directly visible to `LSU` loads on that core.

Accepted `vx_andante_submit` descriptors enter the shared 4-record Cluster Command Queue, and accepted `vx_andante_join` requests on core `p` enter `join_fifo[p]` (2 entries per core). While all 4 cluster records are occupied, a 5th `SUBMIT` (valid or malformed) stalls only the issuing warp; while `join_fifo[p]` holds 2 entries, a 3rd `JOIN` on core `p` stalls only the issuing warp. A broadcast `SUBMIT` from core `c` pairs in strict FIFO order with the head of `join_fifo[1 - c]`; either side may be accepted first, and peer SMEM writeback never starts until the paired `JOIN` is accepted. Pairing a broadcast `SUBMIT` with the head of `join_fifo[p]` on rising edge `e` transfers the peer SMEM offset, `expected_bytes`, barrier ID, and local-validity state into that Cluster Command Queue record and pops `join_fifo[p]` on `e`, making that `join_fifo[p]` entry reusable on `e + 1`. Unicast `SUBMIT` commands (`cfg.broadcast == 0`) bypass both join FIFOs. Each Cluster Command Queue record stays occupied until all required SMEM writes and barrier events across its target core(s) transfer, freeing for reuse on `e_retire + 1`. Barrier completion events to `Core c` transfer strictly in **Cluster Command Queue acceptance order** across records targeting `Core c` (`Core c`'s `SUBMIT`s and paired `broadcast == 1` records from `Core 1 - c`), so an unpaired `JOIN` waiting in `join_fifo[c]` never blocks barrier delivery of already-queued `Core c` `SUBMIT`s. See the [issue and overlap traces](proposal.md#issue-traces) for cluster arbitration and dual-core overlap timing.

Hardware enforces deadlock-free rejection while preserving barrier accounting for every launch that supplies a valid registered CTA barrier (`rs2[4]` for `SUBMIT`, `rs2[0]` for `JOIN`) and defined `cfg.broadcast` (`rs1[0][3]` for `SUBMIT`):

- **Malformed unicast `SUBMIT` (`cfg.broadcast == 0`)**: Any `SUBMIT` failing `tmask == 0xFFFFFFFF`, reserved-zero checks, mode/geometry cross-checks (including `(num_keys & 15) == 0` when `SELECT_ONLY` and `R > 1`), causal bounds, pointer zeroing, alignment, or 64-bit GMEM/SMEM range bounds waits for a free cluster record, returns `UINT32_MAX` in `rd`, performs no GMEM or SMEM accesses, and settles the submitting core's barrier in Cluster Command Queue acceptance order.
- **Malformed broadcast `SUBMIT` (`cfg.broadcast == 1`)**: Returns `UINT32_MAX` in `rd` on submitting core `c`, occupies a cluster record, still pairs in FIFO order with and pops one `vx_andante_join` from `join_fifo[1 - c]`, performs no GMEM reads and no SMEM writes on either core, and settles both the leader's barrier and the peer's join barrier in Cluster Command Queue acceptance order.
- **Locally malformed `JOIN` or `expected_bytes != result_bytes`**: A `JOIN` failing `tmask == 0xFFFFFFFF`, reserved-zero checks (`rs1[2..7]`, `rs2[1..7]`), `16`-byte `dst_smem_offset` alignment, `expected_bytes >= 20`, `4`-byte `expected_bytes` alignment, or `(uint64_t)dst_smem_offset + expected_bytes <= min(LOCAL_MEM_BYTES, 65536ULL)` returns `UINT32_MAX` in `rd` at acceptance and enters `join_fifo[p]` marked invalid until paired and popped. Both a locally malformed `JOIN` and a locally valid `JOIN` (`rd == 0`) whose `expected_bytes != result_bytes` at rendezvous suppress SMEM writes on the peer core while allowing a valid leader `SUBMIT` to complete its own SMEM writeback, then settle both barriers in Cluster Command Queue acceptance order.

Each core `c` tracks an independent `andante_busy[c]` signal alongside `blackwell_backend_busy` in `VX_cta_dispatch`. `andante_busy[c]` asserts whenever `Core c` has an unaccepted entry in its decoupled ingress slice, an unmatched entry in `join_fifo[c]`, or a live Cluster Command Queue record whose `Core c` SMEM writes or `Core c` barrier transfer are still pending. Unicast commands on `Core 0` never assert `andante_busy[1]` or delay CTA retirement on `Core 1`, and once `Core c`'s own SMEM writes and barrier transfer complete on a broadcast (with no remaining ingress or `join_fifo[c]` entries), `Core c` may retire its CTA independently while the cluster record finishes draining the peer core's barrier transfer. Cooperative kernels must match every `SUBMIT(broadcast == 1)` with one peer `JOIN` before CTA exit, keep at most `2` unmatched `SUBMIT(broadcast == 1)` launches in flight when the peer core also issues `SUBMIT`s, and use distinct CTA barrier IDs when a core mixes `JOIN` and `SUBMIT` across concurrent phases.

## 4. Per-core BF16 Tensor Core and TMEM windows

Relative to [Vortex Blackwell-style instruction support](../vortex_blackwell/supported_instructions.md), each core keeps its two-record asynchronous MMA queue and private `64 KiB` TMEM (`32 rows × 512 columns`, `vx_blackwell_columns() == 512` via CSR `0xCCF`), but narrows `vx_blackwell_mma` (`funct3 = 3`) to **BF16 M32N64K16** (`VX_BLACKWELL_BF16`, `flags[0] = 0`). `VX_BLACKWELL_ACCUMULATE` (`flags[1]`), `VX_BLACKWELL_N64` (`flags[3:2] = 0`), and `VX_BLACKWELL_A_TMEM` (`flags[4]`) retain their baseline encodings and `Δ`-slice TMEM RAW rules, and `scale_a` and `scale_b` are ignored.

Block-scaled MXFP4 dot products execute exclusively on the shared cluster indexer. Any per-core `vx_blackwell_mma` launch with `VX_BLACKWELL_MXFP4` (`flags[0] = 1`) is rejected as malformed: it waits for a free per-core MMA record, returns `UINT32_MAX` in `rd`, performs no SMEM or TMEM operand access, and settles its one registered CTA barrier event in per-core MMA acceptance order. `vx_blackwell_tmem_ld` (`funct3 = 5`) and `vx_blackwell_tmem_st` (`funct3 = 6`) are unchanged.

## 5. Kernel example

The header excerpt below defines the Andante CSR, mode flags, 16-word descriptor, and converged-warp `SUBMIT`/`JOIN` intrinsics, followed by a two-core cooperative `P3` sparse-attention kernel (`CTA 0` on `Core 0` for heads `0..31`, `CTA 1` on `Core 1` for heads `32..63`, one converged 32-lane warp per CTA). `Core 0` prefetches shared Top-`16` block indices for query group `g + 1` via `vx_andante_submit` (`SCORE_SELECT | WEIGHTED_RELU | BROADCAST`, `R = 1, H = 64, B = 1, K = 16`) into ping-pong SMEM slot `(g + 1) & 1` while `Core 1` pairs via `vx_andante_join`; concurrently, both cores gather the selected 64-token BF16 KV blocks for group `g` from slot `g & 1` with DXA and accumulate `D = 128` (`8 × K16`) `Q · K^T` logits in TMEM columns `0..63`.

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
    VX_ANDANTE_SELECT_ONLY  = 2u
};

enum vx_andante_flags : uint32_t {
    VX_ANDANTE_BLOCK_MAX     = 0u << 2,
    VX_ANDANTE_WEIGHTED_RELU = 1u << 2,
    VX_ANDANTE_BROADCAST     = 1u << 3
};

static inline constexpr uint32_t vx_andante_cfg(
    uint32_t op_mode, uint32_t flags, uint32_t row_log2,
    uint32_t head_log2, uint32_t block_log2, uint32_t k_select) {
    return (op_mode & 3u) | flags | ((row_log2 & 3u) << 4) |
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

static inline uint32_t vx_andante_submit(const vx_andante_desc_t* desc) {
    const uint32_t lane = vx_thread_id();
    const uint32_t* words = reinterpret_cast<const uint32_t*>(desc);
    const uint32_t w0 = (lane < 8u) ? words[lane & 7u] : 0u;
    const uint32_t w1 = (lane < 8u) ? words[8u + (lane & 7u)] : 0u;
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
        const uint32_t valid = uint32_t(hdr[0]);
        const int32_t* ids = hdr + 4;

        for (uint32_t t = 0u; t < valid; ++t) {
            const uint32_t blk = uint32_t(ids[t]);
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
                    err |= vx_blackwell_mma(
                        a_off, b_off, 0u,
                        VX_BLACKWELL_BF16 | VX_BLACKWELL_N64 |
                            (ks ? VX_BLACKWELL_ACCUMULATE : 0u),
                        0u, 0u, mma_done.id());
                });
                mma_done.wait(mma_phase);
            }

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

`issue_index` runs converged across all 32 lanes (`core` is CTA-uniform, keeping `tmask == 0xFFFFFFFF` in both branches), while `from_issuer` reconverges lane-0 DXA and BF16 MMA launches before each barrier wait and TMEM window load. Dedicated ping-pong barriers `idx_bar[0]` and `idx_bar[1]` and broadcast rendezvous ensure slot `nxt` is never overwritten on either core until group `g - 1` has finished reading its selected block IDs.
