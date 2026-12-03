#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include "vx_blackwell.h"
#include "common.h"

namespace {

// A non-inlined function boundary reconverges the issuing warp before any
// subsequent warp-level barrier or window operation.
template <typename Operation>
__attribute__((noinline)) void from_issuer(Operation operation) {
    if (get_sub_group_id() == 0 && vx_thread_id() == 0)
        operation();
}

// Helper for testing a lane-0-inactive launch (only lane 1 of warp 0 active).
template <typename Operation>
__attribute__((noinline)) void from_lane1_only(Operation operation) {
    if (get_sub_group_id() == 0 && vx_thread_id() == 1)
        operation();
}

struct mma_desc {
    uint32_t a, b, d, flags, scale_a, scale_b, bar_id;
};

// Register-only 2-MMA launch helper: loads all descriptor words and executes
// all four WGATHERs into caller-saved x31/x30 (m0) and x29/x28 (m1) BEFORE
// issuing m0 and m1 back-to-back inside a single 32-byte-aligned block within
// one 64-byte I-cache line. Eliminates inter-launch DRAM stores and I-cache
// misses so both MMAs overlap live in the 2-record queue.
__attribute__((noinline)) void launch_2_mmas(
    const mma_desc& m0, const mma_desc& m1,
    uint32_t* out0, uint32_t* out1, uint32_t* cyc_out) {
    if (get_sub_group_id() == 0 && vx_thread_id() == 0) {
        register uint32_t d1_0 __asm__("x31") = m0.a;
        register uint32_t d2_0 __asm__("x30") = m0.scale_a;
        register uint32_t d1_1 __asm__("x29") = m1.a;
        register uint32_t d2_1 __asm__("x28") = m1.scale_a;
        const uint32_t b0 = m0.b, d0 = m0.d, f0 = m0.flags, sb0 = m0.scale_b, bar0 = m0.bar_id;
        const uint32_t b1 = m1.b, d1 = m1.d, f1 = m1.flags, sb1 = m1.scale_b, bar1 = m1.bar_id;
        uint32_t s0, s1, t0, t1;
        __asm__ volatile (
            ".insn r4 0x2b, 0, 0, %[d1_0], %[b0], %[d0], %[f0]\n\t"
            ".insn r4 0x2b, 0, 0, %[d2_0], %[sb0], %[bar0], x0\n\t"
            ".insn r4 0x2b, 0, 0, %[d1_1], %[b1], %[d1], %[f1]\n\t"
            ".insn r4 0x2b, 0, 0, %[d2_1], %[sb1], %[bar1], x0\n\t"
            ".balign 32\n\t"
            "csrr %[t0], mcycle\n\t"
            ".insn r 0x0b, 3, 0x35, %[s0], %[d1_0], %[d2_0]\n\t"
            ".insn r 0x0b, 3, 0x35, %[s1], %[d1_1], %[d2_1]\n\t"
            "beqz %[s1], 1f\n\t"
            "1:\n\t"
            "csrr %[t1], mcycle\n\t"
            : [d1_0] "+&r"(d1_0), [d2_0] "+&r"(d2_0),
              [d1_1] "+&r"(d1_1), [d2_1] "+&r"(d2_1),
              [s0] "=&r"(s0), [s1] "=&r"(s1),
              [t0] "=&r"(t0), [t1] "=&r"(t1)
            : [b0] "r"(b0), [d0] "r"(d0), [f0] "r"(f0), [sb0] "r"(sb0), [bar0] "r"(bar0),
              [b1] "r"(b1), [d1] "r"(d1), [f1] "r"(f1), [sb1] "r"(sb1), [bar1] "r"(bar1)
            : "memory");
        *out0 = s0;
        *out1 = s1;
        if (cyc_out) {
            cyc_out[0] = t0;
            cyc_out[1] = t1;
        }
    }
}

// Register-only 3-MMA launch helper for CTA 1 Phase 4 (no stack/DRAM traffic
// between L1, L2, and stalled L3). Reuses the WGATHER descriptor pair across
// all three launches so L3 enters ST_MMA_ISSUE ~10 cycles after L1 starts and
// stalls for nearly the full lifetime of L1 (~90-100 cycles). t0 is captured
// right before L3's MMA opcode and t1 is serialized behind L3's status
// writeback via a branch dependency so [t0, t1] spans the true stall window.
__attribute__((noinline)) void launch_3_mmas_timed(
    uint32_t a0, uint32_t b0, uint32_t bar_id, volatile uint32_t* smem_out) {
    if (get_sub_group_id() == 0 && vx_thread_id() == 0) {
        const uint32_t flags = VX_BLACKWELL_BF16 | VX_BLACKWELL_N64;
        register uint32_t desc1 __asm__("x31") = a0;
        register uint32_t desc2 __asm__("x30") = 0u;
        uint32_t s8, s9, s10, t0, t1;
        __asm__ volatile (
            ".insn r4 0x2b, 0, 0, %[desc1], %[b], x0, %[flags]\n\t"
            ".insn r4 0x2b, 0, 0, %[desc2], x0, %[barrier], x0\n\t"
            ".insn r 0x0b, 3, 0x35, %[s8],  %[desc1], %[desc2]\n\t"
            ".insn r 0x0b, 3, 0x35, %[s9],  %[desc1], %[desc2]\n\t"
            "csrr %[t0], mcycle\n\t"
            ".insn r 0x0b, 3, 0x35, %[s10], %[desc1], %[desc2]\n\t"
            "beqz %[s10], 1f\n\t"
            "1:\n\t"
            "csrr %[t1], mcycle\n\t"
            : [desc1] "+&r"(desc1), [desc2] "+&r"(desc2),
              [s8] "=&r"(s8), [s9] "=&r"(s9), [s10] "=&r"(s10),
              [t0] "=&r"(t0), [t1] "=&r"(t1)
            : [b] "r"(b0), [flags] "r"(flags), [barrier] "r"(bar_id)
            : "memory");
        smem_out[0] = s8;
        smem_out[1] = s9;
        smem_out[2] = s10;
        smem_out[3] = t0;
        smem_out[4] = t1;
    }
}

// Raw MMA launch helper allowing a nonzero rs2 lane 3 (reserved word) for malformed testing.
static inline uint32_t vx_blackwell_mma_bad_rs2_res(
    uint32_t a_ref, uint32_t b_offset, uint32_t d_column, uint32_t flags,
    uint32_t scale_a, uint32_t scale_b, uint32_t barrier_id, uint32_t bad_res) {
    register uint32_t desc1 __asm__("x31") = a_ref;
    register uint32_t desc2 __asm__("x30") = scale_a;
    uint32_t status;
    __asm__ volatile (
        ".insn r4 0x2b, 0, 0, %[desc1], %[b], %[d], %[flags]\n\t"
        ".insn r4 0x2b, 0, 0, %[desc2], %[scale_b], %[barrier], %[bad_res]\n\t"
        ".insn r 0x0b, 3, 0x35, %[status], %[desc1], %[desc2]"
        : [desc1] "+&r"(desc1), [desc2] "+&r"(desc2), [status] "=r"(status)
        : [b] "r"(b_offset), [d] "r"(d_column), [flags] "r"(flags),
          [scale_b] "r"(scale_b), [barrier] "r"(barrier_id), [bad_res] "r"(bad_res)
        : "memory");
    return status;
}

// Distinct per-cell pattern including valid UINT32_MAX at (row == 0, word == 0).
inline uint32_t cell_pattern(uint32_t row, uint32_t word) {
    return ~(row * 16u + word);
}

inline void store_tile_from_tmem(uint32_t d_base, uint32_t tile_idx,
                                 uint32_t* output, uint32_t row) {
    for (uint32_t c = 0; c < cols; c += 16) {
        vx_blackwell_window_t win;
        vx_blackwell_tmem_ld(d_base + c, &win);
        for (uint32_t j = 0; j < 16; ++j)
            output[tile_idx * output_words + row * cols + c + j] = win.words[j];
    }
}

// CTA 0: capacity check, multi-warp window checks (verifying warp 0 and warp 1
// address the same 32 rows row = lane, unaligned bases, UINT32_MAX preservation,
// rejected OOB and non-uniform-base windows), and the supported_instructions.md
// Section 5 compute_tile BF16 SMEM overwrite flow (Tile 0).
void run_cta0(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t capacity, uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t last = capacity - 16u;
    uint32_t errors = 0u;

    // 1. Multi-warp register-window checks (row = lane for both warp 0 and warp 1)
    if (warp == 0u) {
        vx_blackwell_window_t win;
        for (uint32_t j = 0; j < 16; ++j) win.words[j] = ~cell_pattern(row, j);
        if (vx_blackwell_tmem_st(last - 1u, &win) != 0u) errors |= (1u << 0);

        for (uint32_t j = 0; j < 16; ++j) win.words[j] = cell_pattern(row, j);
        if (vx_blackwell_tmem_st(last, &win) != 0u) errors |= (1u << 1);

        // Rejected OOB store must return VX_BLACKWELL_INVALID and preserve cells.
        for (uint32_t j = 0; j < 16; ++j) win.words[j] = 0u;
        if (vx_blackwell_tmem_st(last + 1u, &win) != VX_BLACKWELL_INVALID) errors |= (1u << 2);

        // Rejected OOB load must return VX_BLACKWELL_INVALID on all 16 words.
        vx_blackwell_tmem_ld(last + 1u, &win);
        for (uint32_t j = 0; j < 16; ++j) {
            if (win.words[j] != VX_BLACKWELL_INVALID) errors |= (1u << 3);
        }
    }
    __syncthreads();

    // Warp 1 reads the exact same 32 rows written by warp 0, tests non-uniform
    // base rejection, and writes a fresh pattern at unaligned base (last - 3).
    if (warp == 1u) {
        vx_blackwell_window_t win;
        vx_blackwell_tmem_ld(last, &win);
        for (uint32_t j = 0; j < 16; ++j) {
            if (win.words[j] != cell_pattern(row, j)) errors |= (1u << 4);
        }

        vx_blackwell_tmem_ld(last - 1u, &win);
        if (win.words[0] != ~cell_pattern(row, 0u)) errors |= (1u << 5);
        for (uint32_t j = 1; j < 16; ++j) {
            if (win.words[j] != cell_pattern(row, j - 1u)) errors |= (1u << 5);
        }

        const uint32_t bad_base = last - (lane & 1u);
        for (uint32_t j = 0; j < 16; ++j) win.words[j] = 0x12345678u;
        if (vx_blackwell_tmem_st(bad_base, &win) != VX_BLACKWELL_INVALID) errors |= (1u << 6);

        vx_blackwell_tmem_ld(bad_base, &win);
        for (uint32_t j = 0; j < 16; ++j) {
            if (win.words[j] != VX_BLACKWELL_INVALID) errors |= (1u << 7);
        }

        // Verify rejected non-uniform store left `last` untouched.
        vx_blackwell_tmem_ld(last, &win);
        for (uint32_t j = 0; j < 16; ++j) {
            if (win.words[j] != cell_pattern(row, j)) errors |= (1u << 8);
        }

        for (uint32_t j = 0; j < 16; ++j) win.words[j] = cell_pattern(row, j) ^ 0x5A5A5A5Au;
        if (vx_blackwell_tmem_st(last - 3u, &win) != 0u) errors |= (1u << 9);
    }
    __syncthreads();

    // Warp 0 reads back warp 1's write, proving both warps share rows 0..31.
    if (warp == 0u) {
        vx_blackwell_window_t win;
        vx_blackwell_tmem_ld(last - 3u, &win);
        for (uint32_t j = 0; j < 16; ++j) {
            if (win.words[j] != (cell_pattern(row, j) ^ 0x5A5A5A5Au)) errors |= (1u << 10);
        }
    }
    __syncthreads();

    // 2. Exact supported_instructions.md Section 5 compute_tile pattern
    const uint32_t a = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b = a + a_panel_bytes;
    vortex::barrier copy_done(1), mma_done(2);

    if (warp == 0u) copy_done.expect_tx(1);
    const uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] { vx_dxa_issue_1d_wg(0, copy_done.id(), local, 0); });
    copy_done.wait(copy_phase);

    if (warp == 0u) mma_done.expect_tx(1);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        status.mma_ok[0] = vx_blackwell_mma(
            a, b, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, mma_done.id());
    });
    mma_done.wait(mma_phase);

    // Readback into output tile 0 and verify warp 1 observes identical TMEM cells.
    auto scratch = reinterpret_cast<uint32_t*>(local);
    for (uint32_t col = 0; col < cols; col += 16) {
        if (warp == 0u) {
            vx_blackwell_window_t win;
            vx_blackwell_tmem_ld(col, &win);
            for (uint32_t j = 0; j < 16; ++j) {
                output[0u * output_words + row * cols + col + j] = win.words[j];
                scratch[row * 16u + j] = win.words[j];
            }
        }
        __syncthreads();
        if (warp == 1u) {
            vx_blackwell_window_t win;
            vx_blackwell_tmem_ld(col, &win);
            for (uint32_t j = 0; j < 16; ++j) {
                if (win.words[j] != scratch[row * 16u + j]) errors |= (1u << 11);
            }
        }
        __syncthreads();
    }

    status.window_errors[warp * rows + lane] = errors;
}

// CTA 1: multi-panel DXA overlap with back-to-back MMAs (driving live
// TC-over-DXA contention on lmem_dma_arb), delta=0 accumulate (Tile 1),
// delta=+4 accumulate (Tile 2), L1 -> M -> L2 on three separate barriers with
// cycle-order check, 3-warp non-blocking 3rd MMA stall regression test, and a
// fire-and-forget retirement MMA drained before CTA 2 starts.
void run_cta1(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t a0 = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b0 = a0 + a_panel_bytes;
    const uint32_t a1 = a0 + panel_bytes;
    const uint32_t b1 = a1 + a_panel_bytes;
    const uint32_t d_hi = 448u; // last legal D base: [448, 512)
    uint32_t errors = 0u;

    // Phase 1: Stage Panel 1, then overlap 2 DXA panel copies with 2 back-to-back
    // MMAs so DXA write beats collide live with TC SMEM reads on lmem_dma_arb.
    {
        vortex::barrier copy_done(1), warmup_done(2);

        if (warp == 0u) copy_done.expect_tx(1);
        uint32_t copy_phase = copy_done.arrive();
        from_issuer([&] {
            vx_dxa_issue_1d_wg(0, copy_done.id(), local, 1u * (panel_bytes / 4u));
        });
        copy_done.wait(copy_phase);

        if (warp == 0u) {
            copy_done.expect_tx(2);
            warmup_done.expect_tx(2);
        }
        copy_phase = copy_done.arrive();
        const uint32_t warmup_phase = warmup_done.arrive();
        from_issuer([&] {
            vx_dxa_issue_1d_wg(0, copy_done.id(), local + panel_bytes, 2u * (panel_bytes / 4u));
            vx_dxa_issue_1d_wg(0, copy_done.id(), local + 2u * panel_bytes, 1u * (panel_bytes / 4u));
        });
        launch_2_mmas(
            {a0, b0, 0u,   VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, warmup_done.id()},
            {a0, b0, 128u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, warmup_done.id()},
            &status.mma_ok[0], &status.mma_ok[1], nullptr);
        copy_done.wait(copy_phase);
        warmup_done.wait(warmup_phase);
    }
    __syncthreads();

    // Phase 2a: Two back-to-back queued BF16 SMEM MMAs accumulating on d = 448 (delta = 0, Tile 1).
    {
        vortex::barrier mma_done(2);
        if (warp == 0u) mma_done.expect_tx(2);
        const uint32_t mma_phase = mma_done.arrive();
        launch_2_mmas(
            {a0, b0, d_hi, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, mma_done.id()},
            {a1, b1, d_hi, VX_BLACKWELL_BF16 | VX_BLACKWELL_ACCUMULATE | VX_BLACKWELL_N64,
             0u, 0u, mma_done.id()},
            &status.mma_ok[2], &status.mma_ok[3], &status.raw_launch_cycles[0]);
        mma_done.wait(mma_phase);

        if (warp == 0u) store_tile_from_tmem(d_hi, 1u, output, row);
    }
    __syncthreads();

    // Phase 2b: Back-to-back BF16 SMEM delta=+4 accumulate (d_old = 0, d_young = 4, Tile 2)
    // with preloaded non-zero C_ext in columns [64, 68).
    {
        if (warp == 0u) {
            vx_blackwell_window_t cext{};
            for (uint32_t j = 0; j < 4; ++j) cext.words[j] = delta4_cext_bits(row, j);
            if (vx_blackwell_tmem_st(64u, &cext) != 0u) errors |= (1u << 1);
        }
        __syncthreads();

        vortex::barrier mma_done(2);
        if (warp == 0u) mma_done.expect_tx(2);
        const uint32_t mma_phase = mma_done.arrive();
        launch_2_mmas(
            {a0, b0, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, mma_done.id()},
            {a1, b1, 4u, VX_BLACKWELL_BF16 | VX_BLACKWELL_ACCUMULATE | VX_BLACKWELL_N64,
             0u, 0u, mma_done.id()},
            &status.mma_ok[4], &status.mma_ok[5], &status.raw_launch_cycles[2]);
        mma_done.wait(mma_phase);

        if (warp == 0u) store_tile_from_tmem(4u, 2u, output, row);
    }
    __syncthreads();

    // Phase 3: L1 -> M (malformed) -> L2 using THREE separate barriers.
    // Warp 0 records L1's launch cycle (order_cycles[3]), Warp 1 waits on L1
    // then L2 (order_cycles[0], order_cycles[2]), and Warp 2 independently
    // waits on M then joins L2 (order_cycles[1]), proving L1 and M both wait
    // at least 64 cycles after L1 launch and L2 waits at least 64 cycles after M.
    {
        vortex::barrier b_l1(1), b_m(2), b_l2(3);
        if (warp == 0u) {
            b_l1.expect_tx(1);
            b_m.expect_tx(1);
            b_l2.expect_tx(1);
        }
        __syncthreads();
        const uint32_t p_l1 = b_l1.arrive();
        const uint32_t p_m  = b_m.arrive();
        const uint32_t p_l2 = b_l2.arrive();

        if (warp == 0u) {
            uint32_t l1_cyc[2]{};
            launch_2_mmas(
                {a0, b0, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, b_l1.id()},
                {a0 + 64u, b0, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, b_m.id()},
                &status.mma_ok[6], &status.mma_rej[0], l1_cyc);
            from_issuer([&] {
                status.mma_ok[7] = vx_blackwell_mma(
                    a1, b1, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_ACCUMULATE | VX_BLACKWELL_N64,
                    0u, 0u, b_l2.id());
            });
            b_l2.wait(p_l2);
            if (lane == 0u) status.order_cycles[3] = l1_cyc[0];
        } else if (warp == 1u) {
            b_l1.wait(p_l1);
            const uint32_t c1 = static_cast<uint32_t>(csr_read(VX_CSR_MCYCLE));
            b_l2.wait(p_l2);
            const uint32_t c3 = static_cast<uint32_t>(csr_read(VX_CSR_MCYCLE));
            if (lane == 0u) {
                status.order_cycles[0] = c1;
                status.order_cycles[2] = c3;
            }
        } else {
            b_m.wait(p_m);
            const uint32_t c2 = static_cast<uint32_t>(csr_read(VX_CSR_MCYCLE));
            b_l2.wait(p_l2);
            if (lane == 0u) {
                status.order_cycles[1] = c2;
            }
        }
        __syncthreads();

        // Check that d = 0..63 matches d = 448..511 across all 2048 cells.
        if (warp == 0u) {
            for (uint32_t c = 0; c < cols; c += 16) {
                vx_blackwell_window_t win_lo, win_hi;
                vx_blackwell_tmem_ld(c, &win_lo);
                vx_blackwell_tmem_ld(d_hi + c, &win_hi);
                for (uint32_t j = 0; j < 16; ++j) {
                    if (win_lo.words[j] != win_hi.words[j]) errors |= (1u << 0);
                }
            }
        }
    }
    __syncthreads();

    // Phase 4: 3-warp regression test for non-blocking 3rd MMA stall.
    // Pass 0 warms the instruction cache across all three warp branches; Pass 1
    // measures steady-state timing with zero memory traffic during the stall
    // window: Warp 0 queues L1+L2 and stalls on L3 [t0, t1]; Warp 1 arrives at
    // vx_blackwell_tmem_ld(384) inside [t0, t1] and completes after t1; Warp 2
    // executes straight-line ALU work AFTER Warp 1 reaches tmem_ld and finishes
    // strictly before t1.
    {
        volatile uint32_t* smem_out = reinterpret_cast<volatile uint32_t*>(local + 2u * panel_bytes);
        if (warp == 0u) {
            vx_blackwell_window_t pat{};
            for (uint32_t j = 0; j < 16; ++j) pat.words[j] = cell_pattern(row, j) ^ 0x33333333u;
            if (vx_blackwell_tmem_st(384u, &pat) != 0u) errors |= (1u << 2);
        }
        vortex::barrier stall_bar(4);
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            if (warp == 0u) stall_bar.expect_tx(3);
            __syncthreads();
            const uint32_t stall_phase = stall_bar.arrive();
            __syncthreads();

            if (warp == 0u) {
                launch_3_mmas_timed(a0, b0, stall_bar.id(), smem_out);
                if (lane == 0u) {
                    const uint32_t s8  = smem_out[0];
                    const uint32_t s9  = smem_out[1];
                    const uint32_t s10 = smem_out[2];
                    if (pass == 0u) {
                        if ((s8 | s9 | s10) != 0u) errors |= (1u << 5);
                    } else {
                        status.mma_ok[8]       = s8;
                        status.mma_ok[9]       = s9;
                        status.mma_ok[10]      = s10;
                        status.stall_cycles[0] = smem_out[3];
                        status.stall_cycles[1] = smem_out[4];
                    }
                }
            } else if (warp == 1u) {
                // Straight-line dependent ALU delay (~28 ops) so Warp 1 reaches
                // vx_blackwell_tmem_ld shortly after Warp 0's L3 enters ST_MMA_ISSUE.
                uint32_t d = lane + 1u;
                __asm__ volatile (
                    ".rept 28\n\taddi %0, %0, 1\n\t.endr\n\t"
                    : "+r"(d));
                const uint32_t t_win_start = static_cast<uint32_t>(csr_read(VX_CSR_MCYCLE));
                vx_blackwell_window_t win;
                vx_blackwell_tmem_ld(384u, &win);
                const uint32_t t_win_end = static_cast<uint32_t>(csr_read(VX_CSR_MCYCLE));
                for (uint32_t j = 0; j < 16; ++j) {
                    if (win.words[j] != (cell_pattern(row, j) ^ 0x33333333u)) errors |= (1u << 3);
                }
                if (d == 0u) errors |= (1u << 6);
                if (lane == 0u && pass == 1u) {
                    status.stall_cycles[2] = t_win_start;
                    status.stall_cycles[3] = t_win_end;
                }
            } else {
                // Single-register straight-line ALU work (zero SMEM traffic):
                // 29 dependent ops place Warp 2's measurement window after Warp 1's
                // tmem_ld beat 0 reaches VX_scoreboard; `j 0f` skips any `.balign 32`
                // padding NOPs so the aligned 16-byte measurement sequence finishes
                // well before L3 retires.
                uint32_t a = lane + 1u;
                uint32_t t_alu_start, t_alu;
                __asm__ volatile (
                    ".rept 29\n\taddi %[a], %[a], 1\n\t.endr\n\t"
                    "j 0f\n\t"
                    ".balign 32\n\t"
                    "0:\n\t"
                    "csrr %[t0], mcycle\n\t"
                    "addi %[a], %[a], 3\n\t"
                    "beqz %[a], 1f\n\t"
                    "1:\n\t"
                    "csrr %[t1], mcycle\n\t"
                    : [a] "+r"(a), [t0] "=&r"(t_alu_start), [t1] "=&r"(t_alu)
                    :
                    : "memory");
                if (a == 0u) errors |= (1u << 4);
                if (lane == 0u && pass == 1u) {
                    status.stall_cycles[4] = t_alu;
                    status.stall_cycles[5] = t_alu_start;
                }
            }
            stall_bar.wait(stall_phase);
            __syncthreads();
        }
    }

    status.window_errors[warp * rows + lane] = errors;
    __syncthreads();

    // Phase 5: Fire-and-forget retirement MMA: all warps arrive before exiting so
    // CTA retirement must drain the backend and deliver this release before CTA 2 runs.
    {
        vortex::barrier tail_done(3);
        if (warp == 0u) tail_done.expect_tx(1);
        tail_done.arrive();
        from_issuer([&] {
            status.mma_ok[11] = vx_blackwell_mma(
                a0, b0, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, tail_done.id());
        });
    }
}

// CTA 2: MXFP4 SMEM overwrite with unequal K32 E8M0 scales (scale_a = 496,
// unaligned scale_b = 497..498, Tile 3), rejected launches (D/scale overlaps,
// illegal N code, reserved flag bit 5, nonzero rs2 lane 3, and lane-0-inactive),
// and cross-command BF16 -> MXFP4 scale-in-older-D full-drain RAW (Tile 4).
void run_cta2(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t a_fp4 = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b_fp4 = a_fp4 + a_panel_bytes;
    const uint32_t a_sc  = a_fp4 + panel_bytes;
    const uint32_t b_sc  = a_sc + a_panel_bytes;
    const uint32_t scale_a = 496u;
    const uint32_t scale_b = 497u; // unaligned 2-column scale_b [497, 498]
    uint32_t errors = 0u;

    vortex::barrier copy_done(1), mma_done(2), raw_done(3);

    // Stage Panel 3 (MXFP4) and Panel 6 (BF16 scale producer) via DXA.
    if (warp == 0u) copy_done.expect_tx(2);
    const uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local, 3u * (panel_bytes / 4u));
        vx_dxa_issue_1d_wg(0, copy_done.id(), local + panel_bytes, 6u * (panel_bytes / 4u));
    });

    // Populate scale_a (1 col) and scale_b (2 cols) in TMEM while DXA runs.
    if (warp == 0u) {
        vx_blackwell_window_t scales{};
        scales.words[0] = mxfp4_scale_a_word(0u, row);
        scales.words[1] = mxfp4_scale_b_word(0u, row);
        scales.words[2] = mxfp4_scale_b_word(0u, row + 32u);
        if (vx_blackwell_tmem_st(scale_a, &scales) != 0u) errors |= (1u << 0);
    }
    copy_done.wait(copy_phase);
    __syncthreads();

    if (warp == 0u) mma_done.expect_tx(7);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        // Malformed 0: D [448, 512) overlaps scale_a [496, 497)
        status.mma_rej[0] = vx_blackwell_mma(
            a_fp4, b_fp4, 448u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            scale_a, scale_b, mma_done.id());
        // Malformed 1: D [436, 500) overlaps scale_b [497, 499) (disjoint from scale_a = 432)
        status.mma_rej[1] = vx_blackwell_mma(
            a_fp4, b_fp4, 436u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            432u, scale_b, mma_done.id());
        // Malformed 2: illegal N code flags[3:2] = 1
        status.mma_rej[2] = vx_blackwell_mma(
            a_fp4, b_fp4, 0u, VX_BLACKWELL_MXFP4 | (1u << 2),
            scale_a, scale_b, mma_done.id());
        // Malformed 3: reserved flag bit 5
        status.mma_rej[3] = vx_blackwell_mma(
            a_fp4, b_fp4, 0u, VX_BLACKWELL_BF16 | (1u << 5),
            0u, 0u, mma_done.id());
        // Malformed 4: nonzero rs2 lane 3 (reserved word)
        status.mma_rej[4] = vx_blackwell_mma_bad_rs2_res(
            a_fp4, b_fp4, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64,
            0u, 0u, mma_done.id(), 1u);
        // Legal MXFP4 SMEM overwrite (Tile 3)
        status.mma_ok[0] = vx_blackwell_mma(
            a_fp4, b_fp4, 0u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            scale_a, scale_b, mma_done.id());
    });
    // Malformed 5: lane-0-inactive launch invoked by lane 1 only.
    // Must return VX_BLACKWELL_INVALID to lane 1 and settle mma_done.
    from_lane1_only([&] {
        status.mma_rej[5] = vx_blackwell_mma(
            a_fp4, b_fp4, 0u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64,
            0u, 0u, mma_done.id());
    });
    mma_done.wait(mma_phase);

    if (warp == 0u) store_tile_from_tmem(0u, 3u, output, row);
    __syncthreads();

    // Cross-command MXFP4 scale-in-older-D full-drain RAW (Tile 4):
    // Older BF16 writes D = [64, 128) whose col 64 holds exact unequal E8M0 scale bytes;
    // Younger MXFP4 consumes scale_a = 64 (overlapping older D!) and writes D = [128, 192).
    if (warp == 0u) raw_done.expect_tx(2);
    const uint32_t raw_phase = raw_done.arrive();
    launch_2_mmas(
        {a_sc, b_sc, 64u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, raw_done.id()},
        {a_fp4, b_fp4, 128u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
         64u, scale_b, raw_done.id()},
        &status.mma_ok[1], &status.mma_ok[2], &status.raw_launch_cycles[0]);
    raw_done.wait(raw_phase);

    if (warp == 0u) store_tile_from_tmem(128u, 4u, output, row);
    status.window_errors[warp * rows + lane] = errors;
}

// CTA 3: BF16 TMEM A (a = 504, d = 440, Tile 5), cross-command BF16 SMEM ->
// BF16 TMEM A RAW (d_old = 64, a_young = 72, d_young = 128, Tile 6), MXFP4 TMEM A
// (a = 504, d = 4, unequal K32 scales, Tile 7), plus malformed misaligned, OOB,
// and D-overlaps-TMEM-A launches.
void run_cta3(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t a_smem = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b = a_smem + a_panel_bytes;
    const uint32_t win_base = 496u;
    const uint32_t scale_a  = 496u;
    const uint32_t scale_b  = 497u;
    const uint32_t a_tmem   = 504u; // last legal TMEM A base: [504, 512)
    uint32_t errors = 0u;

    vortex::barrier copy_done(1), mma_done(2), mma_done2(3);

    // Part 3a: BF16 TMEM A (Tile 5)
    if (warp == 0u) copy_done.expect_tx(1);
    uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local, 4u * (panel_bytes / 4u));
    });
    copy_done.wait(copy_phase);

    if (warp == 0u) {
        vx_blackwell_window_t win{};
        auto packed_a = reinterpret_cast<const uint32_t*>(local);
        for (uint32_t j = 0; j < 8; ++j) win.words[8u + j] = packed_a[row * 8u + j];
        if (vx_blackwell_tmem_st(win_base, &win) != 0u) errors |= (1u << 0);
    }
    __syncthreads();

    const uint32_t flags_bf16 = VX_BLACKWELL_BF16 | VX_BLACKWELL_N64 | VX_BLACKWELL_A_TMEM;
    if (warp == 0u) mma_done.expect_tx(4);
    uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        // Malformed 0: misaligned TMEM A (not a multiple of 4)
        status.mma_rej[0] = vx_blackwell_mma(a_tmem - 2u, b, 0u, flags_bf16, 0u, 0u, mma_done.id());
        // Malformed 1: OOB TMEM A (508 + 8 = 516 > 512)
        status.mma_rej[1] = vx_blackwell_mma(a_tmem + 4u, b, 0u, flags_bf16, 0u, 0u, mma_done.id());
        // Malformed 2: D [448, 512) overlaps TMEM A [504, 512)
        status.mma_rej[2] = vx_blackwell_mma(a_tmem, b, 448u, flags_bf16, 0u, 0u, mma_done.id());
        // Legal BF16 TMEM A: a = 504, d = 440 ([440, 504), congruent to 0 mod 8)
        status.mma_ok[0]  = vx_blackwell_mma(a_tmem, b, 440u, flags_bf16, 0u, 0u, mma_done.id());
    });
    mma_done.wait(mma_phase);

    if (warp == 0u) store_tile_from_tmem(440u, 5u, output, row);
    __syncthreads();

    // Part 3b: Cross-command BF16 SMEM -> BF16 TMEM A RAW (Tile 6):
    // Older BF16 SMEM writes D = [64, 128); younger BF16 TMEM A reads A = [72, 80)
    // directly from older D and writes D = [128, 192).
    if (warp == 0u) mma_done.expect_tx(2);
    mma_phase = mma_done.arrive();
    launch_2_mmas(
        {a_smem, b, 64u, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0u, 0u, mma_done.id()},
        {72u, b, 128u, flags_bf16, 0u, 0u, mma_done.id()},
        &status.mma_ok[1], &status.mma_ok[2], &status.raw_launch_cycles[0]);
    mma_done.wait(mma_phase);

    if (warp == 0u) store_tile_from_tmem(128u, 6u, output, row);
    __syncthreads();

    // Part 3c: MXFP4 TMEM A with unequal K32 scales and d = 4 (congruent to 4 mod 8, Tile 7)
    if (warp == 0u) copy_done.expect_tx(1);
    copy_phase = copy_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local, 5u * (panel_bytes / 4u));
    });
    copy_done.wait(copy_phase);

    if (warp == 0u) {
        vx_blackwell_window_t win{};
        win.words[0] = mxfp4_scale_a_word(1u, row);
        win.words[1] = mxfp4_scale_b_word(1u, row);
        win.words[2] = mxfp4_scale_b_word(1u, row + 32u);
        auto packed_a = reinterpret_cast<const uint32_t*>(local);
        for (uint32_t j = 0; j < 8; ++j) win.words[8u + j] = packed_a[row * 8u + j];
        if (vx_blackwell_tmem_st(win_base, &win) != 0u) errors |= (1u << 1);
    }
    __syncthreads();

    const uint32_t flags_fp4 = VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64 | VX_BLACKWELL_A_TMEM;
    if (warp == 0u) mma_done2.expect_tx(2);
    const uint32_t mma_phase2 = mma_done2.arrive();
    from_issuer([&] {
        // Malformed 3: misaligned D (d = 6, not a multiple of 4)
        status.mma_rej[3] = vx_blackwell_mma(
            a_tmem, b, 6u, flags_fp4, scale_a, scale_b, mma_done2.id());
        // Legal MXFP4 TMEM A: a = 504, d = 4 ([4, 68), congruent to 4 mod 8)
        status.mma_ok[3] = vx_blackwell_mma(
            a_tmem, b, 4u, flags_fp4, scale_a, scale_b, mma_done2.id());
    });
    mma_done2.wait(mma_phase2);

    if (warp == 0u) store_tile_from_tmem(4u, 7u, output, row);
    __syncthreads();

    // Cover the overlap counters with a DXA transfer during an explicit
    // window and no accepted MMA. Each copy writes its own scratch panel.
    if (warp == 0u) copy_done.expect_tx(3);
    copy_phase = copy_done.arrive();
    __syncthreads();
    from_issuer([&] {
        for (uint32_t i = 0; i < 3; ++i)
            vx_dxa_issue_1d_wg(0, copy_done.id(), local + i * panel_bytes, 0);
    });
    if (warp == 1u) {
        vx_blackwell_window_t win;
        vx_blackwell_tmem_ld(4u, &win);
        vx_blackwell_tmem_ld(20u, &win);
    }
    copy_done.wait(copy_phase);
    status.window_errors[warp * rows + lane] = errors;
}

} // namespace

__kernel void kernel_main(kernel_args* __UNIFORM__ arg) {
    auto local  = static_cast<uint8_t*>(__local_mem());
    auto output = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(arg->dst));
    const uint32_t mode = blockIdx.x;
    auto& status = reinterpret_cast<cta_status*>(static_cast<uintptr_t>(arg->status))[mode];
    const uint32_t warp = get_sub_group_id();
    const uint32_t lane = vx_thread_id();
    const uint32_t capacity = vx_blackwell_columns();

    from_issuer([&] { status.capacity = capacity; });
    if (capacity < expected_columns) return;

    switch (mode) {
        case 0u: run_cta0(local, output, status, capacity, warp, lane); break;
        case 1u: run_cta1(local, output, status, warp, lane); break;
        case 2u: run_cta2(local, output, status, warp, lane); break;
        case 3u: run_cta3(local, output, status, warp, lane); break;
        default: break;
    }
}
