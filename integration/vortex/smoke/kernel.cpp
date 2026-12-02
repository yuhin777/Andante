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
// Section 5 compute_tile BF16 SMEM overwrite flow.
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

// CTA 1: concurrent DXA copy overlapping compute, two back-to-back queued BF16
// SMEM MMAs accumulating on the same D (d = 448, delta = 0), a malformed launch
// between legal launches exercising 2-record backpressure and in-order barrier
// settlement, and a fire-and-forget retirement MMA drained before CTA 2 starts.
void run_cta1(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t a0 = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b0 = a0 + a_panel_bytes;
    const uint32_t a1 = a0 + panel_bytes;
    const uint32_t b1 = a1 + a_panel_bytes;
    const uint32_t d_hi = 448u; // last legal D base: [448, 512)
    uint32_t errors = 0u;

    vortex::barrier copy_done(1), mma_done(2), tail_done(3), warmup_done(4);

    // Stage Panel 1 into local[0 .. panel_bytes-1]
    if (warp == 0u) copy_done.expect_tx(1);
    uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local, 1u * (panel_bytes / 4u));
    });
    copy_done.wait(copy_phase);

    // Overlap DXA copy of Panel 2 into local[panel_bytes .. 2*panel_bytes-1]
    // with an executing MMA consuming Panel 1 (exercises TC-over-DXA priority).
    if (warp == 0u) {
        copy_done.expect_tx(1);
        warmup_done.expect_tx(1);
    }
    copy_phase = copy_done.arrive();
    const uint32_t warmup_phase = warmup_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local + panel_bytes, 2u * (panel_bytes / 4u));
        status.mma_ok[0] = vx_blackwell_mma(
            a0, b0, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, warmup_done.id());
    });
    copy_done.wait(copy_phase);
    warmup_done.wait(warmup_phase);

    // Two back-to-back queued BF16 SMEM MMAs accumulating on the same d = 448 (delta = 0).
    if (warp == 0u) mma_done.expect_tx(2);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        status.mma_ok[1] = vx_blackwell_mma(
            a0, b0, d_hi, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, mma_done.id());
        status.mma_ok[2] = vx_blackwell_mma(
            a1, b1, d_hi, VX_BLACKWELL_BF16 | VX_BLACKWELL_ACCUMULATE | VX_BLACKWELL_N64,
            0, 0, mma_done.id());
    });
    mma_done.wait(mma_phase);

    if (warp == 0u) store_tile_from_tmem(d_hi, 1u, output, row);
    __syncthreads();

    // Malformed launch queued between two legal launches (3 launches > 2 records):
    // verifies 3rd launch stalls until record 0 retires and malformed event settles in order.
    if (warp == 0u) tail_done.expect_tx(3);
    const uint32_t tail_phase = tail_done.arrive();
    from_issuer([&] {
        status.mma_ok[3] = vx_blackwell_mma(
            a0, b0, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, tail_done.id());
        status.mma_rej[0] = vx_blackwell_mma(
            a0 + 64u, b0, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, tail_done.id());
        status.mma_ok[4] = vx_blackwell_mma(
            a1, b1, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_ACCUMULATE | VX_BLACKWELL_N64,
            0, 0, tail_done.id());
    });
    tail_done.wait(tail_phase);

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
    status.window_errors[warp * rows + lane] = errors;
    __syncthreads();

    // Fire-and-forget retirement MMA: all warps arrive before exiting so CTA
    // retirement must drain the backend and deliver this release before CTA 2 runs.
    if (warp == 0u) tail_done.expect_tx(1);
    tail_done.arrive();
    from_issuer([&] {
        status.mma_ok[5] = vx_blackwell_mma(
            a0, b0, 0, VX_BLACKWELL_BF16 | VX_BLACKWELL_N64, 0, 0, tail_done.id());
    });
}

// CTA 2: MXFP4 SMEM overwrite with unequal K32 E8M0 scales (scale_a = 496,
// unaligned scale_b = 497..498), plus malformed D/scale overlap and illegal N code.
void run_cta2(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t a = static_cast<uint32_t>(uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE));
    const uint32_t b = a + a_panel_bytes;
    const uint32_t scale_a = 496u;
    const uint32_t scale_b = 497u; // unaligned 2-column scale_b [497, 498]
    uint32_t errors = 0u;

    vortex::barrier copy_done(1), mma_done(2);

    if (warp == 0u) copy_done.expect_tx(1);
    const uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] {
        vx_dxa_issue_1d_wg(0, copy_done.id(), local, 3u * (panel_bytes / 4u));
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

    if (warp == 0u) mma_done.expect_tx(4);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        // Malformed 0: D [448, 512) overlaps scale_a [496, 497)
        status.mma_rej[0] = vx_blackwell_mma(
            a, b, 448u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            scale_a, scale_b, mma_done.id());
        // Malformed 1: D [436, 500) overlaps scale_b [497, 499) (disjoint from scale_a = 432)
        status.mma_rej[1] = vx_blackwell_mma(
            a, b, 436u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            432u, scale_b, mma_done.id());
        // Malformed 2: illegal N code flags[3:2] = 1
        status.mma_rej[2] = vx_blackwell_mma(
            a, b, 0u, VX_BLACKWELL_MXFP4 | (1u << 2),
            scale_a, scale_b, mma_done.id());
        // Legal MXFP4 SMEM overwrite
        status.mma_ok[0] = vx_blackwell_mma(
            a, b, 0u, VX_BLACKWELL_MXFP4 | VX_BLACKWELL_N64,
            scale_a, scale_b, mma_done.id());
    });
    mma_done.wait(mma_phase);

    if (warp == 0u) store_tile_from_tmem(0u, 2u, output, row);
    status.window_errors[warp * rows + lane] = errors;
}

// CTA 3: BF16 TMEM A (a = 504, d = 440) and MXFP4 TMEM A (a = 504, d = 4,
// unequal K32 scales), plus malformed misaligned, OOB, and D-overlaps-TMEM-A
// (a = 504, d = 448) launches.
void run_cta3(uint8_t* local, uint32_t* output, cta_status& status,
              uint32_t warp, uint32_t lane) {
    const uint32_t row = lane;
    const uint32_t b = static_cast<uint32_t>(
        uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE)) + a_panel_bytes;
    const uint32_t win_base = 496u;
    const uint32_t scale_a  = 496u;
    const uint32_t scale_b  = 497u;
    const uint32_t a_tmem   = 504u; // last legal TMEM A base: [504, 512)
    uint32_t errors = 0u;

    vortex::barrier copy_done(1), mma_done(2), mma_done2(3);

    // Part 3a: BF16 TMEM A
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
    const uint32_t mma_phase = mma_done.arrive();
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

    if (warp == 0u) store_tile_from_tmem(440u, 3u, output, row);
    __syncthreads();

    // Part 3b: MXFP4 TMEM A with unequal K32 scales and d = 4 (congruent to 4 mod 8)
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
        status.mma_ok[1] = vx_blackwell_mma(
            a_tmem, b, 4u, flags_fp4, scale_a, scale_b, mma_done2.id());
    });
    mma_done2.wait(mma_phase2);

    if (warp == 0u) store_tile_from_tmem(4u, 4u, output, row);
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
