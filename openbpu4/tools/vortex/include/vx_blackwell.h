#ifndef VX_BLACKWELL_H
#define VX_BLACKWELL_H

#include <stdint.h>
#include <vx_intrinsics.h>

#define VX_BLACKWELL_INVALID UINT32_MAX

enum vx_blackwell_flags {
    VX_BLACKWELL_BF16       = 0u,
    VX_BLACKWELL_MXFP4      = 1u << 0,
    VX_BLACKWELL_ACCUMULATE = 1u << 1,
    VX_BLACKWELL_N64        = 0u << 2,
    VX_BLACKWELL_A_TMEM     = 1u << 4
};

// Returns the TMEM column capacity (512 columns x 32 cells x 4 bytes = 64 KiB).
static inline uint32_t vx_blackwell_columns(void) {
    return (uint32_t)csr_read_nv(VX_CSR_BLACKWELL_TMEM_COLUMNS);
}

// Lane 0 supplies the descriptor via two adjacent WGATHER instructions.
// The issuing warp must register one completion event with expect_tx and
// arrive on the CTA barrier before lane 0 issues. Completion settles that
// event in acceptance order.
//
// ABI note: WGATHER writes inactive lanes of x30 (t5) and x31 (t6). When
// calling vx_blackwell_mma from divergent warp code (for example, lane 0 only),
// wrap the call in a __attribute__((noinline)) helper so no live caller values
// occupy t5/t6 in inactive lanes across the call boundary.
//
// a_ref is a 128-byte-aligned local-memory byte offset or, with A_TMEM, a
// 4-column-aligned TMEM base column (a + 8 <= 512).
// b_offset is a 128-byte-aligned local-memory byte offset.
// d_column is a 4-column-aligned TMEM base column (d + 64 <= 512).
static inline uint32_t vx_blackwell_mma(uint32_t a_ref, uint32_t b_offset,
                                        uint32_t d_column, uint32_t flags,
                                        uint32_t scale_a, uint32_t scale_b,
                                        uint32_t barrier_id) {
    register uint32_t desc1 __asm__("x31") = a_ref;
    register uint32_t desc2 __asm__("x30") = scale_a;
    uint32_t status;
    // WGATHER writes inactive lanes of its destination. Keep both gathers and
    // their consumer together so the compiler cannot copy or spill the tuple.
    __asm__ volatile (
        ".insn r4 0x2b, 0, 0, %[desc1], %[b], %[d], %[flags]\n\t"
        ".insn r4 0x2b, 0, 0, %[desc2], %[scale_b], %[barrier], x0\n\t"
        ".insn r 0x0b, 3, 0x35, %[status], %[desc1], %[desc2]"
        : [desc1] "+&r"(desc1), [desc2] "+&r"(desc2), [status] "=r"(status)
        : [b] "r"(b_offset), [d] "r"(d_column), [flags] "r"(flags),
          [scale_b] "r"(scale_b), [barrier] "r"(barrier_id)
        : "memory");
    return status;
}

// Each lane transfers 16 consecutive columns in row = lane for every hardware
// warp ID (all warps in the CTA address the same 32 rows). All 32 lanes must
// be active and supply the same unsigned base column (base + 16 <= 512), which
// may be unaligned.
typedef struct {
    uint32_t words[16];
} vx_blackwell_window_t;

static inline float vx_blackwell_word_as_float(uint32_t word) {
    float value;
    __builtin_memcpy(&value, &word, sizeof(value));
    return value;
}

static inline uint32_t vx_blackwell_float_as_word(float value) {
    uint32_t word;
    __builtin_memcpy(&word, &value, sizeof(word));
    return word;
}

// The instruction encodes f0 as the window base. Name every implicit operand
// so the compiler can preserve live FP values and move raw bits at the boundary.
#define VX_BLACKWELL_WINDOW(APPLY) \
    APPLY(0), APPLY(1), APPLY(2), APPLY(3), APPLY(4), APPLY(5), APPLY(6), APPLY(7), \
    APPLY(8), APPLY(9), APPLY(10), APPLY(11), APPLY(12), APPLY(13), APPLY(14), APPLY(15)
#define VX_BLACKWELL_FREG(i) reg##i __asm__("f" #i)
#define VX_BLACKWELL_OUTPUT(i) "=f"(reg##i)
#define VX_BLACKWELL_RESULT(i) vx_blackwell_float_as_word(reg##i)

static inline void vx_blackwell_tmem_ld(uint32_t base, vx_blackwell_window_t *window) {
    register float VX_BLACKWELL_WINDOW(VX_BLACKWELL_FREG);
    __asm__ volatile (".insn r 0x0b, 5, 0x35, x0, %[base], x0"
                      : VX_BLACKWELL_WINDOW(VX_BLACKWELL_OUTPUT)
                      : [base] "r"(base)
                      : "memory");
    const vx_blackwell_window_t result = {{VX_BLACKWELL_WINDOW(VX_BLACKWELL_RESULT)}};
    *window = result;
}

#define VX_BLACKWELL_SOURCE(i) VX_BLACKWELL_FREG(i) = vx_blackwell_word_as_float(window->words[i])
#define VX_BLACKWELL_INPUT(i) "f"(reg##i)

// Store commits its scalar status after all 16 columns have been acknowledged.
static inline uint32_t vx_blackwell_tmem_st(uint32_t base, const vx_blackwell_window_t *window) {
    register float VX_BLACKWELL_WINDOW(VX_BLACKWELL_SOURCE);
    uint32_t status;
    __asm__ volatile (".insn r 0x0b, 6, 0x35, %[status], %[base], x0"
                      : [status] "=&r"(status)
                      : [base] "r"(base), VX_BLACKWELL_WINDOW(VX_BLACKWELL_INPUT)
                      : "memory");
    return status;
}

#undef VX_BLACKWELL_INPUT
#undef VX_BLACKWELL_SOURCE
#undef VX_BLACKWELL_RESULT
#undef VX_BLACKWELL_OUTPUT
#undef VX_BLACKWELL_FREG
#undef VX_BLACKWELL_WINDOW

// Native SMEM panel layout: each A row (0..31) or B column (0..63) occupies
// 32 consecutive bytes in increasing K order.
static inline uint32_t vx_blackwell_panel_byte(uint32_t row, uint32_t kbyte) {
    return 32u * row + kbyte;
}

#endif
