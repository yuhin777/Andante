#ifndef ANDANTE_OPENBPU4_H
#define ANDANTE_OPENBPU4_H

#include <stdint.h>

#define OB4_MMA_A_TMEM UINT32_C(0x20000000)

#if defined(__riscv) && __riscv_xlen == 64
// Eight-lane baseline with ENABLE_IDX. Pass the full physical address and
// {parity, destination, slot[3:0]}. Only a zero return promises an arrival.
#define OB4_IDX_SUBMIT_OP 24
static inline uint32_t ob4_idx_submit(uint64_t descriptor, uint64_t binding) {
    uint64_t status;
    __asm__ volatile (".insn r 0x5b, %3, %4, %0, %1, %2"
                      : "=r"(status) : "r"(descriptor), "r"(binding),
                        "i"(OB4_IDX_SUBMIT_OP & 7), "i"(OB4_IDX_SUBMIT_OP >> 3) : "memory");
    return (uint32_t)status;
}
#endif

// All 32 lanes execute together. Scratchpad, TMEM base columns, DXA
// descriptors and phase slots are uniform across the warp.
static inline uint32_t ob4_store_line(uint32_t byte_address, uint32_t lane_word) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 0, 0, %0, %1, %2"
                      : "=r"(status) : "r"(byte_address), "r"(lane_word) : "memory");
    return status;
}

static inline uint32_t ob4_issue_mma(uint32_t a_descriptor, uint32_t b_descriptor) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 1, 0, %0, %1, %2"
                      : "=r"(status) : "r"(a_descriptor), "r"(b_descriptor) : "memory");
    return status;
}

static inline uint32_t ob4_issue_bf16(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column,
                                      uint32_t accumulate) {
    if (a_bytes > UINT16_MAX || b_bytes > UINT16_MAX || d_column > 448 || accumulate > 1)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    return ob4_issue_mma(a_bytes | (d_column << 16), b_bytes | (accumulate << 31));
}

static inline uint32_t ob4_mma_bf16_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column) {
    return ob4_issue_bf16(a_bytes, b_bytes, d_column, 0);
}

static inline uint32_t ob4_mma_bf16(uint32_t a_bytes, uint32_t b_bytes) {
    return ob4_mma_bf16_at(a_bytes, b_bytes, 0);
}

// Add this K16 product to 64 columns initialized by earlier MMAs in this CTA.
static inline uint32_t ob4_mma_accum_bf16_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column) {
    return ob4_issue_bf16(a_bytes, b_bytes, d_column, 1);
}

static inline uint32_t ob4_mma_accum_bf16(uint32_t a_bytes, uint32_t b_bytes) {
    return ob4_mma_accum_bf16_at(a_bytes, b_bytes, 0);
}

static inline uint32_t ob4_mma_bf16_tmem_a_at(uint32_t a_column, uint32_t b_bytes,
                                              uint32_t d_column) {
    if (a_column > 504 || b_bytes > UINT16_MAX || d_column > 448)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    return ob4_issue_mma(a_column | (d_column << 16), b_bytes | OB4_MMA_A_TMEM);
}

static inline uint32_t ob4_mma_bf16_accum_tmem_a_at(uint32_t a_column, uint32_t b_bytes,
                                                    uint32_t d_column) {
    if (a_column > 504 || b_bytes > UINT16_MAX || d_column > 448)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    return ob4_issue_mma(a_column | (d_column << 16),
                         b_bytes | OB4_MMA_A_TMEM | UINT32_C(0x80000000));
}

static inline uint32_t ob4_issue_mxfp4(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column,
                                      uint32_t scale_a, uint32_t scale_b, uint32_t accumulate) {
    if (a_bytes > UINT16_MAX || b_bytes > UINT16_MAX || d_column > 448 ||
        scale_a > 511 || scale_b > 510 || accumulate > 1)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    const uint32_t a = a_bytes | (d_column << 16) | ((scale_a & 127u) << 25);
    const uint32_t b = b_bytes | (scale_b << 16) | ((scale_a >> 7) << 25)
                     | UINT32_C(0x40000000) | (accumulate << 31);
    return ob4_issue_mma(a, b);
}

static inline uint32_t ob4_mma_mxfp4_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column,
                                       uint32_t scale_a, uint32_t scale_b) {
    return ob4_issue_mxfp4(a_bytes, b_bytes, d_column, scale_a, scale_b, 0);
}

static inline uint32_t ob4_mma_accum_mxfp4_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column,
                                             uint32_t scale_a, uint32_t scale_b) {
    return ob4_issue_mxfp4(a_bytes, b_bytes, d_column, scale_a, scale_b, 1);
}

static inline uint32_t ob4_issue_mxfp4_tmem_a(uint32_t a_column, uint32_t b_bytes,
                                              uint32_t d_column, uint32_t scale_a,
                                              uint32_t scale_b, uint32_t accumulate) {
    if (a_column > 504 || b_bytes > UINT16_MAX || d_column > 448 ||
        scale_a > 511 || scale_b > 510 || accumulate > 1)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    const uint32_t a = a_column | (d_column << 16) | ((scale_a & 127u) << 25);
    const uint32_t b = b_bytes | (scale_b << 16) | ((scale_a >> 7) << 25)
                     | OB4_MMA_A_TMEM | UINT32_C(0x40000000) | (accumulate << 31);
    return ob4_issue_mma(a, b);
}

static inline uint32_t ob4_mma_mxfp4_tmem_a_at(uint32_t a_column, uint32_t b_bytes,
                                               uint32_t d_column, uint32_t scale_a,
                                               uint32_t scale_b) {
    return ob4_issue_mxfp4_tmem_a(a_column, b_bytes, d_column, scale_a, scale_b, 0);
}

static inline uint32_t ob4_mma_accum_mxfp4_tmem_a_at(uint32_t a_column, uint32_t b_bytes,
                                                     uint32_t d_column, uint32_t scale_a,
                                                     uint32_t scale_b) {
    return ob4_issue_mxfp4_tmem_a(a_column, b_bytes, d_column, scale_a, scale_b, 1);
}

static inline uint32_t ob4_wait(void) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 2, 0, %0, x0, x0" : "=r"(status) :: "memory");
    return status;
}

static inline uint32_t ob4_read_column(uint32_t column) {
    uint32_t bits;
    __asm__ volatile (".insn r 0x5b, 3, 0, %0, %1, x0"
                      : "=r"(bits) : "r"(column) : "memory");
    return bits;
}

// Program a 1D DXA descriptor slot (0..7). Invalid parameters emit rs2 = 0 (tile_lines = 0).
static inline uint32_t ob4_dxa_program_1d(uint32_t slot, uint32_t global_base,
                                          uint32_t total_elems, uint32_t tile_elems,
                                          uint32_t elem_bytes) {
    uint32_t elem_log2 = 0;
    uint32_t valid = 1;
    switch (elem_bytes) {
        case 1: elem_log2 = 0; break;
        case 2: elem_log2 = 1; break;
        case 4: elem_log2 = 2; break;
        case 8: elem_log2 = 3; break;
        default: valid = 0; break;
    }
    const uint64_t tile_bytes = (uint64_t)tile_elems * elem_bytes;
    const uint64_t total_bytes = (uint64_t)total_elems * elem_bytes;
    if (slot > 7 ||
        tile_bytes < 128 || tile_bytes > 65536 || (tile_bytes % 128) != 0 ||
        (total_bytes % 64) != 0 || total_bytes > (uint64_t)0x1ffffu * 64ULL) {
        valid = 0;
    }
    const uint32_t tile_lines = (uint32_t)(tile_bytes / 128);
    const uint32_t total_bursts = (uint32_t)(total_bytes / 64);
    const uint32_t cfg = valid
        ? ((slot & 7u) | ((elem_log2 & 3u) << 3) | ((tile_lines & 0x3ffu) << 5) |
           ((total_bursts & 0x1ffffu) << 15))
        : 0u;
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 4, 0, %0, %1, %2"
                      : "=r"(status) : "r"(global_base), "r"(cfg) : "memory");
    return status;
}

static inline uint32_t ob4_raw_dxa_issue_1d(uint32_t rs1, uint32_t elem_coord) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 5, 0, %0, %1, %2"
                      : "=r"(status) : "r"(rs1), "r"(elem_coord) : "memory");
    return status;
}

// Launch a 1D DXA transfer with inline barrier binding (has_bar = 1).
static inline uint32_t ob4_dxa_issue_1d(uint32_t desc_slot, uint32_t bar_slot,
                                        uint32_t scratch_offset, uint32_t elem_coord) {
    if (bar_slot > 7)
        return UINT32_MAX;
    const uint32_t binding = UINT32_C(0x00400000) | (bar_slot << 19);
    // Reserved bit 23 rejects the transfer while preserving its inline binding.
    if (desc_slot > 7 || scratch_offset > UINT16_MAX)
        return ob4_raw_dxa_issue_1d(binding | UINT32_C(0x00800000), elem_coord);
    return ob4_raw_dxa_issue_1d(binding | (desc_slot << 16) | scratch_offset, elem_coord);
}

// Launch a 1D DXA transfer without inline barrier binding (has_bar = 0).
static inline uint32_t ob4_dxa_issue_1d_unbound(uint32_t desc_slot, uint32_t scratch_offset,
                                                uint32_t elem_coord) {
    if (desc_slot > 7 || scratch_offset > UINT16_MAX)
        return ob4_raw_dxa_issue_1d(UINT32_C(0x00800000), elem_coord);
    return ob4_raw_dxa_issue_1d(scratch_offset | (desc_slot << 16), elem_coord);
}

typedef struct {
    uint32_t words[16];
} ob4_window_t;

static inline float ob4_word_as_float(uint32_t word) {
    float value;
    __builtin_memcpy(&value, &word, sizeof(value));
    return value;
}

static inline uint32_t ob4_float_as_word(float value) {
    uint32_t word;
    __builtin_memcpy(&word, &value, sizeof(word));
    return word;
}

// Each window instruction transfers f0..f15 directly for all 32 lanes.
#define OB4_WINDOW(APPLY) \
    APPLY(0), APPLY(1), APPLY(2), APPLY(3), APPLY(4), APPLY(5), APPLY(6), APPLY(7), \
    APPLY(8), APPLY(9), APPLY(10), APPLY(11), APPLY(12), APPLY(13), APPLY(14), APPLY(15)
#define OB4_FREG(i) reg##i __asm__("f" #i)
#define OB4_OUTPUT(i) "=f"(reg##i)
#define OB4_RESULT(i) ob4_float_as_word(reg##i)

static inline __attribute__((always_inline)) uint32_t ob4_tmem_ld(
    uint32_t base, ob4_window_t *window) {
    register float OB4_WINDOW(OB4_FREG);
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 6, 0, %[status], %[base], x0"
                      : [status] "=&r"(status), OB4_WINDOW(OB4_OUTPUT)
                      : [base] "r"(base)
                      : "memory");
    const ob4_window_t result = {{OB4_WINDOW(OB4_RESULT)}};
    *window = result;
    return status;
}

#define OB4_INPUT_NAMED(i) [f##i] "f"(reg##i)
#define OB4_FOLD_LANE(i) \
    "xori %[tmp], %[idx], " #i "\n\t" \
    "seqz %[tmp], %[tmp]\n\t" \
    "sub %[tmp], x0, %[tmp]\n\t" \
    "fmv.x.w %[val], %[f" #i "]\n\t" \
    "xor %[val], %[val], %[acc]\n\t" \
    "and %[val], %[val], %[tmp]\n\t" \
    "xor %[acc], %[val], %[acc]\n\t"

// Load a 16-word TMEM window into f0..f15 and fold out the selected lane word
// using only 3 GPRs (acc, tmp, val) so all 16 window words are never live at once.
static inline __attribute__((always_inline)) uint32_t ob4_tmem_ld_word(
    uint32_t base, uint32_t index, uint32_t *status_out) {
    register float OB4_WINDOW(OB4_FREG);
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 6, 0, %[status], %[base], x0"
                      : [status] "=&r"(status), OB4_WINDOW(OB4_OUTPUT)
                      : [base] "r"(base)
                      : "memory");
    const uint32_t idx = index & 15u;
    uint32_t acc, tmp, val;
    __asm__ (
        "fmv.x.w %[acc], %[f0]\n\t"
        OB4_FOLD_LANE(1) OB4_FOLD_LANE(2) OB4_FOLD_LANE(3)
        OB4_FOLD_LANE(4) OB4_FOLD_LANE(5) OB4_FOLD_LANE(6)
        OB4_FOLD_LANE(7) OB4_FOLD_LANE(8) OB4_FOLD_LANE(9)
        OB4_FOLD_LANE(10) OB4_FOLD_LANE(11) OB4_FOLD_LANE(12)
        OB4_FOLD_LANE(13) OB4_FOLD_LANE(14) OB4_FOLD_LANE(15)
        : [acc] "=&r"(acc), [tmp] "=&r"(tmp), [val] "=&r"(val)
        : [idx] "r"(idx), OB4_WINDOW(OB4_INPUT_NAMED)
    );
    if (status_out)
        *status_out = status;
    return acc;
}

#undef OB4_FOLD_LANE
#undef OB4_INPUT_NAMED

#define OB4_SOURCE(i) OB4_FREG(i) = ob4_word_as_float(window->words[i])
#define OB4_INPUT(i) "f"(reg##i)

static inline __attribute__((always_inline)) uint32_t ob4_tmem_st(
    uint32_t base, const ob4_window_t *window) {
    register float OB4_WINDOW(OB4_SOURCE);
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 7, 0, %[status], %[base], x0"
                      : [status] "=&r"(status)
                      : [base] "r"(base), OB4_WINDOW(OB4_INPUT)
                      : "memory");
    return status;
}

#undef OB4_INPUT
#undef OB4_SOURCE
#undef OB4_RESULT
#undef OB4_OUTPUT
#undef OB4_FREG
#undef OB4_WINDOW

static inline __attribute__((always_inline)) uint32_t ob4_select_mask(uint32_t bit) {
    uint32_t mask;
    __asm__("sub %0, x0, %1" : "=r"(mask) : "r"(bit));
    return mask;
}

static inline __attribute__((always_inline)) uint32_t ob4_select_masked(
    uint32_t mask, uint32_t yes, uint32_t no) {
    uint32_t difference;
    __asm__("xor %0, %2, %3\n\t"
            "and %0, %0, %1\n\t"
            "xor %0, %0, %3"
            : "=&r"(difference)
            : "r"(mask), "r"(yes), "r"(no));
    return difference;
}

static inline __attribute__((always_inline)) uint32_t ob4_select_word(
    uint32_t condition, uint32_t yes, uint32_t no) {
    return ob4_select_masked(ob4_select_mask(condition), yes, no);
}

// Branchless 4-level selection tree over constant window slots keeps f0..f15 in registers.
static inline __attribute__((always_inline)) uint32_t ob4_window_lane_word(
    const ob4_window_t *window, uint32_t index) {
    const uint32_t m0 = ob4_select_mask(index & 1u);
    const uint32_t m1 = ob4_select_mask((index >> 1) & 1u);
    const uint32_t m2 = ob4_select_mask((index >> 2) & 1u);
    const uint32_t m3 = ob4_select_mask((index >> 3) & 1u);
    const uint32_t *const w = window->words;
    const uint32_t q0 = ob4_select_masked(m1,
        ob4_select_masked(m0, w[3], w[2]),
        ob4_select_masked(m0, w[1], w[0]));
    const uint32_t q1 = ob4_select_masked(m1,
        ob4_select_masked(m0, w[7], w[6]),
        ob4_select_masked(m0, w[5], w[4]));
    const uint32_t h0 = ob4_select_masked(m2, q1, q0);
    const uint32_t q2 = ob4_select_masked(m1,
        ob4_select_masked(m0, w[11], w[10]),
        ob4_select_masked(m0, w[9], w[8]));
    const uint32_t q3 = ob4_select_masked(m1,
        ob4_select_masked(m0, w[15], w[14]),
        ob4_select_masked(m0, w[13], w[12]));
    const uint32_t h1 = ob4_select_masked(m2, q3, q2);
    return ob4_select_masked(m3, h1, h0);
}

// Launch a 3072-byte global-to-scratchpad copy. Both addresses are byte offsets
// in their respective spaces, aligned to 64 and 128 bytes respectively.
static inline uint32_t ob4_copy_panel(uint32_t global_address, uint32_t scratch_address) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 0, 1, %0, %1, %2"
                      : "=r"(status) : "r"(global_address), "r"(scratch_address) : "memory");
    return status;
}

static inline uint32_t ob4_wait_copy(void) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 1, 1, %0, x0, x0" : "=r"(status) :: "memory");
    return status;
}

static inline uint32_t ob4_phase_expect(uint32_t slot, uint32_t count) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 2, 1, %0, %1, %2"
                      : "=r"(status) : "r"(slot), "r"(count) : "memory");
    return status;
}

static inline uint32_t ob4_phase_arrive(uint32_t slot, uint32_t participants) {
    uint32_t phase;
    __asm__ volatile (".insn r 0x5b, 3, 1, %0, %1, %2"
                      : "=r"(phase) : "r"(slot), "r"(participants) : "memory");
    return phase;
}

static inline uint32_t ob4_phase_bind(uint32_t slot) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 4, 1, %0, %1, x0"
                      : "=r"(status) : "r"(slot) : "memory");
    return status;
}

static inline uint32_t ob4_phase_test(uint32_t slot, uint32_t old_phase) {
    uint32_t ready;
    __asm__ volatile (".insn r 0x5b, 5, 1, %0, %1, %2"
                      : "=r"(ready) : "r"(slot), "r"(old_phase) : "memory");
    return ready;
}

// Parks the warp until the phase changes, returning one, or UINT32_MAX on invalid operands.
static inline uint32_t ob4_phase_wait(uint32_t slot, uint32_t old_phase) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 6, 1, %0, %1, %2"
                      : "=r"(status) : "r"(slot), "r"(old_phase) : "memory");
    return status;
}

static inline uint32_t ob4_shfl_ctrl(uint32_t bval, uint32_t cval, uint32_t mask) {
    return (bval & 0x3fu) | ((cval & 0x3fu) << 6) | ((mask & 0x3fu) << 12);
}

static inline uint32_t ob4_shfl_up(uint32_t value, uint32_t bval, uint32_t cval, uint32_t mask) {
    uint32_t result;
    const uint32_t ctrl = ob4_shfl_ctrl(bval, cval, mask);
    __asm__ volatile (".insn r 0x5b, 0, 2, %0, %1, %2"
                      : "=r"(result) : "r"(value), "r"(ctrl));
    return result;
}

static inline uint32_t ob4_shfl_down(uint32_t value, uint32_t bval, uint32_t cval, uint32_t mask) {
    uint32_t result;
    const uint32_t ctrl = ob4_shfl_ctrl(bval, cval, mask);
    __asm__ volatile (".insn r 0x5b, 1, 2, %0, %1, %2"
                      : "=r"(result) : "r"(value), "r"(ctrl));
    return result;
}

static inline uint32_t ob4_shfl_bfly(uint32_t value, uint32_t bval, uint32_t cval, uint32_t mask) {
    uint32_t result;
    const uint32_t ctrl = ob4_shfl_ctrl(bval, cval, mask);
    __asm__ volatile (".insn r 0x5b, 2, 2, %0, %1, %2"
                      : "=r"(result) : "r"(value), "r"(ctrl));
    return result;
}

static inline uint32_t ob4_shfl_idx(uint32_t value, uint32_t bval, uint32_t cval, uint32_t mask) {
    uint32_t result;
    const uint32_t ctrl = ob4_shfl_ctrl(bval, cval, mask);
    __asm__ volatile (".insn r 0x5b, 3, 2, %0, %1, %2"
                      : "=r"(result) : "r"(value), "r"(ctrl));
    return result;
}

#endif
