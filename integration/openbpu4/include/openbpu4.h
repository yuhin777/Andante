#ifndef ANDANTE_OPENBPU4_H
#define ANDANTE_OPENBPU4_H

#include <stdint.h>

// All 32 lanes execute together. Scratchpad addresses, TMEM base columns and
// SET slot indices are uniform. Each lane can select its own GET slot.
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

static inline uint32_t ob4_mma_bf16_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column) {
    // Keep oversized byte addresses invalid when packing the format and column fields.
    if (a_bytes > UINT16_MAX || (b_bytes & UINT32_C(0x7fffffff)) > UINT16_MAX || d_column > 448)
        return ob4_issue_mma(UINT32_MAX, UINT32_MAX);
    return ob4_issue_mma(a_bytes | (d_column << 16), b_bytes);
}

static inline uint32_t ob4_mma_bf16(uint32_t a_bytes, uint32_t b_bytes) {
    return ob4_mma_bf16_at(a_bytes, b_bytes, 0);
}

// Add this K16 product to 64 columns initialized by earlier MMAs in this CTA.
static inline uint32_t ob4_mma_accum_bf16_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column) {
    return ob4_mma_bf16_at(a_bytes, b_bytes | UINT32_C(0x80000000), d_column);
}

static inline uint32_t ob4_mma_accum_bf16(uint32_t a_bytes, uint32_t b_bytes) {
    return ob4_mma_accum_bf16_at(a_bytes, b_bytes, 0);
}

static inline uint32_t ob4_issue_mxfp4(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column,
                                      uint32_t scale_a, uint32_t scale_b, uint32_t accumulate) {
    if (a_bytes > UINT16_MAX || b_bytes > UINT16_MAX || d_column > 448 ||
        scale_a > 511 || scale_b > 510)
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

static inline uint32_t ob4_window_set(uint32_t slot, uint32_t lane_word) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 4, 0, %0, %1, %2"
                      : "=r"(status) : "r"(slot), "r"(lane_word) : "memory");
    return status;
}

static inline uint32_t ob4_window_get(uint32_t lane_slot) {
    uint32_t bits;
    __asm__ volatile (".insn r 0x5b, 5, 0, %0, %1, x0"
                      : "=r"(bits) : "r"(lane_slot) : "memory");
    return bits;
}

static inline uint32_t ob4_load16(uint32_t base_column) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 6, 0, %0, %1, x0"
                      : "=r"(status) : "r"(base_column) : "memory");
    return status;
}

static inline uint32_t ob4_store16(uint32_t base_column) {
    uint32_t status;
    __asm__ volatile (".insn r 0x5b, 7, 0, %0, %1, x0"
                      : "=r"(status) : "r"(base_column) : "memory");
    return status;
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

// Returns one after the phase changes, or UINT32_MAX on invalid operands.
static inline uint32_t ob4_phase_wait(uint32_t slot, uint32_t old_phase) {
    uint32_t ready;
    do {
        ready = ob4_phase_test(slot, old_phase);
    } while (ready == 0);
    return ready;
}

#endif
