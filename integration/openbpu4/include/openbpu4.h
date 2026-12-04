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

static inline uint32_t ob4_mma_bf16_at(uint32_t a_bytes, uint32_t b_bytes, uint32_t d_column) {
    uint32_t status;
    // Keep oversized arguments invalid when packing A and D in one register.
    const uint32_t descriptor = (a_bytes <= UINT16_MAX && d_column <= 448)
                              ? a_bytes | (d_column << 16) : UINT32_MAX;
    __asm__ volatile (".insn r 0x5b, 1, 0, %0, %1, %2"
                      : "=r"(status) : "r"(descriptor), "r"(b_bytes) : "memory");
    return status;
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

#endif
