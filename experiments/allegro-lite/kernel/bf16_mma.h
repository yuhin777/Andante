#ifndef ALLEGRO_LITE_BF16_MMA_H
#define ALLEGRO_LITE_BF16_MMA_H

#include <stdbool.h>
#include <stdint.h>

/* One issuer per cluster. The three byte offsets refer to contiguous,
 * disjoint, word-aligned 16x16 tiles in the Virgo 128 KiB shared memory.
 * A[m,k] and B[k,n] are BF16. D[m,n] is FP32. */
static inline void virgo_acc_command(uint32_t command) {
    __asm__ volatile ("csrw 0xacc, %0" :: "r"(command) : "memory");
}

static inline void virgo_acc_wait(void) {
    uint32_t busy;
    do {
        __asm__ volatile ("csrr %0, 0xacc" : "=r"(busy) :: "memory");
    } while (busy & 1u);
}

static inline void bf16_mma(uint32_t a_offset, uint32_t b_offset,
                            uint32_t d_offset, bool accumulate) {
    __asm__ volatile ("fence rw,rw" ::: "memory");
    virgo_acc_command((a_offset << 8) | 0x20u);
    virgo_acc_command((b_offset << 8) | 0x21u);
    virgo_acc_command((d_offset << 8) | 0x22u);
    virgo_acc_command(((uint32_t)accumulate << 8) | 0x23u);
    virgo_acc_wait();
    __asm__ volatile ("fence rw,rw" ::: "memory");
}

#endif
