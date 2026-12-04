#include "openbpu4.h"

uint32_t check_wrappers(void) {
    uint32_t errors = 0;
    // A and B contain BF16 ones, so every K16 product is exactly 16.
    for (uint32_t addr = 0; addr < 3072; addr += 128)
        errors |= ob4_store_line(addr, UINT32_C(0x3f803f80));
    errors |= ob4_mma_bf16(0, 1024);
    errors |= ob4_mma_bf16_at(0, 1024, 64);
    errors |= ob4_wait();
    errors |= (ob4_read_column(0) != UINT32_C(0x41800000)) << 1;
    errors |= (ob4_read_column(64) != UINT32_C(0x41800000)) << 2;

    const uint32_t bad_b = UINT32_C(0x80000400);
    errors |= (ob4_mma_bf16(0, bad_b) != UINT32_MAX) << 3;
    errors |= (ob4_mma_bf16_at(0, bad_b, 64) != UINT32_MAX) << 4;
    errors |= (ob4_mma_accum_bf16(0, bad_b) != UINT32_MAX) << 5;
    errors |= (ob4_mma_accum_bf16_at(0, bad_b, 64) != UINT32_MAX) << 6;
    errors |= ob4_wait();
    errors |= (ob4_read_column(0) != UINT32_C(0x41800000)) << 7;
    errors |= (ob4_read_column(64) != UINT32_C(0x41800000)) << 8;
    errors |= ob4_mma_accum_bf16(0, 1024);
    errors |= ob4_mma_accum_bf16_at(0, 1024, 64);
    errors |= ob4_wait();
    errors |= (ob4_read_column(0) != UINT32_C(0x42000000)) << 9;
    errors |= (ob4_read_column(64) != UINT32_C(0x42000000)) << 10;
    return errors;
}
