#include "openbpu4.h"

uint32_t check_wrappers(void) {
    // E2M1 code 2 and E8M0 exponent 127 both encode one.
    ob4_window_t scales = {{0}};
    scales.words[0] = scales.words[1] = scales.words[2] = UINT32_C(0x7f7f);
    uint32_t errors = ob4_tmem_st(496, &scales);
    for (uint32_t addr = 0; addr < 3072; addr += 128)
        errors |= ob4_store_line(addr, UINT32_C(0x22222222));
    errors |= ob4_mma_mxfp4_at(0, 1024, 0, 496, 497);
    errors |= ob4_mma_accum_mxfp4_at(0, 1024, 0, 496, 497);
    errors |= ob4_wait();
    errors |= (ob4_read_column(0) != UINT32_C(0x43000000)) << 1;

    // An even invalid mode would overwrite 128 with 64; an odd one would add 64.
    errors |= (ob4_issue_mxfp4(0, 1024, 0, 496, 497, 2) != UINT32_MAX) << 2;
    errors |= (ob4_read_column(0) != UINT32_C(0x43000000)) << 3;
    errors |= ob4_phase_expect(1, 1);
    errors |= ob4_phase_arrive(1, 1);
    errors |= ob4_phase_bind(1);
    errors |= (ob4_issue_mxfp4(0, 1024, 0, 496, 497, 3) != UINT32_MAX) << 4;
    errors |= (ob4_phase_wait(1, 0) != 1) << 5;
    errors |= (ob4_read_column(0) != UINT32_C(0x43000000)) << 6;
    return errors;
}
