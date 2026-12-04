#include "openbpu4.h"

uint32_t check_wrappers(void) {
    uint32_t errors = 0;
    // Make a spurious credit to slot 7 visible throughout the test.
    errors |= ob4_phase_expect(7, 1);
    errors |= ob4_phase_arrive(7, 1);

    // Unrepresentable inline descriptors settle the requested event.
    errors |= ob4_phase_expect(3, 1);
    errors |= ob4_phase_arrive(3, 1);
    errors |= (ob4_dxa_issue_1d(8, 3, 0, 0) != UINT32_MAX) << 1;
    errors |= (ob4_phase_test(3, 0) != 1) << 2;
    errors |= (ob4_phase_test(7, 0) != 0) << 3;
    errors |= ob4_phase_expect(4, 1);
    errors |= ob4_phase_arrive(4, 1);
    errors |= (ob4_dxa_issue_1d(0, 4, 65536, 0) != UINT32_MAX) << 4;
    errors |= (ob4_phase_test(4, 0) != 1) << 5;

    // An invalid inline slot has no event to credit, including an explicit binding.
    errors |= (ob4_dxa_issue_1d(0, 15, 0, 0) != UINT32_MAX) << 6;
    errors |= (ob4_phase_test(7, 0) != 0) << 7;
    errors |= ob4_phase_expect(1, 1);
    errors |= ob4_phase_arrive(1, 1);
    errors |= ob4_phase_bind(1);
    errors |= (ob4_dxa_issue_1d(0, 8, 0, 0) != UINT32_MAX) << 8;
    errors |= (ob4_phase_test(1, 0) != 0) << 9;

    // The next unbound reject consumes the preserved explicit binding.
    errors |= (ob4_dxa_issue_1d_unbound(8, 0, 0) != UINT32_MAX) << 10;
    errors |= (ob4_phase_test(1, 0) != 1) << 11;
    errors |= (ob4_dxa_issue_1d_unbound(0, 65536, 0) != UINT32_MAX) << 12;
    errors |= (ob4_phase_test(7, 0) != 0) << 13;
    errors |= (ob4_dxa_issue_1d(0, 7, 1, 0) != UINT32_MAX) << 14;
    errors |= (ob4_phase_test(7, 0) != 1) << 15;
    return errors;
}
