#include "openbpu4.h"

// Move the exact test word into an FP register without using a constant pool.
static inline float from_bits(uint32_t bits) {
    float value;
    __asm__ ("fmv.w.x %0,%1" : "=f"(value) : "r"(bits));
    return value;
}

#define CHECK_BINARY(bit, op, mode, a, b, expected) do {                         \
    __asm__ volatile (op " %0,%1,%2," mode : "=f"(value) : "f"(a), "f"(b));      \
    errors |= (uint32_t)(ob4_float_as_word(value) != (expected)) << (bit);        \
} while (0)

#define CHECK_FUSED(bit, op, a, b, c, expected) do {                             \
    __asm__ volatile (op " %0,%1,%2,%3,rne" : "=f"(value) : "f"(a), "f"(b), "f"(c)); \
    errors |= (uint32_t)(ob4_float_as_word(value) != (expected)) << (bit);        \
} while (0)

uint32_t check_wrappers(void) {
    const uint32_t pos = 0x7f800000, neg = 0xff800000, nan = 0x7fc00000;
    const float one = from_bits(0x3f800000), two = from_bits(0x40000000);
    const float p = from_bits(pos), n = from_bits(neg);
    float value;
    uint32_t errors = 0;

    // An infinite subtrahend changes sign under all five static rounding modes.
    CHECK_BINARY(0, "fsub.s", "rne", one, p, neg);
    CHECK_BINARY(1, "fsub.s", "rtz", one, p, neg);
    CHECK_BINARY(2, "fsub.s", "rdn", one, p, neg);
    CHECK_BINARY(3, "fsub.s", "rup", one, p, neg);
    CHECK_BINARY(4, "fsub.s", "rmm", one, p, neg);
    CHECK_BINARY(5, "fsub.s", "rne", one, n, pos);
    CHECK_BINARY(6, "fsub.s", "rne", n, one, neg);
    CHECK_BINARY(7, "fsub.s", "rne", p, p, nan);
    CHECK_BINARY(8, "fadd.s", "rne", p, n, nan);
    CHECK_BINARY(9, "fsub.s", "rne", two, one, 0x3f800000);

    // Cover a negative fused result with infinity on either FADD input.
    CHECK_FUSED(10, "fnmsub.s", p, one, one, neg);
    CHECK_FUSED(11, "fnmsub.s", one, one, p, pos);
    CHECK_FUSED(12, "fnmadd.s", one, one, p, neg);
    CHECK_FUSED(13, "fnmsub.s", p, one, p, nan);
    return errors;
}
