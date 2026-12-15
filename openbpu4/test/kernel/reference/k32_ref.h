#pragma once
// E4M3 packing uses real powers of two and the host RNE mode. Feedback
// uses integer magnitudes throughout, including the incoming binary32 C.
uint8_t pack_e4m3(float x) {
    if (std::isnan(x)) return 0x7f;
    const unsigned sign = std::signbit(x) ? 128 : 0;
    x = std::abs(x);
    if (x >= 448.f) return sign | 0x7e;
    if (x < 0x1p-6f) return sign | unsigned(std::nearbyint(x * 512.f));
    int e;
    const float m = std::frexp(x, &e);
    return sign | unsigned(8*(e+5) + int(std::nearbyint(m*16.f)));
}

float e4m3_value(uint8_t code) {
    check((code & 127) != 127, "nonfinite E4M3 operand");
    const int e = (code >> 3) & 15;
    const int m = (e ? 8 : 0) + (code & 7);
    return std::ldexp(code & 128 ? -float(m) : float(m), std::max(1, e)-10);
}

uint32_t k32_bits(const uint8_t* a, const uint8_t* b, uint32_t c) {
    struct Term { uint32_t mag; int exp; bool negative; };
    Term terms[33];
    constexpr uint32_t inf = 0x7f800000, nan = 0x7fffffff;
    const int ce = (c >> 23) & 255;
    const uint32_t cm = (c & 0x7fffff) | (ce ? 0x800000 : 0);
    terms[32] = {cm << 2, std::max(1, ce)-127, bool(c >> 31)};
    int top = cm ? terms[32].exp : -256;
    for (unsigned i = 0; i < 32; ++i) {
        if ((a[i] & 127) == 127 || (b[i] & 127) == 127) return nan;
        const int ae = (a[i] >> 3) & 15, be = (b[i] >> 3) & 15;
        const unsigned am = (ae ? 8 : 0) + (a[i] & 7);
        const unsigned bm = (be ? 8 : 0) + (b[i] & 7);
        terms[i] = {am*bm << 19, std::max(1,ae) + std::max(1,be) - 14,
                    bool((a[i] ^ b[i]) & 128)};
        if (terms[i].mag) top = std::max(top, terms[i].exp);
    }
    if (ce == 255) return (c & 0x7fffffff) == inf ? c : nan;
    int64_t sum = 0;
    for (auto term : terms) if (term.mag) {
        const int64_t v = term.mag >> std::min(27, top - term.exp);
        sum += term.negative ? -v : v;
    }
    if (!sum) return 0;
    const uint64_t mag = sum < 0 ? -sum : sum;
    const uint32_t sign = sum < 0 ? 0x80000000 : 0;
    const int high = 63 - __builtin_clzll(mag);
    const int e = high + top - 25;
    if (e < -149) return 0;
    if (e > 127) return sign | inf;
    const int shift = high - 23 + std::max(0, -126-e);
    const uint32_t m = shift < 0 ? mag << -shift : mag >> shift;
    return sign | (uint32_t(std::max(0, e+127)) << 23) | (m & 0x7fffff);
}

void check_k32() {
    uint8_t a[32]{0x7e,0x18}, b[32]{0x7e,0x10};
    a[16] = 0xfe;
    b[16] = 0x7e;
    check(k32_bits(a,b,0) == 0x3b000000, "lost K32 cancellation witness");
    for (unsigned i = 0; i < 256; ++i)
        if ((i & 127) != 127) check(pack_e4m3(e4m3_value(i)) == i, "E4M3 round trip");
    check(pack_e4m3(0x1p-10f) == 0 && pack_e4m3(3*0x1p-10f) == 2 &&
          pack_e4m3(464.f) == 126 && pack_e4m3(-464.f) == 254, "E4M3 RNE or saturation");
}
