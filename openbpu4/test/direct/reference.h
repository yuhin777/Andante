#pragma once
#include <array>
#include <cmath>
#include <cstdint>

using Smem = std::array<uint8_t, 65536>;

// All finite products fit exactly in binary64. Round the value directly to
// BF16, including numbers outside the normal range of a binary32 scale.
inline uint16_t reference_bf16(unsigned raw, unsigned code) {
    if ((raw & 127) == 127 || code == 255) return 0x7fc0;
    unsigned sign = (raw >> 7) << 15;
    int e = (raw >> 3) & 15;
    double frac = (raw & 7) / 8.0;
    double fp8 = e == 0 ? std::ldexp(frac, -6) : std::ldexp(1.0 + frac, e - 7);
    double x = std::ldexp(fp8, int(code) - 127);
    if (x < 0x1p-126) return sign | unsigned(std::nearbyint(std::ldexp(x, 133)));
    int exp;
    double sig = std::frexp(x, &exp);
    if (exp > 128) return sign | 0x7f80;
    return sign | ((exp + 126) << 7) | (unsigned(std::nearbyint(sig * 256)) - 128);
}

struct Panel {
    unsigned layout, base, pitch, footer, index;
    unsigned stripes() const { return layout <= 2 ? 1 : 2; }
    unsigned reads() const { return (layout >= 4 ? 32 : 16) + (layout == 1); }
    unsigned line(unsigned ordinal) const {
        if (layout == 1 && ordinal == 0) return footer;
        unsigned i = ordinal - (layout == 1);
        return base / 128 + (layout == 4 ? i / 2 : i) * pitch;
    }
    // Explicitly construct B[k,n] independent of stripe and buffer order.
    unsigned byte(const Smem &mem, unsigned n, unsigned i) const {
        auto row = [=](unsigned j) { return base + pitch * 128 * j; };
        if (layout == 2) return mem.at(row(n) + i);
        if (layout == 4) return mem.at(row(i/2) + n*2 + (i%2));
        if (layout == 5) return mem.at(row(i) + n);
        unsigned raw = layout == 1 ? mem.at(row(n) + i/2) : mem.at(row(i/2) + n);
        unsigned scale = layout == 1 ? mem.at(footer*128 + 8*n + index) : 127;
        return (reference_bf16(raw, scale) >> ((i%2)*8)) & 255;
    }
};
