#pragma once
// Independent integer reference. Products use a signed code table. No
// hardware decode, mantissa packing, or candidate implementation is used.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float fp32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline void check(const char *name, unsigned edge, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
        std::fprintf(stderr, "%s at edge %u: got %08x expected %08x\n", name, edge, actual, expected);
        std::exit(1);
    }
}

struct Vector {
    uint8_t x[128] = {};
    uint8_t scale[4] = {127,127,127,127};
    float weight = 1;
    uint32_t word(unsigned index) const {
        uint32_t out = 0;
        for (unsigned i = 0; i != 8; ++i) out |= uint32_t(x[index*8 + i]) << (4*i);
        return out;
    }
    uint32_t scales() const {
        uint32_t out = 0;
        for (unsigned i = 0; i != 4; ++i) out |= uint32_t(scale[i]) << (8*i);
        return out;
    }
    void randomize(std::mt19937 &rng, bool extreme = false) {
        for (auto &d : x) d = rng() % 16;
        for (auto &s : scale) s = extreme ? rng() % 255 : 104 + rng() % 47;
        weight = static_cast<int32_t>(rng()) * 0x1p-30f;
    }
};

struct Terms {
    int sum[8] = {};
    bool active[4] = {};
    int exponent[4] = {};
    Terms(const Vector &q, const Vector &k) {
        static const int signed_half[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        for (int i = 0; i < 128; ++i) {
            int p = signed_half[q.x[i]] * signed_half[k.x[i]];
            sum[i/16] += p;
            active[i/32] |= p != 0;
        }
        for (int i = 0; i < 4; ++i)
            exponent[i] = int(q.scale[i]) + int(k.scale[i]) - 254;
    }
    static int64_t trunc(int64_t m, int shift) {
        if (m == 0 || shift <= -47) return 0;
        return shift >= 0 ? m * (int64_t(1) << shift) : m / (int64_t(1) << -shift);
    }
    uint32_t half(int z, uint32_t c) const {
        int field = (c >> 23) & 255;
        if (field == 255) return c;
        int ce = std::max(1, field) - 127;
        int cm = (c & 0x7fffff) | ((field != 0) << 23);
        if (c >> 31) cm = -cm;
        int e = ce;
        for (int i = 2*z; i < 2*z+2; ++i)
            if (active[i]) e = std::max(e, exponent[i]);
        int64_t s = trunc(cm, ce-e+12);
        for (int i = 4*z; i < 4*z+4; ++i) s += trunc(sum[i], exponent[i/2]-e+33);
        if (!s) return 0;
        // Scale an integer by a power of two. Every accumulator bit
        // fits binary64. Correct a nearest conversion that rounded up.
        double magnitude = std::ldexp(std::abs(double(s)), e-35);
        uint32_t sign = s < 0 ? 0x80000000u : 0;
        if (magnitude >= 0x1p128) return sign | 0x7f800000;
        float rounded = static_cast<float>(magnitude);
        if (rounded > magnitude) rounded = std::nextafter(rounded, 0.0f);
        return sign | bits(rounded);
    }
};

// Include the two independently specified cancellation and scale-zero
// discriminators and signed underflow, a subnormal and a full-scale dot.
inline bool witness(unsigned id, Vector &q, Vector &k) {
    q = Vector{};
    k = Vector{};
    uint32_t lo, hi;
    switch (id) {
    case 0: case 1:
        q.x[0] = q.x[1] = q.x[32] = k.x[32] = 2;
        if (!id) { k.x[0] = 2; k.x[1] = 10; } else k.x[2] = 2;
        k.scale[1] = 79;
        lo = hi = !id ? 0 : 0x27800000;
        break;
    case 2:
        q.x[0] = q.x[64] = q.x[96] = k.x[64] = k.x[96] = 2;
        k.x[0] = 10;
        q.scale[2] = 0;
        k.scale[2] = 254;
        k.scale[3] = 92;
        lo = 0xbf800000;
        hi = 0x2e000000;
        break;
    case 3:
        q.x[0] = q.x[32] = q.x[64] = q.x[96] = k.x[0] = 2;
        k.x[32] = 3;
        k.x[64] = 10;
        k.scale[1] = 103;
        lo = 0x3f800000;
        hi = 0;
        break;
    case 4: case 5:
        q.x[0] = 2;
        k.x[0] = id == 4 ? 10 : 2;
        q.scale[0] = 0;
        k.scale[0] = id == 4 ? 104 : 105;
        lo = id == 4 ? 0x80000000 : 1;
        hi = id == 4 ? 0 : 1;
        break;
    case 6:
        std::fill_n(q.x,128,7);
        std::fill_n(k.x,128,7);
        lo = bits(2304.f);
        hi = bits(4608.f);
        break;
    case 7:
        // Two half-ULP partials must truncate separately.
        q.x[0] = q.x[1] = k.x[0] = 2;
        k.x[1] = 10;
        q.x[32] = q.x[48] = k.x[32] = k.x[48] = 2;
        k.scale[1] = 91;
        lo = hi = 0;
        break;
    case 8:
        // The zero-C exponent floor drops a term smaller than 2^-161
        // that would otherwise reduce a minimum subnormal to zero.
        q.x[0] = k.x[0] = 2;
        q.x[32] = 1;
        k.x[32] = 9;
        q.scale[0] = q.scale[1] = 0;
        k.scale[0] = 105;
        k.scale[1] = 92;
        lo = hi = 1;
        break;
    default: return false;
    }
    Terms t(q,k);
    check("witness low oracle", id, t.half(0,0), lo);
    check("witness high oracle", id, t.half(1,lo), hi);
    return true;
}
