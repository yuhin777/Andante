#pragma once
#include "attention.h"
#include "../../../../integration/vortex/msa/stable_exp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace csa_attn {

constexpr unsigned end_addr = CSA_LSE + 128 * 256;
constexpr unsigned output_addr(unsigned row) { return CSA_OUTPUT + 65536 * row; }
constexpr unsigned lse_addr(unsigned row) { return CSA_LSE + 256 * row; }

struct Result {
    // Physical order, including the two interleaved eight-head groups.
    std::array<uint16_t, 32768> output{};
    std::array<float, 64> lse{};
    double max_lse_error = 0;
};

namespace detail {
template<class T> inline T load(const uint8_t* src) {
    T value;
    std::memcpy(&value, src, sizeof(value));
    return value;
}
template<class T> inline void store(uint8_t* dst, T value) {
    std::memcpy(dst, &value, sizeof(value));
}
inline uint32_t bits(float x) { return load<uint32_t>(reinterpret_cast<const uint8_t*>(&x)); }
inline float fp(uint32_t x) { return load<float>(reinterpret_cast<const uint8_t*>(&x)); }
inline float expand(uint16_t x) { return fp(uint32_t(x) << 16); }
inline uint16_t bf16(float x) {
    const uint32_t w = bits(x);
    return (w + 0x7fff + ((w >> 16) & 1)) >> 16;
}

// Random access makes overlapping rows independent of the order of generation.
inline uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    return x ^ (x >> 16);
}
inline uint16_t sample(uint32_t x) {
    return bf16((int(mix(x) & 511) - 256) * (1.f / 128));
}
inline unsigned q_offset(unsigned row, unsigned head, unsigned d) {
    return CSA_QUERY + 65536 * row + 8192 * (head / 8) + 256 * (d / 16)
         + 32 * (head % 8) + 2 * (d % 16);
}
inline void prepare_kv(uint8_t* mem, unsigned first, unsigned stop, bool local) {
    for (unsigned id = first; id < stop; ++id) {
        const unsigned p = id / 64;
        const unsigned page = local ? ((5 * p + 3) & 7) : (p ^ (p >> 1));
        store<uint32_t>(mem + (local ? CSA_LOCAL_MAP : CSA_GLOBAL_MAP) + 4*p, page);
        auto* dst = mem + (local ? CSA_LOCAL : CSA_COMPRESSED) + 1024*(page*64 + id%64);
        for (unsigned d = 0; d < 512; ++d)
            store(dst + 2*d, sample((local ? 0x40000000u : 0u) + 512*id + d));
    }
}

// Finite-input K16 reference. Each term loses low bits at the common
// exponent before signed summation. Packing truncates the magnitude again.
inline float dot16(const uint16_t* a, const uint16_t* b, float c) {
    struct Term { uint32_t mag; int exp; bool neg; };
    Term t[17];
    int top = -256;
    const uint32_t w = bits(c);
    const int ce = (w >> 23) & 255;
    t[16] = {((w & 0x7fffff) | (ce ? 0x800000u : 0u)) << 2,
             std::max(1, ce) - 127, bool(w >> 31)};
    if (t[16].mag) top = t[16].exp;
    for (unsigned i = 0; i < 16; ++i) {
        const int ae = (a[i] >> 7) & 255, be = (b[i] >> 7) & 255;
        const unsigned as = (a[i] & 127) | (ae ? 128 : 0);
        const unsigned bs = (b[i] & 127) | (be ? 128 : 0);
        t[i] = {as * bs << 11, std::max(1, ae) + std::max(1, be) - 254,
                bool((a[i] ^ b[i]) >> 15)};
        if (t[i].mag) top = std::max(top, t[i].exp);
    }
    int64_t sum = 0;
    for (auto term : t) {
        if (!term.mag) continue;
        const int64_t m = term.mag >> std::min(27, top - term.exp);
        sum += term.neg ? -m : m;
    }
    if (!sum) return 0.f;
    const uint64_t mag = sum < 0 ? -sum : sum;
    const int high = 63 - __builtin_clzll(mag);
    const int e = top - 25 + high;
    const uint32_t sign = sum < 0 ? 0x80000000u : 0u;
    if (e < -149) return 0.f;
    if (e > 127) return fp(sign | 0x7f800000);
    const int shift = high - 23 + std::max(0, -126 - e);
    const uint32_t mant = shift < 0 ? mag << -shift : mag >> shift;
    return fp(sign | (uint32_t(std::max(0, e + 127)) << 23) | (mant & 0x7fffff));
}

inline float logsum(float peak, float sum) {
    const int e = int(bits(sum) >> 23) - 127;
    const float u = fp((bits(sum) & 0x7fffff) | 0x3f800000);
    const float x = (u - 1.f) / (u + 1.f), z = x*x;
    float p = 1.f / 15.f;
    for (int k = 13; k >= 1; k -= 2) p = std::fma(p, z, 1.f / k);
    const float ln2 = 0.6931471805599453f;
    return (peak + std::fma(float(e), ln2, (2.f*x)*p)) / ln2;
}
} // namespace detail

inline void prepare(uint8_t* mem, unsigned row, unsigned qpos, unsigned live) {
    using namespace detail;
    if (row >= 128 || qpos < 127 || qpos >= 131072 || live < 512 || live > 32768)
        throw std::invalid_argument("CSA attention requires a full 128 + 512 stream");
    store<uint32_t>(mem + CSA_POSITION + 4*row, qpos);
    prepare_kv(mem, qpos - 127, qpos + 1, true);
    prepare_kv(mem, 0, live, false);
    for (unsigned h = 0; h < 64; ++h) {
        // Include a negligible sink and a dominant sink to exercise both
        // underflow paths. The remaining heads have nontrivial PV outputs.
        const float sink = h == 0 ? -110.f : h == 1 ? 94.f :
            (int(mix(64*qpos + h) & 255) - 64) * (1.f / 32);
        store(mem + CSA_SINK + 256*row + 4*h, sink);
        for (unsigned d = 0; d < 512; ++d)
            store(mem + q_offset(row, h, d), sample(0x80000000u + 32768*row + 512*h + d));
    }
}

inline Result reference(const uint8_t* mem, unsigned row, const uint32_t* ids,
                        unsigned batches = 4) {
    using namespace detail;
    if (!batches || batches > 4)
        throw std::invalid_argument("CSA attention supports 1 to 4 batches");
    const unsigned qpos = load<uint32_t>(mem + CSA_POSITION + 4*row);
    // Reconstruct token-major KV directly from DDR, independently of SMEM
    // panel packing, descriptor setup and the kernel's address cache.
    std::array<std::array<uint16_t, 512>, 640> kv;
    for (unsigned i = 0; i < 640; ++i) {
        const bool local = i < 128;
        const unsigned id = local ? qpos - 127 + i : ids[i - 128];
        if (id >= (local ? 131072u : 32768u)) throw std::out_of_range("CSA logical ID");
        const unsigned map = local ? CSA_LOCAL_MAP : CSA_GLOBAL_MAP;
        const unsigned page = load<uint32_t>(mem + map + 4 * (id / 64));
        if (page >= (local ? 8u : 512u)) throw std::out_of_range("CSA page");
        const unsigned base = local ? CSA_LOCAL : CSA_COMPRESSED;
        std::memcpy(kv[i].data(), mem + base + 1024*(page*64 + id%64), 1024);
    }
    Result result;
    for (unsigned h = 0; h < 16 * batches; ++h) {
        uint16_t q[512], prob[640];
        for (unsigned d = 0; d < 512; ++d) q[d] = load<uint16_t>(mem + q_offset(row, h, d));
        float logits[641], mass[641];
        double dense[641];
        dense[640] = logits[640] = load<float>(mem + CSA_SINK + 256*row + 4*h);
        for (unsigned i = 0; i < 640; ++i) {
            float dot = 0.f;
            double exact = 0.;
            for (unsigned d = 0; d < 512; d += 16)
                dot = dot16(q + d, kv[i].data() + d, dot);
            for (unsigned d = 0; d < 512; ++d)
                exact += double(expand(q[d])) * expand(kv[i][d]);
            logits[i] = dot * 0.04419417382415922f;
            dense[i] = exact / std::sqrt(512.);
        }
        const float peak = *std::max_element(logits, logits + 641);
        const double dense_peak = *std::max_element(dense, dense + 641);
        float sum = 0.f;
        double dense_sum = 0.;
        for (unsigned i = 0; i <= 640; ++i) {
            sum += (mass[i] = stable_exp(logits[i] - peak));
            dense_sum += std::exp(dense[i] - dense_peak);
        }
        result.lse[h] = logsum(peak, sum);
        const double expected = (dense_peak + std::log(dense_sum)) / std::log(2.);
        result.max_lse_error = std::max(result.max_lse_error, std::abs(expected - result.lse[h]));
        for (unsigned i = 0; i < 640; ++i) prob[i] = bf16(mass[i] / sum);
        for (unsigned d = 0; d < 512; ++d) {
            float acc = 0.f;
            for (unsigned j = 0; j < 640; j += 16) {
                uint16_t v[16];
                for (unsigned i = 0; i < 16; ++i) v[i] = kv[j+i][d];
                acc = dot16(prob + j, v, acc);
            }
            result.output[8192*(h/16) + 32*(d/2) + 2*(h%16) + d%2] = bf16(acc);
        }
    }
    return result;
}

inline Result read(const uint8_t* mem, unsigned row) {
    Result result;
    std::memcpy(result.output.data(), mem + output_addr(row), sizeof(result.output));
    std::memcpy(result.lse.data(), mem + lse_addr(row), sizeof(result.lse));
    return result;
}
} // namespace csa_attn
