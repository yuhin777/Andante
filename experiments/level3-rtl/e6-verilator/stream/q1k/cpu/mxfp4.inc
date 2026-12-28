// Keep the original Terms path for arbitrary exponents. For narrow-scale
// vectors the common magnitude unit is 2^(min_scale-128). Each operand
// fits in int8, adjacent products fit in int16, and the absolute sum is
// at most 128*96*96 < 2^21. Both K64 feedback boundaries are exact.
struct Decoded {
    int8_t data[128]{};
    int scale = 0;
    bool fast = false;
    Vector raw;
    Decoded() = default;
    explicit Decoded(Vector v) : raw(v) {
        static constexpr int half[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        auto bounds = std::minmax_element(v.scale, v.scale + 4);
        scale = *bounds.first;
        fast = (scale >= 96 && scale <= 160 && *bounds.second - scale <= 3);
        if (fast)
            for (unsigned i = 0; i < 128; ++i)
                data[i] = int8_t(half[v.x[i]] * (1 << (v.scale[i / 32] - scale)));
    }
};
float scalar(const Vector &q, const Vector &key) {
    const Terms t(q, key);
    return fp32(t.half(1, t.half(0, 0)));
}
inline float dot128(const Decoded &q, const Decoded &key) {
    if (!q.fast || !key.fast)
        return scalar(q.raw, key.raw);
#ifdef __AVX2__
    auto total = _mm256_setzero_si256();
    for (unsigned i = 0; i < 128; i += 32) {
        auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.data + i));
        auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(key.data + i));
        auto p = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
        total = _mm256_add_epi32(total, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
    }
    auto v = _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    v = _mm_hadd_epi32(v, v);
    int sum = _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
#else
    int sum = std::inner_product(q.data, q.data + 128, key.data, 0);
#endif
    return float(sum) * fp32(unsigned(q.scale + key.scale - 129) << 23);
}
std::vector<Decoded> keys;
void setup(q1k::Image &m) {
#if Q1K_FP8
    check_k32();
#endif
    prep::generate(m);
    for (unsigned i = 0; i < HISTORY; ++i)
        require(load<uint32_t>(m.data() + GLOBAL_MAP + 4 * i) == i, "identity map");
    keys.reserve(n);
    unsigned fast = 0;
    for (unsigned t = 0; t < n; ++t) {
        keys.emplace_back(unpack(m.data() + INDEX_K, t, false));
        fast += keys.back().fast;
    }
    std::cerr << "narrow-scale keys " << fast << "/" << n << "\n";
}
void oracle(uint8_t *m, unsigned r, std::ostream *ranks) {
    std::array<Decoded, heads> q;
    for (unsigned h = 0; h < heads; ++h) {
        q[h] = Decoded(unpack(m + q1k::tile(r) + INDEX_Q, (r % 4) * heads + h, true));
        const auto &key = keys[(r * 69 + 137 * h) % q1k::live(r)];
        require(bits(dot128(q[h], key)) == bits(scalar(q[h].raw, key.raw)), "MXFP4 K128");
    }
    std::vector<uint64_t> c(q1k::live(r));
    for (unsigned t = 0; t < c.size(); ++t) {
        float sum[4]{};
        for (unsigned h = 0; h < heads; h += 2) {
            float a = std::max(dot128(q[h], keys[t]), 0.f);
            float b = std::max(dot128(q[h + 1], keys[t]), 0.f);
            sum[(h / 2) % 4] += std::fma(a, q[h].raw.weight, b * q[h + 1].raw.weight);
        }
        c[t] = q1k::rank((sum[0] + sum[1]) + (sum[2] + sum[3]), t);
    }
    Row row{q1k::select(m, r, c, ranks)};
    attention(m, row, r);
}
}
