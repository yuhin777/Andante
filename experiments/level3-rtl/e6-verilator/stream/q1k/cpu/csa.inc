std::vector<Vector> keys;
std::vector<std::vector<Vector>> queries(rows);
std::vector<std::array<float, heads>> weights(rows);

// These fixture planes have signed magnitudes at most 6. Both K64 sums,
// the K128 sum and every int16 pair sum are exact even with opposite signs.
int csa_dot(const Vector &q, const Vector &k) {
#ifdef __AVX2__
    auto total = _mm256_setzero_si256();
    for (unsigned i = 0; i < 128; i += 32) {
        auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q.data() + i));
        auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k.data() + i));
        auto p = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
        total = _mm256_add_epi16(total, p);
    }
    auto v = _mm256_madd_epi16(total, _mm256_set1_epi16(1));
    auto h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_hadd_epi32(h, h);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
#else
    return std::inner_product(q.begin(), q.end(), k.begin(), 0);
#endif
}
void setup(q1k::Image &m) {
    check_k32();
    Rng rng{0x56b362edu};
    keys = plane(m.data() + INDEX_K, max_keys, rng);
    attention_inputs(m.data(), HISTORY, 0);
    for (unsigned r = 0; r < rows; ++r) {
        queries[r] = plane(m.data() + q1k::pos(r, INDEX_Q, 72 * heads), heads, rng, weights[r].data());
        for (unsigned h = 0; h < heads; ++h) {
            const auto &q = queries[r][h];
            const auto &k = keys[(h * 137 + 69 * r) % q1k::live(r)];
            check(csa_dot(q, k) == std::inner_product(q.begin(), q.end(), k.begin(), 0), "integer K128");
        }
    }
}
void oracle(uint8_t *m, unsigned r, std::ostream *ranks) {
    std::vector<uint64_t> c(q1k::live(r));
    for (unsigned j = 0; j < c.size(); ++j) {
        float sum[4]{};
        for (unsigned h = 0; h < heads; h += 2) {
            float a = float(std::max(0, csa_dot(queries[r][h], keys[j])));
            float b = float(std::max(0, csa_dot(queries[r][h + 1], keys[j])));
            sum[(h / 2) % 4] += std::fma(a, weights[r][h], b * weights[r][h + 1]);
        }
        c[j] = q1k::rank((sum[0] + sum[1]) + (sum[2] + sum[3]), j);
    }
    const auto ids = q1k::select(m, r, c, ranks);
    const auto kv = read_kv(m, r, ids);
    for (unsigned b = 0; b < HEAD_BATCHES; ++b)
        check_batch(m, r, b, kv);
}
}
