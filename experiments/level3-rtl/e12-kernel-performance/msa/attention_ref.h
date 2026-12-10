#pragma once
#include "msa.h"
#include "../../../../integration/vortex/msa/stable_exp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace msa_attn {

constexpr unsigned block_bytes = 32768u;
constexpr unsigned q_row_bytes = 2048u;

struct Result {
    std::array<uint16_t, 1024> output{};
    double max_abs_error = 0.0;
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
    return static_cast<uint16_t>((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}
inline float bf16_round_fp32(float x) {
    return expand(bf16(x));
}

inline uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
inline uint16_t sample(uint32_t x) {
    return bf16((int(mix(x) & 511) - 256) * (1.f / 128.f));
}

inline unsigned q_offset(unsigned job_id, unsigned rows, unsigned row, unsigned h, unsigned d) {
    return MSA_Q_BF16 + (job_id * rows + row) * q_row_bytes + 256u * (d / 16u) + 32u * h + 2u * (d % 16u);
}
inline unsigned k_panel_offset(unsigned pool, unsigned blk, unsigned t, unsigned d) {
    const unsigned a = t / 32u, n_col = t % 32u;
    const unsigned k = d / 16u, k_elem = d % 16u;
    return MSA_KV_BASE + pool * MSA_POOL_STRIDE + MSA_POOL_K_BF16 + blk * block_bytes +
           8192u * a + 1024u * k + 32u * n_col + 2u * k_elem;
}
inline unsigned v_panel_offset(unsigned pool, unsigned blk, unsigned t, unsigned d) {
    const unsigned a = t / 32u, t_in = t % 32u;
    const unsigned z = t_in / 16u, k_elem = t_in % 16u;
    const unsigned n = d / 32u, n_col = d % 32u;
    return MSA_KV_BASE + pool * MSA_POOL_STRIDE + MSA_POOL_V_BF16 + blk * block_bytes +
           8192u * a + 4096u * z + 1024u * n + 32u * n_col + 2u * k_elem;
}
inline unsigned out_offset(unsigned row_linear_idx, unsigned h, unsigned d) {
    return MSA_OUT_BF16 + row_linear_idx * q_row_bytes + 32u * (d / 2u) + 4u * h + 2u * (d % 2u);
}

// Finite-input M8N32K16 BF16 dot-accumulate model matching blackwell_f16tf32_dot.
inline float dot16(const uint16_t* a, const uint16_t* b, float c) {
    struct Term { uint32_t mag; int exp; bool neg; };
    Term t[17];
    int top = -256;
    const uint32_t w = bits(c);
    const int ce = (w >> 23) & 255;
    t[16] = {((w & 0x7fffffu) | (ce ? 0x800000u : 0u)) << 2,
             std::max(1, ce) - 127, bool(w >> 31)};
    if (t[16].mag) top = t[16].exp;
    for (unsigned i = 0; i < 16; ++i) {
        const int ae = (a[i] >> 7) & 255, be = (b[i] >> 7) & 255;
        const unsigned as = (a[i] & 127u) | (ae ? 128u : 0u);
        const unsigned bs = (b[i] & 127u) | (be ? 128u : 0u);
        t[i] = {static_cast<uint32_t>(as * bs) << 11, std::max(1, ae) + std::max(1, be) - 254,
                bool((a[i] ^ b[i]) >> 15)};
        if (t[i].mag) top = std::max(top, t[i].exp);
    }
    int64_t sum = 0;
    for (const auto& term : t) {
        if (!term.mag) continue;
        const int64_t m = term.mag >> std::min(27, top - term.exp);
        sum += term.neg ? -m : m;
    }
    if (!sum) return 0.f;
    const uint64_t mag = sum < 0 ? static_cast<uint64_t>(-sum) : static_cast<uint64_t>(sum);
    const int high = 63 - __builtin_clzll(mag);
    const int e = top - 25 + high;
    const uint32_t sign = sum < 0 ? 0x80000000u : 0u;
    if (e < -149) return 0.f;
    if (e > 127) return fp(sign | 0x7f800000u);
    const int shift = high - 23 + std::max(0, -126 - e);
    const uint32_t mant = shift < 0 ? static_cast<uint32_t>(mag << -shift)
                                    : static_cast<uint32_t>(mag >> shift);
    return fp(sign | (uint32_t(std::max(0, e + 127)) << 23) | (mant & 0x7fffffu));
}
}  // namespace detail

inline void prepare_queries(uint8_t* mem, unsigned job_id, unsigned rows) {
    using namespace detail;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned h = 0; h < 8; ++h) {
            for (unsigned d = 0; d < 128; ++d) {
                const uint32_t seed = 0x80000000u + 16384u * job_id + 1024u * r + 128u * h + d;
                store(mem + q_offset(job_id, rows, r, h, d), sample(seed));
            }
        }
    }
}

inline void prepare_kv_pool(uint8_t* mem, unsigned pool, unsigned max_block) {
    using namespace detail;
    const uint32_t pool_salt = 0x01000000u * pool;
    for (unsigned blk = 0; blk <= max_block; ++blk) {
        for (unsigned t = 0; t < 128; ++t) {
            for (unsigned d = 0; d < 128; ++d) {
                const uint32_t k_seed = 0x10000000u + pool_salt + 16384u * blk + 128u * t + d;
                const uint32_t v_seed = 0x20000000u + pool_salt + 16384u * blk + 128u * t + d;
                store(mem + k_panel_offset(pool, blk, t, d), sample(k_seed));
                store(mem + v_panel_offset(pool, blk, t, d), sample(v_seed));
            }
        }
    }
}

inline Result reference(const uint8_t* mem, unsigned job_id, unsigned rows, unsigned pool,
                        unsigned q0, const uint32_t* row_ids, unsigned row_idx,
                        unsigned k_sel = 4) {
    using namespace detail;
    const unsigned b = q0 >> 7;
    if (k_sel == 0 || k_sel > 16 || b < k_sel - 1)
        throw std::out_of_range("invalid MSA attention selection geometry");
    const unsigned forced_idx = std::min(15u, b);
    const unsigned q_local = (q0 & 127u) + row_idx;
    if (q_local >= 128u) throw std::out_of_range("q_local exceeds block capacity");
    const float inv_sqrt_128 = fp(0x3db504f3u);

    std::vector<unsigned> blks(k_sel);
    std::vector<std::array<std::array<uint16_t, 128>, 128>> k_blks(k_sel), v_blks(k_sel);
    for (unsigned ks = 0; ks < k_sel; ++ks) {
        const unsigned idx = (ks + 1 == k_sel) ? forced_idx : ks;
        blks[ks] = row_ids[idx];
        if (blks[ks] > b) throw std::out_of_range("MSA selected block ID out of range");
        for (unsigned t = 0; t < 128; ++t) {
            for (unsigned d = 0; d < 128; ++d) {
                k_blks[ks][t][d] = load<uint16_t>(mem + k_panel_offset(pool, blks[ks], t, d));
                v_blks[ks][t][d] = load<uint16_t>(mem + v_panel_offset(pool, blks[ks], t, d));
            }
        }
    }

    Result result;
    for (unsigned h = 0; h < 8; ++h) {
        uint16_t q[128];
        for (unsigned d = 0; d < 128; ++d)
            q[d] = load<uint16_t>(mem + q_offset(job_id, rows, row_idx, h, d));

        float M = 0.f, Z = 0.f;
        std::array<float, 128> Y{};
        std::vector<double> dense_logits, dense_v_flat;

        for (unsigned ks = 0; ks < k_sel; ++ks) {
            const unsigned q_limit = (ks + 1 == k_sel) ? q_local : 127u;
            const auto& k_blk = k_blks[ks];
            const auto& v_blk = v_blks[ks];

            std::array<float, 128> raw_dot{};
            for (unsigned t = 0; t < 128; ++t) {
                float acc = 0.f;
                for (unsigned k = 0; k < 8; ++k)
                    acc = dot16(q + 16u * k, k_blk[t].data() + 16u * k, acc);
                raw_dot[t] = acc;
                if (t <= q_limit) {
                    double exact = 0.0;
                    for (unsigned d = 0; d < 128; ++d)
                        exact += double(expand(q[d])) * double(expand(k_blk[t][d]));
                    dense_logits.push_back(exact / std::sqrt(128.0));
                    for (unsigned d = 0; d < 128; ++d)
                        dense_v_flat.push_back(double(expand(v_blk[t][d])));
                }
            }

            float raw_peak = -INFINITY;
            for (unsigned t = 0; t <= q_limit; ++t)
                raw_peak = std::fmax(raw_peak, raw_dot[t]);
            const float m = raw_peak * inv_sqrt_128;

            float s = 0.f;
            std::array<float, 128> exps{};
            for (unsigned t = 0; t <= q_limit; ++t) {
                const float scaled = raw_dot[t] * inv_sqrt_128;
                exps[t] = stable_exp(scaled - m);
                s = s + exps[t];
            }

            std::array<uint16_t, 128> prob{};
            for (unsigned t = 0; t < 128; ++t)
                prob[t] = (t <= q_limit) ? bf16(exps[t]) : 0x0000u;

            std::array<float, 128> pv{};
            for (unsigned d = 0; d < 128; ++d) {
                float acc = 0.f;
                for (unsigned w = 0; w < 8; ++w) {
                    uint16_t v_chunk[16];
                    for (unsigned i = 0; i < 16; ++i) v_chunk[i] = v_blk[16u * w + i][d];
                    acc = dot16(prob.data() + 16u * w, v_chunk, acc);
                }
                pv[d] = acc;
            }

            std::array<float, 128> y{};
            for (unsigned d = 0; d < 128; ++d) y[d] = bf16_round_fp32(pv[d] / s);

            if (ks == 0) {
                M = m;
                Z = s;
                for (unsigned d = 0; d < 128; ++d) Y[d] = s * y[d];
            } else {
                const float m_new = std::fmax(M, m);
                const float alpha = stable_exp(M - m_new);
                const float beta = s * stable_exp(m - m_new);
                Z = (alpha * Z) + beta;
                for (unsigned d = 0; d < 128; ++d)
                    Y[d] = (alpha * Y[d]) + (beta * y[d]);
                M = m_new;
            }
        }

        // Independent dense double-precision attention comparison.
        const double dense_peak = *std::max_element(dense_logits.begin(), dense_logits.end());
        double dense_sum = 0.0;
        std::vector<double> dense_p(dense_logits.size());
        for (size_t i = 0; i < dense_logits.size(); ++i) {
            dense_p[i] = std::exp(dense_logits[i] - dense_peak);
            dense_sum += dense_p[i];
        }
        for (unsigned d = 0; d < 128; ++d) {
            const uint16_t got_bf16 = bf16(Y[d] / Z);
            result.output[16u * (d / 2u) + 2u * h + (d % 2u)] = got_bf16;
            double dense_o = 0.0;
            for (size_t i = 0; i < dense_p.size(); ++i)
                dense_o += (dense_p[i] / dense_sum) * dense_v_flat[i * 128u + d];
            result.max_abs_error = std::max(
                result.max_abs_error, std::abs(double(expand(got_bf16)) - dense_o));
        }
    }
    return result;
}

inline Result read_output(const uint8_t* mem, unsigned row_linear_idx) {
    Result result;
    std::memcpy(result.output.data(), mem + MSA_OUT_BF16 + row_linear_idx * q_row_bytes,
                sizeof(result.output));
    return result;
}

}  // namespace msa_attn
