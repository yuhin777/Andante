#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common.h"
#include "stable_exp.h"

namespace {

using Index = std::array<uint8_t, index_dim>;
using Vector = std::array<float, dim>;

struct inputs {
    Index qi{};
    Index ki[cases][blocks][tokens]{};
    Vector q{}, k[blocks][tokens]{}, v[blocks][tokens]{};
};

uint16_t to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits + 0x7fff + ((bits >> 16) & 1u)) >> 16;
}

float from_bf16(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Include subnormal results, ties in the range reduction and deep underflow.
void check_exp() {
    unsigned max_ulp = 0;
    auto check = [&](float x) {
        const float got = stable_exp(x), want = float(std::exp(double(x)));
        uint32_t a, b;
        std::memcpy(&a, &got, sizeof(a));
        std::memcpy(&b, &want, sizeof(b));
        max_ulp = std::max(max_ulp, a > b ? a - b : b - a);
    };
    for (unsigned i = 0; i <= 1000000; ++i) check(-104.0f * (float(i) / 1000000));
    for (int n = 0; n <= 150; ++n) {
        const float edge = float(-(n + 0.5) * std::log(2.0));
        check(edge);
        check(std::nextafter(edge, -INFINITY));
        check(std::nextafter(edge, 0.0f));
    }
    check(-INFINITY);
    std::printf("MSA host exponential max_ulp=%u (limit 2)\n", max_ulp);
    if (max_ulp > 2) std::exit(1);
}

inputs make_inputs() {
    inputs in{};
    constexpr uint8_t qi[] = {2, 3, 4, 6}; // E2M1 +1, +1.5, +2, +4
    for (unsigned i = 0; i < index_dim; i += 32) in.qi[i] = qi[i / 32];
    in.q[0] = 1;
    in.q[7] = 2;
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned t = 0; t < tokens; ++t) {
            // The winning block has the lower mean and its peak is in the second half.
            for (unsigned c = 0; c < cases; ++c) {
                const bool peaked = b < blocks - 1 && b != c;
                const unsigned code = b == blocks - 1 ? 9 : (!peaked ? 2 : (t == 93 + 24 * b ? 7 : 9));
                for (unsigned i = 0; i < index_dim; i += 32) {
                    const unsigned upper = code == 7 ? 5 : (code == 2 ? 3 : 10);
                    in.ki[c][b][t][i] = i < 64 ? code : upper;
                }
            }
            in.k[b][t][0] = int(t % 5) - 2 + int(4 * b);
            in.k[b][t][7] = int((t / 3 + b) % 4) - 1;
            for (unsigned d = 0; d < dim; ++d) {
                in.v[b][t][d] = float(int((t * (d + 1) + t / 11 + d) % 13) - 6 + int(7 * b));
            }
        }
    }
    return in;
}

struct expected {
    float scores[blocks];
    unsigned ids[kept];
    uint16_t output[dim];
    double ideal[dim];
};

// Evaluate logical tensors directly, before either TC operand is packed.
expected reference(const inputs& in, unsigned c) {
    constexpr double e2m1[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const auto decode = [&](unsigned x) { return (x & 8 ? -1.0 : 1.0) * e2m1[x & 7]; };
    expected ref{};
    for (unsigned b = 0; b < blocks; ++b) {
        double best = -INFINITY;
        for (unsigned t = 0; t < tokens; ++t) {
            double dot = 0;
            for (unsigned i = 0; i < index_dim; ++i) {
                const double scale_q = (i / 32) % 2 ? 2 : 0.5;
                dot += decode(in.qi[i]) * scale_q * decode(in.ki[c][b][t][i]);
            }
            best = std::max(best, dot);
        }
        ref.scores[b] = best;
    }
    ref.ids[0] = unsigned(std::max_element(ref.scores, ref.scores + blocks - 1) - ref.scores);
    ref.ids[1] = blocks - 1; // The model reserves a slot for the query's local block.
    // Dense mask and blockwise precision oracle, both on the original logical inputs.
    double logits[blocks][tokens];
    double peak[blocks], sum[blocks]{};
    std::fill_n(peak, blocks, -INFINITY);
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned t = 0; t < tokens; ++t) {
            double dot = 0;
            for (unsigned d = 0; d < dim; ++d) dot += in.q[d] * in.k[b][t][d];
            logits[b][t] = dot / std::sqrt(128.0);
            peak[b] = std::max(peak[b], logits[b][t]);
        }
    }
    double denominator = 0;
    for (const auto b : ref.ids) {
        for (unsigned t = 0; t < tokens; ++t) {
            sum[b] += std::exp(logits[b][t] - peak[b]);
            denominator += std::exp(logits[b][t]);
        }
    }
    for (unsigned d = 0; d < dim; ++d) {
        double combined = 0;
        for (const auto b : ref.ids) {
            double pv = 0;
            for (unsigned t = 0; t < tokens; ++t) {
                const auto v = in.v[b][t][d];
                ref.ideal[d] += std::exp(logits[b][t]) * v / denominator;
                const auto p = to_bf16(float(std::exp(logits[b][t] - peak[b])));
                pv += from_bf16(p) * v;
            }
            const double mass = sum[b] * std::exp(peak[b]) / denominator;
            combined += from_bf16(to_bf16(float(pv / sum[b]))) * mass;
        }
        ref.output[d] = to_bf16(float(combined));
    }
    return ref;
}

void pack_index(uint8_t* dst, const Index& vec, unsigned half) {
    for (unsigned i = 0; i < 32; ++i) dst[i] = vec[64 * half + 2 * i] | (vec[64 * half + 2 * i + 1] << 4);
}

void pack_bf16(uint8_t* dst, float value) {
    const uint16_t word = to_bf16(value);
    dst[0] = uint8_t(word);
    dst[1] = uint8_t(word >> 8);
}

std::vector<uint8_t> pack(const inputs& in) {
    std::vector<uint8_t> data(panel_count * panel_bytes);
    auto panel = [&](unsigned id) { return data.data() + id * panel_bytes; };
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned tile = 0; tile < tokens / cols; ++tile) {
            for (unsigned c = 0; c < cases; ++c) {
                for (unsigned half = 0; half < 2; ++half) {
                    auto p = panel(c * score_panels + (2 * b + tile) * 2 + half);
                    for (unsigned r = 0; r < rows; ++r) pack_index(p + 32 * r, in.qi, half);
                    for (unsigned j = 0; j < cols; ++j) pack_index(p + a_bytes + 32 * j, in.ki[c][b][tile * cols + j], half);
                }
            }
            auto p = panel(key_base + 2 * b + tile);
            for (unsigned d = 0; d < dim; ++d) {
                for (unsigned r = 0; r < rows; ++r) pack_bf16(p + 32 * r + 2 * d, in.q[d]);
                for (unsigned j = 0; j < cols; ++j) pack_bf16(p + a_bytes + 32 * j + 2 * d, in.k[b][tile * cols + j][d]);
            }
        }
        for (unsigned part = 0; part < tokens / 16; ++part) {
            auto p = panel(value_base + b * (tokens / 16) + part);
            for (unsigned d = 0; d < dim; ++d)
                for (unsigned k = 0; k < 16; ++k)
                    pack_bf16(p + a_bytes + 32 * d + 2 * k, in.v[b][16 * part + k][d]);
        }
    }
    return data;
}

} // namespace
