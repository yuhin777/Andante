#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <vortex2.h>
#include <dxa.h>
#include "common.h"

#define CHECK(call) do { \
    if ((call) != 0) { \
        std::fprintf(stderr, "%s failed\n", #call); \
        std::exit(1); \
    } \
} while (0)

namespace {

inline unsigned panel_byte(unsigned row_or_col, unsigned kbyte) {
    return 32u * row_or_col + kbyte;
}

// Signed fractional/integer BF16 alphabet: every product is an exact multiple
// of 0.25 and every K16/K32 sum is bit-exact in FP32 with zero rounding error.
static constexpr uint16_t kBf16Palette[13] = {
    0xC080u, // -4.0
    0xC040u, // -3.0
    0xC000u, // -2.0
    0xBFC0u, // -1.5
    0xBF80u, // -1.0
    0xBF00u, // -0.5
    0x0000u, // +0.0
    0x3F00u, // +0.5
    0x3F80u, // +1.0
    0x3FC0u, // +1.5
    0x4000u, // +2.0
    0x4040u, // +3.0
    0x4080u  // +4.0
};

void pack_bf16_panel(uint8_t* panel, unsigned seed) {
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < 16u; ++k) {
            const uint16_t raw = kBf16Palette[(seed * 7u + r * 3u + k * 5u + (k / 4u)) % 13u];
            const unsigned off = panel_byte(r, 2u * k);
            panel[off]     = static_cast<uint8_t>(raw & 0xFFu);
            panel[off + 1] = static_cast<uint8_t>(raw >> 8);
        }
    }
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned k = 0; k < 16u; ++k) {
            const uint16_t raw = kBf16Palette[(seed * 11u + c * 5u + k * 3u + 1u) % 13u];
            const unsigned off = a_panel_bytes + panel_byte(c, 2u * k);
            panel[off]     = static_cast<uint8_t>(raw & 0xFFu);
            panel[off + 1] = static_cast<uint8_t>(raw >> 8);
        }
    }
}

// Pack a BF16 panel whose column 0 dot result D[r][0] equals the exact FP32 bit
// pattern 0x3F80_0000 | (hi_scale << 8) | lo_scale, producing unequal valid
// E8M0 scales in {126, 127, 128} for CTA 2's cross-command scale-in-older-D RAW test.
void pack_bf16_scale_producer_panel(uint8_t* panel) {
    static constexpr uint16_t kHiTerm[3] = {0x3B7Cu, 0x3B7Eu, 0x3B80u}; // {126,127,128} * 2^-15
    static constexpr uint16_t kLoTerm[3] = {0x377Cu, 0x377Eu, 0x3780u}; // {126,127,128} * 2^-23
    std::memset(panel, 0, panel_bytes);
    for (unsigned r = 0; r < rows; ++r) {
        const uint16_t a_vals[3] = {
            0x3F80u,
            kHiTerm[(r + 1u) % 3u],
            kLoTerm[r % 3u]
        };
        for (unsigned k = 0; k < 3u; ++k) {
            const unsigned off = panel_byte(r, 2u * k);
            panel[off]     = static_cast<uint8_t>(a_vals[k] & 0xFFu);
            panel[off + 1] = static_cast<uint8_t>(a_vals[k] >> 8);
        }
    }
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned k = 0; k < 3u; ++k) {
            const uint16_t b_val = (c == 0u) ? 0x3F80u : kBf16Palette[(c * 5u + k * 3u) % 13u];
            const unsigned off = a_panel_bytes + panel_byte(c, 2u * k);
            panel[off]     = static_cast<uint8_t>(b_val & 0xFFu);
            panel[off + 1] = static_cast<uint8_t>(b_val >> 8);
        }
    }
}

void pack_mxfp4_panel(uint8_t* panel, unsigned seed) {
    std::memset(panel, 0, panel_bytes);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < 64u; ++k) {
            // Exercise all 16 E2M1 nibble encodings across signed/fractional/integer values.
            const uint8_t nib = static_cast<uint8_t>((seed * 5u + r * 3u + k * 7u + (k / 16u)) & 0xFu);
            const unsigned off = panel_byte(r, k / 2u);
            panel[off] |= static_cast<uint8_t>(nib << (4u * (k & 1u)));
        }
    }
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned k = 0; k < 64u; ++k) {
            const uint8_t nib = static_cast<uint8_t>((seed * 9u + c * 5u + k * 3u + (k / 8u) + 3u) & 0xFu);
            const unsigned off = a_panel_bytes + panel_byte(c, k / 2u);
            panel[off] |= static_cast<uint8_t>(nib << (4u * (k & 1u)));
        }
    }
}

// Independent bit-exact integer-significand BF16 K16 + FP32 C evaluator
// matching doc/allegro/rtl_specs/dot/blackwell_f16tf32_dot.md (RZ, CANONICAL_ZERO=1).
uint32_t ref_bf16_k16_raw(const uint16_t a_vals[16], const uint16_t b_vals[16], uint32_t c_bits) {
    constexpr uint32_t QNAN = 0x7FFFFFFFu;
    constexpr uint32_t PINF = 0x7F800000u;
    constexpr uint32_t NINF = 0xFF800000u;

    struct Term {
        bool     neg;
        uint64_t mag;
        int      exp;
    };
    Term terms[17];
    unsigned n_terms = 0u;
    bool has_nan = false, has_pinf = false, has_ninf = false;

    // Decode FP32 C
    {
        const bool cs = ((c_bits >> 31) & 1u) != 0u;
        const unsigned ce = (c_bits >> 23) & 0xFFu;
        const uint32_t cf = c_bits & 0x7FFFFFu;
        if (ce == 0xFFu) {
            if (cf != 0u) has_nan = true;
            else if (cs)  has_ninf = true;
            else          has_pinf = true;
        } else {
            const uint32_t sig = ((ce ? (1u << 23) : 0u) | cf);
            const int exp = ce ? (static_cast<int>(ce) - 127) : -126;
            if (sig != 0u) {
                terms[n_terms++] = {cs, static_cast<uint64_t>(sig) << 2, exp};
            }
        }
    }

    // Decode 16 BF16 products
    for (unsigned k = 0; k < 16u; ++k) {
        const bool an = ((a_vals[k] >> 15) & 1u) != 0u;
        const unsigned ae_raw = (a_vals[k] >> 7) & 0xFFu;
        const uint32_t af = a_vals[k] & 0x7Fu;
        const bool bn = ((b_vals[k] >> 15) & 1u) != 0u;
        const unsigned be_raw = (b_vals[k] >> 7) & 0xFFu;
        const uint32_t bf = b_vals[k] & 0x7Fu;

        const bool a_nan = (ae_raw == 0xFFu) && (af != 0u);
        const bool b_nan = (be_raw == 0xFFu) && (bf != 0u);
        const bool a_inf = (ae_raw == 0xFFu) && (af == 0u);
        const bool b_inf = (be_raw == 0xFFu) && (bf == 0u);
        const uint32_t asig = (((ae_raw ? (1u << 7) : 0u) | af) << 3);
        const uint32_t bsig = (((be_raw ? (1u << 7) : 0u) | bf) << 3);
        const bool a_zero = !a_nan && !a_inf && (asig == 0u);
        const bool b_zero = !b_nan && !b_inf && (bsig == 0u);

        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
            has_nan = true;
        } else if (a_inf || b_inf) {
            if (an != bn) has_ninf = true;
            else          has_pinf = true;
        } else if (!a_zero && !b_zero) {
            const int ae = ae_raw ? (static_cast<int>(ae_raw) - 127) : -126;
            const int be = be_raw ? (static_cast<int>(be_raw) - 127) : -126;
            terms[n_terms++] = {
                an != bn,
                (static_cast<uint64_t>(asig) * static_cast<uint64_t>(bsig)) << 5,
                ae + be
            };
        }
    }

    if (has_nan || (has_pinf && has_ninf)) return QNAN;
    if (has_ninf) return NINF;
    if (has_pinf) return PINF;
    if (n_terms == 0u) return 0u;

    int emax = terms[0].exp;
    for (unsigned i = 1u; i < n_terms; ++i) {
        if (terms[i].exp > emax) emax = terms[i].exp;
    }

    int64_t total = 0;
    for (unsigned i = 0u; i < n_terms; ++i) {
        const int sh = emax - terms[i].exp;
        const uint64_t aligned = (sh >= 64) ? 0ull : (terms[i].mag >> sh);
        total += terms[i].neg ? -static_cast<int64_t>(aligned) : static_cast<int64_t>(aligned);
    }

    if (total == 0) return 0u;
    const uint32_t sign_bit = (total < 0) ? (1u << 31) : 0u;
    const uint64_t mag = static_cast<uint64_t>(total < 0 ? -total : total);
    int high = 0;
    for (int bit = 63; bit >= 0; --bit) {
        if ((mag >> bit) & 1ull) {
            high = bit;
            break;
        }
    }
    const int base_exp = emax - 25;
    const int e = high + base_exp;
    if (e > 127) return sign_bit | PINF;
    if (e < -149) return 0u; // CANONICAL_ZERO = 1
    if (e < -126) {
        const int shift = -149 - base_exp;
        const uint64_t frac = (shift >= 0) ? ((shift >= 64) ? 0ull : (mag >> shift)) : (mag << (-shift));
        return sign_bit | static_cast<uint32_t>(frac & 0x7FFFFFull);
    }
    const uint64_t frac = (high >= 23) ? (mag >> (high - 23)) : (mag << (23 - high));
    return sign_bit | (static_cast<uint32_t>(e + 127) << 23) | static_cast<uint32_t>(frac & 0x7FFFFFull);
}

uint32_t ref_bf16_k16(const uint8_t* panel, unsigned r, unsigned c, uint32_t c_bits) {
    uint16_t a_vals[16], b_vals[16];
    for (unsigned k = 0; k < 16u; ++k) {
        const unsigned off_a = panel_byte(r, 2u * k);
        const unsigned off_b = a_panel_bytes + panel_byte(c, 2u * k);
        a_vals[k] = static_cast<uint16_t>(panel[off_a]) | (static_cast<uint16_t>(panel[off_a + 1]) << 8);
        b_vals[k] = static_cast<uint16_t>(panel[off_b]) | (static_cast<uint16_t>(panel[off_b + 1]) << 8);
    }
    return ref_bf16_k16_raw(a_vals, b_vals, c_bits);
}

// Independent bit-exact integer-significand MXFP4 (E2M1) K64 + two UE8M0 scales + FP32 C evaluator
// matching test/vortex_blackwell/reference.py (mxfp4_dot64_fp32, RZ, CANONICAL_ZERO=0).
uint32_t ref_mxfp4_k64_raw(const uint32_t a_words[8], const uint32_t b_words[8],
                           uint32_t sa_word, uint32_t sb_word,
                           uint32_t c_bits, bool acc_en = true) {
    constexpr uint32_t QNAN = 0x7FFFFFFFu;
    constexpr uint32_t PINF = 0x7F800000u;
    constexpr uint32_t NINF = 0xFF800000u;
    static constexpr uint32_t kE2M1Q[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u};

    struct Term {
        bool     neg;
        uint64_t mag;
        int      exp;
    };
    Term terms[5];
    unsigned n_terms = 0u;
    bool has_nan = false, has_pinf = false, has_ninf = false;

    const uint32_t c_eff = acc_en ? c_bits : 0u;
    {
        const bool cs = ((c_eff >> 31) & 1u) != 0u;
        const unsigned ce = (c_eff >> 23) & 0xFFu;
        const uint32_t cf = c_eff & 0x7FFFFFu;
        if (ce == 0xFFu) {
            if (cf != 0u) has_nan = true;
            else if (cs)  has_ninf = true;
            else          has_pinf = true;
        } else {
            const uint32_t cmag = (ce ? (1u << 23) : 0u) | cf;
            const int cexp = ce ? (static_cast<int>(ce) - 127) : -126;
            if (cmag != 0u) {
                terms[n_terms++] = {cs, static_cast<uint64_t>(cmag) << 12, cexp - 6};
            }
        }
    }

    auto decode_ue8m0 = [](uint32_t byte, bool& is_nan, uint32_t& sig4, int& exp) {
        byte &= 0xFFu;
        if (byte == 0u) {
            is_nan = false;
            sig4 = 4u;
            exp = -129;
        } else if (byte == 0xFFu) {
            is_nan = true;
            sig4 = 8u;
            exp = 125;
        } else {
            is_nan = false;
            sig4 = 8u;
            exp = static_cast<int>(byte) - 130;
        }
    };

    for (unsigned h = 0u; h < 4u; ++h) {
        int32_t sigma = 0;
        for (unsigned l_idx = 0u; l_idx < 16u; ++l_idx) {
            const unsigned k = 16u * h + l_idx;
            const uint32_t a_nib = (a_words[k / 8u] >> (4u * (k % 8u))) & 0xFu;
            const uint32_t b_nib = (b_words[k / 8u] >> (4u * (k % 8u))) & 0xFu;
            const bool neg = ((a_nib ^ b_nib) & 8u) != 0u;
            const int32_t prod = static_cast<int32_t>(kE2M1Q[a_nib & 7u] * kE2M1Q[b_nib & 7u]);
            sigma += neg ? -prod : prod;
        }
        const unsigned g = h / 2u;
        bool an = false, bn = false;
        uint32_t am = 0u, bm = 0u;
        int ae = 0, be = 0;
        decode_ue8m0((sa_word >> (8u * g)) & 0xFFu, an, am, ae);
        decode_ue8m0((sb_word >> (8u * g)) & 0xFFu, bn, bm, be);
        if (an || bn) has_nan = true;
        const uint64_t sigma_abs = static_cast<uint64_t>(sigma < 0 ? -sigma : sigma);
        const uint64_t gamma_mag = sigma_abs * static_cast<uint64_t>(am) * static_cast<uint64_t>(bm);
        if (gamma_mag != 0ull) {
            terms[n_terms++] = {sigma < 0, gamma_mag << 27, ae + be};
        }
    }

    if (has_nan || (has_pinf && has_ninf)) return QNAN;
    if (has_ninf) return NINF;
    if (has_pinf) return PINF;
    if (n_terms == 0u) return 0u;

    int emax = terms[0].exp;
    for (unsigned i = 1u; i < n_terms; ++i) {
        if (terms[i].exp > emax) emax = terms[i].exp;
    }

    int64_t total = 0;
    for (unsigned i = 0u; i < n_terms; ++i) {
        const int sh = emax - terms[i].exp;
        const uint64_t aligned = (sh >= 64) ? 0ull : (terms[i].mag >> sh);
        total += terms[i].neg ? -static_cast<int64_t>(aligned) : static_cast<int64_t>(aligned);
    }

    if (total == 0) return 0u;
    const uint32_t sign_bit = (total < 0) ? (1u << 31) : 0u;
    const uint64_t mag = static_cast<uint64_t>(total < 0 ? -total : total);
    int high = 0;
    for (int bit = 63; bit >= 0; --bit) {
        if ((mag >> bit) & 1ull) {
            high = bit;
            break;
        }
    }
    const int base_exp = emax - 29;
    const int e = high + base_exp;
    if (e > 127) return sign_bit | PINF;
    if (e < -149) return sign_bit; // CANONICAL_ZERO = 0
    if (e < -126) {
        const int shift = -149 - base_exp;
        uint64_t frac = 0ull;
        if (shift >= 0) {
            frac = (shift >= 64) ? 0ull : (mag >> shift);
        } else {
            const int lsh = -shift;
            frac = (lsh >= 64) ? 0ull : (mag << lsh);
        }
        return sign_bit | static_cast<uint32_t>(frac & 0x7FFFFFull);
    }
    const uint64_t frac = (high >= 23) ? (mag >> (high - 23)) : (mag << (23 - high));
    return sign_bit | (static_cast<uint32_t>(e + 127) << 23) | static_cast<uint32_t>(frac & 0x7FFFFFull);
}

uint32_t ref_mxfp4_k64_words(const uint8_t* panel, uint32_t sa_word, uint32_t sb_word,
                             unsigned r, unsigned c, uint32_t c_bits) {
    uint32_t a_words[8], b_words[8];
    for (unsigned w = 0u; w < 8u; ++w) {
        const unsigned off_a = panel_byte(r, 4u * w);
        const unsigned off_b = a_panel_bytes + panel_byte(c, 4u * w);
        a_words[w] = static_cast<uint32_t>(panel[off_a + 0u])
                   | (static_cast<uint32_t>(panel[off_a + 1u]) << 8)
                   | (static_cast<uint32_t>(panel[off_a + 2u]) << 16)
                   | (static_cast<uint32_t>(panel[off_a + 3u]) << 24);
        b_words[w] = static_cast<uint32_t>(panel[off_b + 0u])
                   | (static_cast<uint32_t>(panel[off_b + 1u]) << 8)
                   | (static_cast<uint32_t>(panel[off_b + 2u]) << 16)
                   | (static_cast<uint32_t>(panel[off_b + 3u]) << 24);
    }
    return ref_mxfp4_k64_raw(a_words, b_words, sa_word, sb_word, c_bits);
}

void verify_mxfp4_reference_self_test() {
    auto expect_eq = [](const char* name, uint32_t got, uint32_t want) {
        if (got != want) {
            std::fprintf(stderr, "MXFP4 reference self-test failed (%s): got 0x%08x, expected 0x%08x\n",
                         name, got, want);
            std::exit(1);
        }
    };

    const uint32_t z8[8]{};

    // 1. RZ rounding: 1.0 * 1.0 (unit scales 127) + (2^-24 + 2^-25) -> 1.0 (0x3f800000), not RNE 0x3f800001.
    const uint32_t one_words[8] = {0x00000002u}; // +1.0 at k=0
    expect_eq("rz_truncation",
              ref_mxfp4_k64_raw(one_words, one_words, 0x7F7Fu, 0x7F7Fu, 0x33C00000u),
              0x3F800000u);

    // 2. scale_a = 0xff in either K32 half forces canonical QNAN (0x7fffffff) even with +/-Inf C.
    expect_eq("scale_a_nan_lo",
              ref_mxfp4_k64_raw(z8, z8, 0x7FFFu, 0x7F7Fu, 0x7F800000u),
              0x7FFFFFFFu);
    expect_eq("scale_a_nan_hi",
              ref_mxfp4_k64_raw(z8, z8, 0xFF7Fu, 0x7F7Fu, 0xFF800000u),
              0x7FFFFFFFu);

    // 3. CANONICAL_ZERO=0: negative nonzero underflow (-2^-150) -> -0.0 (0x80000000),
    //    -2^-149 -> 0x80000001, exact cancellation -> +0.0 (0x00000000).
    const uint32_t neg1_words[8] = {0x0000000Au}; // -1.0 at k=0
    expect_eq("neg_underflow_m0",
              ref_mxfp4_k64_raw(neg1_words, one_words, 0x3434u, 0x3434u, 0u, false),
              0x80000000u);
    expect_eq("neg_subnormal_min",
              ref_mxfp4_k64_raw(neg1_words, one_words, 0x3434u, 0x3535u, 0u, false),
              0x80000001u);
    const uint32_t cancel_a[8] = {0x000000A2u}; // +1.0 at k=0, -1.0 at k=1
    const uint32_t cancel_b[8] = {0x00000022u}; // +1.0 at k=0, +1.0 at k=1
    expect_eq("exact_cancel_p0",
              ref_mxfp4_k64_raw(cancel_a, cancel_b, 0x3434u, 0x3434u, 0u, false),
              0x00000000u);
}

} // namespace

int main() {
    verify_mxfp4_reference_self_test();
    std::vector<uint8_t> inputs(num_input_panels * panel_bytes, 0u);
    pack_bf16_panel(inputs.data() + 0u * panel_bytes, 1u); // CTA 0: BF16 SMEM overwrite
    pack_bf16_panel(inputs.data() + 1u * panel_bytes, 2u); // CTA 1 stage 0: BF16 SMEM overwrite
    pack_bf16_panel(inputs.data() + 2u * panel_bytes, 3u); // CTA 1 stage 1: BF16 SMEM accumulate
    pack_mxfp4_panel(inputs.data() + 3u * panel_bytes, 4u); // CTA 2: MXFP4 SMEM overwrite
    pack_bf16_panel(inputs.data() + 4u * panel_bytes, 5u); // CTA 3a/3b: BF16 TMEM A & RAW
    pack_mxfp4_panel(inputs.data() + 5u * panel_bytes, 6u); // CTA 3c: MXFP4 TMEM A overwrite
    pack_bf16_scale_producer_panel(inputs.data() + 6u * panel_bytes); // CTA 2 scale-in-older-D

    vx_device_h dev;
    vx_queue_h queue;
    vx_module_h module;
    vx_kernel_h kernel;
    vx_buffer_h src, dst, status_buf;

    CHECK(vx_device_open(0, &dev));
    vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    CHECK(vx_queue_create(dev, &qi, &queue));
    CHECK(vx_module_load_file(dev, "kernel.vxbin", &module));
    CHECK(vx_module_get_kernel(module, "main", &kernel));

    std::vector<uint32_t> results(num_tiles * output_words, 0u);
    std::array<cta_status, num_ctas> markers;
    std::memset(markers.data(), 0xA5, sizeof(markers));

    CHECK(vx_buffer_create(dev, inputs.size(), VX_MEM_READ, &src));
    CHECK(vx_buffer_create(dev, 4u * results.size(), VX_MEM_WRITE, &dst));
    CHECK(vx_buffer_create(dev, sizeof(markers), VX_MEM_READ_WRITE, &status_buf));

    uint64_t src_addr = 0;
    kernel_args args{};
    CHECK(vx_buffer_address(src, &src_addr));
    CHECK(vx_buffer_address(dst, &args.dst));
    CHECK(vx_buffer_address(status_buf, &args.status));

    CHECK(vx_enqueue_write(queue, src, 0, inputs.data(), inputs.size(), 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, status_buf, 0, markers.data(), sizeof(markers), 0, nullptr, nullptr));
    CHECK(vortex::dxa::program_1d(dev, 0, src_addr, inputs.size() / 4u, panel_bytes / 4u, 4u));

    vx_launch_info_t launch{};
    launch.struct_size = sizeof(launch);
    launch.kernel      = kernel;
    launch.args_host   = &args;
    launch.args_size   = sizeof(args);
    launch.ndim        = 1;
    launch.grid_dim[0]  = num_ctas;
    launch.block_dim[0] = cta_threads;
    launch.lmem_size    = 3u * panel_bytes;

    CHECK(vx_enqueue_launch(queue, &launch, 0, nullptr, nullptr));
    CHECK(vx_enqueue_read(queue, results.data(), dst, 0, 4u * results.size(), 0, nullptr, nullptr));
    CHECK(vx_enqueue_read(queue, markers.data(), status_buf, 0, sizeof(markers), 0, nullptr, nullptr));
    CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));

    // Verify per-CTA capacity, launch statuses, window error bitmasks, and CTA 1 timing checks.
    static constexpr unsigned kOkCount[num_ctas]  = {1u, 12u, 3u, 4u};
    static constexpr unsigned kRejCount[num_ctas] = {0u, 1u, 6u, 4u};
    unsigned errors = 0u;

    for (unsigned cta = 0; cta < num_ctas; ++cta) {
        const auto& mark = markers[cta];
        if (mark.capacity != expected_columns) {
            std::fprintf(stderr, "CTA %u: capacity %u != expected %u\n",
                         cta, mark.capacity, expected_columns);
            ++errors;
        }
        for (unsigned i = 0; i < kOkCount[cta]; ++i) {
            if (mark.mma_ok[i] != 0u) {
                std::fprintf(stderr, "CTA %u: legal MMA[%u] returned 0x%08x (expected 0)\n",
                             cta, i, mark.mma_ok[i]);
                ++errors;
            }
        }
        for (unsigned i = 0; i < kRejCount[cta]; ++i) {
            if (mark.mma_rej[i] != UINT32_MAX) {
                std::fprintf(stderr, "CTA %u: malformed MMA[%u] returned 0x%08x (expected UINT32_MAX)\n",
                             cta, i, mark.mma_rej[i]);
                ++errors;
            }
        }
        for (unsigned t = 0; t < cta_threads; ++t) {
            if (mark.window_errors[t] != 0u) {
                if (errors < 16u) {
                    std::fprintf(stderr, "CTA %u thread %u: window error mask 0x%08x\n",
                                 cta, t, mark.window_errors[t]);
                }
                ++errors;
            }
        }
    }

    // Verify CTA 1 L1 -> M -> L2 separate-barrier ordering and 3-warp Item #1 progress.
    {
        const auto& m1 = markers[1];
        const uint32_t c1       = m1.order_cycles[0];
        const uint32_t c2       = m1.order_cycles[1];
        const uint32_t c3       = m1.order_cycles[2];
        const uint32_t t_launch = m1.order_cycles[3];
        std::printf("CTA 1 barrier order cycles: t_launch=%u L1=%u M=%u L2=%u\n",
                    t_launch, c1, c2, c3);
        if (!(c1 >= t_launch + 64u && c2 >= t_launch + 64u && c3 >= c2 + 64u && c3 > c1)) {
            std::fprintf(stderr,
                         "CTA 1: L1->M->L2 barrier order violated (t_launch=%u L1=%u M=%u L2=%u)\n",
                         t_launch, c1, c2, c3);
            ++errors;
        }
        std::printf("CTA 1 3-warp 3rd-MMA stall cycles: w0_l3=[%u..%u] (delta=%u) w1_win=[%u..%u] w2_alu=[%u..%u]\n",
                    m1.stall_cycles[0], m1.stall_cycles[1],
                    m1.stall_cycles[1] - m1.stall_cycles[0],
                    m1.stall_cycles[2], m1.stall_cycles[3],
                    m1.stall_cycles[5], m1.stall_cycles[4]);
        if (m1.stall_cycles[1] <= m1.stall_cycles[0] + 30u) {
            std::fprintf(stderr, "CTA 1: Warp 0 3rd MMA did not observe expected backpressure stall (delta=%u)\n",
                         m1.stall_cycles[1] - m1.stall_cycles[0]);
            ++errors;
        }
        if (!(m1.stall_cycles[2] < m1.stall_cycles[1]
              && m1.stall_cycles[1] < m1.stall_cycles[3])) {
            std::fprintf(stderr, "CTA 1: Warp 1 TMEM window [%u..%u] did not queue before and finish after L3 stall [%u..%u]!\n",
                         m1.stall_cycles[2], m1.stall_cycles[3],
                         m1.stall_cycles[0], m1.stall_cycles[1]);
            ++errors;
        }
        if (!(m1.stall_cycles[5] >= m1.stall_cycles[2]
              && m1.stall_cycles[4] > m1.stall_cycles[5]
              && m1.stall_cycles[4] < m1.stall_cycles[1]
              && m1.stall_cycles[4] < m1.stall_cycles[3])) {
            std::fprintf(stderr, "CTA 1: Warp 2 ALU [%u..%u] did not start after Warp 1 window queued (%u) and finish strictly before L3 (%u) / window (%u)!\n",
                         m1.stall_cycles[5], m1.stall_cycles[4], m1.stall_cycles[2],
                         m1.stall_cycles[1], m1.stall_cycles[3]);
            ++errors;
        }
    }

    // Verify all four cross-command RAW pairs were accepted back-to-back within
    // < 64 cycles (shorter than 1 MMA's 64-slice execution), proving live
    // simultaneous 2-record queue overlap rather than serialized execution.
    {
        const struct {
            const char* name;
            uint32_t t0;
            uint32_t t1;
        } raw_pairs[4] = {
            {"CTA 1 Phase 2a (delta=0)",        markers[1].raw_launch_cycles[0], markers[1].raw_launch_cycles[1]},
            {"CTA 1 Phase 2b (delta=+4)",       markers[1].raw_launch_cycles[2], markers[1].raw_launch_cycles[3]},
            {"CTA 2 Tile 4 (scale-in-older-D)", markers[2].raw_launch_cycles[0], markers[2].raw_launch_cycles[1]},
            {"CTA 3 Part 3b (TMEM-A-in-D)",     markers[3].raw_launch_cycles[0], markers[3].raw_launch_cycles[1]},
        };
        for (const auto& p : raw_pairs) {
            const uint32_t span = p.t1 - p.t0;
            std::printf("Cross-command RAW pair %s launch span: %u cycles ([%u..%u])\n",
                        p.name, span, p.t0, p.t1);
            if (p.t1 <= p.t0 || span >= 64u) {
                std::fprintf(stderr, "%s: back-to-back MMAs did not overlap in 2-record queue (span=%u cycles >= 64)!\n",
                             p.name, span);
                ++errors;
            }
        }
    }

    // Precompute intermediate tiles needed for cross-command RAW verifications:
    // - CTA 2 Tile 4: scale_a[r] produced by Panel 6 BF16 at column 0
    // - CTA 3 Tile 6: TMEM A [r][0..7] produced by Panel 4 BF16 at columns [8..15]
    uint32_t cta2_prod_sa[rows];
    for (unsigned r = 0; r < rows; ++r) {
        cta2_prod_sa[r] = ref_bf16_k16(inputs.data() + 6u * panel_bytes, r, 0u, 0u);
    }
    uint32_t cta3_prod_a[rows][8];
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned w = 0; w < 8u; ++w) {
            cta3_prod_a[r][w] = ref_bf16_k16(inputs.data() + 4u * panel_bytes, r, 8u + w, 0u);
        }
    }

    // Verify every FP32 cell across all 8 output tiles bit-for-bit.
    for (unsigned tile = 0; tile < num_tiles; ++tile) {
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned c = 0; c < cols; ++c) {
                uint32_t expected_bits = 0u;
                switch (tile) {
                    case 0u:
                        expected_bits = ref_bf16_k16(inputs.data() + 0u * panel_bytes, r, c, 0u);
                        break;
                    case 1u: {
                        const uint32_t mid = ref_bf16_k16(inputs.data() + 1u * panel_bytes, r, c, 0u);
                        expected_bits = ref_bf16_k16(inputs.data() + 2u * panel_bytes, r, c, mid);
                        break;
                    }
                    case 2u: {
                        // Delta=+4 accumulate: older D=[0,64), younger C=[4,68).
                        const uint32_t c_in = (c < 60u)
                            ? ref_bf16_k16(inputs.data() + 1u * panel_bytes, r, c + 4u, 0u)
                            : delta4_cext_bits(r, c - 60u);
                        expected_bits = ref_bf16_k16(inputs.data() + 2u * panel_bytes, r, c, c_in);
                        break;
                    }
                    case 3u:
                        expected_bits = ref_mxfp4_k64_words(
                            inputs.data() + 3u * panel_bytes,
                            mxfp4_scale_a_word(0u, r), mxfp4_scale_b_word(0u, c), r, c, 0u);
                        break;
                    case 4u:
                        expected_bits = ref_mxfp4_k64_words(
                            inputs.data() + 3u * panel_bytes,
                            cta2_prod_sa[r], mxfp4_scale_b_word(0u, c), r, c, 0u);
                        break;
                    case 5u:
                        expected_bits = ref_bf16_k16(inputs.data() + 4u * panel_bytes, r, c, 0u);
                        break;
                    case 6u: {
                        uint16_t a_vals[16], b_vals[16];
                        for (unsigned w = 0; w < 8u; ++w) {
                            a_vals[2u * w]     = static_cast<uint16_t>(cta3_prod_a[r][w] & 0xFFFFu);
                            a_vals[2u * w + 1] = static_cast<uint16_t>(cta3_prod_a[r][w] >> 16);
                        }
                        const uint8_t* p4 = inputs.data() + 4u * panel_bytes;
                        for (unsigned k = 0; k < 16u; ++k) {
                            const unsigned off_b = a_panel_bytes + panel_byte(c, 2u * k);
                            b_vals[k] = static_cast<uint16_t>(p4[off_b])
                                      | (static_cast<uint16_t>(p4[off_b + 1]) << 8);
                        }
                        expected_bits = ref_bf16_k16_raw(a_vals, b_vals, 0u);
                        break;
                    }
                    case 7u:
                        expected_bits = ref_mxfp4_k64_words(
                            inputs.data() + 5u * panel_bytes,
                            mxfp4_scale_a_word(1u, r), mxfp4_scale_b_word(1u, c), r, c, 0u);
                        break;
                    default:
                        break;
                }
                const uint32_t actual_bits = results[tile * output_words + r * cols + c];
                if (actual_bits != expected_bits) {
                    if (errors < 16u) {
                        std::fprintf(stderr, "tile %u [%u,%u]: expected 0x%08x, got 0x%08x\n",
                                     tile, r, c, expected_bits, actual_bits);
                    }
                    ++errors;
                }
            }
        }
    }

    std::printf("Device reported %u TMEM columns; verified %zu FP32 cells across %u CTAs (%u tiles) with %u errors.\n",
                markers[0].capacity, results.size(), num_ctas, num_tiles, errors);

    vx_buffer_release(status_buf);
    vx_buffer_release(dst);
    vx_buffer_release(src);
    vx_kernel_release(kernel);
    vx_module_release(module);
    vx_queue_release(queue);
    vx_device_release(dev);
    return errors != 0u;
}
