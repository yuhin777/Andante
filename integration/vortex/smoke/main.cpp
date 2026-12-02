#include <array>
#include <cmath>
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

// Independent bit-exact C++ decoders and reference evaluators reading directly
// from the packed device input buffer.
double decode_bf16(uint16_t raw) {
    const uint32_t f32_bits = static_cast<uint32_t>(raw) << 16;
    float value = 0.0f;
    std::memcpy(&value, &f32_bits, sizeof(value));
    return static_cast<double>(value);
}

double decode_e2m1(uint8_t nibble) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kMag[nibble & 0x7u];
    return (nibble & 0x8u) ? -v : v;
}

double decode_e8m0(uint8_t raw) {
    return std::ldexp(1.0, static_cast<int>(raw) - 127);
}

uint32_t encode_canonical_fp32(double value) {
    const float f = (value == 0.0) ? 0.0f : static_cast<float>(value);
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

double decode_fp32(uint32_t bits) {
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

uint32_t ref_bf16_k16(const uint8_t* panel, unsigned r, unsigned c, uint32_t c_bits) {
    double acc = decode_fp32(c_bits);
    for (unsigned k = 0; k < 16u; ++k) {
        const unsigned off_a = panel_byte(r, 2u * k);
        const unsigned off_b = a_panel_bytes + panel_byte(c, 2u * k);
        const uint16_t raw_a = static_cast<uint16_t>(panel[off_a])
                             | (static_cast<uint16_t>(panel[off_a + 1]) << 8);
        const uint16_t raw_b = static_cast<uint16_t>(panel[off_b])
                             | (static_cast<uint16_t>(panel[off_b + 1]) << 8);
        acc += decode_bf16(raw_a) * decode_bf16(raw_b);
    }
    return encode_canonical_fp32(acc);
}

uint32_t ref_mxfp4_k64(const uint8_t* panel, unsigned tc_case, unsigned r, unsigned c, uint32_t c_bits) {
    const uint32_t sa_word = mxfp4_scale_a_word(tc_case, r);
    const uint32_t sb_word = mxfp4_scale_b_word(tc_case, c);
    const double sa[2] = {
        decode_e8m0(static_cast<uint8_t>(sa_word & 0xFFu)),
        decode_e8m0(static_cast<uint8_t>((sa_word >> 8) & 0xFFu))
    };
    const double sb[2] = {
        decode_e8m0(static_cast<uint8_t>(sb_word & 0xFFu)),
        decode_e8m0(static_cast<uint8_t>((sb_word >> 8) & 0xFFu))
    };
    double acc = decode_fp32(c_bits);
    for (unsigned k = 0; k < 64u; ++k) {
        const unsigned off_a = panel_byte(r, k / 2u);
        const unsigned off_b = a_panel_bytes + panel_byte(c, k / 2u);
        const uint8_t nib_a = (panel[off_a] >> (4u * (k & 1u))) & 0xFu;
        const uint8_t nib_b = (panel[off_b] >> (4u * (k & 1u))) & 0xFu;
        const unsigned g = k / 32u;
        acc += (decode_e2m1(nib_a) * sa[g]) * (decode_e2m1(nib_b) * sb[g]);
    }
    return encode_canonical_fp32(acc);
}

} // namespace

int main() {
    std::vector<uint8_t> inputs(num_input_panels * panel_bytes, 0u);
    pack_bf16_panel(inputs.data() + 0u * panel_bytes, 1u); // CTA 0: BF16 SMEM overwrite
    pack_bf16_panel(inputs.data() + 1u * panel_bytes, 2u); // CTA 1 stage 0: BF16 SMEM overwrite
    pack_bf16_panel(inputs.data() + 2u * panel_bytes, 3u); // CTA 1 stage 1: BF16 SMEM accumulate
    pack_mxfp4_panel(inputs.data() + 3u * panel_bytes, 4u); // CTA 2: MXFP4 SMEM overwrite
    pack_bf16_panel(inputs.data() + 4u * panel_bytes, 5u); // CTA 3a: BF16 TMEM A overwrite
    pack_mxfp4_panel(inputs.data() + 5u * panel_bytes, 6u); // CTA 3b: MXFP4 TMEM A overwrite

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
    launch.lmem_size    = 2u * panel_bytes;

    CHECK(vx_enqueue_launch(queue, &launch, 0, nullptr, nullptr));
    CHECK(vx_enqueue_read(queue, results.data(), dst, 0, 4u * results.size(), 0, nullptr, nullptr));
    CHECK(vx_enqueue_read(queue, markers.data(), status_buf, 0, sizeof(markers), 0, nullptr, nullptr));
    CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));

    // Verify per-CTA capacity, launch statuses, and window error bitmasks.
    static constexpr unsigned kOkCount[num_ctas]  = {1u, 6u, 1u, 2u};
    static constexpr unsigned kRejCount[num_ctas] = {0u, 1u, 3u, 4u};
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

    // Verify every FP32 cell across all 5 output tiles bit-for-bit.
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
                    case 2u:
                        expected_bits = ref_mxfp4_k64(inputs.data() + 3u * panel_bytes, 0u, r, c, 0u);
                        break;
                    case 3u:
                        expected_bits = ref_bf16_k16(inputs.data() + 4u * panel_bytes, r, c, 0u);
                        break;
                    case 4u:
                        expected_bits = ref_mxfp4_k64(inputs.data() + 5u * panel_bytes, 1u, r, c, 0u);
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
