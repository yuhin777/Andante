#pragma once
#include <stdint.h>

constexpr unsigned rows             = 32;
constexpr unsigned cols             = 64;
constexpr unsigned cta_warps        = 2;
constexpr unsigned cta_threads      = cta_warps * rows;
constexpr unsigned num_ctas         = 4;
constexpr unsigned num_tiles        = 5;
constexpr unsigned num_input_panels = 6;
constexpr unsigned a_panel_bytes    = rows * 32;
constexpr unsigned b_panel_bytes    = cols * 32;
constexpr unsigned panel_bytes      = a_panel_bytes + b_panel_bytes;
constexpr unsigned output_words     = rows * cols;
constexpr uint32_t expected_columns = 512;

struct kernel_args {
    uint64_t dst;
    uint64_t status;
};

struct cta_status {
    uint32_t capacity;
    uint32_t mma_ok[6];
    uint32_t mma_rej[4];
    uint32_t window_errors[cta_threads];
};

// Packed pair of unequal K32 E8M0 scales: bits [7:0] for K=0..31, bits [15:8] for K=32..63.
static inline uint32_t mxfp4_scale_a_word(unsigned tc_case, unsigned row) {
    const uint32_t e0 = (tc_case == 0u) ? ((row + 0u) % 3u) : ((row / 3u + 0u) % 3u);
    const uint32_t e1 = (tc_case == 0u) ? ((row + 1u) % 3u) : ((row / 3u + 1u) % 3u);
    return (127u + e0) | ((127u + e1) << 8);
}

static inline uint32_t mxfp4_scale_b_word(unsigned tc_case, unsigned col) {
    const uint32_t e0 = (tc_case == 0u) ? ((col / 3u + 0u) % 3u) : ((col / 5u + 1u) % 3u);
    const uint32_t e1 = (tc_case == 0u) ? ((col / 3u + 2u) % 3u) : ((col / 5u + 2u) % 3u);
    return (127u + e0) | ((127u + e1) << 8);
}
