#pragma once
#include <stdint.h>

constexpr unsigned cases = 2;
constexpr unsigned blocks = 3;
constexpr unsigned kept = 2;
constexpr unsigned tokens = 128;
constexpr unsigned index_dim = 128;
constexpr unsigned dim = 16;
constexpr unsigned rows = 32;
constexpr unsigned cols = 64;
constexpr unsigned a_bytes = rows * 32;
constexpr unsigned panel_bytes = a_bytes + cols * 32;
constexpr unsigned score_panels = blocks * (tokens / cols) * (index_dim / 64);
constexpr unsigned key_base = cases * score_panels;
constexpr unsigned value_base = key_base + blocks * (tokens / cols);
constexpr unsigned panel_count = value_base + blocks * (tokens / 16);

enum stage { begin, scales_ready, selected, keys0_ready, weights0_ready, partial0_ready, keys1_ready, weights1_ready, partial1_ready, output_done, stages };
struct result {
    uint32_t cycles[stages];
    float scores[blocks];
    uint32_t ids[kept];
    uint32_t errors;
    uint16_t output[dim];
};

struct kernel_args {
    uint64_t results;
};
