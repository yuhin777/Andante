#pragma once
#include "layout.h"
#include <cstdint>

namespace q1k {
static_assert(SUFFIX_ROWS == 4 && Q_ROWS == 4 * REQUEST_COUNT);
static_assert(REQUEST_COUNT >= 2 && REQUEST_COUNT <= 256);
static_assert(uint64_t(REQUEST_COUNT) * REQUEST_BYTES <= INDEX_K);
static_assert(uint64_t(GLOBAL_KV) + GLOBAL_BYTES <= IMAGE_BYTES);
static_assert(HEAD_BATCHES * 8 == MAIN_HEADS);
constexpr uint64_t deadline = HISTORY == 1048576                ? 160000000000ull
                              : HISTORY == 8192 && Q_ROWS <= 12 ? 500000000ull
                                                                : 80000000000ull;
constexpr unsigned ctas(bool mixed) {
    return mixed ? REQUEST_COUNT + 1 : 3 * REQUEST_COUNT - 1;
}
constexpr unsigned fault_id(uint32_t high) {
    return (high >> 6) & 0xfffffu;
}
constexpr unsigned fault_head(uint32_t high) {
    return high & 63u;
}
constexpr uint64_t index_reads() {
    uint64_t lines = 0;
    for (unsigned r = 1; r < Q_ROWS; r += 2) {
        const unsigned visible = HISTORY - Q_ROWS + r + 1;
        // Both rows are nonempty. The later row determines the last K group.
        lines += 36 * (INDEX_HEADS / 16) + 17 * ((INDEX_KEYS(visible) + 15) / 16);
    }
    return lines;
}
} // namespace q1k
