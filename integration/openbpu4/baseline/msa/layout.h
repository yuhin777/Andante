#pragma once
#include "common.h"

namespace m3 {
constexpr uintptr_t ddr = 0x100000000ull;
constexpr unsigned pool_stride_addr = 0x20000;
constexpr unsigned output_offset = 0x800000, workspace = 0x100000;
constexpr unsigned query_bytes = 3 * 256;  // Two K64 halves and the BF16 query.
constexpr unsigned block_bytes = tokens * 32;
constexpr unsigned mx_keys = query_bytes;
constexpr unsigned keys = mx_keys + cases * blocks * 2 * block_bytes;
constexpr unsigned values = keys + blocks * block_bytes;
constexpr unsigned pool_bytes = values + blocks * block_bytes;
static_assert(pool_bytes == 74496 && sizeof(result) == 96);
}
