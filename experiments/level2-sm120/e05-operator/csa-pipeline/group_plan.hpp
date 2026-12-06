#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace csa {

struct Group {
  int start, rows, packing;
};

// Keep a stable descriptor address per pair even across packing changes.
// Four-slot groups use a separate launch and the original dense layout.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int descriptor_index(int row, int packing) {
  return packing == 1 ? 2 * row : row;
}

// A reused pair is refilled by the CTA that releases it. Spread previously
// idle pairs over existing mappers so no new work issues before a completion.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int refill_owner(int row, int packing, int old_rows, int old_packing) {
  const int pair = descriptor_index(row, packing);
  const int old = old_packing == 2 ? pair : pair / 2;
  const bool present = old < old_rows && (old_packing == 2 || pair % 2 == 0);
  return present ? old : row % old_rows;
}

inline int bank_stride(const std::vector<Group> &groups) {
  int stride = 0;
  for (const auto &g : groups)
    stride = std::max(stride, descriptor_index(g.rows - 1, g.packing) + 1);
  return stride;
}

// Input and output arrays stay contiguous across request boundaries.
inline std::vector<Group> group_plan(int total, int cap, int packing, const char *plan) {
  if (total <= 0 || cap <= 0 || cap > 1024 ||
      (packing != 1 && packing != 2 && packing != 4))
    throw std::invalid_argument("invalid group geometry");
  std::vector<Group> result;
  int start = 0;
  auto append = [&](int n) {
    if (n <= 0 || n > cap || n > total - start)
      throw std::invalid_argument("invalid group width or sum");
    const int slots = n == cap ? packing : n <= 42 ? 1 : n <= 84 ? 2 : 4;
    result.push_back({start, n, slots});
    start += n;
  };
  if (!plan) {
    while (start < total) append(std::min(cap, total - start));
  } else {
    for (;;) {
      int n = 0;
      while (*plan >= '0' && *plan <= '9') {
        n = 10 * n + (*plan++ - '0');
        if (n > cap) throw std::invalid_argument("group exceeds cap");
      }
      append(n);
      if (!*plan) break;
      if (*plan++ != ',') throw std::invalid_argument("expected comma between widths");
    }
    if (start != total) throw std::invalid_argument("group plan does not cover all rows");
  }
  return result;
}

}  // namespace csa
