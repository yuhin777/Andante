#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace csa {

struct Group {
  int start, rows, packing;
};

// The descriptor banks use a fixed stride of cap. The input and output
// arrays stay contiguous, including across request boundaries.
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
