#pragma once

#ifdef __CUDACC__
#define ANDANTE_HD __host__ __device__
#else
#define ANDANTE_HD
#endif

namespace andante {

// Round the two lists separately. An empty compressed list consumes no phase.
struct Lists {
  int local, compressed;
  ANDANTE_HD int split() const { return (local + 63) / 64; }
  ANDANTE_HD int tiles() const { return split() + (compressed + 63) / 64; }
  ANDANTE_HD int offset(int t) const {
    return t < split() ? 64 * t : 128 + 64 * (t - split());
  }
  ANDANTE_HD int valid(int t) const {
    int left = t < split() ? local - 64 * t : compressed - 64 * (t - split());
    return left < 64 ? left : 64;
  }
};

template <int N>
struct Cursor {
  static_assert(N == 1 || N == 2);
  int start = 0;
  ANDANTE_HD int slot(int t) const { return (start + t) % N; }
  ANDANTE_HD int phase(int t) const { return ((start + t) / N) % 2; }
  ANDANTE_HD void advance(int tiles) { start = (start + tiles) % (2 * N); }
};

}  // namespace andante
#undef ANDANTE_HD
