#include "../score.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

using andante::Scores;

namespace {

#define CHECK(expr)                                                         \
  do {                                                                      \
    if (!(expr)) {                                                          \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);       \
      std::abort();                                                         \
    }                                                                       \
  } while (false)

using Group = std::array<uint8_t, 1088>;

Group unit_group() {
  Group key{};
  std::fill(key.begin() + 1024, key.end(), 127);
  return key;
}

struct Query {
  uint8_t q[4096] = {}, scale[256];
  float w[64] = {};

  Query() { std::memset(scale, 127, sizeof(scale)); }

  void load(Scores &scores, unsigned row = 0) const {
    CHECK(scores.setup(0, row * 4096, q, sizeof(q)));
    CHECK(scores.setup(1, row * 256, scale, sizeof(scale)));
    auto bytes = reinterpret_cast<const uint8_t *>(w);
    // Return split weights out of order across two different word boundaries.
    CHECK(scores.setup(2, row * 256 + 3, bytes + 3, 250));
    CHECK(scores.setup(2, row * 256 + 253, bytes + 253, 3));
    CHECK(scores.setup(2, row * 256, bytes, 3));
  }
};

void rounding() {
  Scores scores;
  scores.reset(4, 1, 2051, 513);
  Query query;
  query.q[0] = 3;        // Head 0 reads dimension 0 with coefficient 1.5.
  query.q[64] = 0x20;   // Head 1 reads dimension 1.
  query.w[0] = 1.f + std::ldexp(1.f, -23);
  query.w[1] = -std::ldexp(1.f, -100);
  query.load(scores);
  Group key = unit_group();
  for (unsigned i = 0; i < 16; ++i) key[64 * i] = 2;
  for (unsigned g = 0; g < 32; ++g) CHECK(scores.score(0, g, key.data()));
  key[0] = 0x22;
  CHECK(scores.score(0, 32, key.data()));
  CHECK(scores.count(0) == 512);
  for (int i = 0; i < 512; ++i) {
    CHECK(scores.id(0, i) == i);
    CHECK(scores.rank(0, i) == 0xbfc00002u);
  }
  scores.reset(4, 1, 3, 1);
  query.load(scores);
  CHECK(scores.score(0, 0, key.data()));
  CHECK(scores.rank(0, 0) == 0xbfc00001u);

  // Half 0 rounds 1 + 2^-24 to 1. Half 1 must feed back that rounded value.
  Query cancel;
  cancel.q[0] = cancel.q[16] = cancel.q[32] = 2;
  cancel.scale[1] = 103;
  key[0] = key[16] = 2;
  key[32] = 10;
  const auto *ks = key.data() + 1024;
  float half = Scores::k64(cancel.q, cancel.scale, key.data(), ks, 0.f);
  CHECK(half == 1.f);
  CHECK(Scores::k64(cancel.q + 32, cancel.scale + 2, key.data() + 32, ks + 2,
                    half) == 0.f);
  scores.reset(4, 1, 3, 1);
  cancel.w[0] = 1.f;
  cancel.load(scores);
  CHECK(scores.score(0, 0, key.data()));
  CHECK(scores.rank(0, 0) == 0x80000000u);
}

void tails_and_ties() {
  Scores scores;
  Query query;
  Group key = unit_group();
  scores.reset(4, 2, 2, 17);
  for (unsigned row = 0; row < 2; ++row) query.load(scores, row);
  std::fill(key.begin() + 1028, key.end(), 255);
  CHECK(scores.score(0, 0, nullptr));
  CHECK(scores.score(1, 0, key.data()));
  CHECK(scores.score(2, 0, nullptr));
  CHECK(scores.count(0) == 0 && scores.count(1) == 1 && scores.count(2) == 0);
  for (int i = 0; i < 512; ++i) {
    CHECK(scores.id(0, i) == -1);
    CHECK(scores.id(1, i) == (i == 0 ? 0 : -1));
  }

  // All scores are negative. A worse tail loses, while an equal tail
  // displaces ID zero. Both cases straddle a ragged block boundary.
  Query negative;
  negative.q[0] = 2;
  negative.w[0] = -1.f;
  for (int tied = 0; tied < 2; ++tied) {
    scores.reset(4, 1, 2051, 513);
    negative.load(scores);
    key = unit_group();
    for (unsigned k = 0; k < 16; ++k) key[64 * k] = 2;
    for (unsigned g = 0; g < 32; ++g) CHECK(scores.score(0, g, key.data()));
    if (!tied) key[0] = 4;
    CHECK(scores.score(0, 32, key.data()));
    for (int i = 0; i < 512; ++i) CHECK(scores.id(0, i) == i + tied);
  }

  // A full 1,024-candidate all-equal merge drives every lane bin to 256.
  key = unit_group();
  scores.reset(8, 8, 4 * 1088 - 1, 1089);
  for (unsigned r = 0; r < 8; ++r) query.load(scores, r);
  for (unsigned g = 0; g < 69; ++g)
    for (unsigned r = 0; r < 8; ++r) CHECK(scores.score(r, g, key.data()));
  for (unsigned r = 0; r < 8; ++r) {
    CHECK(scores.count(r) == 512);
    for (int i = 0; i < 512; ++i)
      CHECK(scores.id(r, i) == 1088 + int(r >= 4) - 512 + i);
  }
}

void faults_and_subnormals() {
  Scores scores;
  scores.reset(4, 1, 3, 1);
  uint8_t scale[] = {127, 255};
  CHECK(scores.setup(1, 255, scale, 2));  // Poison in a padded row.
  CHECK(!scores.setup(1, 254, scale, 2));
  uint8_t infinity[] = {0, 0, 128, 127};
  CHECK(scores.setup(2, 2, infinity + 2, 2));
  CHECK(!scores.setup(2, 0, infinity, 2));

  Query query;
  Group key = unit_group();
  scores.reset(4, 1, 3, 1);
  query.q[0] = key[0] = 2;
  query.w[0] = std::numeric_limits<float>::denorm_min();
  query.load(scores);
  CHECK(scores.score(0, 0, key.data()));
  CHECK(scores.rank(0, 0) == 0x80000001u);

  scores.reset(4, 1, 3, 1);
  query.load(scores);
  key[1024] = 255;
  CHECK(!scores.score(0, 0, key.data()));
  key[1024] = 254;
  key[0] = 15;
  CHECK(!scores.score(0, 0, key.data()));  // Negative infinity before ReLU.
  key[1024] = 127;
  key[0] = 4;
  query.w[0] = std::numeric_limits<float>::max();
  query.load(scores);
  CHECK(!scores.score(0, 0, key.data()));  // Finite dot, overflowing score.
}

// Exhaustive floating-point reference, using unpacked nibbles and one dot
// per head before the independent four-lane epilogue.
float element(const uint8_t *bytes, int i) {
  static const float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  unsigned code = (bytes[i / 2] >> (4 * (i % 2))) & 15;
  return code & 8 ? -magnitude[code & 7] : magnitude[code];
}

float reference(const Query &q, const uint8_t *k, const uint8_t *ks) {
  float z[64];
  for (int h = 0; h < 64; ++h) {
    double acc = 0;
    for (int b = 0; b < 4; ++b) {
      double dot = 0;
      for (int i = 32 * b; i < 32 * (b + 1); ++i)
        dot += element(q.q + 64 * h, i) * element(k, i);
      acc += dot * std::ldexp(1., q.scale[4 * h + b] - 127) *
             std::ldexp(1., ks[b] - 127);
      if (b == 1) acc = float(acc);
    }
    z[h] = std::max(0.f, float(acc));
  }
  float lane[4] = {};
  for (int l = 0; l < 4; ++l)
    for (int x = 2 * l; x < 64; x += 8)
      lane[l] += std::fma(z[x], q.w[x], z[x + 1] * q.w[x + 1]);
  return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

void exhaustive() {
  constexpr unsigned n = 1613;
  std::mt19937 random(713);
  Query q;
  for (auto &x : q.q) x = random();
  for (auto &x : q.scale) x = 116 + random() % 23;
  for (auto &w : q.w) w = (int(random() % 1001) - 500) / 107.f;
  Scores scores;
  scores.reset(5, 1, 4 * n - 1, n);
  q.load(scores);
  std::vector<std::pair<float, int>> all;
  for (unsigned g = 0; g * 16 < n; ++g) {
    Group key;
    for (unsigned i = 0; i < 1024; ++i) key[i] = random();
    for (unsigned i = 1024; i < 1088; ++i) key[i] = 116 + random() % 23;
    CHECK(scores.score(0, g, key.data()));
    for (unsigned k = 0; k < 16 && 16 * g + k < n; ++k)
      all.emplace_back(reference(q, key.data() + 64 * k, key.data() + 1024 + 4 * k),
                       16 * g + k);
  }
  std::sort(all.rbegin(), all.rend());
  all.resize(512);
  std::sort(all.begin(), all.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
  CHECK(scores.count(0) == 512);
  for (unsigned i = 0; i < all.size(); ++i) {
    CHECK(scores.id(0, i) == all[i].second);
    uint32_t bits;
    std::memcpy(&bits, &all[i].first, sizeof(bits));
    CHECK(scores.rank(0, i) == (all[i].first < 0 ? ~bits : bits ^ 0x80000000u));
  }
}

}  // namespace

int main() {
  rounding();
  tails_and_ties();
  faults_and_subnormals();
  exhaustive();
  std::puts("Andante score tests passed");
}
