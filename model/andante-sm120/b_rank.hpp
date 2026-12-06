// Functional datapath for the B memory-side indexer. All vector records are D128.
#ifndef ANDANTE_B_RANK_HPP
#define ANDANTE_B_RANK_HPP

#include "mailbox.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace andante_b {

static_assert(sizeof(andante_b_tuple) == 8, "Unexpected tuple packing");

inline float e4m3(unsigned char v) {
  const unsigned exponent = (v >> 3) & 15;
  const unsigned mantissa = v & 7;
  if (exponent == 15 && mantissa == 7)
    return std::numeric_limits<float>::quiet_NaN();
  const float mag = exponent ? std::ldexp(float(8 + mantissa), int(exponent) - 10)
                             : std::ldexp(float(mantissa), -9);
  return (v & 128) ? -mag : mag;
}

inline float f32le(const unsigned char *p) {
  const std::uint32_t bits = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
                             (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline float ue8m0(unsigned char v) {
  return v == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.0f, int(v) - 127);
}

inline float dot(unsigned family, const unsigned char *q, const unsigned char *key) {
  double sum = 0;
  if (family == 1 || family == 3) {
    for (unsigned i = 0; i < 128; ++i)
      sum += double(e4m3(q[i])) * e4m3(key[i]);
    return float(sum * f32le(q + 128) * f32le(key + 128));
  }
  if (family != 0 && family != 2) throw std::invalid_argument("unknown index format");
  static const float fp4[16] = {0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
  const unsigned group_bytes = family == 0 ? 8 : 16;
  for (unsigned offset = 0; offset < 64; offset += group_bytes) {
    float subtotal = 0;
    for (unsigned i = offset; i < offset + group_bytes; ++i) {
      subtotal += fp4[q[i] & 15] * fp4[key[i] & 15];
      subtotal += fp4[q[i] >> 4] * fp4[key[i] >> 4];
    }
    const unsigned si = 64 + offset / group_bytes;
    const float qs = family == 0 ? e4m3(q[si]) : ue8m0(q[si]);
    const float ks = family == 0 ? e4m3(key[si]) : ue8m0(key[si]);
    sum += double(subtotal) * qs * ks;
  }
  return float(sum);
}

inline float positive(float x) { return x < 0 ? 0.0f : x; }

inline float reduce_heads(unsigned family, const float *dots, const float *weights, unsigned heads) {
  if (family == 2) {
    if (heads != 64) throw std::invalid_argument("CSA needs 64 index heads");
    // Native SM120 epilogue: round the odd product, fused even multiply-add,
    // accumulate eight tiles for each lane, then reduce the four lanes.
    float partial[4] = {};
    for (unsigned i = 0; i < heads; i += 2) {
      const float odd = positive(dots[i + 1]) * weights[i + 1];
      partial[(i / 2) % 4] += std::fma(positive(dots[i]), weights[i], odd);
    }
    return (partial[0] + partial[1]) + (partial[2] + partial[3]);
  }
  if (family == 0) {
    if (heads != 1) throw std::invalid_argument("M3 ranks per head group");
    return dots[0];  // The caller takes a maximum over the valid tokens of the block.
  }
  if (family != 1 && family != 3) throw std::invalid_argument("unknown index format");
  float score = 0;
  for (unsigned h = 0; h < heads; ++h) {
    const float contribution = positive(dots[h]) * (family == 1 ? 1.0f : weights[h]);
    score += contribution;
  }
  return score;
}

// Each tile is sorted into 32-pair runs. Merge their heads with the previous
// retained run and keep exactly K records. Sentinel tuples with id == UINT32_MAX
// are ignored so underfilled shards merge cleanly without sideband counts.
class rank_row {
  struct item { float score; std::uint32_t id; };
  const unsigned k_, tile_;
  const bool larger_id_first_, publish_ids_ascending_;
  std::vector<item> retained_, pending_;

  bool before(const item &a, const item &b) const {
    if (std::isnan(a.score) != std::isnan(b.score)) return !std::isnan(a.score);
    if (a.score > b.score) return true;
    if (a.score < b.score) return false;
    return larger_id_first_ ? a.id > b.id : a.id < b.id;
  }

  void flush() {
    if (pending_.empty()) return;
    struct run { const item *next; const item *end; };
    std::vector<run> heap;
    if (!retained_.empty())
      heap.push_back({retained_.data(), retained_.data() + retained_.size()});
    for (std::size_t start = 0; start < pending_.size(); start += 32) {
      const std::size_t end = std::min(start + 32, pending_.size());
      std::sort(pending_.begin() + start, pending_.begin() + end,
                [this](const item &a, const item &b) { return before(a, b); });
      heap.push_back({pending_.data() + start, pending_.data() + end});
    }
    auto lower = [this](const run &a, const run &b) { return before(*b.next, *a.next); };
    std::make_heap(heap.begin(), heap.end(), lower);
    std::vector<item> next;
    next.reserve(std::min<std::size_t>(k_, retained_.size() + pending_.size()));
    while (!heap.empty() && next.size() < k_) {
      std::pop_heap(heap.begin(), heap.end(), lower);
      run &top = heap.back();
      next.push_back(*top.next++);
      if (top.next == top.end) heap.pop_back();
      else std::push_heap(heap.begin(), heap.end(), lower);
    }
    retained_.swap(next);
    pending_.clear();
  }

 public:
  explicit rank_row(unsigned k, unsigned tile, bool larger_id_first = false,
                    bool publish_ids_ascending = false)
      : k_(k), tile_(tile), larger_id_first_(larger_id_first),
        publish_ids_ascending_(publish_ids_ascending) {
    if (k == 0 || k > 2048) throw std::invalid_argument("invalid winner count");
    if (tile != 32 && tile != 512) throw std::invalid_argument("invalid tile size");
    pending_.reserve(tile_);
  }

  void push(float score, std::uint32_t id) {
    if (id == UINT32_MAX) return;
    pending_.push_back({score, id});
    if (pending_.size() == tile_) flush();
  }

  unsigned retained_count() {
    flush();
    return static_cast<unsigned>(retained_.size());
  }

  std::vector<std::uint32_t> finish() {
    flush();
    std::vector<std::uint32_t> ids;
    ids.reserve(retained_.size());
    for (const item &r : retained_) ids.push_back(r.id);
    if (publish_ids_ascending_) std::sort(ids.begin(), ids.end());
    return ids;
  }

  std::vector<andante_b_tuple> finish_tuples() {
    flush();
    std::vector<andante_b_tuple> out;
    out.reserve(retained_.size());
    for (const item &r : retained_) out.push_back(andante_b_tuple{r.score, r.id});
    return out;
  }
};
}  // namespace andante_b
#endif
