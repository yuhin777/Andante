#ifndef ANDANTE_SM120_SCORE_H
#define ANDANTE_SM120_SCORE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace andante {

// Functional state of one scan. The scheduler controls when setup bytes and
// rank writes arrive and when the resulting winner lines can be exported.
class Scores {
 public:
  static unsigned first_block(unsigned rows, unsigned row) {
    static constexpr unsigned lengths[5][8] = {
        {16, 144, 272, 400},
        {16, 320, 112, 416, 208},
        {16, 272, 96, 352, 176, 432},
        {16, 160, 304, 448, 80, 224, 368},
        {64, 512, 128, 448, 192, 384, 256, 320}};
    return lengths[rows - 4][row];
  }

  // The caller validates tile geometry and the group limit before admission.
  void reset(unsigned rows, unsigned valid_rows, uint64_t first_position,
             uint32_t compressed) {
    valid_ = valid_rows;
    std::memset(weight_mask_, 0, sizeof(weight_mask_));
    for (unsigned r = 0; r < valid_; ++r) {
      Row &state = row_[r];
      // Divide before adding the row offset to avoid position + 1 overflow.
      uint64_t visible = first_position / 4 + (first_position % 4 + r + 1) / 4;
      state.visible = std::min<uint64_t>(visible, compressed);
      state.end = std::min(state.visible, first_block(rows, r));
      state.begin = state.next = state.count = 0;
    }
  }

  static bool valid_key_scales(const uint8_t *bytes, unsigned size) {
    return !size || !std::memchr(bytes, 255, size);
  }

  // Offsets are relative to the source plane. A weight can straddle a
  // fragment boundary, so validate its encoding only once all bytes arrive.
  bool setup(unsigned plane, unsigned byte_offset, const uint8_t *bytes,
             unsigned size) {
    if (plane > 2) return false;
    unsigned limit = valid_ * (plane == 0 ? 4096 : 256);
    if (byte_offset >= limit || !size) return true;
    size = std::min(size, limit - byte_offset);
    if (plane != 2) {
      if (plane == 1 && !valid_key_scales(bytes, size)) return false;
      std::memcpy((plane ? scale_ : query_) + byte_offset, bytes, size);
      return true;
    }
    for (unsigned i = 0; i < size; ++i) {
      unsigned offset = byte_offset + i, h = offset / 4, b = offset % 4;
      uint32_t &word = weight_[h];
      word = (word & ~(0xffu << (8 * b))) | (uint32_t(bytes[i]) << (8 * b));
      weight_mask_[h] |= 1u << b;
      if (weight_mask_[h] == 15 && !std::isfinite(as_float(word))) return false;
    }
    return true;
  }

  bool score(unsigned row, unsigned group, const uint8_t *key) {
    if (row >= valid_) return true;
    Row &state = row_[row];
    if (group >= (state.visible + 15) / 16) return true;
    unsigned base = group * 16;
    if (base != state.next) return false;
    unsigned n = std::min(16u, state.visible - base);
    if (!valid_key_scales(key + 1024, 4 * n)) return false;
    for (unsigned k = 0; k < n; ++k) {
      uint32_t &rank = state.ranks[base + k - state.begin];
      if (!reduce(row, key + 64 * k, key + 1024 + 4 * k, rank)) return false;
    }
    state.next += n;
    if (state.next == state.end) {
      state.merge();
      state.begin = state.end;
      state.end = std::min(state.visible, state.begin + 512);
    }
    return true;
  }

  unsigned count(unsigned row) const {
    return row < valid_ ? row_[row].count : 0;
  }

  int32_t id(unsigned row, unsigned index) const {
    return index < count(row) ? row_[row].winners[index].id : -1;
  }

  uint32_t rank(unsigned row, unsigned index) const {
    return row_[row].winners[index].rank;
  }

  // Match the simulator's artifact-mma-mxf4-k64.patch. Products of doubled
  // E2M1 values sum exactly as integers. Account for both factors of two in
  // the exponent, accumulate two scaled blocks in double, then round once.
  static float k64(const uint8_t *q, const uint8_t *qs, const uint8_t *k,
                   const uint8_t *ks, float feedback) {
    static constexpr int8_t twice[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    double acc = feedback;
    for (unsigned block = 0; block < 2; ++block) {
      int dot = 0;
      for (unsigned i = block * 16; i < (block + 1) * 16; ++i) {
        dot += twice[q[i] & 15] * twice[k[i] & 15] +
               twice[q[i] >> 4] * twice[k[i] >> 4];
      }
      acc += std::ldexp(double(dot), int(qs[block]) + ks[block] - 256);
    }
    return static_cast<float>(acc);
  }

 private:
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                "Andante requires IEEE 754 binary32");

  static float as_float(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  }

  bool reduce(unsigned row, const uint8_t *k, const uint8_t *ks,
              uint32_t &rank) const {
    float sum[4] = {};
    for (unsigned h = 0; h < 64; h += 2) {
      unsigned head = 64 * row + h;
      float z[2];
      for (unsigned j = 0; j < 2; ++j) {
        const uint8_t *q = query_ + 64 * (head + j);
        const uint8_t *qs = scale_ + 4 * (head + j);
        float partial = k64(q, qs, k, ks, 0.f);
        float dot = k64(q + 32, qs + 2, k + 32, ks + 2, partial);
        if (!std::isfinite(dot)) return false;
        z[j] = std::max(0.f, dot);
      }
      float odd = z[1] * as_float(weight_[head + 1]);
      sum[(h / 2) % 4] += std::fma(z[0], as_float(weight_[head]), odd);
    }
    float score = (sum[0] + sum[1]) + (sum[2] + sum[3]);
    if (!std::isfinite(score)) return false;
    if (score == 0) score = 0.f;
    std::memcpy(&rank, &score, sizeof(rank));
    rank = rank & 0x80000000u ? ~rank : rank ^ 0x80000000u;
    return true;
  }

  struct Winner {
    uint32_t rank;
    int32_t id;
  };

  struct Row {
    unsigned visible, begin, next, end, count;
    uint32_t ranks[512];
    Winner winners[512];

    Winner candidate(unsigned i) const {
      if (i < count) return winners[i];
      return {ranks[i - count], int32_t(begin + i - count)};
    }

    void merge() {
      unsigned total = count + end - begin, skip = 0;
      uint32_t cutoff = 0, mask = 0;
      if (total > 512) {
        unsigned position = 512;
        for (int shift = 24; shift >= 0; shift -= 8) {
          uint16_t bins[4][256] = {};
          for (unsigned i = 0; i < total; ++i) {
            uint32_t rank = candidate(i).rank;
            if ((rank & mask) == cutoff)
              ++bins[i % 4][(rank >> shift) & 255];
          }
          for (int bin = 255; bin >= 0; --bin) {
            unsigned n = bins[0][bin] + bins[1][bin] + bins[2][bin] + bins[3][bin];
            if (position <= n) {
              cutoff |= uint32_t(bin) << shift;
              mask |= 255u << shift;
              skip = n - position;
              break;
            }
            position -= n;
          }
        }
      }
      // Stable compaction drops the earliest excess ties. The destination
      // never overtakes the read cursor in the old winner prefix.
      unsigned kept = 0;
      for (unsigned i = 0; i < total; ++i) {
        Winner item = candidate(i);
        if (item.rank < cutoff) continue;
        if (item.rank == cutoff && skip) {
          --skip;
          continue;
        }
        winners[kept++] = item;
      }
      count = kept;
    }
  };

  unsigned valid_ = 0;
  uint8_t query_[8 * 4096], scale_[8 * 256], weight_mask_[8 * 64];
  uint32_t weight_[8 * 64] = {};
  Row row_[8];
};

}  // namespace andante

#endif
