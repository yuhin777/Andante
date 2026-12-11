#include "l2.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace andante::sm120::memory {
namespace {

constexpr uint64_t kQ16Scale = uint64_t{65536};
constexpr uint64_t kNoOpenRow = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kFlatChannelCap = uint64_t{65536};
constexpr uint64_t kFlatBankCap = uint64_t{1048576};

bool is_pow2_u64(uint64_t x) {
  return x != uint64_t{0} && (x & (x - uint64_t{1})) == uint64_t{0};
}

inline uint32_t ctz64(uint64_t x) {
  static constexpr uint8_t kDeBruijn[64] = {
      0,  1,  48, 2,  57, 49, 28, 3,  61, 58, 50, 42, 38, 29, 17, 4,
      62, 55, 59, 36, 53, 51, 43, 22, 45, 39, 33, 30, 24, 18, 12, 5,
      63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11,
      46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19, 9,  13, 8,  7,  6,
  };
  const uint64_t lsb = x & (uint64_t{0} - x);
  return static_cast<uint32_t>(
      kDeBruijn[(lsb * uint64_t{0x03f79d71b4cb0a89}) >> 58]);
}

inline uint32_t popcount8(uint8_t x) {
  static constexpr uint8_t kPop4[16] = {
      0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
  };
  return static_cast<uint32_t>(kPop4[x & 15u] + kPop4[x >> 4]);
}

// Overflow-safe ceil(x * num / den) for den > 0.
uint64_t mul_ceil_div(uint64_t x, uint64_t num, uint64_t den) {
  const uint64_t q = x / den;
  const uint64_t r = x % den;
  const uint64_t prod = r * num;
  const uint64_t extra = (prod == uint64_t{0}) ? uint64_t{0} : ((prod - uint64_t{1}) / den + uint64_t{1});
  return q * num + extra;
}

// Overflow-safe floor(x * num / den) for den > 0.
uint64_t mul_floor_div(uint64_t x, uint64_t num, uint64_t den) {
  const uint64_t q = x / den;
  const uint64_t r = x % den;
  return q * num + (r * num) / den;
}

inline uint64_t mul_ceil_div_fast(uint64_t x, uint64_t num, uint64_t den, uint64_t limit) {
  if (x <= limit) {
    return (x * num + den - uint64_t{1}) / den;
  }
  return mul_ceil_div(x, num, den);
}

inline uint64_t mul_floor_div_fast(uint64_t x, uint64_t num, uint64_t den, uint64_t limit) {
  if (x <= limit) {
    return (x * num) / den;
  }
  return mul_floor_div(x, num, den);
}

}  // namespace

bool L2Cache::validate_config(const L2Config& cfg, std::string& err) {
  if (cfg.core_mhz < 100 || cfg.core_mhz > 5000) {
    err = "core_mhz must be in [100, 5000]";
    return false;
  }
  if (cfg.l2_mhz < 100 || cfg.l2_mhz > 5000) {
    err = "l2_mhz must be in [100, 5000]";
    return false;
  }
  if (!is_pow2_u64(cfg.partitions)) {
    err = "l2_partitions must be a power of two";
    return false;
  }
  if (!is_pow2_u64(cfg.sets)) {
    err = "l2_sets must be a power of two";
    return false;
  }
  if (cfg.ways < 1 || cfg.ways > 31) {
    err = "l2_ways must be in [1, 31]";
    return false;
  }
  if (cfg.mshrs < 1 || cfg.mshrs > uint64_t{1024}) {
    err = "l2_mshrs must be in [1, 1024]";
    return false;
  }
  if (cfg.merge_limit < 1) {
    err = "l2_merge_limit must be >= 1";
    return false;
  }
  if (cfg.lookup_queue < 1) {
    err = "l2_lookup_queue must be >= 1";
    return false;
  }
  if (cfg.dram_channels < 1 || cfg.dram_channels > uint64_t{2147483647}) {
    err = "dram_channels must be in [1, 2^31 - 1]";
    return false;
  }
  if (cfg.writeback_entries < 4) {
    err = "l2_writeback_entries must be >= 4";
    return false;
  }
  if (cfg.dram_banks < 1 || cfg.dram_banks > uint64_t{2147483647}) {
    err = "dram_banks must be in [1, 2^31 - 1]";
    return false;
  }
  if (!is_pow2_u64(cfg.dram_row_bytes) || cfg.dram_row_bytes < uint64_t{128}) {
    err = "dram_row_bytes must be a power of two >= 128";
    return false;
  }
  if (cfg.dram_row_window > uint64_t{1024}) {
    err = "dram_row_window must be in [0, 1024]";
    return false;
  }
  if (cfg.hash == L2Hash::Xor7 && (cfg.partitions != 128 || cfg.sets != 256)) {
    err = "xor7 hash requires 128 l2_partitions and 256 l2_sets";
    return false;
  }
  return true;
}

L2Cache::L2Cache(const L2Config& cfg) : cfg_(cfg) {
  std::string err;
  if (!validate_config(cfg_, err)) {
    throw std::invalid_argument(err);
  }
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  ticks_fast_limit_ = (kMaxU64 - (cfg_.core_mhz - uint64_t{1})) / cfg_.l2_mhz;
  cycles_fast_limit_ = (kMaxU64 - (cfg_.l2_mhz - uint64_t{1})) / cfg_.core_mhz;
  xfer_to_q16_limit_ = (kMaxU64 - (cfg_.l2_mhz - uint64_t{1})) / (cfg_.core_mhz * kQ16Scale);
  xfer_from_q16_limit_ = (kMaxU64 - (cfg_.core_mhz * kQ16Scale - uint64_t{1})) / cfg_.l2_mhz;
  floor_fast_limit_ = kMaxU64 / cfg_.core_mhz;
  cycle_cache_in_.fill(0);
  cycle_cache_out_.fill(0);
  part_bits_ = ctz64(cfg_.partitions);
  row_bytes_shift_ = ctz64(cfg_.dram_row_bytes);
  dram_banks_is_pow2_ = is_pow2_u64(cfg_.dram_banks);
  if (dram_banks_is_pow2_) {
    dram_banks_shift_ = ctz64(cfg_.dram_banks);
    dram_banks_mask_ = cfg_.dram_banks - uint64_t{1};
  }
  const std::size_t num_sets =
      static_cast<std::size_t>(cfg_.partitions) * static_cast<std::size_t>(cfg_.sets);
  set_counts_.assign(num_sets, uint32_t{0});
  set_tags_.assign(num_sets * static_cast<std::size_t>(cfg_.ways), uint64_t{0});
  set_fills_.resize(num_sets * static_cast<std::size_t>(cfg_.ways));
  set_slots_.resize(num_sets * static_cast<std::size_t>(cfg_.ways));
  set_dirty_.assign(num_sets * static_cast<std::size_t>(cfg_.ways), uint8_t{0});
  set_lines_cold_.resize(num_sets * static_cast<std::size_t>(cfg_.ways));
  parts_.resize(static_cast<std::size_t>(cfg_.partitions),
                PartitionState(static_cast<uint32_t>(cfg_.mshrs)));
  if (cfg_.dram_channels <= kFlatChannelCap) {
    use_flat_channels_ = true;
    flat_channels_.resize(static_cast<std::size_t>(cfg_.dram_channels));
  } else {
    use_flat_channels_ = false;
  }
  if (cfg_.dram_channels <= kFlatBankCap &&
      cfg_.dram_banks <= kFlatBankCap / cfg_.dram_channels) {
    use_flat_banks_ = true;
    flat_open_rows_.assign(
        static_cast<std::size_t>(cfg_.dram_channels) * static_cast<std::size_t>(cfg_.dram_banks),
        kNoOpenRow);
  } else {
    use_flat_banks_ = false;
  }
}

uint64_t L2Cache::LineCold::unlocked(const LineFills& l) const {
  uint64_t ready = 0;
  for (int i = 0; i < 4; ++i) {
    ready = std::max<uint64_t>(ready, std::max<uint64_t>(l.fill[i], pending_until[i]));
  }
  return ready;
}

uint64_t L2Cache::Calendar::reserve(uint64_t start, uint64_t now) {
  uint64_t bit_start = start;
  const uint64_t now_word = now >> 6;
  for (uint64_t n = bit_start >> 6;; ++n) {
    std::size_t cap = heap_words.empty() ? kInlineWords : heap_words.size();
    while (n - now_word >= cap) {
      std::vector<Word> larger(cap * std::size_t{2});
      const Word* src_words = heap_words.empty() ? inline_words : heap_words.data();
      for (std::size_t i = 0; i < cap; ++i) {
        if (src_words[i].bits != uint64_t{0}) {
          larger[src_words[i].epoch & (larger.size() - std::size_t{1})] = src_words[i];
        }
      }
      heap_words.swap(larger);
      cap = heap_words.size();
    }
    Word* w_arr = heap_words.empty() ? inline_words : heap_words.data();
    Word& w = w_arr[n & (cap - std::size_t{1})];
    if (w.epoch != n) {
      w = Word{n, uint64_t{0}};
    }
    const uint64_t free_mask = (~w.bits) & ((~uint64_t{0}) << (bit_start & uint64_t{63}));
    if (free_mask != uint64_t{0}) {
      const uint32_t bit = ctz64(free_mask);
      w.bits |= (uint64_t{1} << bit);
      return n * uint64_t{64} + uint64_t{bit};
    }
    bit_start = uint64_t{0};
  }
}

L2Cache::PartitionState::PartitionState(uint32_t num_mshrs)
    : mshrs(num_mshrs),
      mshr_chunk_min((num_mshrs + 63u) >> 6, uint64_t{0}) {}

uint64_t L2Cache::ticks(uint64_t core_cycles) const {
  return mul_ceil_div_fast(core_cycles, cfg_.l2_mhz, cfg_.core_mhz, ticks_fast_limit_);
}

uint64_t L2Cache::cycles(uint64_t tick) const {
  return mul_ceil_div_fast(tick, cfg_.core_mhz, cfg_.l2_mhz, cycles_fast_limit_);
}

uint64_t L2Cache::cycles_cached(uint64_t tick) {
  const std::size_t slot = static_cast<std::size_t>(tick) & (kCycleCacheSize - std::size_t{1});
  if (cycle_cache_in_[slot] == tick) {
    return cycle_cache_out_[slot];
  }
  const uint64_t out = cycles(tick);
  cycle_cache_in_[slot] = tick;
  cycle_cache_out_[slot] = out;
  return out;
}

uint32_t L2Cache::channel_of(uint32_t partition) const {
  return static_cast<uint32_t>((static_cast<uint64_t>(partition) * cfg_.dram_channels) /
                               cfg_.partitions);
}

L2Cache::ChannelState& L2Cache::channel_state(uint32_t ch) {
  if (use_flat_channels_) {
    return flat_channels_[ch];
  }
  return sparse_channels_[ch];
}

uint64_t& L2Cache::open_row_ref(uint32_t ch, uint64_t bank) {
  if (use_flat_banks_) {
    const std::size_t idx = static_cast<std::size_t>(ch) * static_cast<std::size_t>(cfg_.dram_banks) +
                            static_cast<std::size_t>(bank);
    return flat_open_rows_[idx];
  }
  const uint64_t key =
      static_cast<uint64_t>(ch) * cfg_.dram_banks + bank;
  auto [it, inserted] = sparse_open_rows_.emplace(key, kNoOpenRow);
  (void)inserted;
  return it->second;
}

uint64_t L2Cache::transfer(uint32_t ch, uint64_t lookup_tick, uint64_t sectors, uint64_t addr) {
  uint64_t arrival_q = last_xfer_arrival_q_;
  if (lookup_tick != last_xfer_tick_) {
    arrival_q = mul_ceil_div_fast(
                    lookup_tick + uint64_t{1}, cfg_.core_mhz * kQ16Scale, cfg_.l2_mhz, xfer_to_q16_limit_) +
                cfg_.dram_latency_q16;
    last_xfer_tick_ = lookup_tick;
    last_xfer_arrival_q_ = arrival_q;
  }
  const uint64_t block = addr >> row_bytes_shift_;
  const uint64_t bank =
      dram_banks_is_pow2_ ? (block & dram_banks_mask_) : (block % cfg_.dram_banks);
  const uint64_t row =
      dram_banks_is_pow2_ ? (block >> dram_banks_shift_) : (block / cfg_.dram_banks);

  ChannelState& cs = channel_state(ch);
  bool in_active = false;
  std::size_t active_pos = 0;
  const std::size_t cap = static_cast<std::size_t>(cfg_.dram_row_window);
  constexpr uint64_t kUnpackedActiveRowKey = ~uint64_t{0};
  const bool pack_key =
      (cfg_.dram_banks <= uint64_t{65536}) && (row < ((uint64_t{1} << 48) - uint64_t{1}));
  const uint64_t key = pack_key ? ((row << 16) | bank) : kUnpackedActiveRowKey;
  if (cap > std::size_t{0}) {
    const std::size_t buf_cap = cap * std::size_t{2};
    if (cs.ar_done_q.empty()) {
      cs.ar_keys.resize(buf_cap);
      cs.ar_done_q.resize(buf_cap);
    }
    if (!pack_key && cs.ar_banks.empty()) {
      cs.ar_banks.resize(buf_cap);
      cs.ar_rows.resize(buf_cap);
    }
    while (cs.ar_head < cs.ar_tail && cs.ar_done_q[cs.ar_head] <= arrival_q) {
      ++cs.ar_head;
    }
    if (cs.ar_head == cs.ar_tail) {
      cs.ar_head = 0;
      cs.ar_tail = 0;
    }
    if (pack_key) {
      std::size_t pos = cs.ar_head;
      while (pos + std::size_t{4} <= cs.ar_tail) {
        const bool m0 = (cs.ar_keys[pos] == key);
        const bool m1 = (cs.ar_keys[pos + std::size_t{1}] == key);
        const bool m2 = (cs.ar_keys[pos + std::size_t{2}] == key);
        const bool m3 = (cs.ar_keys[pos + std::size_t{3}] == key);
        if (m0 || m1 || m2 || m3) {
          in_active = true;
          active_pos = m0 ? pos
                          : (m1 ? (pos + std::size_t{1})
                                : (m2 ? (pos + std::size_t{2}) : (pos + std::size_t{3})));
          break;
        }
        pos += std::size_t{4};
      }
      if (!in_active) {
        while (pos < cs.ar_tail) {
          if (cs.ar_keys[pos] == key) {
            in_active = true;
            active_pos = pos;
            break;
          }
          ++pos;
        }
      }
    } else {
      for (std::size_t pos = cs.ar_head; pos < cs.ar_tail; ++pos) {
        if (cs.ar_keys[pos] == kUnpackedActiveRowKey &&
            cs.ar_rows[pos] == row && cs.ar_banks[pos] == bank) {
          in_active = true;
          active_pos = pos;
          break;
        }
      }
    }
  }

  uint64_t& open = open_row_ref(ch, bank);
  uint64_t extra = uint64_t{0};
  if (open == row || in_active) {
    extra = uint64_t{0};
  } else {
    extra = cfg_.dram_row_miss_q16;
    open = row;
  }

  cs.tail = std::max<uint64_t>(cs.tail, arrival_q) + extra + sectors * cfg_.dram_service_q16;

  if (cap > std::size_t{0}) {
    const std::size_t buf_cap = cap * std::size_t{2};
    const bool has_unpacked_buf = !cs.ar_banks.empty();
    if (in_active) {
      const std::size_t back = cs.ar_tail - std::size_t{1};
      if (has_unpacked_buf) {
        for (std::size_t i = active_pos; i < back; ++i) {
          cs.ar_banks[i] = cs.ar_banks[i + std::size_t{1}];
          cs.ar_rows[i] = cs.ar_rows[i + std::size_t{1}];
          cs.ar_keys[i] = cs.ar_keys[i + std::size_t{1}];
          cs.ar_done_q[i] = cs.ar_done_q[i + std::size_t{1}];
        }
        cs.ar_banks[back] = bank;
        cs.ar_rows[back] = row;
      } else {
        for (std::size_t i = active_pos; i < back; ++i) {
          cs.ar_keys[i] = cs.ar_keys[i + std::size_t{1}];
          cs.ar_done_q[i] = cs.ar_done_q[i + std::size_t{1}];
        }
      }
      cs.ar_keys[back] = key;
      cs.ar_done_q[back] = cs.tail;
    } else {
      if (cs.ar_tail - cs.ar_head == cap) {
        ++cs.ar_head;
      }
      if (cs.ar_tail == buf_cap) {
        const std::size_t n = cs.ar_tail - cs.ar_head;
        if (has_unpacked_buf) {
          for (std::size_t i = 0; i < n; ++i) {
            cs.ar_banks[i] = cs.ar_banks[cs.ar_head + i];
            cs.ar_rows[i] = cs.ar_rows[cs.ar_head + i];
            cs.ar_keys[i] = cs.ar_keys[cs.ar_head + i];
            cs.ar_done_q[i] = cs.ar_done_q[cs.ar_head + i];
          }
        } else {
          for (std::size_t i = 0; i < n; ++i) {
            cs.ar_keys[i] = cs.ar_keys[cs.ar_head + i];
            cs.ar_done_q[i] = cs.ar_done_q[cs.ar_head + i];
          }
        }
        cs.ar_head = 0;
        cs.ar_tail = n;
      }
      if (has_unpacked_buf) {
        cs.ar_banks[cs.ar_tail] = bank;
        cs.ar_rows[cs.ar_tail] = row;
      }
      cs.ar_keys[cs.ar_tail] = key;
      cs.ar_done_q[cs.ar_tail] = cs.tail;
      ++cs.ar_tail;
    }
  }

  return mul_ceil_div_fast(cs.tail, cfg_.l2_mhz, cfg_.core_mhz * kQ16Scale, xfer_from_q16_limit_);
}

Answer L2Cache::make_retry(uint64_t now, uint64_t tick) const {
  const uint64_t first =
      (tick >= uint64_t{2})
          ? (mul_floor_div_fast(tick - uint64_t{2}, cfg_.core_mhz, cfg_.l2_mhz, floor_fast_limit_) +
             uint64_t{1})
          : uint64_t{0};
  const uint64_t target = (first > cfg_.rop_cycles) ? (first - cfg_.rop_cycles) : uint64_t{0};
  return Answer{std::max<uint64_t>(now + uint64_t{1}, target), Outcome::Retry};
}

uint32_t L2Cache::xor7_partition(uint64_t addr) {
  const uint32_t a = static_cast<uint32_t>(addr >> 8);
  const uint32_t seed =
      ((a & 15u) << 3) | (static_cast<uint32_t>(addr >> 7) & 1u) | ((a >> 7) & 6u);
  const uint32_t fold = (a >> 6) ^ (a >> 7) ^ (a >> 8) ^ (a >> 9) ^
                        (a >> 10) ^ (a >> 11) ^ (a >> 12);
  return (seed ^ fold ^ a ^ (a >> 3) ^ (a << 3)) & 127u;
}

uint32_t L2Cache::xor7_set(uint64_t addr) {
  const uint64_t line = ((addr >> 12) & uint64_t{15}) | ((addr >> 14) & ~uint64_t{15});
  const uint32_t b = static_cast<uint32_t>(line >> 8);
  const uint32_t fold2 = b ^ (b >> 2) ^ (b >> 3) ^ (b >> 4) ^ (b >> 7) ^
                         (b >> 10) ^ (b >> 12) ^ (b >> 13) ^ (b >> 15) ^
                         (b >> 17) ^ (b >> 18) ^ (b >> 19) ^ (b << 4);
  return (static_cast<uint32_t>(line) ^ fold2) & 255u;
}

uint32_t L2Cache::partition_of(uint64_t addr) const {
  if (cfg_.hash == L2Hash::Xor7) {
    return xor7_partition(addr);
  }
  return static_cast<uint32_t>((addr >> 7) & (cfg_.partitions - uint64_t{1}));
}

uint32_t L2Cache::set_of(uint64_t addr) const {
  if (cfg_.hash == L2Hash::Xor7) {
    return xor7_set(addr);
  }
  return static_cast<uint32_t>((addr >> (7u + part_bits_)) & (cfg_.sets - uint64_t{1}));
}

Answer L2Cache::access(uint64_t cycle, uint64_t addr, bool write, uint32_t write_mask) {
  assert((addr & uint64_t{31}) == uint64_t{0});
  assert(!write || write_mask != 0u);
  const uint32_t p = partition_of(addr);
  const uint32_t s = static_cast<uint32_t>((addr >> 5) & uint64_t{3});
  PartitionState& part = parts_[p];

  // 1. Lookup slot.
  uint64_t arrival = last_arrival_tick_;
  if (cycle != last_arrival_cycle_) {
    arrival = ticks(cycle + cfg_.rop_cycles) + uint64_t{1};
    last_arrival_cycle_ = cycle;
    last_arrival_tick_ = arrival;
  }
  const uint64_t t = std::max<uint64_t>(arrival, part.lookup);
  if (t >= arrival + cfg_.lookup_queue) {
    return make_retry(cycle, t - (cfg_.lookup_queue - uint64_t{1}));
  }

  // 2. Find or replace the line.
  const std::size_t set_idx =
      static_cast<std::size_t>(p) * static_cast<std::size_t>(cfg_.sets) + set_of(addr);
  const std::size_t ways_sz = static_cast<std::size_t>(cfg_.ways);
  const std::size_t set_base = set_idx * ways_sz;
  uint32_t& set_count = set_counts_[set_idx];
  uint64_t* tags = set_tags_.data() + set_base;
  LineFills* fills = set_fills_.data() + set_base;
  LineSlots* slots = set_slots_.data() + set_base;
  uint8_t* dirty_arr = set_dirty_.data() + set_base;
  LineCold* cold_lines = set_lines_cold_.data() + set_base;

  const uint64_t tag = addr & ~uint64_t{127};
  uint32_t pos = 0;
  if (set_count > 0 && (tags[0] ^ tag) >= uint64_t{128}) {
    uint32_t i = 1;
    while (i + 3u < set_count) {
      const bool m0 = ((tags[i] ^ tag) < uint64_t{128});
      const bool m1 = ((tags[i + 1u] ^ tag) < uint64_t{128});
      const bool m2 = ((tags[i + 2u] ^ tag) < uint64_t{128});
      const bool m3 = ((tags[i + 3u] ^ tag) < uint64_t{128});
      if (m0 || m1 || m2 || m3) {
        pos = m0 ? i : (m1 ? (i + 1u) : (m2 ? (i + 2u) : (i + 3u)));
        goto found_pos;
      }
      i += 4u;
    }
    while (i < set_count && (tags[i] ^ tag) >= uint64_t{128}) {
      ++i;
    }
    pos = i;
  }
found_pos:
  const bool fresh = (pos == set_count);
  uint32_t way = fresh ? pos : static_cast<uint32_t>(tags[pos] & uint64_t{31});
  if (fresh && pos == cfg_.ways) {
    uint64_t earliest = std::numeric_limits<uint64_t>::max();
    do {
      way = static_cast<uint32_t>(tags[--pos] & uint64_t{31});
      const uint64_t available = cold_lines[way].unlocked(fills[way]);
      earliest = std::min<uint64_t>(earliest, available);
      if (available <= t) {
        break;
      }
    } while (pos > 0);
    if (earliest > t) {
      return make_retry(cycle, earliest);
    }
    if (dirty_arr[way] != 0) {
      const uint64_t d = static_cast<uint64_t>(popcount8(dirty_arr[way]));
      scratch_busy_ticks_.clear();
      for (uint64_t comp : part.wb_completions) {
        if (comp > t) {
          scratch_busy_ticks_.push_back(comp);
        }
      }
      const uint64_t busy = static_cast<uint64_t>(scratch_busy_ticks_.size());
      if (busy + d > cfg_.writeback_entries) {
        const uint64_t need = busy + d - cfg_.writeback_entries;
        std::sort(scratch_busy_ticks_.begin(), scratch_busy_ticks_.end());
        return make_retry(cycle, scratch_busy_ticks_[static_cast<std::size_t>(need - uint64_t{1})]);
      }
    }
  }

  // 3. Classify.
  LineFills& line_fills = fills[way];
  LineSlots& line_slots = slots[way];
  uint64_t f = fresh ? uint64_t{0} : line_fills.fill[s];
  const Outcome outcome =
      (f == uint64_t{0}) ? Outcome::Miss : (f > t) ? Outcome::Merge : Outcome::Hit;

  // 4. Read MSHR checks.
  uint32_t mshr_id = part.cursor;
  if (!write && f == uint64_t{0}) {
    if (part.mshrs[mshr_id].release > t) {
      if (t < part.mshr_all_busy_until) {
        return make_retry(cycle, part.mshr_all_busy_until);
      }
      uint64_t earliest = std::numeric_limits<uint64_t>::max();
      const uint32_t num_mshrs = static_cast<uint32_t>(cfg_.mshrs);
      const std::size_t n_chunks = part.mshr_chunk_min.size();
      bool found_free = false;
      for (std::size_t c = 0; c < n_chunks; ++c) {
        const uint64_t cmin = part.mshr_chunk_min[c];
        if (cmin > t) {
          if (cmin < earliest) {
            earliest = cmin;
          }
          continue;
        }
        const uint32_t begin = static_cast<uint32_t>(c << 6);
        const uint32_t end = std::min<uint32_t>(begin + 64u, num_mshrs);
        uint64_t real_cmin = std::numeric_limits<uint64_t>::max();
        for (uint32_t idx = begin; idx < end; ++idx) {
          const uint64_t rel = part.mshrs[idx].release;
          if (rel <= t) {
            mshr_id = idx;
            found_free = true;
            break;
          }
          if (rel < real_cmin) {
            real_cmin = rel;
          }
        }
        if (found_free) {
          break;
        }
        part.mshr_chunk_min[c] = real_cmin;
        if (real_cmin < earliest) {
          earliest = real_cmin;
        }
      }
      if (!found_free) {
        part.mshr_all_busy_until = earliest;
        return make_retry(cycle, earliest);
      }
    }
  } else if (!write && f > t && part.mshrs[line_slots.slot[s]].readers == cfg_.merge_limit) {
    return make_retry(cycle, f);
  }

  // 5. Commit.
  part.lookup = t + uint64_t{1};
  if (fresh) {
    if (!part.wb_completions.empty()) {
      std::size_t wb_write = 0;
      for (std::size_t idx = 0; idx < part.wb_completions.size(); ++idx) {
        if (part.wb_completions[idx] > t) {
          part.wb_completions[wb_write++] = part.wb_completions[idx];
        }
      }
      part.wb_completions.resize(wb_write);
    }

    if (set_count < cfg_.ways) {
      ++set_count;
    } else {
      if (dirty_arr[way] != 0) {
        const uint32_t n = popcount8(dirty_arr[way]);
        const uint64_t victim_addr = tags[pos] & ~uint64_t{127};
        const uint64_t wb_done = transfer(channel_of(p), t, n, victim_addr);
        dram_writes_ += n;
        for (uint32_t k = 0; k < n; ++k) {
          part.wb_completions.push_back(wb_done);
        }
      }
      line_fills = LineFills{};
      line_slots = LineSlots{};
      dirty_arr[way] = 0;
      cold_lines[way] = LineCold{};
    }
  }
  if (pos > 0) {
    for (uint32_t k = pos; k > 0u; --k) {
      tags[k] = tags[k - 1u];
    }
    tags[0] = tag | static_cast<uint64_t>(way);
  } else if (fresh) {
    tags[0] = tag | static_cast<uint64_t>(way);
  }

  // 6. Write.
  if (write) {
    dirty_arr[way] = static_cast<uint8_t>(dirty_arr[way] | (1u << s));
    cold_lines[way].written_mask[s] |= write_mask;
    if (cold_lines[way].written_mask[s] == kFullSectorMask) {
      line_fills.fill[s] = t;
    }
    return Answer{cycles_cached(t + uint64_t{1}), outcome};
  }

  // 7. Read hit.
  if (outcome == Outcome::Hit) {
    return Answer{cycles_cached(t + uint64_t{1}), outcome};
  }

  // 8. Read miss.
  if (f == uint64_t{0}) {
    ++dram_reads_;
    f = std::max<uint64_t>(part.fill, transfer(channel_of(p), t, uint64_t{1}, addr));
    part.fill = f + uint64_t{1};
    line_fills.fill[s] = f;
    cold_lines[way].pending_until[s] = f;
    cold_lines[way].written_mask[s] = 0u;
    line_slots.slot[s] = static_cast<uint16_t>(mshr_id);
    part.cursor = (mshr_id + 1u == cfg_.mshrs) ? 0u : (mshr_id + 1u);
    part.mshrs[mshr_id].release = uint64_t{0};
    part.mshrs[mshr_id].readers = uint64_t{0};
    part.mshr_all_busy_until = uint64_t{0};
  }

  // 9. Every read miss or merge.
  const uint16_t slot_idx = line_slots.slot[s];
  MshrEntry& mshr = part.mshrs[slot_idx];
  ++mshr.readers;
  const uint64_t old_rel = mshr.release;
  if (part.mshr_all_busy_until == old_rel) {
    part.mshr_all_busy_until = uint64_t{0};
  }
  const uint64_t new_rel =
      part.drain.reserve(std::max<uint64_t>(f, old_rel) + uint64_t{1}, t);
  mshr.release = new_rel;
  const std::size_t chunk_idx = static_cast<std::size_t>(slot_idx >> 6);
  if (old_rel <= part.mshr_chunk_min[chunk_idx]) {
    part.mshr_chunk_min[chunk_idx] = uint64_t{0};
  }
  return Answer{cycles_cached(new_rel + uint64_t{1}), outcome};
}

}  // namespace andante::sm120::memory
