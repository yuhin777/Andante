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

uint32_t ctz64(uint64_t x) {
  uint32_t n = 0;
  while ((x & uint64_t{1}) == uint64_t{0}) {
    x >>= 1;
    ++n;
  }
  return n;
}

uint32_t popcount8(uint8_t x) {
  uint32_t n = 0;
  while (x != 0) {
    n += static_cast<uint32_t>(x & 1u);
    x = static_cast<uint8_t>(x >> 1);
  }
  return n;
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
  part_bits_ = ctz64(cfg_.partitions);
  sets_.resize(static_cast<std::size_t>(cfg_.partitions) * static_cast<std::size_t>(cfg_.sets),
               Set(static_cast<uint32_t>(cfg_.ways)));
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

uint64_t L2Cache::Line::unlocked() const {
  uint64_t ready = 0;
  for (int i = 0; i < 4; ++i) {
    ready = std::max<uint64_t>(ready, std::max<uint64_t>(fill[i], pending_until[i]));
  }
  return ready;
}

L2Cache::Set::Set(uint32_t ways) : tags(ways, uint64_t{0}), lines(ways) {}

void L2Cache::Set::promote(uint32_t pos, uint64_t tag_with_way) {
  for (uint32_t i = pos; i > 0; --i) {
    tags[i] = tags[i - 1];
  }
  tags[0] = tag_with_way;
}

L2Cache::Calendar::Calendar() : words(64) {}

uint64_t L2Cache::Calendar::reserve(uint64_t start, uint64_t now) {
  uint64_t bit_start = start;
  for (uint64_t n = bit_start >> 6;; ++n) {
    while (n - (now >> 6) >= words.size()) {
      std::vector<Word> larger(words.size() * 2);
      for (const Word& w : words) {
        if (w.bits != uint64_t{0}) {
          larger[w.epoch & (larger.size() - 1)] = w;
        }
      }
      words.swap(larger);
    }
    Word& w = words[n & (words.size() - 1)];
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

L2Cache::PartitionState::PartitionState(uint32_t num_mshrs) : mshr(num_mshrs) {}

uint64_t L2Cache::ticks(uint64_t core_cycles) const {
  return mul_ceil_div(core_cycles, cfg_.l2_mhz, cfg_.core_mhz);
}

uint64_t L2Cache::cycles(uint64_t tick) const {
  return mul_ceil_div(tick, cfg_.core_mhz, cfg_.l2_mhz);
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
  const uint64_t arrival_q =
      mul_ceil_div(lookup_tick + uint64_t{1}, cfg_.core_mhz * kQ16Scale, cfg_.l2_mhz) +
      cfg_.dram_latency_q16;
  const uint64_t block = addr / cfg_.dram_row_bytes;
  const uint64_t bank = block % cfg_.dram_banks;
  const uint64_t row = block / cfg_.dram_banks;

  ChannelState& cs = channel_state(ch);
  bool in_active = false;
  std::size_t active_idx = 0;
  if (cfg_.dram_row_window > uint64_t{0}) {
    if (cs.active_rows.capacity() < static_cast<std::size_t>(cfg_.dram_row_window)) {
      cs.active_rows.reserve(static_cast<std::size_t>(cfg_.dram_row_window));
    }
    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < cs.active_rows.size(); ++i) {
      if (cs.active_rows[i].done_q > arrival_q) {
        cs.active_rows[write_idx] = cs.active_rows[i];
        if (cs.active_rows[write_idx].bank == bank && cs.active_rows[write_idx].row == row) {
          in_active = true;
          active_idx = write_idx;
        }
        ++write_idx;
      }
    }
    cs.active_rows.resize(write_idx);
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

  if (cfg_.dram_row_window > uint64_t{0}) {
    if (in_active) {
      cs.active_rows.erase(cs.active_rows.begin() +
                           static_cast<std::ptrdiff_t>(active_idx));
    } else if (cs.active_rows.size() == static_cast<std::size_t>(cfg_.dram_row_window)) {
      cs.active_rows.erase(cs.active_rows.begin());
    }
    cs.active_rows.push_back(ActiveRow{bank, row, cs.tail});
  }

  return mul_ceil_div(cs.tail, cfg_.l2_mhz, cfg_.core_mhz * kQ16Scale);
}

Answer L2Cache::make_retry(uint64_t now, uint64_t tick) const {
  const uint64_t first =
      (tick >= uint64_t{2})
          ? (mul_floor_div(tick - uint64_t{2}, cfg_.core_mhz, cfg_.l2_mhz) + uint64_t{1})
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
  const uint64_t arrival = ticks(cycle + cfg_.rop_cycles) + uint64_t{1};
  const uint64_t t = std::max<uint64_t>(arrival, part.lookup);
  if (t >= arrival + cfg_.lookup_queue) {
    return make_retry(cycle, t - (cfg_.lookup_queue - uint64_t{1}));
  }

  // 2. Find or replace the line.
  Set& set = sets_[static_cast<std::size_t>(p) * static_cast<std::size_t>(cfg_.sets) + set_of(addr)];
  const uint64_t tag = addr & ~uint64_t{127};
  uint32_t pos = 0;
  while (pos < set.count && (set.tags[pos] & ~uint64_t{127}) != tag) {
    ++pos;
  }
  const bool fresh = (pos == set.count);
  uint32_t way = fresh ? pos : static_cast<uint32_t>(set.tags[pos] & uint64_t{31});
  if (fresh && pos == cfg_.ways) {
    uint64_t earliest = std::numeric_limits<uint64_t>::max();
    do {
      way = static_cast<uint32_t>(set.tags[--pos] & uint64_t{31});
      const uint64_t available = set.lines[way].unlocked();
      earliest = std::min<uint64_t>(earliest, available);
      if (available <= t) {
        break;
      }
    } while (pos > 0);
    if (earliest > t) {
      return make_retry(cycle, earliest);
    }
    if (set.lines[way].dirty != 0) {
      const uint64_t d = static_cast<uint64_t>(popcount8(set.lines[way].dirty));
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
  Line& line = set.lines[way];
  uint64_t f = fresh ? uint64_t{0} : line.fill[s];
  const Outcome outcome =
      (f == uint64_t{0}) ? Outcome::Miss : (f > t) ? Outcome::Merge : Outcome::Hit;

  // 4. Read MSHR checks.
  uint32_t mshr_id = part.cursor;
  if (!write && f == uint64_t{0}) {
    if (part.mshr[mshr_id].release > t) {
      uint64_t earliest = part.mshr[mshr_id].release;
      for (mshr_id = 0; mshr_id < cfg_.mshrs && part.mshr[mshr_id].release > t; ++mshr_id) {
        earliest = std::min<uint64_t>(earliest, part.mshr[mshr_id].release);
      }
      if (mshr_id == cfg_.mshrs) {
        return make_retry(cycle, earliest);
      }
    }
  } else if (!write && f > t && part.mshr[line.slot[s]].readers == cfg_.merge_limit) {
    return make_retry(cycle, f);
  }

  // 5. Commit.
  part.lookup = t + uint64_t{1};
  if (fresh) {
    std::size_t wb_write = 0;
    for (std::size_t idx = 0; idx < part.wb_completions.size(); ++idx) {
      if (part.wb_completions[idx] > t) {
        part.wb_completions[wb_write++] = part.wb_completions[idx];
      }
    }
    part.wb_completions.resize(wb_write);

    if (set.count < cfg_.ways) {
      ++set.count;
    }
    if (line.dirty != 0) {
      const uint32_t n = popcount8(line.dirty);
      const uint64_t victim_addr = set.tags[pos] & ~uint64_t{127};
      const uint64_t wb_done = transfer(channel_of(p), t, n, victim_addr);
      dram_writes_ += n;
      for (uint32_t k = 0; k < n; ++k) {
        part.wb_completions.push_back(wb_done);
      }
    }
    line = Line{};
  }
  set.promote(pos, tag | static_cast<uint64_t>(way));

  // 6. Write.
  if (write) {
    line.dirty = static_cast<uint8_t>(line.dirty | (1u << s));
    line.written_mask[s] |= write_mask;
    if (line.written_mask[s] == kFullSectorMask) {
      line.fill[s] = t;
    }
    return Answer{cycles(t + uint64_t{1}), outcome};
  }

  // 7. Read hit.
  if (outcome == Outcome::Hit) {
    return Answer{cycles(t + uint64_t{1}), outcome};
  }

  // 8. Read miss.
  if (f == uint64_t{0}) {
    ++dram_reads_;
    f = std::max<uint64_t>(part.fill, transfer(channel_of(p), t, uint64_t{1}, addr));
    part.fill = f + uint64_t{1};
    line.fill[s] = f;
    line.pending_until[s] = f;
    line.written_mask[s] = 0u;
    line.slot[s] = static_cast<uint16_t>(mshr_id);
    part.cursor = (mshr_id + 1u == cfg_.mshrs) ? 0u : (mshr_id + 1u);
    part.mshr[mshr_id] = Mshr{};
  }

  // 9. Every read miss or merge.
  Mshr& m = part.mshr[line.slot[s]];
  ++m.readers;
  m.release = part.drain.reserve(std::max<uint64_t>(f, m.release) + uint64_t{1}, t);
  return Answer{cycles(m.release + uint64_t{1}), outcome};
}

}  // namespace andante::sm120::memory
