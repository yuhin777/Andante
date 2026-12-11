#ifndef ANDANTE_SM120_RUNTIME_MEMORY_L2_HPP
#define ANDANTE_SM120_RUNTIME_MEMORY_L2_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace andante::sm120::memory {

enum class L2Hash : uint8_t {
  Linear = 0,
  Xor7 = 1,
};

enum class Outcome : uint8_t {
  Hit = 0,
  Merge = 1,
  Miss = 2,
  Retry = 3,
};

struct Answer {
  uint64_t ready = 0;
  Outcome outcome = Outcome::Hit;
};

struct L2Config {
  uint64_t core_mhz = 2895;
  uint64_t l2_mhz = 2317;
  uint64_t partitions = 128;
  uint64_t sets = 256;
  uint64_t ways = 24;
  uint64_t mshrs = 192;
  uint64_t merge_limit = 96;
  uint64_t lookup_queue = 64;
  L2Hash hash = L2Hash::Xor7;
  uint64_t dram_channels = 16;
  uint64_t rop_cycles = 260;
  uint64_t dram_latency_q16 = 0;
  uint64_t dram_service_q16 = 0;
  uint64_t writeback_entries = 64;
  uint64_t dram_banks = 16;
  uint64_t dram_row_bytes = 2048;
  uint64_t dram_row_miss_q16 = 0;
  uint64_t dram_row_window = 0;
};

class L2Cache {
 public:
  static bool validate_config(const L2Config& cfg, std::string& err);

  explicit L2Cache(const L2Config& cfg);

  const L2Config& config() const { return cfg_; }
  uint64_t dram_reads() const { return dram_reads_; }
  uint64_t dram_writes() const { return dram_writes_; }

  static uint32_t xor7_partition(uint64_t addr);
  static uint32_t xor7_set(uint64_t addr);

  uint32_t partition_of(uint64_t addr) const;
  uint32_t set_of(uint64_t addr) const;

  static constexpr uint32_t kFullSectorMask = uint32_t{0xffffffff};

  // Accesses one 32-byte aligned sector at core cycle `cycle`.
  // `write_mask` is ignored when `write` is false.
  Answer access(uint64_t cycle,
                uint64_t addr,
                bool write,
                uint32_t write_mask = kFullSectorMask);

 private:
  struct LineFills {
    uint64_t fill[4]{};
  };

  struct LineSlots {
    uint16_t slot[4]{};
  };

  struct LineCold {
    uint64_t pending_until[4]{};
    uint32_t written_mask[4]{};

    uint64_t unlocked(const LineFills& l) const;
  };

  struct Calendar {
    struct Word {
      uint64_t epoch = 0;
      uint64_t bits = 0;
    };
    static constexpr std::size_t kInlineWords = 64;
    Word inline_words[kInlineWords]{};
    std::vector<Word> heap_words;

    Calendar() = default;
    uint64_t reserve(uint64_t start, uint64_t now);
  };

  struct MshrEntry {
    uint64_t release = 0;
    uint64_t readers = 0;
  };

  struct PartitionState {
    uint64_t lookup = 0;
    uint64_t fill = 0;
    Calendar drain;
    std::vector<MshrEntry> mshrs;
    std::vector<uint64_t> mshr_chunk_min;
    std::vector<uint64_t> wb_completions;
    uint64_t mshr_all_busy_until = 0;
    uint32_t cursor = 0;

    explicit PartitionState(uint32_t num_mshrs = 0);
  };

  struct ChannelState {
    uint64_t tail = 0;
    std::vector<uint64_t> ar_banks;
    std::vector<uint64_t> ar_rows;
    std::vector<uint64_t> ar_keys;
    std::vector<uint64_t> ar_done_q;
    std::size_t ar_head = 0;
    std::size_t ar_tail = 0;
  };

  uint64_t ticks(uint64_t cycles) const;
  uint64_t cycles(uint64_t tick) const;
  uint64_t cycles_cached(uint64_t tick);
  uint32_t channel_of(uint32_t partition) const;
  ChannelState& channel_state(uint32_t ch);
  uint64_t& open_row_ref(uint32_t ch, uint64_t bank);
  uint64_t transfer(uint32_t ch, uint64_t lookup_tick, uint64_t sectors, uint64_t addr);
  Answer make_retry(uint64_t now, uint64_t tick) const;

  static constexpr std::size_t kCycleCacheSize = 1024;

  L2Config cfg_;
  uint64_t ticks_fast_limit_ = 0;
  uint64_t cycles_fast_limit_ = 0;
  uint64_t xfer_to_q16_limit_ = 0;
  uint64_t xfer_from_q16_limit_ = 0;
  uint64_t floor_fast_limit_ = 0;
  uint32_t part_bits_ = 0;
  uint32_t row_bytes_shift_ = 0;
  bool dram_banks_is_pow2_ = false;
  uint32_t dram_banks_shift_ = 0;
  uint64_t dram_banks_mask_ = 0;
  std::vector<uint32_t> set_counts_;
  std::vector<uint64_t> set_tags_;
  std::vector<LineFills> set_fills_;
  std::vector<LineSlots> set_slots_;
  std::vector<uint8_t> set_dirty_;
  std::vector<LineCold> set_lines_cold_;
  uint64_t last_arrival_cycle_ = std::numeric_limits<uint64_t>::max();
  uint64_t last_arrival_tick_ = 0;
  std::array<uint64_t, kCycleCacheSize> cycle_cache_in_{};
  std::array<uint64_t, kCycleCacheSize> cycle_cache_out_{};
  uint64_t last_xfer_tick_ = std::numeric_limits<uint64_t>::max();
  uint64_t last_xfer_arrival_q_ = 0;
  std::vector<PartitionState> parts_;
  bool use_flat_channels_ = true;
  std::vector<ChannelState> flat_channels_;
  std::unordered_map<uint32_t, ChannelState> sparse_channels_;
  bool use_flat_banks_ = true;
  std::vector<uint64_t> flat_open_rows_;
  std::unordered_map<uint64_t, uint64_t> sparse_open_rows_;
  std::vector<uint64_t> scratch_busy_ticks_;
  uint64_t dram_reads_ = 0;
  uint64_t dram_writes_ = 0;
};

}  // namespace andante::sm120::memory

#endif  // ANDANTE_SM120_RUNTIME_MEMORY_L2_HPP
