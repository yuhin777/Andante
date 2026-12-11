#ifndef ANDANTE_SM120_RUNTIME_MEMORY_L2_HPP
#define ANDANTE_SM120_RUNTIME_MEMORY_L2_HPP

#include <cstdint>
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
  struct Line {
    uint64_t fill[4]{};
    uint64_t pending_until[4]{};
    uint32_t written_mask[4]{};
    uint16_t slot[4]{};
    uint8_t dirty = 0;

    uint64_t unlocked() const;
  };

  struct Set {
    std::vector<uint64_t> tags;
    std::vector<Line> lines;
    uint32_t count = 0;

    explicit Set(uint32_t ways = 0);
    void promote(uint32_t pos, uint64_t tag_with_way);
  };

  struct Mshr {
    uint64_t release = 0;
    uint64_t readers = 0;
  };

  struct Calendar {
    struct Word {
      uint64_t epoch = 0;
      uint64_t bits = 0;
    };
    std::vector<Word> words;

    Calendar();
    uint64_t reserve(uint64_t start, uint64_t now);
  };

  struct PartitionState {
    uint64_t lookup = 0;
    uint64_t fill = 0;
    Calendar drain;
    std::vector<Mshr> mshr;
    std::vector<uint64_t> wb_completions;
    uint32_t cursor = 0;

    explicit PartitionState(uint32_t num_mshrs = 0);
  };

  struct ActiveRow {
    uint64_t bank = 0;
    uint64_t row = 0;
    uint64_t done_q = 0;
  };

  struct ChannelState {
    uint64_t tail = 0;
    std::vector<ActiveRow> active_rows;
  };

  uint64_t ticks(uint64_t cycles) const;
  uint64_t cycles(uint64_t tick) const;
  uint32_t channel_of(uint32_t partition) const;
  ChannelState& channel_state(uint32_t ch);
  uint64_t& open_row_ref(uint32_t ch, uint64_t bank);
  uint64_t transfer(uint32_t ch, uint64_t lookup_tick, uint64_t sectors, uint64_t addr);
  Answer make_retry(uint64_t now, uint64_t tick) const;

  L2Config cfg_;
  uint32_t part_bits_ = 0;
  std::vector<Set> sets_;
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
