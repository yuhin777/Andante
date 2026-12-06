// Memory-side scoring, Top-K selection, and zero-perturbation tracer for the RTX 5090 model.
#include "b_endpoint.hpp"
#include "mailbox.h"
#include "b_rank.hpp"
#include "gpu-sim.h"
#include "shader.h"
#include "mem_fetch.h"
#include "../cuda-sim/memory.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace andante_b {
namespace {

constexpr unsigned key_port = 144;
constexpr unsigned link_port = 64;
constexpr unsigned rank_port = 32;
constexpr unsigned key_bank_bytes = 32 * 144;
constexpr unsigned vectors_per_bank = 32;
constexpr unsigned sector = 32;
constexpr unsigned score_fifo_depth = 32;
constexpr unsigned dot_pipe_lat = 6;
constexpr uint64_t timeline_window = 250;

static_assert(sizeof(andante_b_command) == 80, "Unexpected v1 descriptor packing");
static_assert(sizeof(andante_b_command_v2) == 96, "Unexpected v2 descriptor packing");
static_assert(sizeof(andante_b_tuple) == 8, "Unexpected tuple packing");

void require(bool test, const char *message) {
  if (!test) {
    std::fprintf(stderr, "Andante B endpoint error: %s\n", message);
    std::abort();
  }
}

unsigned ceil_div(unsigned value, unsigned divisor) {
  return value / divisor + (value % divisor != 0);
}

unsigned env_u32(const char *name, unsigned fallback) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  unsigned long val = std::strtoul(raw, &end, 0);
  require(end != raw && *end == '\0', name);
  return static_cast<unsigned>(val);
}

uint64_t env_u64(const char *name, uint64_t fallback) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  unsigned long long val = std::strtoull(raw, &end, 0);
  require(end != raw && *end == '\0', name);
  return static_cast<uint64_t>(val);
}

void mkdir_p(const std::string &dir) {
  if (dir.empty()) return;
  std::string cur;
  for (std::size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) {
      if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
        std::fprintf(stderr, "Andante B trace mkdir failed: %s\n", cur.c_str());
      }
    }
  }
  if (::mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
    std::fprintf(stderr, "Andante B trace mkdir failed: %s\n", dir.c_str());
  }
}

struct HwConfig {
  unsigned fp4_lanes = 16;
  unsigned fp8_lanes = 8;
  unsigned q_port = 1152;
  unsigned q_fanout = 1, rank_bytes = 96 * 1024;
  unsigned key_banks = 2;
  unsigned index_kib = 64;
  unsigned index_bytes = 64 * 1024;
  unsigned key_sram_bytes = 2 * key_bank_bytes;
  unsigned q_sram_bytes = 64 * 1024 - 2 * key_bank_bytes;
  unsigned max_credits = 32;
  unsigned reserved_ctrl_credits = 0;
  unsigned key_credit_limit = 32;
  unsigned stripe_return = 0;
  unsigned prefix_share = 0;
  unsigned cmd_fifo_depth = 16;
  unsigned score_lookahead = 0;
  unsigned num_out_slots = 2;
  std::string trace_dir;
  bool trace_enabled = false;
  uint64_t out_begin = 0;
  uint64_t out_end = 0;
  uint64_t out_group_bytes = 0;
  uint64_t out_row_bytes = 0;
};

struct Transfer {
  uint64_t begin = 0, end = 0, cursor = 0;
  uint64_t span_bytes = 0, stride_bytes = 0;
  unsigned spans_left = 0;
  unsigned outstanding = 0;
  unsigned sectors_issued = 0;
  bool write = false;

  void start(uint64_t address, uint64_t bytes, bool store = false) {
    require(done(), "overwriting an active DMA");
    begin = address;
    end = address + bytes;
    require(end >= begin, "address range overflow");
    cursor = bytes ? (address & ~uint64_t(sector - 1)) : end;
    span_bytes = 0;
    stride_bytes = 0;
    spans_left = 0;
    sectors_issued = 0;
    write = store;
  }

  void start_strided(uint64_t address, uint64_t bytes_per_span,
                     uint64_t stride, unsigned num_spans, bool store = false) {
    require(done(), "overwriting an active DMA");
    if (num_spans == 0 || bytes_per_span == 0) {
      start(address, 0, store);
      return;
    }
    if (num_spans == 1 || stride == bytes_per_span) {
      start(address, bytes_per_span * uint64_t(num_spans), store);
      return;
    }
    begin = address;
    end = address + bytes_per_span;
    require(end >= begin, "address range overflow");
    cursor = address & ~uint64_t(sector - 1);
    span_bytes = bytes_per_span;
    stride_bytes = stride;
    spans_left = num_spans - 1;
    sectors_issued = 0;
    write = store;
  }

  void advance_span_if_needed() {
    while (cursor >= end && spans_left > 0) {
      begin += stride_bytes;
      end = begin + span_bytes;
      require(end >= begin, "address range overflow");
      cursor = begin & ~uint64_t(sector - 1);
      --spans_left;
    }
  }

  bool has_pending_issue() const {
    return cursor < end || spans_left > 0;
  }

  bool done() const {
    return cursor >= end && spans_left == 0 && outstanding == 0;
  }
};

enum Stage { descriptor, admission, load_q, scanning, publish, notify, retired };

struct PipeTuple {
  float score = 0.0f;
  uint32_t id = 0;
  uint64_t ready_cycle = 0;
};

struct PendingCmd {
  uint64_t desc_addr = 0;
  uint64_t submit_cycle = 0;
  uint64_t stream = 0;
  unsigned desc_bytes = sizeof(andante_b_command_v2);
};

struct TraceEvent {
  unsigned domain = 0;
  unsigned slot = 0;
  unsigned pair = 0;
  unsigned tag = 0;
  unsigned group_id = 0;
  unsigned row_id = 0;
  unsigned mode = 0;
  unsigned candidates = 0;
  unsigned valid_count = 0;
  uint64_t completion_addr = 0;
  uint64_t submit_cycle = 0;
  uint64_t desc_done_cycle = 0;
  uint64_t admit_cycle = 0;
  uint64_t first_dot_cycle = 0;
  uint64_t last_dot_cycle = 0;
  uint64_t topk_done_cycle = 0;
  uint64_t id_publish_cycle = 0;
  uint64_t first_dep_gather_cycle = 0;
  uint64_t final_writeback_cycle = 0;
  uint64_t slot_release_cycle = 0;
};

struct Row {
  unsigned slot = 0;
  unsigned desc_bytes = sizeof(andante_b_command_v2);
  Stage stage = descriptor;
  andante_b_command_v2 cmd{};
  uint64_t desc_addr = 0;
  uint64_t stream = 0;
  std::size_t event_idx = 0;
  Transfer dma, aux;
  std::unique_ptr<rank_row> rank;
  std::vector<unsigned char> queries;
  std::vector<float> weights, dots, scores;
  std::vector<uint32_t> winners;
  std::vector<andante_b_tuple> out_tuples;
  std::deque<PipeTuple> score_pipe;
  std::deque<PipeTuple> score_fifo;

  unsigned tag = 0, group_id = 0, row_id = 0;
  unsigned width = 0, tile = 0;
  unsigned q_size = 0, work_rank_size = 0, out_rank_size = 0;
  unsigned shard_index = 0;
  std::array<uint32_t, 32> shard_counts{};
  unsigned candidate = 0, element = 0;
  unsigned lookahead = 0;
  unsigned tile_emitted = 0, sorted = 0, retained = 0;
  unsigned rank_left = 0, sort_count = 0, fifo_pop_left = 0, reorder_left = 0, link_left = 0;
  uint32_t valid_count = 0;

  bool q_held = false, work_rank_held = false;
  bool out_slot_locked = false, out_rank_held_uncounted = false;
  bool sorting_run = false, merging = false, merge_pending = false;
  bool selected = false, copying_ids = false;
  float maximum = -std::numeric_limits<float>::infinity();
  uint64_t admitted_cycle = 0;

  Row(unsigned s, const PendingCmd &req, std::size_t ev_idx)
      : slot(s),
        desc_bytes(req.desc_bytes),
        desc_addr(req.desc_addr),
        stream(req.stream),
        event_idx(ev_idx) {
    dma.start(req.desc_addr, req.desc_bytes, false);
  }

  unsigned pair() const { return (slot % 4) / 2; }
  bool has_forced_id() const { return cmd.forced_id >= 0; }
  uint64_t total_vectors() const { return uint64_t(cmd.candidates) * cmd.group; }
  uint64_t key_index() const {
    return uint64_t(candidate) * cmd.group + (cmd.family == ANDANTE_B_M3 ? element : 0);
  }
  bool wants_scan() const {
    return stage == scanning && cmd.mode != ANDANTE_B_MODE_SELECT_MERGE &&
           candidate < cmd.candidates;
  }
  bool backpressured() const {
    return (score_pipe.size() + score_fifo.size() >= score_fifo_depth + lookahead) ||
           (tile_emitted >= tile);
  }
  bool scan_ready() const {
    return wants_scan() && !backpressured();
  }
  bool tile_input_done() const {
    return (tile_emitted == tile || candidate == cmd.candidates) && score_pipe.empty();
  }
};

struct KeyBank {
  uint64_t address = 0;
  uint64_t stream = 0;
  unsigned bytes = 0;
  Transfer dma;
  std::array<unsigned char, key_bank_bytes> data{};
  bool loaded = false;
  unsigned forwarded_bytes = 0;
  // Per-record reader mask for measuring reuse across different row slots.
  std::array<uint8_t, vectors_per_bank> readers{};
};

struct OutputSlot {
  bool busy = false;
  bool published = false;
  uint32_t generation = 0;
  uint32_t readers_left = 0;
  unsigned out_bytes = 0;
  std::size_t event_idx = std::numeric_limits<std::size_t>::max();
};

struct Domain {
  unsigned domain_id = 0;
  unsigned base = 0, span = 4, cursor = 0, victim = 0, outstanding = 0;
  unsigned q_used = 0;
  unsigned rank_used[2]{}, rank_turn[2]{};
  std::vector<KeyBank> banks;
  std::array<std::array<OutputSlot, 4>, 2> out_slots{};
  std::vector<std::unique_ptr<Row>> rows;

  uint64_t cycles = 0, dot_count = 0, scan_cycles = 0, rank_cycles[2]{};
  uint64_t q_read = 0, key_read = 0, link_bytes = 0, rd = 0, wr = 0;
  uint64_t scan_wait = 0, residency_wait = 0, overlap = 0, rank_traffic[2]{};
  uint64_t scanner_wait_key = 0, rank_backpressure = 0, slot_release_wait = 0;
  uint64_t credit_wait = 0, icnt_full_wait = 0;
  uint64_t command_retries = 0, key_fills = 0, key_fill_bytes = 0;
  uint64_t key_absent = 0, key_inflight = 0, partial_issue = 0;
  uint64_t candidate_scores = 0, reused_records = 0;
  unsigned fifo_high = 0;
  unsigned q_high = 0, rank_high[2]{}, inflight_high = 0;

  void reset_batch_counters(unsigned key_sram_bytes) {
    cursor = 0;
    victim = 0;
    q_used = key_sram_bytes;
    rank_used[0] = rank_used[1] = 0;
    rank_turn[0] = rank_turn[1] = 0;
    for (auto &b : banks) b = KeyBank{};
    for (auto &p : out_slots)
      for (auto &s : p) s = OutputSlot{};
    cycles = dot_count = scan_cycles = 0;
    rank_cycles[0] = rank_cycles[1] = 0;
    q_read = key_read = link_bytes = rd = wr = 0;
    scan_wait = residency_wait = overlap = 0;
    rank_traffic[0] = rank_traffic[1] = 0;
    scanner_wait_key = rank_backpressure = slot_release_wait = 0;
    credit_wait = icnt_full_wait = 0;
    command_retries = key_fills = key_fill_bytes = 0;
    key_absent = key_inflight = partial_issue = 0;
    candidate_scores = reused_records = fifo_high = 0;
    q_high = key_sram_bytes;
    rank_high[0] = rank_high[1] = 0;
    inflight_high = 0;
  }
};

struct Receipt {
  Transfer *transfer = nullptr;
  Domain *domain = nullptr;
};

struct StagedMmioWrite {
  unsigned lane = 0;
  unsigned size = 0;
  uint64_t value = 0;
};

struct MmioKey {
  unsigned sid = 0;
  unsigned wid = 0;
  uint64_t addr = 0;
  bool operator<(const MmioKey &o) const {
    return std::tie(sid, wid, addr) < std::tie(o.sid, o.wid, o.addr);
  }
};

struct alignas(64) SmMmaSlot {
  uint64_t cycle = std::numeric_limits<uint64_t>::max();
  unsigned count = 0;
};

struct TimelineBucket {
  uint64_t window_idx = 0;
  std::set<unsigned> index_groups;
  std::set<unsigned> rank_groups;
  uint64_t sm_bf16_mma_count = 0;
  uint64_t endpoint_dot_count = 0;
  uint64_t endpoint_dma_sectors = 0;
};

struct Engine {
  bool initialized = false;
  HwConfig cfg;
  unsigned num_slots = 0;

  kernel_info_t *producer = nullptr;
  bool legacy_batch_live = false;
  bool ring_used = false;
  bool releasing = false;
  bool progress = false;
  unsigned kernel_uid = 0;
  uint64_t stream = 0, start = 0;
  uint64_t last_seen_cycle = 0;

  std::vector<Domain> domains;
  std::vector<std::deque<PendingCmd>> slot_fifos;
  std::map<mem_fetch *, Receipt> receipts;

  std::mutex mmio_mutex;
  std::map<MmioKey, std::deque<StagedMmioWrite>> staged_mmio;

  // Per-cycle activity staged during andante_b::cycle and finalized in finish_core_cycle.
  uint64_t cycle_stamp = std::numeric_limits<uint64_t>::max();
  uint64_t cycle_dots = 0;
  uint64_t cycle_dma_sectors = 0;
  bool cycle_endpoint_active = false;
  std::vector<unsigned> cycle_index_groups;
  std::vector<unsigned> cycle_rank_groups;

  std::array<SmMmaSlot, 1024> sm_mma_trace{};
  uint64_t first_completion_reply = std::numeric_limits<uint64_t>::max();
  uint64_t dot_mma_before_first_reply = 0;
  uint64_t concurrent_dot_and_bf16_mma_cycles = 0;
  uint64_t concurrent_endpoint_and_bf16_mma_cycles = 0;

  std::vector<TraceEvent> events;
  std::unordered_map<uint64_t, std::size_t> output_rows;
  std::unordered_map<uint64_t, std::vector<std::size_t>> completion_sector_map;
  std::vector<TimelineBucket> timeline;

  ~Engine() {
    if (initialized && cfg.trace_enabled) {
      flush_trace(nullptr);
    }
  }
};

Engine state;

void ensure_initialized(gpgpu_sim *gpu) {
  if (state.initialized) return;
  const auto *shader_cfg = gpu->getShaderCoreConfig();
  require(shader_cfg->n_simt_cores_per_cluster == 1, "one SM per cluster required");
  state.num_slots = shader_cfg->num_shader();
  require(state.num_slots > 0 && state.num_slots <= state.sm_mma_trace.size(), "invalid SM count");

  HwConfig &c = state.cfg;
  c.fp4_lanes = env_u32("ANDANTE_HW_FP4_LANES", 16);
  require(c.fp4_lanes >= 2 && (c.fp4_lanes % 2) == 0, "ANDANTE_HW_FP4_LANES must be even >= 2");
  c.fp8_lanes = c.fp4_lanes / 2;
  c.q_fanout = env_u32("ANDANTE_HW_Q_FANOUT", 1);
  require(c.q_fanout == 1 || c.q_fanout == 2, "Q fanout must be one or two");
  const unsigned rank_kib = env_u32("ANDANTE_HW_RANK_KIB", 96);
  require(rank_kib == 64 || rank_kib == 96, "rank capacity must be 64 or 96 KiB");
  c.rank_bytes = rank_kib * 1024;
  require(c.q_fanout == 1 || c.fp4_lanes <= 64, "paired reduction requires at least two edges");
  c.q_port = (c.fp4_lanes / c.q_fanout) * 72;

  c.key_banks = env_u32("ANDANTE_HW_KEY_BANKS", 2);
  require(c.key_banks >= 1 && c.key_banks <= 32, "ANDANTE_HW_KEY_BANKS out of range 1..32");

  c.index_kib = env_u32("ANDANTE_HW_INDEX_KIB", 64);
  c.index_bytes = c.index_kib * 1024;
  c.key_sram_bytes = c.key_banks * key_bank_bytes;
  require(c.key_sram_bytes <= c.index_bytes, "Key banks exceed total Index SRAM capacity");
  c.q_sram_bytes = c.index_bytes - c.key_sram_bytes;

  c.max_credits = env_u32("ANDANTE_HW_CREDITS", 32);
  require(c.max_credits >= 1, "ANDANTE_HW_CREDITS must be >= 1");
  c.reserved_ctrl_credits = (c.max_credits >= 64) ? 8u : 0u;
  c.key_credit_limit = c.max_credits - c.reserved_ctrl_credits;

  c.stripe_return = env_u32("ANDANTE_HW_STRIPE_RETURN", 0) ? 1u : 0u;
  c.prefix_share = env_u32("ANDANTE_HW_PREFIX_SHARE", 0) ? 1u : 0u;
  c.cmd_fifo_depth = env_u32("ANDANTE_HW_CMD_FIFO_DEPTH", 16);
  require(c.cmd_fifo_depth >= 1, "ANDANTE_HW_CMD_FIFO_DEPTH must be >= 1");
  c.score_lookahead = env_u32("ANDANTE_HW_SCORE_LOOKAHEAD", 0);
  require(c.score_lookahead <= 512 && c.score_lookahead % 32 == 0,
          "score lookahead must be a multiple of 32 in 0..512");
  c.num_out_slots = env_u32("ANDANTE_HW_OUT_SLOTS", 2);
  require(c.num_out_slots >= 2 && c.num_out_slots <= 4, "ANDANTE_HW_OUT_SLOTS must be in 2..4");

  require(rank_kib != 64 || c.num_out_slots == 2, "compact rank requires two output tags");

  const char *tdir = std::getenv("ANDANTE_TRACE_DIR");
  if (tdir && *tdir) {
    c.trace_dir = tdir;
    c.trace_enabled = true;
  }
  c.out_begin = env_u64("ANDANTE_OUT_BEGIN", 0);
  c.out_end = env_u64("ANDANTE_OUT_END", 0);
  c.out_group_bytes = env_u64("ANDANTE_OUT_GROUP_BYTES", 0);
  c.out_row_bytes = env_u64("ANDANTE_OUT_ROW_BYTES", 0);

  const unsigned num_domains = ceil_div(state.num_slots, 4);
  state.domains.resize(num_domains);
  for (unsigned idx = 0; idx < num_domains; ++idx) {
    Domain &d = state.domains[idx];
    d.domain_id = idx;
    d.base = idx * 4;
    d.span = std::min(4u, state.num_slots - d.base);
    d.banks.resize(c.key_banks);
    d.rows.resize(d.span);
    d.q_used = c.key_sram_bytes;
    d.q_high = c.key_sram_bytes;
  }
  state.slot_fifos.resize(state.num_slots);
  state.initialized = true;
}

unsigned peek_desc_bytes(memory_space *mem, uint64_t desc_addr) {
  uint32_t ver = 0;
  mem->read(desc_addr, sizeof(ver), &ver);
  return (ver == ANDANTE_B_ABI_V2) ? sizeof(andante_b_command_v2)
                                   : sizeof(andante_b_command);
}

void enqueue_slot_command(gpgpu_sim *gpu, unsigned slot, uint64_t desc_addr,
                          uint64_t submit_cycle, uint64_t stream) {
  require(slot < state.num_slots, "MMIO ring doorbell slot out of range");
  if (!desc_addr) return;
  auto &fifo = state.slot_fifos[slot];
  require(fifo.size() < state.cfg.cmd_fifo_depth, "slot hardware command FIFO overflow");
  unsigned desc_bytes = peek_desc_bytes(gpu->get_global_memory(), desc_addr);
  fifo.push_back(PendingCmd{desc_addr, submit_cycle, stream, desc_bytes});
  auto &domain = state.domains[slot / 4];
  domain.fifo_high = std::max(domain.fifo_high, static_cast<unsigned>(fifo.size()));
  state.progress = true;
}

void release_output_slot(unsigned domain, unsigned pair, unsigned tag,
                         uint32_t gen, uint64_t now) {
  require(domain < state.domains.size() && pair < 2 && tag < state.cfg.num_out_slots,
          "MMIO release address out of range");
  Domain &d = state.domains[domain];
  OutputSlot &os = d.out_slots[pair][tag];
  require(os.busy && os.published && os.generation == gen && os.readers_left > 0,
          "invalid output slot release write (not busy, generation mismatch, or zero readers)");
  --os.readers_left;
  state.progress = true;
  if (os.readers_left == 0) {
    d.rank_used[pair] -= os.out_bytes;
    state.events.at(os.event_idx).slot_release_cycle = now;
    os = OutputSlot{};
  }
}

void record_group_writeback(unsigned group_id, int row_id, uint64_t now) {
  for (auto &ev : state.events) {
    if (ev.id_publish_cycle == 0 || ev.group_id != group_id) continue;
    if (row_id >= 0 && ev.row_id != static_cast<unsigned>(row_id)) continue;
    ev.final_writeback_cycle = std::max(ev.final_writeback_cycle, now);
  }
}

void handle_trace_mmio(uint64_t addr, unsigned size, uint64_t value, uint64_t now) {
  if (addr == ANDANTE_B_TRACE_OUT_BEGIN && size == 8) {
    state.cfg.out_begin = value;
    state.output_rows.clear();
  } else if (addr == ANDANTE_B_TRACE_OUT_END && size == 8) {
    state.cfg.out_end = value;
  } else if (addr == ANDANTE_B_TRACE_GROUP_BYTES && (size == 4 || size == 8)) {
    state.cfg.out_group_bytes = value;
  } else if (addr == ANDANTE_B_TRACE_ROW_BYTES && (size == 4 || size == 8)) {
    state.cfg.out_row_bytes = value;
  } else if (addr >= ANDANTE_B_TRACE_BASE + UINT64_C(0x1000) &&
             addr < ANDANTE_B_TRACE_BASE + UINT64_C(0x8000) && size == 4) {
    unsigned group_id = static_cast<unsigned>((addr - (ANDANTE_B_TRACE_BASE + UINT64_C(0x1000))) / 4);
    record_group_writeback(group_id, -1, now);
  } else if (addr >= ANDANTE_B_TRACE_BASE + UINT64_C(0x8000) &&
             addr < ANDANTE_B_MMIO_END && size == 4) {
    uint64_t rel = addr - (ANDANTE_B_TRACE_BASE + UINT64_C(0x8000));
    unsigned group_id = static_cast<unsigned>(rel / 64);
    unsigned row_in_group = static_cast<unsigned>((rel % 64) / 4);
    record_group_writeback(group_id, static_cast<int>(row_in_group), now);
  }
}

void decode(Row &r, memory_space *mem, uint64_t now) {
  if (r.desc_bytes == sizeof(andante_b_command)) {
    andante_b_command c1{};
    mem->read(r.desc_addr, sizeof(c1), &c1);
    require(c1.version == ANDANTE_B_ABI_VERSION, "expected ABI v1 descriptor");
    r.cmd.version = c1.version;
    r.cmd.family = c1.family;
    r.cmd.candidates = c1.candidates;
    r.cmd.heads = c1.heads;
    r.cmd.k = c1.k;
    r.cmd.group = c1.group;
    r.cmd.forced_id = (c1.forced_id == UINT32_MAX) ? -1 : static_cast<int32_t>(c1.forced_id);
    r.cmd.generation = c1.generation;
    r.cmd.q = c1.q;
    r.cmd.keys = c1.keys;
    r.cmd.weights = c1.weights;
    r.cmd.ids = c1.ids;
    r.cmd.completion = c1.completion;
    r.cmd.scores = c1.scores;
    r.cmd.mode = ANDANTE_B_MODE_SCORE_SELECT;
    r.cmd.base_id = 0;
    r.cmd.expected_readers = 0;
    r.cmd.slot_tag = ANDANTE_B_SLOT_TAG(0, r.slot & 0xFFu, r.slot % 2);
  } else {
    mem->read(r.desc_addr, sizeof(r.cmd), &r.cmd);
    require(r.cmd.version == ANDANTE_B_ABI_V2, "expected ABI v2 descriptor");
  }

  const auto &c = r.cmd;
  require(c.family <= ANDANTE_B_DSA, "descriptor family out of range");
  require(c.mode <= ANDANTE_B_MODE_SELECT_MERGE, "descriptor mode out of range");
  const bool m3 = (c.family == ANDANTE_B_M3);
  require(c.k > 0 && c.k <= 2048 && c.completion != 0, "missing completion or invalid K");
  require(m3 || c.forced_id < 0, "forced ID outside block-max mode");

  if (state.cfg.rank_bytes == 64 * 1024 || state.cfg.q_fanout == 2) {
    // One scoring slot per pair leaves a separate two-bank staging path.
    require(c.version == ANDANTE_B_ABI_V2 && c.family == ANDANTE_B_CSA &&
                c.mode == ANDANTE_B_MODE_SCORE_SELECT && c.k <= 512 && !(r.slot % 2),
            "compact or paired mode requires even-slot v2 CSA selection with K <= 512");
  }

  r.tile = m3 ? 32u : 512u;
  r.width = m3 ? 72u : (c.family == ANDANTE_B_CSA ? 68u : 132u);
  r.tag = c.slot_tag & 0xFFu;
  require(r.tag < state.cfg.num_out_slots, "output tag out of range");
  require(c.mode == ANDANTE_B_MODE_SELECT_MERGE ||
              uint64_t(c.base_id) + c.candidates <= UINT32_MAX,
          "candidate ID collides with padding");
  require(c.completion % 8 == 0, "unaligned completion");
  r.group_id = (c.slot_tag >> 16) & 0xFFFFu;
  r.row_id = (c.version == ANDANTE_B_ABI_V2) ? ((c.slot_tag >> 8) & 0xFFu) : r.slot;

  if (c.mode == ANDANTE_B_MODE_SELECT_MERGE) {
    require(c.version == ANDANTE_B_ABI_V2, "SELECT_MERGE requires ABI v2");
    require(c.candidates >= 1 && c.candidates <= 16, "SELECT_MERGE shards must be 1..16");
    require(c.group >= c.k, "SELECT_MERGE group stride must be >= k");
    require(c.keys != 0 && c.ids != 0, "SELECT_MERGE missing keys or ids buffer");
    require(c.scores == 0, "SELECT_MERGE does not support diagnostic scores");
    r.q_size = 0;
    r.work_rank_size = 2 * r.tile * 8 + 3 * c.k * 8 + c.candidates * 8;
    r.out_rank_size = 8 * c.k;
  } else {
    require(c.heads > 0 && c.heads <= 64 && c.group == (m3 ? 128u : 1u) &&
                (!m3 || c.heads == 1) && (c.family != ANDANTE_B_CSA || c.heads == 64),
            "illegal D128 head count or block shape");
    require(!c.candidates || (c.q && c.keys && (m3 || c.weights)),
            "missing q, keys, or weights");
    if (c.mode == ANDANTE_B_MODE_SCORE_SHARD) {
      require(c.version == ANDANTE_B_ABI_V2, "SCORE_SHARD requires ABI v2");
      require(c.ids != 0, "SCORE_SHARD missing output tuple buffer");
      require(c.forced_id < 0, "SCORE_SHARD does not accept forced_id");
    } else {
      require(c.ids != 0 || (c.candidates == 0 && c.forced_id < 0), "missing result buffer");
    }
    r.q_size = (c.candidates == 0) ? 0u : c.heads * (r.width + (m3 ? 0u : 4u));
    r.work_rank_size = (c.candidates == 0) ? 0u : (2 * r.tile * 8 + 2 * c.k * 8);
    r.out_rank_size = 8 * c.k;
  }

  if (c.family == ANDANTE_B_CSA && c.mode != ANDANTE_B_MODE_SELECT_MERGE && c.candidates) {
    r.lookahead = state.cfg.score_lookahead;
    // The extra run buffer occupies reserved pair SRAM through selection.
    if (r.lookahead) r.work_rank_size += 16 * 1024;
  }
  require(r.q_size <= state.cfg.q_sram_bytes, "row cannot fit the configured Q SRAM");
  TraceEvent &ev = state.events[r.event_idx];
  ev.tag = r.tag;
  ev.group_id = r.group_id;
  ev.row_id = r.row_id;
  ev.mode = c.mode;
  ev.candidates = c.candidates;
  ev.completion_addr = c.completion;
  ev.desc_done_cycle = now;

  r.stage = admission;
}

void admit(Row &r, Domain &d, uint64_t now) {
  const unsigned pair = r.pair();
  if ((r.cmd.version == ANDANTE_B_ABI_V2 || r.cmd.expected_readers > 0) &&
      d.out_slots[pair][r.tag].busy) {
    ++d.slot_release_wait;
    return;
  }
  if (r.q_size + d.q_used > state.cfg.index_bytes ||
      r.work_rank_size + r.out_rank_size + d.rank_used[pair] > state.cfg.rank_bytes) {
    ++d.residency_wait;
    return;
  }

  d.q_used += r.q_size;
  r.q_held = (r.q_size > 0);
  d.rank_used[pair] += r.work_rank_size + r.out_rank_size;
  r.work_rank_held = (r.work_rank_size > 0);
  d.q_high = std::max(d.q_high, d.q_used);
  d.rank_high[pair] = std::max(d.rank_high[pair], d.rank_used[pair]);

  if (r.cmd.version == ANDANTE_B_ABI_V2) {
    d.out_slots[pair][r.tag] = OutputSlot{
        true, false, r.cmd.generation, r.cmd.expected_readers,
        r.out_rank_size, r.event_idx};
    r.out_slot_locked = true;
  } else {
    r.out_rank_held_uncounted = true;
  }

  r.admitted_cycle = now;
  state.events[r.event_idx].admit_cycle = now;

  const auto &c = r.cmd;
  const bool m3 = (c.family == ANDANTE_B_M3);
  const bool asc_ids = (m3 || c.family == ANDANTE_B_CSA) &&
                       (c.mode != ANDANTE_B_MODE_SCORE_SHARD);
  r.rank.reset(new rank_row(c.k, r.tile, c.family == ANDANTE_B_CSA, asc_ids));

  if (c.mode != ANDANTE_B_MODE_SELECT_MERGE && c.candidates == 0) {
    // Clean zero-candidate underfill: skip Q and Key DMAs, publish immediately.
    if (c.mode == ANDANTE_B_MODE_SCORE_SELECT) {
      if (r.has_forced_id()) r.winners.push_back(static_cast<uint32_t>(c.forced_id));
      r.valid_count = static_cast<uint32_t>(r.winners.size());
      if (r.slot % 2) r.link_left = 4 * static_cast<unsigned>(r.winners.size()) + 8;
    } else {
      r.out_tuples.assign(c.k, andante_b_tuple{-std::numeric_limits<float>::infinity(), UINT32_MAX});
      r.valid_count = 0;
      if (r.slot % 2) r.link_left = 8 * c.k + 8;
    }
    r.selected = true;
    state.events[r.event_idx].topk_done_cycle = now;
    r.stage = scanning;
    return;
  }

  if (c.mode == ANDANTE_B_MODE_SELECT_MERGE) {
    // Fetch one shard at a time into the reserved work SRAM. Consume the
    // shard before refilling it, even when stride and K happen to agree.
    r.dma.start(c.keys, uint64_t(c.k) * sizeof(andante_b_tuple));
    if (c.weights) {
      r.aux.start(c.weights, uint64_t(c.candidates) * 2 * sizeof(uint32_t), false);
    }
    if (r.slot % 2) r.link_left = c.k * 8;
    r.stage = load_q;
    return;
  }

  r.queries.resize(r.width * c.heads);
  r.weights.assign(c.heads, 1.0f);
  r.dots.resize(c.heads * state.cfg.q_fanout);
  r.dma.start(c.q, r.queries.size(), false);
  if (!m3) r.aux.start(c.weights, c.heads * sizeof(float), false);
  if (r.slot != d.base) r.link_left = r.q_size;
  r.stage = load_q;
}

void use_link(unsigned &remaining, unsigned &budget, Domain &d) {
  unsigned count = std::min(remaining, budget);
  remaining -= count;
  budget -= count;
  d.link_bytes += count;
  if (count) state.progress = true;
}

enum class IssueResult { Issued, Empty, NoCredit, IcntFull };

IssueResult try_issue(Transfer &t, Domain &d, unsigned credit_limit, unsigned sm,
                      uint64_t stream, gpgpu_sim *gpu, simt_core_cluster **clusters,
                      uint64_t now) {
  t.advance_span_if_needed();
  if (t.cursor >= t.end) return IssueResult::Empty;
  if (d.outstanding >= credit_limit) return IssueResult::NoCredit;
  simt_core_cluster *cluster = clusters[sm];
  if (cluster->icnt_injection_buffer_full(WRITE_PACKET_SIZE + sector, t.write))
    return IssueResult::IcntFull;

  mem_access_byte_mask_t bytes;
  for (uint64_t p = std::max(t.begin, t.cursor); p < std::min(t.end, t.cursor + sector); ++p)
    bytes.set(p % MAX_MEMORY_ACCESS_SIZE);
  mem_access_sector_mask_t sectors;
  sectors.set((t.cursor % MAX_MEMORY_ACCESS_SIZE) / sector);
  mem_access_t access(t.write ? GLOBAL_ACC_W : GLOBAL_ACC_R, t.cursor, sector, t.write,
                      active_mask_t(), bytes, sectors, gpu->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, nullptr, stream,
                                t.write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
                                0, sm, sm, gpu->getMemoryConfig(), now);
  state.receipts.emplace(mf, Receipt{&t, &d});
  ++t.outstanding;
  ++t.sectors_issued;
  ++d.outstanding;
  d.inflight_high = std::max(d.inflight_high, d.outstanding);
  (t.write ? d.wr : d.rd) += sector;
  t.cursor += sector;
  t.advance_span_if_needed();
  cluster->icnt_inject_request_packet(mf);
  state.progress = true;
  ++state.cycle_dma_sectors;
  return IssueResult::Issued;
}

void register_published_completion(uint64_t completion_addr, std::size_t event_idx) {
  const uint64_t sec = completion_addr & ~uint64_t(sector - 1);
  auto &vec = state.completion_sector_map[sec];
  for (auto &idx : vec) {
    if (state.events[idx].completion_addr == completion_addr) {
      idx = event_idx;
      return;
    }
  }
  vec.push_back(event_idx);
}

void advance(Row &r, Domain &d, memory_space *mem, unsigned &link, uint64_t now) {
  const auto &c = r.cmd;
  switch (r.stage) {
    case descriptor:
      if (r.dma.done()) decode(r, mem, now);
      break;
    case admission:
      admit(r, d, now);
      break;
    case load_q:
      if (r.dma.done() && r.aux.done()) {
        use_link(r.link_left, link, d);
        if (!r.link_left) {
          if (c.mode == ANDANTE_B_MODE_SELECT_MERGE) {
            if (!r.shard_index && c.weights)
              mem->read(c.weights, c.candidates * 8, r.shard_counts.data());
            const unsigned shard = r.shard_index;
            const unsigned count = c.weights ? r.shard_counts[2 * shard] : c.k;
            require(count <= c.k, "invalid shard count");
            if (count) {
              std::vector<andante_b_tuple> tuples(count);
              mem->read(c.keys + uint64_t(shard) * c.group * sizeof(andante_b_tuple),
                        count * sizeof(andante_b_tuple), tuples.data());
              for (const auto &tuple : tuples) r.rank->push(tuple.score, tuple.id);
            }
            if (++r.shard_index < c.candidates) {
              r.dma.start(c.keys + uint64_t(r.shard_index) * c.group * sizeof(andante_b_tuple),
                          uint64_t(c.k) * sizeof(andante_b_tuple));
              if (r.slot % 2) r.link_left = c.k * 8;
              break;
            }
            r.retained = r.rank->retained_count();
            r.merge_pending = true;
            r.stage = scanning;
          } else {
            if (c.candidates) {
              mem->read(c.q, r.queries.size(), r.queries.data());
              if (c.family != ANDANTE_B_M3)
                mem->read(c.weights, 4 * c.heads, r.weights.data());
            }
            r.stage = scanning;
          }
        }
      }
      break;
    case scanning:
      if (!r.selected) break;
      use_link(r.link_left, link, d);
      if (r.link_left) break;
      if (r.work_rank_held) {
        d.rank_used[r.pair()] -= r.work_rank_size;
        r.work_rank_held = false;
      }
      if (c.mode == ANDANTE_B_MODE_SCORE_SHARD) {
        r.dma.start(c.ids, uint64_t(r.out_tuples.size()) * sizeof(andante_b_tuple), true);
      } else {
        r.dma.start(c.ids, 4ull * r.winners.size(), true);
      }
      if (c.scores && !r.scores.empty()) {
        r.aux.start(c.scores, 4ull * r.scores.size(), true);
      }
      r.stage = publish;
      break;
    case publish:
      if (!r.dma.done() || !r.aux.done()) break;
      if (c.mode == ANDANTE_B_MODE_SCORE_SHARD) {
        if (!r.out_tuples.empty()) {
          mem->write(c.ids, r.out_tuples.size() * sizeof(andante_b_tuple),
                     r.out_tuples.data(), nullptr, nullptr);
        }
      } else {
        if (!r.winners.empty()) {
          mem->write(c.ids, r.winners.size() * sizeof(uint32_t),
                     r.winners.data(), nullptr, nullptr);
        }
      }
      if (!r.scores.empty()) {
        mem->write(c.scores, r.scores.size() * sizeof(float),
                   r.scores.data(), nullptr, nullptr);
      }
      r.dma.start(c.completion, 8, true);
      r.stage = notify;
      break;
    case notify:
      if (r.dma.done()) {
        uint32_t result[2] = {r.valid_count, c.generation};
        mem->write(c.completion, sizeof(result), result, nullptr, nullptr);
        if (r.q_held) {
          d.q_used -= r.q_size;
          r.q_held = false;
        }
        TraceEvent &ev = state.events[r.event_idx];
        ev.valid_count = r.valid_count;
        ev.id_publish_cycle = now;
        register_published_completion(c.completion, r.event_idx);
        if (state.cfg.trace_enabled && state.cfg.out_group_bytes == ANDANTE_B_TRACE_BY_GENERATION) {
          require(c.generation && state.cfg.out_row_bytes &&
                      state.output_rows.emplace(c.generation - 1, r.event_idx).second,
                  "output tracing requires a row stride and unique one-based generations");
        }

        if (r.out_slot_locked) {
          OutputSlot &os = d.out_slots[r.pair()][r.tag];
          os.published = true;
          if (os.readers_left == 0) {
            d.rank_used[r.pair()] -= os.out_bytes;
            ev.slot_release_cycle = now;
            os = OutputSlot{};
          }
        } else if (r.out_rank_held_uncounted) {
          d.rank_used[r.pair()] -= r.out_rank_size;
          r.out_rank_held_uncounted = false;
          ev.slot_release_cycle = now;
        }

        if (c.version == ANDANTE_B_ABI_VERSION) {
          std::printf("andante_b_row kernel=%u slot=%u domain=%u pair=%u family=%u generation=%u "
                      "candidates=%u count=%u admitted=%llu ready=%llu\n",
                      state.kernel_uid, r.slot, d.domain_id, r.pair(), c.family, c.generation,
                      c.candidates, result[0], (unsigned long long)r.admitted_cycle,
                      (unsigned long long)now);
        } else {
          std::printf("andante_b_row kernel=%u slot=%u domain=%u pair=%u tag=%u mode=%u family=%u "
                      "generation=%u candidates=%u count=%u admitted=%llu ready=%llu\n",
                      state.kernel_uid, r.slot, d.domain_id, r.pair(), r.tag, c.mode, c.family,
                      c.generation, c.candidates, result[0], (unsigned long long)r.admitted_cycle,
                      (unsigned long long)now);
        }
        // The producer may recycle the address after the last reader retires.
        // Only overlapping descriptors may share a cached Key tile.
        if (c.mode != ANDANTE_B_MODE_SELECT_MERGE && c.candidates) {
          for (auto &bank : d.banks) {
            if (!bank.bytes || bank.address < c.keys ||
                bank.address - c.keys >= r.total_vectors() * r.width) continue;
            bool live = false;
            for (const auto &peer : d.rows) {
              if (!peer || peer.get() == &r || peer->stage < load_q || peer->stage >= notify ||
                  peer->cmd.mode == ANDANTE_B_MODE_SELECT_MERGE) continue;
              if (bank.address >= peer->cmd.keys &&
                  bank.address - peer->cmd.keys < peer->total_vectors() * peer->width) live = true;
            }
            if (!live) bank.bytes = 0;
          }
        }
        r.stage = retired;
      }
      break;
    case retired:
      break;
  }
}

std::pair<uint64_t, unsigned> tile_span_for_row(const Domain &d, const Row &r, uint64_t index) {
  const uint64_t first = (index / vectors_per_bank) * vectors_per_bank;
  uint64_t max_vecs = r.total_vectors();
  if (state.cfg.prefix_share) {
    for (const auto &rp : d.rows) {
      if (!rp || rp->stage < admission || rp->stage == retired) continue;
      if (rp->cmd.mode == ANDANTE_B_MODE_SELECT_MERGE) continue;
      if (rp->cmd.keys == r.cmd.keys && rp->width == r.width) {
        max_vecs = std::max(max_vecs, rp->total_vectors());
      }
    }
  }
  const unsigned count = static_cast<unsigned>(
      std::min<uint64_t>(vectors_per_bank, max_vecs - first));
  return {r.cmd.keys + first * r.width, count * r.width};
}

std::pair<uint64_t, unsigned> exact_row_span(const Row &r, uint64_t index) {
  const uint64_t first = (index / vectors_per_bank) * vectors_per_bank;
  const unsigned count = static_cast<unsigned>(
      std::min<uint64_t>(vectors_per_bank, r.total_vectors() - first));
  return {r.cmd.keys + first * r.width, count * r.width};
}

bool bank_matches(const KeyBank &b, uint64_t address, unsigned bytes) {
  if (!b.bytes || b.address != address) return false;
  return state.cfg.prefix_share ? (b.bytes >= bytes) : (b.bytes == bytes);
}

KeyBank *lookup(Domain &d, uint64_t address, unsigned bytes) {
  for (auto &b : d.banks) {
    if (bank_matches(b, address, bytes)) return &b;
  }
  return nullptr;
}

bool bank_needed_up_to_dist(const Domain &d, const KeyBank &b, unsigned max_dist) {
  if (!b.bytes) return false;
  for (const auto &rp : d.rows) {
    if (!rp || !rp->wants_scan()) continue;
    for (unsigned dist = 0; dist <= max_dist; ++dist) {
      uint64_t idx = (dist == 0)
                         ? rp->key_index()
                         : ((rp->key_index() / vectors_per_bank + dist) * vectors_per_bank);
      if (idx >= rp->total_vectors()) break;
      auto span = exact_row_span(*rp, idx);
      if (bank_matches(b, span.first, span.second)) return true;
    }
  }
  return false;
}

bool bank_needed_at_dist(const Domain &d, const KeyBank &b, unsigned dist) {
  if (!b.bytes) return false;
  for (const auto &rp : d.rows) {
    if (!rp || !rp->wants_scan()) continue;
    uint64_t idx = (dist == 0)
                       ? rp->key_index()
                       : ((rp->key_index() / vectors_per_bank + dist) * vectors_per_bank);
    if (idx >= rp->total_vectors()) continue;
    auto span = exact_row_span(*rp, idx);
    if (bank_matches(b, span.first, span.second)) return true;
  }
  return false;
}

void fetch_tile(Domain &d, uint64_t address, unsigned bytes, uint64_t stream,
                unsigned protect_dist) {
  if (lookup(d, address, bytes)) return;
  const unsigned nbanks = static_cast<unsigned>(d.banks.size());
  for (unsigned i = 0; i < nbanks; ++i) {
    unsigned n = (d.victim + i) % nbanks;
    KeyBank &b = d.banks[n];
    if (!b.dma.done() || b.forwarded_bytes) continue;
    if (bank_needed_up_to_dist(d, b, protect_dist)) continue;
    b.address = address;
    b.bytes = bytes;
    b.stream = stream;
    b.loaded = false;
    b.readers.fill(0);
    ++d.key_fills;
    d.key_fill_bytes += bytes;
    b.dma.start(address, bytes, false);
    d.victim = (n + 1) % nbanks;
    return;
  }
}

void finish_selection(Row &r, uint64_t now) {
  if (r.cmd.mode == ANDANTE_B_MODE_SCORE_SHARD) {
    auto valid_tuples = r.rank->finish_tuples();
    r.valid_count = static_cast<uint32_t>(valid_tuples.size());
    r.out_tuples = std::move(valid_tuples);
    if (r.out_tuples.size() < r.cmd.k) {
      r.out_tuples.resize(
          r.cmd.k, andante_b_tuple{-std::numeric_limits<float>::infinity(), UINT32_MAX});
    }
    if (r.slot % 2) r.link_left = 8 * r.cmd.k + 8;
  } else {
    r.winners = r.rank->finish();
    if (r.has_forced_id()) r.winners.push_back(static_cast<uint32_t>(r.cmd.forced_id));
    r.valid_count = static_cast<uint32_t>(r.winners.size());
    if (r.slot % 2) r.link_left = 4 * static_cast<unsigned>(r.winners.size()) + 8;
  }
  r.selected = true;
  state.events[r.event_idx].topk_done_cycle = now;
}

unsigned compute_ascending_reorder_cycles(unsigned retained, Domain &d, unsigned pair) {
  unsigned runs = ceil_div(retained, 32);
  unsigned cycles = runs * 15 + 2 * ceil_div(retained * 8, rank_port);
  d.rank_traffic[pair] += 2 * retained * 8;
  while (runs > 1) {
    cycles += retained + ceil_div(runs * 8, rank_port);
    d.rank_traffic[pair] += retained * 16 + runs * 8;
    runs = ceil_div(runs, 16);
  }
  return cycles;
}

void drain_score_pipes(Domain &d, unsigned &link_budget, uint64_t now) {
  // Two 128-bit 1R1W banks per pair hold the optional run queue. Its read
  // port feeds fifo_pop_left and its write port can accept four scores.
  unsigned enqueue_bytes[2] = {rank_port, rank_port};
  for (auto &rp : d.rows) {
    if (!rp) continue;
    Row &r = *rp;
    while (!r.score_pipe.empty() && r.score_pipe.front().ready_cycle <= now) {
      if (enqueue_bytes[r.pair()] < 8) break;
      if (r.pair() == 1) {
        if (link_budget < 8) break;
        link_budget -= 8;
        d.link_bytes += 8;
      }
      enqueue_bytes[r.pair()] -= 8;
      PipeTuple item = r.score_pipe.front();
      r.score_pipe.pop_front();
      r.score_fifo.push_back(item);
      r.rank->push(item.score, item.id);
      if (r.cmd.scores) r.scores.push_back(item.score);
      state.progress = true;
    }
  }
}

void rank_tick(Domain &d, unsigned pair, unsigned &port, uint64_t now) {
  if (2 * pair >= d.span) return;
  const unsigned pair_slots = std::min(2u, d.span - 2 * pair);
  for (unsigned n = 0; n < pair_slots; ++n) {
    unsigned sub = (d.rank_turn[pair] + n) % pair_slots;
    Row *rp = d.rows[2 * pair + sub].get();
    if (!rp) continue;
    Row &r = *rp;
    if (r.stage != scanning || r.selected) continue;

    if (!r.rank_left) {
      if (r.cmd.mode == ANDANTE_B_MODE_SELECT_MERGE) {
        if (r.merge_pending) {
          r.merge_pending = false;
          r.merging = true;
          unsigned merge_bytes = r.cmd.candidates * r.cmd.k * 8;
          const unsigned retained_bytes = r.retained * sizeof(andante_b_tuple);
          r.rank_left = ceil_div(merge_bytes, rank_port) +
                        std::max(r.retained, ceil_div(retained_bytes, rank_port)) + 15;
          d.rank_traffic[pair] += merge_bytes + r.retained * 8;
        } else if (r.reorder_left) {
          r.rank_left = r.reorder_left;
          r.reorder_left = 0;
        } else {
          unsigned bytes = 4 * (r.retained + (r.has_forced_id() ? 1u : 0u)) + 8;
          r.copying_ids = true;
          r.rank_left = 2 * ceil_div(bytes, rank_port);
          d.rank_traffic[pair] += 2 * bytes;
        }
      } else {
        const unsigned available = static_cast<unsigned>(r.score_fifo.size());
        if (r.reorder_left) {
          r.rank_left = r.reorder_left;
          r.reorder_left = 0;
        } else if (available >= 32 || (available > 0 && r.tile_input_done())) {
          r.sorting_run = true;
          r.sort_count = std::min(32u, available);
          r.fifo_pop_left = r.sort_count;
          r.rank_left = 15 + 2 * ceil_div(r.sort_count * 8, rank_port);
          d.rank_traffic[pair] += 2 * r.sort_count * 8;
        } else if (r.tile_input_done() && available == 0 && r.sorted > 0) {
          r.merging = true;
          unsigned runs = ceil_div(r.sorted, 32) + (r.retained != 0);
          r.retained = std::min(r.cmd.k, r.retained + r.sorted);
          // The previous tile has entered merge. Its retained output and
          // the next tile use disjoint runs in the same pair SRAM.
          if (r.lookahead) r.tile_emitted = 0;
          r.rank_left = ceil_div(runs * 8, rank_port) + r.retained;
          d.rank_traffic[pair] += runs * 8 + r.retained * 16;
        } else if (r.candidate == r.cmd.candidates && r.score_pipe.empty() &&
                   available == 0 && r.tile_emitted == 0 && r.sorted == 0) {
          unsigned bytes = (r.cmd.mode == ANDANTE_B_MODE_SCORE_SHARD)
                               ? (8 * r.retained + 8)
                               : (4 * (r.retained + (r.has_forced_id() ? 1u : 0u)) + 8);
          r.copying_ids = true;
          r.rank_left = 2 * ceil_div(bytes, rank_port);
          d.rank_traffic[pair] += 2 * bytes;
        } else {
          continue;
        }
      }
    }

    if (r.fifo_pop_left > 0) {
      const unsigned pop_cnt = std::min(rank_port / 8u, r.fifo_pop_left);
      for (unsigned k = 0; k < pop_cnt; ++k) r.score_fifo.pop_front();
      r.fifo_pop_left -= pop_cnt;
      r.sorted += pop_cnt;
    }

    port = 0;
    ++d.rank_cycles[pair];
    state.progress = true;

    if (!--r.rank_left) {
      if (r.copying_ids) {
        r.copying_ids = false;
        finish_selection(r, now);
      } else if (r.sorting_run) {
        r.sorting_run = false;
        r.sort_count = 0;
      } else if (r.merging) {
        r.merging = false;
        r.sorted = 0;
        if (!r.lookahead) r.tile_emitted = 0;
        const bool is_final =
            r.cmd.mode == ANDANTE_B_MODE_SELECT_MERGE ||
            (r.candidate == r.cmd.candidates && !r.tile_emitted);
        if (is_final && r.retained > 1 && r.cmd.mode != ANDANTE_B_MODE_SCORE_SHARD &&
            (r.cmd.family == ANDANTE_B_M3 || r.cmd.family == ANDANTE_B_CSA)) {
          r.reorder_left = compute_ascending_reorder_cycles(r.retained, d, pair);
        }
      }
      d.rank_turn[pair] = (sub + 1) % pair_slots;
    } else {
      d.rank_turn[pair] = sub;
    }
    return;
  }
}

struct Ports {
  unsigned lanes = 0, q = 0, keys = key_port, link = link_port;
  unsigned rank[2] = {rank_port, rank_port};
  std::vector<std::pair<uint64_t, unsigned>> broadcasts;
};

bool score_one(Row &r, Domain &d, Ports &p, uint64_t now,
               bool &saw_wait_key, bool &saw_rank_bp) {
  if (!r.wants_scan()) return false;
  if (r.backpressured()) {
    saw_rank_bp = true;
    return false;
  }
  const auto &c = r.cmd;
  const bool m3 = (c.family == ANDANTE_B_M3);
  const unsigned cost = (m3 || c.family == ANDANTE_B_CSA) ? 1u : 2u;
  const unsigned qbytes = r.width + (m3 ? 0u : 4u);
  const unsigned elements = m3 ? c.group : c.heads;
  const bool emits = (r.element + 1 == elements);

  if (p.lanes < cost || p.q < qbytes) return false;

  const uint64_t ix = r.key_index();
  const auto span = exact_row_span(r, ix);
  KeyBank *bank = lookup(d, span.first, span.second);
  if (!bank || !bank->loaded) {
    if (bank) ++d.key_inflight;
    else ++d.key_absent;
    saw_wait_key = true;
    return false;
  }

  const uint64_t addr = c.keys + ix * r.width;
  const auto broadcast = std::make_pair(addr, r.width);
  if (std::find(p.broadcasts.begin(), p.broadcasts.end(), broadcast) == p.broadcasts.end()) {
    if (r.width > p.keys) return false;
    p.keys -= r.width;
    p.broadcasts.push_back(broadcast);
    d.key_read += r.width;
  }

  TraceEvent &ev = state.events[r.event_idx];
  if (ev.first_dot_cycle == 0) ev.first_dot_cycle = now;

  if (m3 || r.element == 0) {
    auto &readers = bank->readers[(addr - bank->address) / r.width];
    const unsigned owner = 1u << (r.slot - d.base);
    if (readers & ~owner) ++d.reused_records;
    readers |= owner;
  }
  const unsigned head = m3 ? 0u : r.element;
  const float value = dot(c.family, &r.queries[head * r.width], &bank->data[addr - bank->address]);
  if (m3) r.maximum = std::max(r.maximum, value);
  else r.dots[head] = value;

  ++r.element;
  ++d.dot_count;
  ++state.cycle_dots;
  p.lanes -= cost;
  p.q -= qbytes;
  d.q_read += qbytes;

  if (emits) {
    const float result = m3 ? r.maximum : reduce_heads(c.family, r.dots.data(), r.weights.data(), c.heads);
    const uint32_t logical_id = c.base_id + r.candidate;
    r.score_pipe.push_back(PipeTuple{result, logical_id, now + dot_pipe_lat});
    ++d.candidate_scores;
    ++r.candidate;
    ++r.tile_emitted;
    r.maximum = -std::numeric_limits<float>::infinity();
    r.element = 0;
    d.rank_traffic[r.pair()] += 8;

    if (r.candidate == c.candidates) {
      ev.last_dot_cycle = now;
      if (r.q_held) {
        d.q_used -= r.q_size;
        r.q_held = false;
      }
    }
  }
  return true;
}

// One Q read feeds two adjacent CSA keys. Keep one row on the port until
// its pair completes, then rotate to the next ready slot. Pairs start even
// and cannot straddle a 32-record bank or a 512-score rank tile.
bool score_pair(Row &r, Domain &d, Ports &p, uint64_t now,
                bool &saw_wait_key, bool &saw_rank_bp) {
  if (!r.wants_scan()) return false;
  const auto &c = r.cmd;
  const unsigned count = std::min(2u, c.candidates - r.candidate);
  if (r.score_pipe.size() + r.score_fifo.size() + count > score_fifo_depth + r.lookahead ||
      r.tile_emitted + count > r.tile) {
    saw_rank_bp = true;
    return false;
  }
  const auto span = exact_row_span(r, r.candidate);
  KeyBank *bank = lookup(d, span.first, span.second);
  if (!bank || !bank->loaded) {
    if (bank) ++d.key_inflight;
    else ++d.key_absent;
    saw_wait_key = true;
    return false;
  }

  const unsigned offset = r.candidate % vectors_per_bank;
  const unsigned heads = std::min(c.heads - r.element, p.lanes / 2);
  const unsigned qbytes = heads * (r.width + 4);
  const unsigned kbytes = count * r.width;
  require(!(offset % 2) && (offset + count) * r.width <= bank->bytes &&
              heads && qbytes <= p.q && kbytes <= p.keys,
          "paired scanner exceeded a port or tile");
  TraceEvent &ev = state.events[r.event_idx];
  if (!ev.first_dot_cycle) ev.first_dot_cycle = now;
  for (unsigned k = 0; k < count; ++k) {
    if (!r.element) {
      auto &readers = bank->readers[offset + k];
      const unsigned owner = 1u << (r.slot - d.base);
      if (readers & ~owner) ++d.reused_records;
      readers |= owner;
    }
    const auto *key = &bank->data[(offset + k) * r.width];
    for (unsigned h = r.element; h < r.element + heads; ++h)
      r.dots[k * c.heads + h] = dot(c.family, &r.queries[h * r.width], key);
  }
  r.element += heads;
  d.dot_count += heads * count;
  state.cycle_dots += heads * count;
  p.lanes -= heads * count;
  p.q -= qbytes;
  p.keys -= kbytes;
  d.q_read += qbytes;
  d.key_read += kbytes;
  if (r.element == c.heads) {
    for (unsigned k = 0; k < count; ++k) {
      const float value = reduce_heads(c.family, &r.dots[k * c.heads], r.weights.data(), c.heads);
      // The reduction path starts one result per edge.
      r.score_pipe.push_back(PipeTuple{value, c.base_id + r.candidate + k, now + dot_pipe_lat + k});
    }
    r.element = 0;
    r.candidate += count;
    r.tile_emitted += count;
    d.candidate_scores += count;
    d.rank_traffic[r.pair()] += 8 * count;
    if (r.candidate == c.candidates) {
      ev.last_dot_cycle = now;
      d.q_used -= r.q_size;
      r.q_held = false;
    }
  }
  return true;
}

bool domain_has_active_work(const Domain &d) {
  if (d.outstanding > 0) return true;
  for (const auto &rp : d.rows) {
    if (rp && rp->stage != retired) return true;
  }
  for (const auto &b : d.banks) {
    if (!b.dma.done() || b.forwarded_bytes) return true;
  }
  return false;
}

void tick(Domain &d, gpgpu_sim *gpu, simt_core_cluster **clusters, uint64_t now) {
  memory_space *mem = gpu->get_global_memory();
  Ports ports;
  ports.lanes = state.cfg.fp4_lanes;
  ports.q = state.cfg.q_port;
  ++d.cycles;

  for (auto &rp : d.rows) {
    if (rp) advance(*rp, d, mem, ports.link, now);
  }
  drain_score_pipes(d, ports.link, now);

  const uint64_t ranked_before = d.rank_cycles[0] + d.rank_cycles[1];
  for (unsigned p = 0; p < 2; ++p) rank_tick(d, p, ports.rank[p], now);

  for (auto &b : d.banks) {
    // Returning sectors occupy their reserved tile until remote beats have
    // also crossed the finite link shared with Q, score and result traffic.
    if (b.forwarded_bytes) use_link(b.forwarded_bytes, ports.link, d);
    if (b.bytes && !b.loaded && b.dma.done() && !b.forwarded_bytes) {
      mem->read(b.address, b.bytes, b.data.data());
      b.loaded = true;
    }
  }

  // Distance 0: satisfy all current scanning rows first.
  for (unsigned n = 0; n < d.span; ++n) {
    Row *rp = d.rows[(d.cursor + n) % d.span].get();
    if (rp && rp->wants_scan()) {
      auto span = tile_span_for_row(d, *rp, rp->key_index());
      fetch_tile(d, span.first, span.second, rp->stream, 0);
    }
  }

  // Distance-prioritized multi-bank lookahead across 1 .. key_banks - 1.
  for (unsigned dist = 1; dist < state.cfg.key_banks; ++dist) {
    for (unsigned n = 0; n < d.span; ++n) {
      Row *rp = d.rows[(d.cursor + n) % d.span].get();
      if (!rp || !rp->wants_scan()) continue;
      const uint64_t next = (rp->key_index() / vectors_per_bank + dist) * vectors_per_bank;
      if (next < rp->total_vectors()) {
        auto span = tile_span_for_row(d, *rp, next);
        fetch_tile(d, span.first, span.second, rp->stream, dist);
      }
    }
  }

  const uint64_t before = d.dot_count;
  bool saw_wait_key = false;
  bool saw_rank_bp = false;
  unsigned attempts = 0;
  while (ports.lanes && attempts < d.span) {
    Row *rp = d.rows[d.cursor].get();
    if (state.cfg.q_fanout == 2 && rp &&
        score_pair(*rp, d, ports, now, saw_wait_key, saw_rank_bp)) {
      if (!rp->element) d.cursor = (d.cursor + 1) % d.span;
      break;
    }
    d.cursor = (d.cursor + 1) % d.span;
    if (state.cfg.q_fanout == 1 && rp && score_one(*rp, d, ports, now, saw_wait_key, saw_rank_bp)) {
      attempts = 0;
    } else {
      ++attempts;
    }
  }

  if (d.dot_count != before) {
    ++d.scan_cycles;
    if (ports.lanes) ++d.partial_issue;
    if (d.rank_cycles[0] + d.rank_cycles[1] != ranked_before) ++d.overlap;
    state.progress = true;
  } else {
    bool any_wants = false;
    for (const auto &rp : d.rows) {
      if (rp && rp->wants_scan()) {
        any_wants = true;
        if (rp->backpressured()) saw_rank_bp = true;
      }
    }
    if (any_wants) {
      ++d.scan_wait;
      if (saw_wait_key) ++d.scanner_wait_key;
      if (saw_rank_bp) ++d.rank_backpressure;
    }
  }

  // Record active index and rank groups for timeline tracing.
  for (const auto &rp : d.rows) {
    if (!rp || rp->stage < load_q || rp->stage >= retired) continue;
    const Row &r = *rp;
    if (r.cmd.mode != ANDANTE_B_MODE_SELECT_MERGE &&
        (r.stage == load_q || (r.stage == scanning && r.candidate < r.cmd.candidates))) {
      state.cycle_index_groups.push_back(r.group_id);
    }
    if (r.cmd.mode == ANDANTE_B_MODE_SELECT_MERGE ||
        !r.score_pipe.empty() || !r.score_fifo.empty() ||
        r.rank_left > 0 || r.reorder_left > 0 ||
        r.stage == publish || r.stage == notify) {
      state.cycle_rank_groups.push_back(r.group_id);
    }
  }

  // DMA arbitration: up to 5 sectors/cycle. Control/Q/ID/completion DMAs use full
  // max_credits; Key bank DMAs respect key_credit_limit and prioritize dist 0 over lookahead.
  bool any_sent = false;
  bool any_no_credit = false;
  bool any_icnt_full = false;
  for (unsigned grant = 0; grant < ceil_div(key_port, sector); ++grant) {
    bool sent = false;
    for (unsigned n = 0; n < d.span && !sent; ++n) {
      Row *rp = d.rows[(d.cursor + n) % d.span].get();
      if (!rp) continue;
      for (Transfer *tp : {&rp->dma, &rp->aux}) {
        IssueResult res = try_issue(*tp, d, state.cfg.max_credits, rp->slot,
                                    rp->stream, gpu, clusters, now);
        if (res == IssueResult::Issued) {
          sent = true;
          break;
        }
        if (res == IssueResult::NoCredit) any_no_credit = true;
        if (res == IssueResult::IcntFull) any_icnt_full = true;
      }
    }
    for (int pass = 0; pass < 2 && !sent; ++pass) {
      for (auto &b : d.banks) {
        if (!b.dma.has_pending_issue()) continue;
        const bool is_demand = bank_needed_at_dist(d, b, 0);
        if ((pass == 0) != is_demand) continue;
        const unsigned sm = state.cfg.stripe_return
                                ? (d.base + (b.dma.sectors_issued % d.span))
                                : d.base;
        IssueResult res = try_issue(b.dma, d, state.cfg.key_credit_limit, sm,
                                    b.stream, gpu, clusters, now);
        if (res == IssueResult::Issued) {
          sent = true;
          break;
        }
        if (res == IssueResult::NoCredit) any_no_credit = true;
        if (res == IssueResult::IcntFull) any_icnt_full = true;
      }
    }
    if (sent) any_sent = true;
    else break;
  }
  if (!any_sent) {
    if (any_no_credit) ++d.credit_wait;
    else if (any_icnt_full) ++d.icnt_full_wait;
  }
}

void print_domain(const Domain &d) {
  std::printf("andante_b_ports base=%u rank0_bytes=%llu rank1_bytes=%llu rank_scan_overlap=%llu\n",
              d.base, (unsigned long long)d.rank_traffic[0], (unsigned long long)d.rank_traffic[1],
              (unsigned long long)d.overlap);
  std::printf("andante_b_domain base=%u cycles=%llu dots=%llu scan_busy=%llu scan_wait=%llu "
              "rank0_busy=%llu rank1_busy=%llu q_bytes=%llu key_bytes=%llu link_bytes=%llu "
              "mem_read_sector_bytes=%llu mem_write_sector_bytes=%llu q_high=%u rank0_high=%u "
              "rank1_high=%u outstanding_high=%u residency_wait=%llu slot_release_wait=%llu "
              "rank_backpressure=%llu credit_wait=%llu icnt_full_wait=%llu\n",
              d.base, (unsigned long long)d.cycles, (unsigned long long)d.dot_count,
              (unsigned long long)d.scan_cycles, (unsigned long long)d.scan_wait,
              (unsigned long long)d.rank_cycles[0], (unsigned long long)d.rank_cycles[1],
              (unsigned long long)d.q_read, (unsigned long long)d.key_read,
              (unsigned long long)d.link_bytes, (unsigned long long)d.rd,
              (unsigned long long)d.wr, d.q_high, d.rank_high[0], d.rank_high[1],
              d.inflight_high, (unsigned long long)d.residency_wait,
              (unsigned long long)d.slot_release_wait, (unsigned long long)d.rank_backpressure,
              (unsigned long long)d.credit_wait, (unsigned long long)d.icnt_full_wait);
}

bool any_work_in_flight() {
  if (!state.initialized) return false;
  if (state.legacy_batch_live || !state.receipts.empty()) return true;
  for (const auto &q : state.slot_fifos) {
    if (!q.empty()) return true;
  }
  for (const auto &d : state.domains) {
    if (domain_has_active_work(d)) return true;
  }
  return false;
}

std::string format_group_set(const std::set<unsigned> &groups) {
  std::string out;
  for (auto it = groups.begin(); it != groups.end(); ++it) {
    if (it != groups.begin()) out.push_back('|');
    out += std::to_string(*it);
  }
  return out;
}

}  // namespace

bool acquire(gpgpu_sim *gpu, kernel_info_t *kernel) {
  const bool fence = (kernel->name() == "andante_b_submit");
  if ((!fence && kernel->name() != "andante_b_enqueue") || state.releasing) return false;
  ensure_initialized(gpu);
  require(!state.legacy_batch_live, "overlapping legacy producer launches require separate windows");
  require(!gpu->cycle_insn_cta_max_hit(), "producer interrupted by simulator limit");

  memory_space *mem = gpu->get_global_memory();
  const uint64_t now = gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle;
  uint64_t zero = 0;
  unsigned count = 0;
  for (unsigned s = 0; s < state.num_slots; ++s) {
    uint64_t cmd = 0;
    const uint64_t addr = ANDANTE_B_MAILBOX_BASE + uint64_t(s) * 8;
    mem->read(addr, 8, &cmd);
    if (!cmd) continue;
    enqueue_slot_command(gpu, s, cmd, now, kernel->get_streamID());
    mem->write(addr, 8, &zero, nullptr, nullptr);
    ++count;
  }
  if (!count) return false;

  state.start = now;
  state.stream = kernel->get_streamID();
  state.producer = fence ? kernel : nullptr;
  state.kernel_uid = kernel->get_uid();
  state.legacy_batch_live = true;
  state.progress = true;
  std::printf("andante_b_acquire kernel=%u cycle=%llu slots=%u fp4_lanes=%u fp8_lanes=%u q_port=%u\n",
              kernel->get_uid(), (unsigned long long)state.start, count,
              state.cfg.fp4_lanes, state.cfg.fp8_lanes, state.cfg.q_port);
  return fence;
}

bool active() {
  return any_work_in_flight();
}

bool holds(const kernel_info_t *kernel) {
  return kernel && state.producer == kernel;
}

bool progressed() {
  bool value = state.progress;
  state.progress = false;
  return value;
}

bool receive(mem_fetch *packet) {
  auto it = state.receipts.find(packet);
  if (it == state.receipts.end()) return false;
  Domain &domain = *it->second.domain;
  if (state.cfg.stripe_return && packet->get_sid() != domain.base) {
    for (auto &bank : domain.banks) {
      if (&bank.dma == it->second.transfer) {
        bank.forwarded_bytes += sector;
        break;
      }
    }
  }
  --it->second.transfer->outstanding;
  --it->second.domain->outstanding;
  state.receipts.erase(it);
  state.progress = true;
  delete packet;
  return true;
}

void stage_mmio_write(unsigned sid, unsigned wid, unsigned lane, uint64_t addr,
                      std::size_t size, uint64_t value) {
  require(size == 4 || size == 8, "MMIO store must be 4-byte or 8-byte integer");
  std::lock_guard<std::mutex> lock(state.mmio_mutex);
  state.staged_mmio[MmioKey{sid, wid, addr}].push_back(
      StagedMmioWrite{lane, static_cast<unsigned>(size), value});
}

bool try_commit_mmio_write(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle) {
  ensure_initialized(gpu);
  state.last_seen_cycle = std::max(state.last_seen_cycle, cycle);

  const uint64_t sector_base = mf->get_addr() & ~uint64_t(sector - 1);
  const unsigned bit_base = static_cast<unsigned>(sector_base & (MAX_MEMORY_ACCESS_SIZE - 1));
  const mem_access_byte_mask_t mask = mf->get_access_byte_mask();
  const active_mask_t &warp_mask = mf->get_access_warp_mask();
  const unsigned sid = mf->get_sid();
  const unsigned wid = mf->get_wid();

  // Reserve the complete coalesced packet before consuming any staged payload.
  // Each aligned doorbell has one writer per warp store. A retry keeps its
  // payload and write acknowledgment outstanding while older DMA makes progress.
  if (sector_base >= ANDANTE_B_RING_BASE && sector_base < ANDANTE_B_RELEASE_BASE) {
    for (unsigned off = 0; off < sector; off += 8) {
      if (!mask.test(bit_base + off)) continue;
      const unsigned slot = (sector_base + off - ANDANTE_B_RING_BASE) / 8;
      require(slot < state.num_slots, "invalid doorbell slot");
      if (state.slot_fifos[slot].size() >= state.cfg.cmd_fifo_depth) {
        ++state.domains[slot / 4].command_retries;
        return false;
      }
    }
  }
  std::vector<std::tuple<uint64_t, unsigned, uint64_t>> committed;
  {
    std::lock_guard<std::mutex> lock(state.mmio_mutex);
    for (unsigned offset = 0; offset < sector; ) {
      if (!mask.test(bit_base + offset)) {
        ++offset;
        continue;
      }
      const uint64_t addr = sector_base + offset;
      auto it = state.staged_mmio.find(MmioKey{sid, wid, addr});
      require(it != state.staged_mmio.end() && !it->second.empty(),
              "MMIO commit missing staged write payload");
      auto &q = it->second;
      unsigned step = q.front().size;
      uint32_t seen_lanes = 0;
      while (!q.empty()) {
        const unsigned ln = q.front().lane;
        if (ln < 32 && warp_mask.any() && !warp_mask.test(ln)) break;
        if (ln < 32 && (seen_lanes & (1u << ln))) break;
        if (ln < 32) seen_lanes |= (1u << ln);
        step = q.front().size;
        committed.emplace_back(addr, q.front().size, q.front().value);
        q.pop_front();
        if (!warp_mask.any()) break;
      }
      if (q.empty()) state.staged_mmio.erase(it);
      offset += step ? step : 4u;
    }
  }

  for (const auto &[addr, sz, val] : committed) {
    if (addr >= ANDANTE_B_RING_BASE && addr < ANDANTE_B_RELEASE_BASE) {
      require(((addr - ANDANTE_B_RING_BASE) % 8) == 0 && sz == 8,
              "ring doorbell requires 8-byte aligned u64 store");
      const unsigned slot = static_cast<unsigned>((addr - ANDANTE_B_RING_BASE) / 8);
      state.ring_used = true;
      enqueue_slot_command(gpu, slot, val, cycle, mf->get_streamID());
    } else if (addr >= ANDANTE_B_RELEASE_BASE && addr < ANDANTE_B_TRACE_BASE) {
      require(((addr - ANDANTE_B_RELEASE_BASE) % 4) == 0 && sz == 4,
              "slot release requires 4-byte aligned u32 store");
      const uint64_t rel = addr - ANDANTE_B_RELEASE_BASE;
      const unsigned domain = static_cast<unsigned>(rel / 64);
      const unsigned pair = static_cast<unsigned>((rel % 64) / 16);
      const unsigned tag = static_cast<unsigned>((rel % 16) / 4);
      release_output_slot(domain, pair, tag, static_cast<uint32_t>(val), cycle);
    } else if (addr >= ANDANTE_B_TRACE_BASE && addr < ANDANTE_B_MMIO_END) {
      handle_trace_mmio(addr, sz, val, cycle);
    }
  }
  return true;
}

void cycle(gpgpu_sim *gpu, simt_core_cluster **clusters) {
  const uint64_t now = gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle;
  state.last_seen_cycle = std::max(state.last_seen_cycle, now);
  state.cycle_stamp = now;
  state.cycle_dots = 0;
  state.cycle_dma_sectors = 0;
  state.cycle_endpoint_active = false;
  state.cycle_index_groups.clear();
  state.cycle_rank_groups.clear();

  if (!state.initialized) return;

  // Retire finished slot rows and pop newly queued descriptors into idle slot executors.
  for (auto &d : state.domains) {
    for (unsigned local_s = 0; local_s < d.span; ++local_s) {
      if (d.rows[local_s] && d.rows[local_s]->stage == retired) {
        d.rows[local_s].reset();
      }
      const unsigned slot = d.base + local_s;
      if (!d.rows[local_s] && !state.slot_fifos[slot].empty()) {
        PendingCmd req = state.slot_fifos[slot].front();
        state.slot_fifos[slot].pop_front();
        const std::size_t ev_idx = state.events.size();
        TraceEvent ev{};
        ev.domain = d.domain_id;
        ev.slot = slot;
        ev.pair = (slot % 4) / 2;
        ev.submit_cycle = req.submit_cycle;
        state.events.push_back(ev);
        d.rows[local_s] = std::make_unique<Row>(slot, req, ev_idx);
        state.progress = true;
      }
    }
  }

  bool live = false;
  for (auto &d : state.domains) {
    if (domain_has_active_work(d)) {
      state.cycle_endpoint_active = true;
      tick(d, gpu, clusters, now);
    }
    if (domain_has_active_work(d)) live = true;
  }
  for (const auto &q : state.slot_fifos) {
    if (!q.empty()) live = true;
  }

  if (live || !state.receipts.empty()) return;

  if (state.legacy_batch_live) {
    for (const auto &d : state.domains) {
      if (d.cycles > 0) print_domain(d);
    }
    std::printf("andante_b_release kernel=%u cycle=%llu service_cycles=%llu\n",
                state.kernel_uid, (unsigned long long)now,
                (unsigned long long)(now - state.start));
    kernel_info_t *kernel = state.producer;
    state.producer = nullptr;
    state.legacy_batch_live = false;
    if (kernel) {
      state.releasing = true;
      gpu->set_kernel_done(kernel);
      state.releasing = false;
    }
    if (!state.ring_used) {
      for (auto &d : state.domains) {
        d.reset_batch_counters(state.cfg.key_sram_bytes);
      }
    }
  }
}

void note_sm_attention_mma(unsigned sm_id, uint64_t cycle) {
  if (sm_id >= state.sm_mma_trace.size()) return;
  SmMmaSlot &slot = state.sm_mma_trace[sm_id];
  if (slot.cycle != cycle) {
    slot.cycle = cycle;
    slot.count = 1;
  } else {
    ++slot.count;
  }
}

void finish_core_cycle(gpgpu_sim *gpu) {
  ensure_initialized(gpu);
  const uint64_t now = gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle;
  state.last_seen_cycle = std::max(state.last_seen_cycle, now);
  const unsigned num_sms = gpu->getShaderCoreConfig()->num_shader();

  unsigned mma_units = 0;
  for (unsigned sm = 0; sm < num_sms && sm < state.sm_mma_trace.size(); ++sm) {
    if (state.sm_mma_trace[sm].cycle == now) {
      mma_units += state.sm_mma_trace[sm].count;
    }
  }

  const bool ep_this_cycle = (state.cycle_stamp == now) && state.cycle_endpoint_active;
  const uint64_t dots_this_cycle = (state.cycle_stamp == now) ? state.cycle_dots : 0;
  const uint64_t dma_this_cycle = (state.cycle_stamp == now) ? state.cycle_dma_sectors : 0;

  if (mma_units > 0) {
    if (dots_this_cycle > 0) {
      ++state.concurrent_dot_and_bf16_mma_cycles;
      // The packed schedule runs all preparation before the first mapper.
      // This counter has no such interpretation for persistent consumers.
      if (now < state.first_completion_reply) ++state.dot_mma_before_first_reply;
    }
    if (ep_this_cycle) ++state.concurrent_endpoint_and_bf16_mma_cycles;
  }

  if (!state.initialized || !state.cfg.trace_enabled) return;
  if (!ep_this_cycle && mma_units == 0 && dma_this_cycle == 0) return;

  const uint64_t w = now / timeline_window;
  if (state.timeline.empty() || state.timeline.back().window_idx != w) {
    TimelineBucket b{};
    b.window_idx = w;
    state.timeline.push_back(std::move(b));
  }
  TimelineBucket &cur = state.timeline.back();
  cur.sm_bf16_mma_count += mma_units;
  cur.endpoint_dot_count += dots_this_cycle;
  cur.endpoint_dma_sectors += dma_this_cycle;
  if (state.cycle_stamp == now) {
    for (unsigned g : state.cycle_index_groups) cur.index_groups.insert(g);
    for (unsigned g : state.cycle_rank_groups) cur.rank_groups.insert(g);
  }
}

void note_ldst_response(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle) {
  if (!state.initialized || !mf) return;
  if (mf->get_type() != READ_REPLY || mf->get_access_type() != GLOBAL_ACC_R) return;
  const uint64_t sec = mf->get_addr() & ~uint64_t(sector - 1);
  auto it = state.completion_sector_map.find(sec);
  if (it == state.completion_sector_map.end()) return;

  const mem_access_byte_mask_t mask = mf->get_access_byte_mask();
  for (std::size_t ev_idx : it->second) {
    TraceEvent &ev = state.events[ev_idx];
    if (ev.id_publish_cycle == 0 || ev.first_dep_gather_cycle != 0) continue;
    if (mf->get_timestamp() < ev.id_publish_cycle) continue;
    // Check if any byte of [completion_addr, completion_addr + 8) is covered by this read reply.
    bool hits_completion = false;
    for (uint64_t a = ev.completion_addr; a < ev.completion_addr + 8; ++a) {
      if ((a & ~uint64_t(sector - 1)) == sec &&
          mask.test(static_cast<unsigned>(a & (MAX_MEMORY_ACCESS_SIZE - 1)))) {
        hits_completion = true;
        break;
      }
    }
    if (hits_completion) {
      ev.first_dep_gather_cycle = cycle;
      state.first_completion_reply = std::min(state.first_completion_reply, cycle);
    }
  }
}

void note_global_write(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle) {
  (void)gpu;
  if (!state.initialized || !state.cfg.trace_enabled || !mf) return;
  if (mf->get_access_type() != GLOBAL_ACC_W) return;
  if (state.cfg.out_end <= state.cfg.out_begin) return;

  const uint64_t sec = mf->get_addr() & ~uint64_t(sector - 1);
  if (sec + sector <= state.cfg.out_begin || sec >= state.cfg.out_end) return;

  const unsigned bit_base = static_cast<unsigned>(sec & (MAX_MEMORY_ACCESS_SIZE - 1));
  const mem_access_byte_mask_t mask = mf->get_access_byte_mask();
  for (unsigned off = 0; off < sector; off += 4) {
    if (!mask.test(bit_base + off)) continue;
    const uint64_t addr = sec + off;
    if (addr < state.cfg.out_begin || addr >= state.cfg.out_end) continue;
    const uint64_t rel = addr - state.cfg.out_begin;
    if (state.cfg.out_group_bytes == ANDANTE_B_TRACE_BY_GENERATION) {
      if (!state.cfg.out_row_bytes) continue;
      const auto found = state.output_rows.find(rel / state.cfg.out_row_bytes);
      if (found == state.output_rows.end()) continue;
      auto &ev = state.events[found->second];
      ev.final_writeback_cycle = std::max(ev.final_writeback_cycle, cycle);
    } else if (state.cfg.out_group_bytes > 0) {
      const unsigned grp = static_cast<unsigned>(rel / state.cfg.out_group_bytes);
      int row_id = -1;
      if (state.cfg.out_row_bytes > 0) {
        row_id = static_cast<int>((rel % state.cfg.out_group_bytes) / state.cfg.out_row_bytes);
      }
      record_group_writeback(grp, row_id, cycle);
    } else {
      for (auto &ev : state.events) {
        if (ev.id_publish_cycle != 0) {
          ev.final_writeback_cycle = std::max(ev.final_writeback_cycle, cycle);
        }
      }
    }
  }
}

void flush_trace(gpgpu_sim *gpu) {
  if (!state.initialized || !state.cfg.trace_enabled) return;
  if (gpu) {
    state.last_seen_cycle = std::max<uint64_t>(
        state.last_seen_cycle, gpu->gpu_tot_sim_cycle + gpu->gpu_sim_cycle);
  }
  mkdir_p(state.cfg.trace_dir);
  const HwConfig &c = state.cfg;

  // 1. hw_config.json
  {
    const std::string path = c.trace_dir + "/hw_config.json";
    FILE *fp = std::fopen(path.c_str(), "w");
    require(fp != nullptr, "failed to open hw_config.json");
    std::fprintf(
        fp,
        "{\n"
        "  \"num_sms\": %u,\n"
        "  \"num_domains\": %zu,\n"
        "  \"fp4_lanes\": %u,\n"
        "  \"fp8_lanes\": %u,\n"
        "  \"q_fanout\": %u,\n"
        "  \"q_port_bytes_per_cycle\": %u,\n"
        "  \"key_port_bytes_per_cycle\": %u,\n"
        "  \"link_port_bytes_per_cycle\": %u,\n"
        "  \"rank_port_bytes_per_cycle\": %u,\n"
        "  \"key_banks\": %u,\n"
        "  \"vectors_per_bank\": %u,\n"
        "  \"key_bank_bytes\": %u,\n"
        "  \"index_kib\": %u,\n"
        "  \"index_total_bytes\": %u,\n"
        "  \"key_sram_bytes\": %u,\n"
        "  \"q_sram_bytes\": %u,\n"
        "  \"rank_sram_bytes_per_pair\": %u,\n"
        "  \"max_credits\": %u,\n"
        "  \"reserved_ctrl_credits\": %u,\n"
        "  \"key_credit_limit\": %u,\n"
        "  \"stripe_return\": %u,\n"
        "  \"prefix_share\": %u,\n"
        "  \"cmd_fifo_depth\": %u,\n"
        "  \"num_out_slots_per_pair\": %u,\n"
        "  \"score_fifo_depth\": %u,\n"
        "  \"score_lookahead\": %u,\n"
        "  \"dot_pipe_latency_cycles\": %u,\n"
        "  \"timeline_window_cycles\": %llu\n"
        "}\n",
        state.num_slots, state.domains.size(), c.fp4_lanes, c.fp8_lanes, c.q_fanout, c.q_port,
        key_port, link_port, rank_port, c.key_banks, vectors_per_bank, key_bank_bytes,
        c.index_kib, c.index_bytes, c.key_sram_bytes, c.q_sram_bytes, c.rank_bytes,
        c.max_credits, c.reserved_ctrl_credits, c.key_credit_limit, c.stripe_return,
        c.prefix_share, c.cmd_fifo_depth, c.num_out_slots, score_fifo_depth, c.score_lookahead, dot_pipe_lat,
        (unsigned long long)timeline_window);
    std::fclose(fp);
  }

  // 2. events.csv
  {
    const std::string path = c.trace_dir + "/events.csv";
    FILE *fp = std::fopen(path.c_str(), "w");
    require(fp != nullptr, "failed to open events.csv");
    std::fprintf(
        fp,
        "domain,slot,pair,tag,group_id,row_id,mode,candidates,valid_count,"
        "submit_cycle,desc_done_cycle,admit_cycle,first_dot_cycle,last_dot_cycle,"
        "topk_done_cycle,id_publish_cycle,first_dep_gather_cycle,"
        "final_writeback_cycle,slot_release_cycle\n");
    for (const auto &ev : state.events) {
      std::fprintf(
          fp,
          "%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
          ev.domain, ev.slot, ev.pair, ev.tag, ev.group_id, ev.row_id, ev.mode,
          ev.candidates, ev.valid_count,
          (unsigned long long)ev.submit_cycle,
          (unsigned long long)ev.desc_done_cycle,
          (unsigned long long)ev.admit_cycle,
          (unsigned long long)ev.first_dot_cycle,
          (unsigned long long)ev.last_dot_cycle,
          (unsigned long long)ev.topk_done_cycle,
          (unsigned long long)ev.id_publish_cycle,
          (unsigned long long)ev.first_dep_gather_cycle,
          (unsigned long long)ev.final_writeback_cycle,
          (unsigned long long)ev.slot_release_cycle);
    }
    std::fclose(fp);
  }

  // 3. stalls.json
  {
    uint64_t agg_dot_busy = 0, agg_wait_key = 0, agg_rank_bp = 0;
    uint64_t agg_slot_wait = 0, agg_sram_wait = 0, agg_credit_wait = 0, agg_icnt_wait = 0;
    uint64_t agg_dots = 0, agg_rd = 0, agg_wr = 0;
    for (const auto &d : state.domains) {
      agg_dot_busy += d.scan_cycles;
      agg_wait_key += d.scanner_wait_key;
      agg_rank_bp += d.rank_backpressure;
      agg_slot_wait += d.slot_release_wait;
      agg_sram_wait += d.residency_wait;
      agg_credit_wait += d.credit_wait;
      agg_icnt_wait += d.icnt_full_wait;
      agg_dots += d.dot_count;
      agg_rd += d.rd;
      agg_wr += d.wr;
    }

    const std::string path = c.trace_dir + "/stalls.json";
    FILE *fp = std::fopen(path.c_str(), "w");
    require(fp != nullptr, "failed to open stalls.json");
    std::fprintf(
        fp,
        "{\n"
        "  \"gpu_tot_sim_cycle\": %llu,\n"
        "  \"scanner_dot_busy\": %llu,\n"
        "  \"scanner_wait_key\": %llu,\n"
        "  \"rank_backpressure\": %llu,\n"
        "  \"slot_release_wait\": %llu,\n"
        "  \"sram_residency_wait\": %llu,\n"
        "  \"credit_wait\": %llu,\n"
        "  \"icnt_full_wait\": %llu,\n"
        "  \"concurrent_dot_and_bf16_mma_cycles\": %llu,\n"
        "  \"concurrent_endpoint_and_bf16_mma_cycles\": %llu,\n"
        "  \"aggregate\": {\n"
        "    \"gpu_tot_sim_cycle\": %llu,\n"
        "    \"total_dots\": %llu,\n"
        "    \"mem_read_sector_bytes\": %llu,\n"
        "    \"mem_write_sector_bytes\": %llu,\n"
        "    \"scanner_dot_busy\": %llu,\n"
        "    \"scanner_wait_key\": %llu,\n"
        "    \"rank_backpressure\": %llu,\n"
        "    \"slot_release_wait\": %llu,\n"
        "    \"sram_residency_wait\": %llu,\n"
        "    \"credit_wait\": %llu,\n"
        "    \"icnt_full_wait\": %llu,\n"
        "    \"dot_mma_before_first_reply\": %llu,\n"
        "    \"concurrent_dot_and_bf16_mma_cycles\": %llu,\n"
        "    \"concurrent_endpoint_and_bf16_mma_cycles\": %llu\n"
        "  },\n"
        "  \"domains\": [\n",
        (unsigned long long)state.last_seen_cycle,
        (unsigned long long)agg_dot_busy,
        (unsigned long long)agg_wait_key,
        (unsigned long long)agg_rank_bp,
        (unsigned long long)agg_slot_wait,
        (unsigned long long)agg_sram_wait,
        (unsigned long long)agg_credit_wait,
        (unsigned long long)agg_icnt_wait,
        (unsigned long long)state.concurrent_dot_and_bf16_mma_cycles,
        (unsigned long long)state.concurrent_endpoint_and_bf16_mma_cycles,
        (unsigned long long)state.last_seen_cycle,
        (unsigned long long)agg_dots,
        (unsigned long long)agg_rd,
        (unsigned long long)agg_wr,
        (unsigned long long)agg_dot_busy,
        (unsigned long long)agg_wait_key,
        (unsigned long long)agg_rank_bp,
        (unsigned long long)agg_slot_wait,
        (unsigned long long)agg_sram_wait,
        (unsigned long long)agg_credit_wait,
        (unsigned long long)agg_icnt_wait,
        (unsigned long long)state.dot_mma_before_first_reply,
        (unsigned long long)state.concurrent_dot_and_bf16_mma_cycles,
        (unsigned long long)state.concurrent_endpoint_and_bf16_mma_cycles);
    for (std::size_t i = 0; i < state.domains.size(); ++i) {
      const Domain &d = state.domains[i];
      std::fprintf(
          fp,
          "    {\n"
          "      \"domain\": %u,\n"
          "      \"base_sm\": %u,\n"
          "      \"cycles\": %llu,\n"
          "      \"dots\": %llu,\n"
          "      \"scanner_dot_busy\": %llu,\n"
          "      \"scanner_wait_key\": %llu,\n"
          "      \"rank_backpressure\": %llu,\n"
          "      \"slot_release_wait\": %llu,\n"
          "      \"sram_residency_wait\": %llu,\n"
          "      \"credit_wait\": %llu,\n"
          "      \"icnt_full_wait\": %llu,\n"
          "      \"rank0_busy\": %llu,\n"
          "      \"rank1_busy\": %llu,\n"
          "      \"mem_read_sector_bytes\": %llu,\n"
          "      \"mem_write_sector_bytes\": %llu,\n"
          "      \"command_retries\": %llu,\n"
          "      \"fifo_high\": %llu,\n"
          "      \"key_fills\": %llu,\n"
          "      \"key_fill_bytes\": %llu,\n"
          "      \"key_absent\": %llu,\n"
          "      \"key_inflight\": %llu,\n"
          "      \"partial_issue\": %llu,\n"
          "      \"candidate_scores\": %llu,\n"
          "      \"reused_records\": %llu,\n"
          "      \"q_read\": %llu,\n"
          "      \"key_read\": %llu,\n"
          "      \"link_bytes\": %llu,\n"
          "      \"q_high\": %llu,\n"
          "      \"outstanding_high\": %u\n"
          "    }%s\n",
          d.domain_id, d.base,
          (unsigned long long)d.cycles,
          (unsigned long long)d.dot_count,
          (unsigned long long)d.scan_cycles,
          (unsigned long long)d.scanner_wait_key,
          (unsigned long long)d.rank_backpressure,
          (unsigned long long)d.slot_release_wait,
          (unsigned long long)d.residency_wait,
          (unsigned long long)d.credit_wait,
          (unsigned long long)d.icnt_full_wait,
          (unsigned long long)d.rank_cycles[0],
          (unsigned long long)d.rank_cycles[1],
          (unsigned long long)d.rd,
          (unsigned long long)d.wr,
          (unsigned long long)d.command_retries,
          (unsigned long long)d.fifo_high,
          (unsigned long long)d.key_fills,
          (unsigned long long)d.key_fill_bytes,
          (unsigned long long)d.key_absent,
          (unsigned long long)d.key_inflight,
          (unsigned long long)d.partial_issue,
          (unsigned long long)d.candidate_scores,
          (unsigned long long)d.reused_records,
          (unsigned long long)d.q_read,
          (unsigned long long)d.key_read,
          (unsigned long long)d.link_bytes,
          (unsigned long long)d.q_high,
          d.inflight_high,
          (i + 1 < state.domains.size()) ? "," : "");
    }
    std::fprintf(fp, "  ]\n}\n");
    std::fclose(fp);
  }

  // 4. timeline.csv
  {
    const std::string path = c.trace_dir + "/timeline.csv";
    FILE *fp = std::fopen(path.c_str(), "w");
    require(fp != nullptr, "failed to open timeline.csv");
    std::fprintf(
        fp,
        "cycle_start,cycle_end,active_index_groups,active_rank_groups,"
        "sm_bf16_mma_count,endpoint_dot_count,endpoint_dma_sectors\n");
    for (const auto &b : state.timeline) {
      const uint64_t c_start = b.window_idx * timeline_window;
      const uint64_t c_end = (b.window_idx + 1) * timeline_window;
      const std::string idx_str = format_group_set(b.index_groups);
      const std::string rnk_str = format_group_set(b.rank_groups);
      std::fprintf(
          fp, "%llu,%llu,%s,%s,%llu,%llu,%llu\n",
          (unsigned long long)c_start, (unsigned long long)c_end,
          idx_str.c_str(), rnk_str.c_str(),
          (unsigned long long)b.sm_bf16_mma_count,
          (unsigned long long)b.endpoint_dot_count,
          (unsigned long long)b.endpoint_dma_sectors);
    }
    std::fclose(fp);
  }
}

}  // namespace andante_b
