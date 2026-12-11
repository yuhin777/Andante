#include "engine.hpp"

#include "memory/l2.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace andante::sm120 {
namespace {

constexpr int64_t kInfCycle = std::numeric_limits<int64_t>::max();

enum class StepOutcome : uint8_t {
  AtExec = 0,
  Finished = 1,
  Issued = 2,
  Launch = 3,
  Dependency = 4,
  Barrier = 5,
  MemoryQueue = 6,
  UnitBusy = 7,
  IssueSlot = 8,
  Error = 9,
};

struct Int128 {
  int64_t hi = 0;
  uint64_t lo = 0;

  static Int128 from_i64(int64_t x) {
    return Int128{(x < 0) ? -1 : 0, static_cast<uint64_t>(x)};
  }

  static Int128 negate(Int128 a) {
    const uint64_t nlo = ~a.lo + uint64_t{1};
    const int64_t nhi = ~a.hi + ((nlo == uint64_t{0}) ? 1 : 0);
    return Int128{nhi, nlo};
  }

  static Int128 add(Int128 a, Int128 b) {
    const uint64_t slo = a.lo + b.lo;
    const int64_t carry = (slo < a.lo) ? 1 : 0;
    return Int128{a.hi + b.hi + carry, slo};
  }

  static Int128 mul_i64(int64_t a, int64_t b) {
    if (a == 0 || b == 0) {
      return Int128{0, 0};
    }
    const bool neg = (a < 0) != (b < 0);
    const uint64_t ua =
        (a < 0) ? (~static_cast<uint64_t>(a) + uint64_t{1}) : static_cast<uint64_t>(a);
    const uint64_t ub =
        (b < 0) ? (~static_cast<uint64_t>(b) + uint64_t{1}) : static_cast<uint64_t>(b);
    const uint64_t a0 = ua & uint64_t{0xffffffff};
    const uint64_t a1 = ua >> 32;
    const uint64_t b0 = ub & uint64_t{0xffffffff};
    const uint64_t b1 = ub >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid =
        (p00 >> 32) + (p01 & uint64_t{0xffffffff}) + (p10 & uint64_t{0xffffffff});
    const uint64_t rlo = (p00 & uint64_t{0xffffffff}) | (mid << 32);
    const uint64_t rhi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    Int128 res{static_cast<int64_t>(rhi), rlo};
    return neg ? negate(res) : res;
  }

  static bool lt(Int128 a, Int128 b) {
    if (a.hi != b.hi) {
      return a.hi < b.hi;
    }
    return a.lo < b.lo;
  }

  static bool gt(Int128 a, Int128 b) { return lt(b, a); }
};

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

enum class WarpStepStatus {
  Finished,
  DepTokBlocked,
  DepPanelBlocked,
  BarrierBlocked,
  AtExec,
  Error,
};

enum class SkippableState : uint8_t {
  None = 0,
  Launch = 1,
  Dependency = 2,
  Barrier = 3,
  MemoryQueue = 4,
  UnitBusy = 5,
};

enum class WarpFastState : uint8_t {
  Eval = 0,
  Launch = 1,
  Barrier = 2,
  UnitBusyIssue = 3,
  DepTok = 4,
  DepPanel = 5,
};

struct CoalescedSector {
  uint64_t addr = 0;
  uint32_t mask = 0;
  bool new_line = false;
};

struct HotOp {
  OpKind kind = OpKind::Issue;
  uint8_t has_deps = 0;  // 0=none, 1=deps_mask, 2=vector fallback
  uint8_t is_mem_op = 0;
  uint8_t is_smem_op = 0;
  uint8_t is_ca_load = 0;
  uint8_t is_exec = 0;
  uint8_t max_sectors = 0;
  uint8_t pure_issue = 0;
  uint8_t is_terminal_pure = 0;
  uint8_t smem_fast = 0;
  uint8_t lb_hit_ext = 1;
  uint8_t lb_end_post = 1;
  uint8_t zc_exec_sec = 0;
  uint8_t zc_reach_end = 1;
  uint8_t loop_zc_body_sec = 0;
  uint8_t loop_zc_body_reach = 1;
  uint8_t loop_zc_after_sec = 0;
  uint8_t loop_zc_after_reach = 1;
  uint8_t loop_body_ext[2]{1, 1};
  uint8_t loop_body_post[2]{0, 1};
  uint8_t loop_after_ext[2]{1, 1};
  uint8_t loop_after_post[2]{0, 1};
  int32_t a = 0;
  int32_t b = 0;
  int32_t c = -1;
  int32_t loop_end = 0;
  int32_t tmpl_full_warps = 0;
  int32_t smem_rounds_full = 0;
  int32_t smem_rounds_tail = 0;
  int64_t lb_after_fin = 0;
  int64_t loop_body_cyc[2]{0, 0};
  int64_t loop_after_cyc[2]{0, 0};
  uint64_t deps_mask = 0;
};

struct PureLane {
  int64_t* cptr;
  const HotOp* hops;
  uint64_t vis;
  uint64_t need;
  int64_t dep_since;
  int64_t tok_at;
  uint64_t tok_gen;
  uint32_t part_idx;
  int32_t pc;
  int32_t rem;
  int32_t interval;
  int32_t lat;
  int32_t c;
  int32_t tok_slot;
  int32_t loc_pend;
  uint8_t waiting;
  uint8_t wait_exec;
  uint8_t is_mem;
};

struct SmDeferState {
  uint64_t mask = 0;
  int64_t since[64]{};
  int64_t until[64]{};
  int64_t min_until = kInfCycle;
};

struct LoopFrame {
  int32_t loop_op_idx = 0;
  int32_t body_start = 0;
  int32_t body_end = 0;
  int64_t iter = 0;
  int64_t remaining = 0;
};

struct WarpState {
  int64_t barrier_eligible_at = kInfCycle;
  int64_t unit_blocked_until = 0;
  int64_t cached_pure_tail_lb = -1;
  int32_t warp_idx = 0;
  int32_t role_idx = 0;
  int32_t partition = 0;
  uint32_t part_slot = 0;
  int32_t pc = 0;
  int32_t role_end = 0;
  int32_t boundary_pc = 0;
  int32_t cached_slot = 0;
  int32_t cached_ca_misses = 0;
  bool finished = false;
  bool waiting_barrier = false;
  bool slot_cached = false;
  bool mem_cached = false;
  bool smem_cached = false;

  int64_t cached_smem_interval = 0;
  int64_t cached_smem_latency = 0;
  int64_t group_idx = 0;
  int64_t pending_tokens = 0;
  int64_t cached_useful_bytes = 0;
  std::vector<CoalescedSector> cached_sectors;

  uint64_t visible_mask = 0;
  bool use_token_mask = false;
  std::vector<uint8_t> slot_visible;
  std::vector<uint64_t> slot_gen;
  std::vector<uint64_t> slot_write_gen;
  std::vector<uint64_t> slot_read_gen;
  std::vector<LoopFrame> loop_stack;
};

inline void invalidate_warp_step_caches(WarpState& w) {
  w.slot_cached = false;
  w.mem_cached = false;
  w.smem_cached = false;
  w.unit_blocked_until = 0;
  w.cached_pure_tail_lb = -1;
}

struct BarrierState {
  std::vector<int32_t> open_waiters;
};

struct PanelSlot {
  uint64_t gen = 0;
  int64_t free_at = 0;
  bool committed = false;
  bool commit_scheduled = false;
  bool free_scheduled = false;
  bool data_ready = false;
  int64_t producers_arrived = 0;
  int64_t expected_producers = 0;
  int64_t readers_arrived = 0;
  int64_t expected_readers = 0;
  int64_t pending_copies = 0;
};

struct CtaState {
  const HotOp* hot_ops = nullptr;
  int32_t sm_idx = 0;
  int32_t grid_idx = 0;
  int32_t template_idx = 0;
  int64_t cta_idx = 0;
  uint64_t admission_seq = 0;
  int64_t eligible_at = 0;
  int64_t unfinished_warps = 0;
  int64_t total_pending_tokens = 0;
  int64_t pending_async_ops = 0;
  int64_t pending_panel_events = 0;
  uint64_t used_part_mask = 0;
  std::vector<uint32_t> used_parts_large;
  std::vector<WarpState> warps;
  std::vector<BarrierState> barriers;
  std::vector<PanelSlot> panel_slots;
};

struct alignas(64) WarpHot {
  int64_t block_until = 0;
  CtaState* cta = nullptr;
  WarpState* warp = nullptr;
  int64_t* cached_unit_ptr = nullptr;
  int32_t cached_interval = 0;
  int32_t cached_latency = 0;
  int32_t cached_c = -1;
  int32_t group_rem = 0;
  int32_t template_idx = 0;
  WarpFastState fast_state = WarpFastState::Eval;
  uint8_t at_exec = 0;
  SkippableState last_skippable = SkippableState::None;
  uint8_t finished = 0;
  uint8_t is_mem_op = 0;
  uint8_t deps_pending = 0;
  uint8_t sleeping = 0;
  uint8_t pad_[5]{};
};
static_assert(sizeof(WarpHot) == 64, "WarpHot must fit one cache line");

struct PendingBarrierRelease {
  CtaState* cta = nullptr;
  int64_t participant_warps = 0;
  std::vector<int32_t> warp_indices;
};

struct TokenEvent {
  int64_t cycle = 0;
  CtaState* cta = nullptr;
  int32_t warp_idx = 0;
  int32_t slot = -1;
  uint64_t gen = 0;

  bool operator>(const TokenEvent& other) const { return cycle > other.cycle; }
};

enum class PanelEventKind : uint8_t {
  Commit = 0,
  CopyComplete = 1,
  Free = 2,
};

struct PanelEvent {
  int64_t cycle = 0;
  PanelEventKind kind = PanelEventKind::Commit;
  CtaState* cta = nullptr;
  int32_t slot_idx = 0;
  uint64_t gen = 0;

  bool operator>(const PanelEvent& other) const {
    if (cycle != other.cycle) {
      return cycle > other.cycle;
    }
    return static_cast<uint8_t>(kind) > static_cast<uint8_t>(other.kind);
  }
};

struct SmWakeEvent {
  int64_t cycle = 0;
  int32_t sm_idx = 0;
  uint64_t sched_gen = 0;

  bool operator>(const SmWakeEvent& other) const { return cycle > other.cycle; }
};

struct GridDispatchEvent {
  int64_t cycle = 0;
  int32_t grid_idx = 0;

  bool operator>(const GridDispatchEvent& other) const {
    if (cycle != other.cycle) {
      return cycle > other.cycle;
    }
    return grid_idx > other.grid_idx;
  }
};

struct PortSector {
  uint64_t addr = 0;
  int64_t push_cycle = 0;
  uint32_t write_mask = 0;
  uint32_t mem_op_id = 0;
  uint64_t l1_fill_id = 0;
  bool is_write = false;
  bool new_line = false;
  bool is_last = false;
  bool is_ca_load = false;
};

struct PendingMemOp {
  CtaState* cta = nullptr;
  uint64_t gen = 0;
  int64_t max_ret = 0;
  int32_t warp_idx = 0;
  int32_t slot = -1;
  int32_t part_idx = 0;
  int32_t panel_slot = 0;
  int32_t pending_resolutions = 0;
  bool is_cp_async = false;
  bool is_ca_load = false;
};

struct L1Waiter {
  uint32_t mop_id = 0;
  int64_t hit_floor = 0;
};

struct L1Sector {
  int64_t ready_at = 0;
  uint64_t fill_id = 0;
  bool valid = false;
};

struct L1Line {
  uint64_t tag = 0;
  L1Sector sectors[4]{};

  bool has_pending_fill(int64_t now) const {
    for (int i = 0; i < 4; ++i) {
      if (sectors[i].valid && sectors[i].ready_at > now) {
        return true;
      }
    }
    return false;
  }
};

struct SmL1Cache {
  L1DProfile cfg;
  uint64_t set_mask = 0;
  std::vector<L1Line> lines_flat;
  std::vector<uint8_t> set_counts;
  std::unordered_map<uint64_t, std::vector<L1Waiter>> waiters;
  uint64_t next_fill_id = 1;
  int64_t hits = 0;
  int64_t merges = 0;
  int64_t misses = 0;

  void init(const L1DProfile& l1_cfg) {
    cfg = l1_cfg;
    set_mask = static_cast<uint64_t>(cfg.sets) - uint64_t{1};
    lines_flat.assign(static_cast<std::size_t>(cfg.sets) * static_cast<std::size_t>(cfg.ways),
                      L1Line{});
    set_counts.assign(static_cast<std::size_t>(cfg.sets), uint8_t{0});
    waiters.clear();
    next_fill_id = 1;
    hits = 0;
    merges = 0;
    misses = 0;
  }

  bool enabled() const { return !set_counts.empty() && cfg.smem_total_bytes > 0; }

  int32_t active_ways(int64_t smem_used) const {
    if (cfg.smem_total_bytes <= 0) {
      return 0;
    }
    const int64_t avail = cfg.smem_total_bytes - smem_used;
    if (avail <= 0) {
      return 0;
    }
    const int64_t by_smem = avail / (cfg.sets * int64_t{128});
    return static_cast<int32_t>(std::min<int64_t>(cfg.ways, by_smem));
  }

  static void promote_line(L1Line* ways, int32_t pos) {
    if (pos <= 0) {
      return;
    }
    const L1Line target = ways[pos];
    for (int32_t i = pos; i > 0; --i) {
      ways[i] = ways[i - 1];
    }
    ways[0] = target;
  }

  bool shrink_to_active_ways(int64_t smem_used) {
    const int32_t aw = active_ways(smem_used);
    bool dropped_any = false;
    for (std::size_t s = 0; s < set_counts.size(); ++s) {
      if (static_cast<int32_t>(set_counts[s]) > aw) {
        set_counts[s] = static_cast<uint8_t>(aw);
        dropped_any = true;
      }
    }
    return dropped_any;
  }

  int64_t count_misses(int64_t smem_used, const std::vector<CoalescedSector>& sectors) const {
    const int32_t aw = active_ways(smem_used);
    if (aw == 0) {
      return static_cast<int64_t>(sectors.size());
    }
    const std::size_t ways_cap = static_cast<std::size_t>(cfg.ways);
    int64_t miss_cnt = 0;
    for (const CoalescedSector& cs : sectors) {
      const std::size_t s_idx = static_cast<std::size_t>((cs.addr >> 7) & set_mask);
      const uint64_t tag = cs.addr & ~uint64_t{127};
      const uint32_t sec_num = static_cast<uint32_t>((cs.addr >> 5) & uint64_t{3});
      const int32_t limit = std::min<int32_t>(static_cast<int32_t>(set_counts[s_idx]), aw);
      const L1Line* ways = lines_flat.data() + s_idx * ways_cap;
      bool hit = false;
      for (int32_t idx = 0; idx < limit; ++idx) {
        if (ways[idx].tag == tag) {
          hit = ways[idx].sectors[sec_num].valid;
          break;
        }
      }
      if (!hit) {
        ++miss_cnt;
      }
    }
    return miss_cnt;
  }

  void resolve_fill(uint64_t sec_addr,
                    uint64_t fill_id,
                    int64_t ret_cycle,
                    int64_t smem_used,
                    std::vector<L1Waiter>& out_waiters) {
    out_waiters.clear();
    if (fill_id == uint64_t{0}) {
      return;
    }
    const int32_t aw = active_ways(smem_used);
    if (aw > 0) {
      const std::size_t s_idx = static_cast<std::size_t>((sec_addr >> 7) & set_mask);
      const uint64_t tag = sec_addr & ~uint64_t{127};
      const uint32_t sec_num = static_cast<uint32_t>((sec_addr >> 5) & uint64_t{3});
      const int32_t limit = std::min<int32_t>(static_cast<int32_t>(set_counts[s_idx]), aw);
      const std::size_t ways_cap = static_cast<std::size_t>(cfg.ways);
      L1Line* ways = lines_flat.data() + s_idx * ways_cap;
      for (int32_t idx = 0; idx < limit; ++idx) {
        if (ways[idx].tag == tag) {
          L1Sector& sec = ways[idx].sectors[sec_num];
          if (sec.valid && sec.fill_id == fill_id) {
            sec.ready_at = ret_cycle;
          }
          break;
        }
      }
    }
    if (!waiters.empty()) {
      auto it = waiters.find(fill_id);
      if (it != waiters.end()) {
        out_waiters = std::move(it->second);
        waiters.erase(it);
      }
    }
  }

  bool write_invalidate(int64_t smem_used, const std::vector<CoalescedSector>& sectors) {
    if (!enabled()) {
      return false;
    }
    const int32_t aw = active_ways(smem_used);
    if (aw == 0) {
      return false;
    }
    const std::size_t ways_cap = static_cast<std::size_t>(cfg.ways);
    bool invalidated_any = false;
    for (const CoalescedSector& cs : sectors) {
      const std::size_t s_idx = static_cast<std::size_t>((cs.addr >> 7) & set_mask);
      const uint64_t tag = cs.addr & ~uint64_t{127};
      const uint32_t sec_num = static_cast<uint32_t>((cs.addr >> 5) & uint64_t{3});
      const int32_t limit = std::min<int32_t>(static_cast<int32_t>(set_counts[s_idx]), aw);
      L1Line* ways = lines_flat.data() + s_idx * ways_cap;
      for (int32_t idx = 0; idx < limit; ++idx) {
        if (ways[idx].tag == tag) {
          L1Sector& sec = ways[idx].sectors[sec_num];
          if (sec.valid) {
            invalidated_any = true;
          }
          sec.valid = false;
          sec.ready_at = 0;
          sec.fill_id = 0;
          break;
        }
      }
    }
    return invalidated_any;
  }
};

struct SmRequestPort {
  std::vector<PortSector> ring;
  std::size_t mask = 0;
  std::size_t head = 0;
  std::size_t count = 0;
  int64_t next_q = 0;
  uint64_t retry_at = 0;

  void init(int64_t max_capacity) {
    const std::size_t target =
        std::min<std::size_t>(static_cast<std::size_t>(max_capacity), std::size_t{1024});
    std::size_t cap = 32;
    while (cap < target) {
      cap <<= 1;
    }
    ring.resize(cap);
    mask = cap - std::size_t{1};
    head = 0;
    count = 0;
    next_q = 0;
    retry_at = 0;
  }

  bool empty() const { return count == std::size_t{0}; }

  int64_t queued_sectors() const { return static_cast<int64_t>(count); }

  const PortSector& front() const { return ring[head]; }

  void push_back(const PortSector& sec, int64_t) {
    if (count == ring.size()) {
      const std::size_t old_sz = ring.size();
      const std::size_t new_cap = (old_sz == 0) ? std::size_t{64} : (old_sz * 2);
      std::vector<PortSector> grown(new_cap);
      for (std::size_t i = 0; i < count; ++i) {
        grown[i] = ring[(head + i) & mask];
      }
      ring.swap(grown);
      mask = new_cap - std::size_t{1};
      head = 0;
    }
    ring[(head + count) & mask] = sec;
    ++count;
  }

  void pop_front() {
    head = (head + std::size_t{1}) & mask;
    --count;
  }
};

struct PartUnitRef {
  int64_t* single_free = nullptr;
  int64_t* insts = nullptr;
  int32_t inst_count = 0;
  int32_t interval = 0;
  int64_t latency = 0;
};

struct PartitionState {
  std::vector<WarpHot> hot;
  std::size_t rr_pos = 0;  // Round-robin upper-bound index in [0 .. hot.size()].
  uint64_t active_mask = 0;
  bool use_sleep_mask = true;
  std::vector<PartUnitRef> unit_refs;

  bool dirty = false;
  bool frozen = false;
  bool frozen_has_memq = false;
  bool frozen_has_cp = false;
  bool frozen_has_ca = false;
  bool in_memq_list = false;
  bool in_ub_mem_list = false;
  bool in_ca_list = false;
  bool pure_has_mem = false;
  int64_t frozen_since = 0;
  // -1: empty, >= 0: all warps share this template, -2: mixed templates.
  int32_t uniform_template_idx = -1;
  uint32_t dep_panel_count = 0;
  // Bytes 0..4: Launch, Dependency, Barrier, MemoryQueue, UnitBusy
  uint64_t frozen_packed = 0;
  int64_t frozen_counts[5]{};
  int64_t frozen_unit_busy_max_sec = 0;
  int64_t frozen_memq_min_sec = kInfCycle;
  int64_t pure_until = -1;
  int64_t pure_port_ver = -1;
  int64_t pure_outer_now = -1;
  std::vector<TokenEvent> toks;
  int64_t min_tok = kInfCycle;
};

struct SmState {
  int64_t blocks_used = 0;
  int64_t warps_used = 0;
  int64_t smem_used = 0;
  std::vector<int64_t> part_regs_used;

  int64_t pending_blocks_return = 0;
  int64_t pending_warps_return = 0;
  int64_t pending_smem_return = 0;
  std::vector<int64_t> pending_part_regs_return;

  uint64_t next_admission_seq = 0;
  std::vector<std::unique_ptr<CtaState>> resident_ctas;
  std::vector<PartitionState> partitions;
  uint64_t dirty_part_lo = 0;
  std::vector<uint64_t> dirty_part_extra;
  std::vector<uint32_t> memq_frozen_parts;
  std::vector<uint32_t> unit_busy_mem_frozen_parts;
  std::vector<uint32_t> ca_frozen_parts;
  std::vector<uint32_t> wake_next_cycle_parts;

  std::vector<int64_t> unit_pool;
  std::vector<std::size_t> sm_unit_off;
  std::vector<std::size_t> part_unit_off;
  SmRequestPort port;
  SmL1Cache l1;

  std::vector<int64_t> part_wake_at;
  std::vector<PanelEvent> panel_heap;
  std::vector<PendingBarrierRelease> pending_barrier_releases;
  int64_t next_cycle = kInfCycle;
  int64_t retire_cycle = kInfCycle;
  int64_t err_cycle = kInfCycle;
  int64_t phase1_done_at = -1;
  int64_t earliest_phase1_cycle = kInfCycle;
  int64_t next_heap_cycle = kInfCycle;
  int64_t min_part_wake = kInfCycle;
  int64_t min_tok = kInfCycle;
  int64_t port_state_ver = 0;
  int64_t cur_mop_max_ret = 0;
  uint64_t port_sched_gen = 0;
  int64_t last_active_cycle = 0;
  int64_t last_grant_cycle = -1;
  uint64_t sched_gen = 0;
  uint64_t checked_tmpl_version = 0;
  bool cached_can_accept = false;
  bool any_retirable_flag = false;
  SmDeferState defer;
  std::string pending_err;
};

inline void push_part_token_active(SmState& sm,
                                   PartitionState& part,
                                   const TokenEvent& ev) {
  part.toks.push_back(ev);
  if (part.pure_until > ev.cycle) {
    part.pure_until = -1;
  }
  if (ev.cycle < part.min_tok) {
    part.min_tok = ev.cycle;
    if (ev.cycle < sm.min_tok) {
      sm.min_tok = ev.cycle;
    }
    if (ev.cycle < sm.earliest_phase1_cycle) {
      sm.earliest_phase1_cycle = ev.cycle;
    }
  }
}

inline void push_part_token(SmState& sm,
                            PartitionState& part,
                            int32_t p_i32,
                            const TokenEvent& ev) {
  part.toks.push_back(ev);
  if (part.pure_until > ev.cycle) {
    part.pure_until = -1;
  }
  const uint64_t pbit =
      (p_i32 < 64) ? (uint64_t{1} << static_cast<uint32_t>(p_i32)) : uint64_t{0};
  const bool is_def = (sm.defer.mask & pbit) != uint64_t{0};
  if (is_def && ev.cycle < sm.defer.until[p_i32]) {
    sm.defer.until[p_i32] = ev.cycle;
    if (ev.cycle < sm.defer.min_until) {
      sm.defer.min_until = ev.cycle;
    }
  }
  if (ev.cycle < part.min_tok) {
    part.min_tok = ev.cycle;
    if (part.frozen && ev.cycle < sm.part_wake_at[static_cast<std::size_t>(p_i32)]) {
      sm.part_wake_at[static_cast<std::size_t>(p_i32)] = ev.cycle;
      if (ev.cycle < sm.min_part_wake) {
        sm.min_part_wake = ev.cycle;
      }
    }
    if (!is_def) {
      if (ev.cycle < sm.min_tok) {
        sm.min_tok = ev.cycle;
      }
      if (ev.cycle < sm.earliest_phase1_cycle) {
        sm.earliest_phase1_cycle = ev.cycle;
      }
    }
  }
  if (ev.cycle == sm.phase1_done_at) {
    sm.phase1_done_at = -1;
  }
}

inline void push_sm_panel(SmState& sm, const PanelEvent& ev) {
  sm.panel_heap.push_back(ev);
  std::push_heap(sm.panel_heap.begin(), sm.panel_heap.end(), std::greater<PanelEvent>{});
  if (ev.cycle < sm.next_heap_cycle) {
    sm.next_heap_cycle = ev.cycle;
  }
  if (ev.cycle < sm.earliest_phase1_cycle) {
    sm.earliest_phase1_cycle = ev.cycle;
  }
  if (ev.cycle == sm.phase1_done_at) {
    sm.phase1_done_at = -1;
  }
}

struct GridRuntime {
  int64_t remaining_deps = 0;
  std::vector<int32_t> dependents;
  bool launchable = false;
  int64_t ctas_dispatched = 0;
  int64_t ctas_retired = 0;
  int64_t start_cycle = -1;
  int64_t end_cycle = -1;
  bool completed = false;
};

bool cta_ready_to_retire(const CtaState& cta) {
  return cta.unfinished_warps == 0 && cta.total_pending_tokens == 0 &&
         cta.pending_async_ops == 0 && cta.pending_panel_events == 0;
}

bool eval_index_spec(const LoweredPlan& plan,
                     const IndexSpec& spec,
                     const CtaState& cta,
                     const WarpState& warp,
                     int64_t lane,
                     const char* what,
                     int64_t& val_out,
                     std::string& err) {
  const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(spec.array)];
  if (spec.safe_i64) {
    const int64_t cta_q =
        spec.cta_div_is_pow2
            ? static_cast<int64_t>(static_cast<uint64_t>(cta.cta_idx) >> spec.cta_div_shift)
            : (cta.cta_idx / spec.cta_div);
    int64_t idx = spec.offset + spec.cta * cta_q +
                  spec.warp * static_cast<int64_t>(warp.warp_idx) + spec.lane * lane;
    for (std::size_t k = 0; k < spec.loop_coeffs.size(); ++k) {
      idx += spec.loop_coeffs[k] * warp.loop_stack[k].iter;
    }
    if (idx < 0 || idx >= arr.numel) {
      err = "template " + std::to_string(cta.template_idx) + " role " +
            std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) + ": " + what +
            " array " + std::to_string(spec.array) + " index out of bounds [0, " +
            std::to_string(arr.numel) + ")";
      return false;
    }
    const std::size_t u_idx = static_cast<std::size_t>(idx);
    val_out = (arr.dtype == ArrayDtype::Int32) ? static_cast<int64_t>(arr.i32[u_idx])
                                               : arr.i64[u_idx];
    return true;
  }

  Int128 idx = Int128::from_i64(spec.offset);
  idx = Int128::add(idx, Int128::mul_i64(spec.cta, cta.cta_idx / spec.cta_div));
  idx = Int128::add(idx, Int128::mul_i64(spec.warp, static_cast<int64_t>(warp.warp_idx)));
  idx = Int128::add(idx, Int128::mul_i64(spec.lane, lane));
  for (std::size_t k = 0; k < spec.loop_coeffs.size(); ++k) {
    idx = Int128::add(idx, Int128::mul_i64(spec.loop_coeffs[k], warp.loop_stack[k].iter));
  }

  if (Int128::lt(idx, Int128::from_i64(0)) ||
      !Int128::lt(idx, Int128::from_i64(arr.numel))) {
    err = "template " + std::to_string(cta.template_idx) + " role " +
          std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) + ": " + what +
          " array " + std::to_string(spec.array) + " index out of bounds [0, " +
          std::to_string(arr.numel) + ")";
    return false;
  }

  const std::size_t u_idx = static_cast<std::size_t>(idx.lo);
  val_out = (arr.dtype == ArrayDtype::Int32) ? static_cast<int64_t>(arr.i32[u_idx])
                                             : arr.i64[u_idx];
  return true;
}

bool eval_slot_spec(const SlotSpec& spec,
                    const CtaState& cta,
                    const WarpState& warp,
                    int32_t& slot_out,
                    std::string& err) {
  const int64_t loop_term =
      (spec.loop < 0)
          ? int64_t{0}
          : ((warp.loop_stack[static_cast<std::size_t>(spec.loop)].iter + spec.offset) %
             spec.mod);
  const int64_t s = spec.base + spec.warp * static_cast<int64_t>(warp.warp_idx) + loop_term;
  if (s < 0 || s >= static_cast<int64_t>(cta.panel_slots.size())) {
    err = "template " + std::to_string(cta.template_idx) + " role " +
          std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
          ": panel slot (" + std::to_string(s) + ") out of bounds";
    return false;
  }
  slot_out = static_cast<int32_t>(s);
  return true;
}

inline void coalesce_emit(std::vector<CoalescedSector>& out,
                          uint64_t sa,
                          uint32_t mask,
                          bool& already_strict_sorted,
                          uint64_t& prev_sec_addr) {
  const std::size_t sz = out.size();
  if (sz > std::size_t{0} && out[sz - std::size_t{1}].addr == sa) {
    out[sz - std::size_t{1}].mask |= mask;
    return;
  }
  if (sz > std::size_t{0} && sa <= prev_sec_addr) {
    already_strict_sorted = false;
  }
  prev_sec_addr = sa;
  out.push_back(CoalescedSector{sa, mask, false});
}

bool coalesce_mem_op(const LoweredPlan& plan,
                     const BufferSpec& buf,
                     const TemplateSpec& tmpl,
                     const OpSpec& op,
                     const CtaState& cta,
                     const WarpState& warp,
                     std::vector<CoalescedSector>& out_sectors,
                     int64_t& out_useful_bytes,
                     std::string& err) {
  out_sectors.clear();
  int64_t lanes_val = op.mem.lanes;
  if (op.mem.lanes_is_idx) {
    if (!eval_index_spec(plan, op.mem.lanes_idx, cta, warp, 0, "lanes", lanes_val, err)) {
      return false;
    }
    const int64_t max_allowed =
        (op.kind == OpKind::CpAsync && op.mem.bytes > 16) ? int64_t{1} : int64_t{32};
    if (lanes_val < 0 || lanes_val > max_allowed) {
      err = "template " + std::to_string(cta.template_idx) + " role " +
            std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
            ": runtime lanes (" + std::to_string(lanes_val) + ") outside [0, " +
            std::to_string(max_allowed) + "]";
      return false;
    }
  }

  const int64_t threads_in_warp =
      std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * warp.warp_idx));
  const int64_t active_lanes = std::min<int64_t>(lanes_val, threads_in_warp);
  out_useful_bytes = active_lanes * op.mem.bytes;
  if (active_lanes == 0) {
    return true;
  }

  const IndexSpec& g_spec = op.mem.gather.index;
  const ArraySpec* g_arr =
      op.mem.has_gather ? &plan.arrays[static_cast<std::size_t>(g_spec.array)] : nullptr;
  int64_t g_base_i64 = 0;
  Int128 g_base_128{};
  if (op.mem.has_gather) {
    if (g_spec.safe_i64) {
      const int64_t g_cta_q =
          g_spec.cta_div_is_pow2
              ? static_cast<int64_t>(static_cast<uint64_t>(cta.cta_idx) >> g_spec.cta_div_shift)
              : (cta.cta_idx / g_spec.cta_div);
      g_base_i64 = g_spec.offset + g_spec.cta * g_cta_q +
                   g_spec.warp * static_cast<int64_t>(warp.warp_idx);
      for (std::size_t k = 0; k < g_spec.loop_coeffs.size(); ++k) {
        g_base_i64 += g_spec.loop_coeffs[k] * warp.loop_stack[k].iter;
      }
    } else {
      g_base_128 = Int128::from_i64(g_spec.offset);
      g_base_128 =
          Int128::add(g_base_128, Int128::mul_i64(g_spec.cta, cta.cta_idx / g_spec.cta_div));
      g_base_128 = Int128::add(
          g_base_128, Int128::mul_i64(g_spec.warp, static_cast<int64_t>(warp.warp_idx)));
      for (std::size_t k = 0; k < g_spec.loop_coeffs.size(); ++k) {
        g_base_128 =
            Int128::add(g_base_128, Int128::mul_i64(g_spec.loop_coeffs[k], warp.loop_stack[k].iter));
      }
    }
  }
  auto eval_gather_val = [&](int64_t lane_arg, int64_t& val_out) -> bool {
    std::size_t u_idx = 0;
    if (g_spec.safe_i64) {
      const int64_t g_idx = g_base_i64 + g_spec.lane * lane_arg;
      if (g_idx < 0 || g_idx >= g_arr->numel) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) + ": gather array " +
              std::to_string(g_spec.array) + " index out of bounds [0, " +
              std::to_string(g_arr->numel) + ")";
        return false;
      }
      u_idx = static_cast<std::size_t>(g_idx);
    } else {
      const Int128 idx128 = Int128::add(g_base_128, Int128::mul_i64(g_spec.lane, lane_arg));
      if (Int128::lt(idx128, Int128::from_i64(0)) ||
          !Int128::lt(idx128, Int128::from_i64(g_arr->numel))) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) + ": gather array " +
              std::to_string(g_spec.array) + " index out of bounds [0, " +
              std::to_string(g_arr->numel) + ")";
        return false;
      }
      u_idx = static_cast<std::size_t>(idx128.lo);
    }
    val_out = (g_arr->dtype == ArrayDtype::Int32) ? static_cast<int64_t>(g_arr->i32[u_idx])
                                                  : g_arr->i64[u_idx];
    return true;
  };

  const uint64_t ubytes = static_cast<uint64_t>(op.mem.bytes);
  bool already_strict_sorted = true;
  uint64_t prev_sec_addr = 0;
  if (out_sectors.capacity() < std::size_t{32}) {
    out_sectors.reserve(std::size_t{32});
  }

  if (op.mem.safe_i64) {
    int64_t base = buf.base + op.mem.offset + op.mem.cta * cta.cta_idx +
                   op.mem.warp * static_cast<int64_t>(warp.warp_idx);
    for (std::size_t k = 0; k < op.mem.loop_coeffs.size(); ++k) {
      base += op.mem.loop_coeffs[k] * warp.loop_stack[k].iter;
    }
    const int64_t buf_end = buf.base + buf.bytes;
    const uint64_t div_mask =
        op.mem.gather.div_is_pow2
            ? (static_cast<uint64_t>(op.mem.gather.div_val) - uint64_t{1})
            : uint64_t{0};
    bool lane_has_gather = op.mem.has_gather;
    if (lane_has_gather && g_spec.safe_i64 && g_spec.lane == 0) {
      if (g_base_i64 < 0 || g_base_i64 >= g_arr->numel) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) + ": gather array " +
              std::to_string(g_spec.array) + " index out of bounds [0, " +
              std::to_string(g_arr->numel) + ")";
        return false;
      }
      const std::size_t u_idx = static_cast<std::size_t>(g_base_i64);
      const int64_t gval = (g_arr->dtype == ArrayDtype::Int32)
                               ? static_cast<int64_t>(g_arr->i32[u_idx])
                               : g_arr->i64[u_idx];
      if (gval < 0) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
              ": negative gather value (" + std::to_string(gval) + ")";
        return false;
      }
      int64_t q = 0;
      int64_t r = 0;
      if (op.mem.gather.div_is_pow2) {
        const uint64_t ug = static_cast<uint64_t>(gval);
        q = static_cast<int64_t>(ug >> op.mem.gather.div_shift);
        r = static_cast<int64_t>(ug & div_mask);
      } else {
        q = gval / op.mem.gather.div_val;
        r = gval % op.mem.gather.div_val;
      }
      base += q * op.mem.gather.mul_q + r * op.mem.gather.mul_r;
      lane_has_gather = false;
    }

    if (!lane_has_gather) {
      const int64_t end_lane_addr = base + op.mem.lane * (active_lanes - int64_t{1});
      const int64_t min_addr = (op.mem.lane >= 0) ? base : end_lane_addr;
      const int64_t max_addr = (op.mem.lane >= 0) ? end_lane_addr : base;
      if (min_addr < buf.base || max_addr + op.mem.bytes > buf_end) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
              ": runtime memory access out of buffer " + std::to_string(op.b) + " bounds";
        return false;
      }
      const uint64_t u_start = static_cast<uint64_t>(base);
      if (op.mem.lane == 0 || active_lanes == 1) {
        const uint64_t uoff = u_start & uint64_t{31};
        if (ubytes <= uint64_t{16} && uoff + ubytes <= uint64_t{32}) {
          const uint32_t mask =
              ((uint32_t{1} << static_cast<uint32_t>(ubytes)) - 1u) << static_cast<uint32_t>(uoff);
          out_sectors.push_back(CoalescedSector{u_start & ~uint64_t{31}, mask, true});
          return true;
        }
        if (uoff == uint64_t{0} && (ubytes & uint64_t{31}) == uint64_t{0}) {
          const std::size_t nsec = static_cast<std::size_t>(ubytes >> 5);
          out_sectors.resize(nsec);
          uint64_t sa = u_start;
          uint64_t prev_line = 0;
          for (std::size_t k = 0; k < nsec; ++k) {
            const uint64_t line_addr = sa & ~uint64_t{127};
            const bool nl = (k == std::size_t{0}) || (line_addr != prev_line);
            prev_line = line_addr;
            out_sectors[k] = CoalescedSector{sa, 0xffffffffu, nl};
            sa += uint64_t{32};
          }
          return true;
        }
        const uint64_t uend = u_start + ubytes - uint64_t{1};
        const uint64_t sec_start = u_start >> 5;
        const uint64_t sec_end = uend >> 5;
        uint64_t prev_line = 0;
        for (uint64_t s = sec_start; s <= sec_end; ++s) {
          const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uoff) : 0u;
          const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
          const uint32_t len = hi - lo + 1u;
          const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
          const uint64_t sa = s << 5;
          const uint64_t line_addr = sa & ~uint64_t{127};
          const bool nl = (s == sec_start) || (line_addr != prev_line);
          prev_line = line_addr;
          out_sectors.push_back(CoalescedSector{sa, mask, nl});
        }
        return true;
      }
      if (ubytes <= uint64_t{16} && op.mem.lane > 0 &&
          static_cast<uint64_t>(op.mem.lane) == ubytes &&
          (u_start & (ubytes - uint64_t{1})) == uint64_t{0}) {
        const uint64_t uend = u_start + static_cast<uint64_t>(active_lanes) * ubytes - uint64_t{1};
        const uint64_t sec_start = u_start >> 5;
        const uint64_t sec_end = uend >> 5;
        const uint64_t uoff = u_start & uint64_t{31};
        uint64_t prev_line = 0;
        for (uint64_t s = sec_start; s <= sec_end; ++s) {
          const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uoff) : 0u;
          const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
          const uint32_t len = hi - lo + 1u;
          const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
          const uint64_t sa = s << 5;
          const uint64_t line_addr = sa & ~uint64_t{127};
          const bool nl = (s == sec_start) || (line_addr != prev_line);
          prev_line = line_addr;
          out_sectors.push_back(CoalescedSector{sa, mask, nl});
        }
        return true;
      }
      for (int64_t l = 0; l < active_lanes; ++l) {
        const uint64_t uaddr = static_cast<uint64_t>(base + op.mem.lane * l);
        const uint64_t uoff = uaddr & uint64_t{31};
        if (ubytes <= uint64_t{16} && uoff + ubytes <= uint64_t{32}) {
          const uint32_t mask =
              ((uint32_t{1} << static_cast<uint32_t>(ubytes)) - 1u) << static_cast<uint32_t>(uoff);
          coalesce_emit(
              out_sectors, uaddr & ~uint64_t{31}, mask, already_strict_sorted, prev_sec_addr);
        } else {
          const uint64_t uend = uaddr + ubytes - uint64_t{1};
          const uint64_t sec_start = uaddr >> 5;
          const uint64_t sec_end = uend >> 5;
          for (uint64_t s = sec_start; s <= sec_end; ++s) {
            const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uoff) : 0u;
            const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
            const uint32_t len = hi - lo + 1u;
            const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
            coalesce_emit(out_sectors, s << 5, mask, already_strict_sorted, prev_sec_addr);
          }
        }
      }
    } else {
      const bool gather_fast_i64 = g_spec.safe_i64;
      const int64_t g_numel = gather_fast_i64 ? g_arr->numel : int64_t{0};
      const bool g_is_i32 = (gather_fast_i64 && g_arr->dtype == ArrayDtype::Int32);
      const int32_t* const g_i32 = g_is_i32 ? g_arr->i32.data() : nullptr;
      const int64_t* const g_i64 = (gather_fast_i64 && !g_is_i32) ? g_arr->i64.data() : nullptr;

      for (int64_t l = 0; l < active_lanes; ++l) {
        int64_t addr = base + op.mem.lane * l;
        int64_t gval = 0;
        if (gather_fast_i64) {
          const int64_t g_idx = g_base_i64 + g_spec.lane * l;
          if (g_idx < 0 || g_idx >= g_numel) {
            err = "template " + std::to_string(cta.template_idx) + " role " +
                  std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                  ": gather array " + std::to_string(g_spec.array) + " index out of bounds [0, " +
                  std::to_string(g_numel) + ")";
            return false;
          }
          const std::size_t u_idx = static_cast<std::size_t>(g_idx);
          gval = g_is_i32 ? static_cast<int64_t>(g_i32[u_idx]) : g_i64[u_idx];
        } else if (!eval_gather_val(l, gval)) {
          return false;
        }
        if (gval < 0) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": negative gather value (" + std::to_string(gval) + ")";
          return false;
        }
        int64_t q = 0;
        int64_t r = 0;
        if (op.mem.gather.div_is_pow2) {
          const uint64_t ug = static_cast<uint64_t>(gval);
          q = static_cast<int64_t>(ug >> op.mem.gather.div_shift);
          r = static_cast<int64_t>(ug & div_mask);
        } else {
          q = gval / op.mem.gather.div_val;
          r = gval % op.mem.gather.div_val;
        }
        addr += q * op.mem.gather.mul_q + r * op.mem.gather.mul_r;

        if (addr < buf.base || addr + op.mem.bytes > buf_end) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": runtime memory access out of buffer " + std::to_string(op.b) + " bounds";
          return false;
        }

        const uint64_t uaddr = static_cast<uint64_t>(addr);
        const uint64_t uoff = uaddr & uint64_t{31};
        if (ubytes <= uint64_t{16} && uoff + ubytes <= uint64_t{32}) {
          const uint32_t mask =
              ((uint32_t{1} << static_cast<uint32_t>(ubytes)) - 1u) << static_cast<uint32_t>(uoff);
          coalesce_emit(
              out_sectors, uaddr & ~uint64_t{31}, mask, already_strict_sorted, prev_sec_addr);
        } else {
          const uint64_t uend = uaddr + ubytes - uint64_t{1};
          const uint64_t sec_start = uaddr >> 5;
          const uint64_t sec_end = uend >> 5;
          for (uint64_t s = sec_start; s <= sec_end; ++s) {
            const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uoff) : 0u;
            const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
            const uint32_t len = hi - lo + 1u;
            const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
            coalesce_emit(out_sectors, s << 5, mask, already_strict_sorted, prev_sec_addr);
          }
        }
      }
    }
  } else {
    Int128 base128 = Int128::add(Int128::from_i64(buf.base), Int128::from_i64(op.mem.offset));
    base128 = Int128::add(base128, Int128::mul_i64(op.mem.cta, cta.cta_idx));
    base128 =
        Int128::add(base128, Int128::mul_i64(op.mem.warp, static_cast<int64_t>(warp.warp_idx)));
    for (std::size_t k = 0; k < op.mem.loop_coeffs.size(); ++k) {
      base128 =
          Int128::add(base128, Int128::mul_i64(op.mem.loop_coeffs[k], warp.loop_stack[k].iter));
    }

    const Int128 buf_start = Int128::from_i64(buf.base);
    const Int128 buf_end = Int128::from_i64(buf.base + buf.bytes);
    const Int128 bytes128 = Int128::from_i64(op.mem.bytes);

    for (int64_t l = 0; l < active_lanes; ++l) {
      Int128 addr128 = Int128::add(base128, Int128::mul_i64(op.mem.lane, l));
      if (op.mem.has_gather) {
        int64_t gval = 0;
        if (!eval_gather_val(l, gval)) {
          return false;
        }
        if (gval < 0) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": negative gather value (" + std::to_string(gval) + ")";
          return false;
        }
        const int64_t q = gval / op.mem.gather.div_val;
        const int64_t r = gval % op.mem.gather.div_val;
        addr128 = Int128::add(addr128, Int128::mul_i64(q, op.mem.gather.mul_q));
        addr128 = Int128::add(addr128, Int128::mul_i64(r, op.mem.gather.mul_r));
      }

      const Int128 end128 = Int128::add(addr128, bytes128);
      if (Int128::lt(addr128, buf_start) || Int128::gt(end128, buf_end)) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
              ": runtime memory access out of buffer " + std::to_string(op.b) + " bounds";
        return false;
      }

      const uint64_t uaddr = addr128.lo;
      const uint64_t uend = uaddr + ubytes - uint64_t{1};
      const uint64_t sec_start = uaddr >> 5;
      const uint64_t sec_end = uend >> 5;
      for (uint64_t s = sec_start; s <= sec_end; ++s) {
        const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uaddr & uint64_t{31}) : 0u;
        const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
        const uint32_t len = hi - lo + 1u;
        const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
        coalesce_emit(out_sectors, s << 5, mask, already_strict_sorted, prev_sec_addr);
      }
    }
  }
  const std::size_t n_sec = out_sectors.size();
  if (!already_strict_sorted && n_sec > std::size_t{1}) {
    if (n_sec <= std::size_t{64}) {
      for (std::size_t i = 1; i < n_sec; ++i) {
        const CoalescedSector cur = out_sectors[i];
        std::size_t j = i;
        while (j > 0 && out_sectors[j - std::size_t{1}].addr > cur.addr) {
          out_sectors[j] = out_sectors[j - std::size_t{1}];
          --j;
        }
        out_sectors[j] = cur;
      }
    } else {
      std::sort(out_sectors.begin(), out_sectors.end(),
                [](const CoalescedSector& a, const CoalescedSector& b) { return a.addr < b.addr; });
    }
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 0; read_idx < n_sec; ++read_idx) {
      if (write_idx > 0 && out_sectors[write_idx - 1].addr == out_sectors[read_idx].addr) {
        out_sectors[write_idx - 1].mask |= out_sectors[read_idx].mask;
      } else {
        out_sectors[write_idx++] = out_sectors[read_idx];
      }
    }
    out_sectors.resize(write_idx);
  }

  for (std::size_t i = 0; i < out_sectors.size(); ++i) {
    out_sectors[i].new_line =
        (i == 0) || ((out_sectors[i].addr & ~uint64_t{127}) !=
                     (out_sectors[i - 1].addr & ~uint64_t{127}));
  }
  return true;
}

bool compute_smem_rounds_for_base(OpKind kind,
                                  const SmemAccessSpec& smem,
                                  int64_t base_addr,
                                  int64_t active_lanes,
                                  int64_t& rounds_out,
                                  int32_t role_idx,
                                  int32_t template_idx,
                                  int32_t pc,
                                  std::string& err) {
  if (active_lanes <= 0) {
    rounds_out = 0;
    return true;
  }
  const int64_t words_per_lane = std::max<int64_t>(int64_t{1}, smem.bytes / int64_t{4});
  const int64_t num_phases = words_per_lane;
  const int64_t lanes_per_phase = int64_t{32} / num_phases;
  const bool dedup = (kind == OpKind::SharedLoad);

  int64_t total_rounds = 0;
  for (int64_t ph = 0; ph < num_phases; ++ph) {
    const int64_t lo = ph * lanes_per_phase;
    const int64_t hi = std::min<int64_t>(active_lanes, (ph + 1) * lanes_per_phase);
    if (lo >= hi) {
      continue;
    }
    int32_t bank_counts[32]{};
    int64_t seen_words[32]{};
    std::size_t n_seen = 0;
    for (int64_t l = lo; l < hi; ++l) {
      const int64_t addr = base_addr + smem.lane * l;
      if (addr < 0) {
        err = "template " + std::to_string(template_idx) + " role " + std::to_string(role_idx) +
              " op " + std::to_string(pc) + ": runtime negative shared memory address (" +
              std::to_string(addr) + ")";
        return false;
      }
      const uint64_t uaddr = static_cast<uint64_t>(addr);
      for (int64_t j = 0; j < words_per_lane; ++j) {
        const int64_t word_addr =
            static_cast<int64_t>((uaddr + static_cast<uint64_t>(j) * uint64_t{4}) >> 2);
        if (dedup) {
          bool found = false;
          for (std::size_t k = 0; k < n_seen; ++k) {
            if (seen_words[k] == word_addr) {
              found = true;
              break;
            }
          }
          if (found) {
            continue;
          }
          seen_words[n_seen++] = word_addr;
        }
        const std::size_t bank = static_cast<std::size_t>(word_addr) & std::size_t{31};
        ++bank_counts[bank];
      }
    }
    int32_t ph_max = 0;
    for (std::size_t b = 0; b < std::size_t{32}; ++b) {
      if (bank_counts[b] > ph_max) {
        ph_max = bank_counts[b];
      }
    }
    total_rounds += static_cast<int64_t>(ph_max);
  }
  rounds_out = total_rounds;
  return true;
}

bool compute_smem_conflict_rounds(const LoweredPlan& plan,
                                  const TemplateSpec& tmpl,
                                  const OpSpec& op,
                                  const CtaState& cta,
                                  const WarpState& warp,
                                  int64_t& rounds_out,
                                  std::string& err) {
  const SmemAccessSpec& smem = op.smem;
  int64_t lanes_val = smem.lanes;
  if (smem.lanes_is_idx) {
    if (!eval_index_spec(plan, smem.lanes_idx, cta, warp, 0, "smem lanes", lanes_val, err)) {
      return false;
    }
    if (lanes_val < 0 || lanes_val > 32) {
      err = "template " + std::to_string(cta.template_idx) + " role " +
            std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
            ": runtime smem lanes (" + std::to_string(lanes_val) + ") outside [0, 32]";
      return false;
    }
  }
  const int64_t threads_in_warp =
      std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * warp.warp_idx));
  const int64_t active_lanes = std::min<int64_t>(lanes_val, threads_in_warp);
  if (active_lanes <= 0) {
    rounds_out = 0;
    return true;
  }

  if (smem.safe_i64) {
    int64_t base_addr = smem.offset + smem.warp * static_cast<int64_t>(warp.warp_idx);
    for (std::size_t k = 0; k < smem.loop_coeffs.size(); ++k) {
      base_addr += smem.loop_coeffs[k] * warp.loop_stack[k].iter;
    }
    return compute_smem_rounds_for_base(op.kind,
                                        smem,
                                        base_addr,
                                        active_lanes,
                                        rounds_out,
                                        warp.role_idx,
                                        cta.template_idx,
                                        warp.pc,
                                        err);
  }

  Int128 base128 = Int128::add(Int128::from_i64(smem.offset),
                               Int128::mul_i64(smem.warp, static_cast<int64_t>(warp.warp_idx)));
  for (std::size_t k = 0; k < smem.loop_coeffs.size(); ++k) {
    base128 = Int128::add(base128, Int128::mul_i64(smem.loop_coeffs[k], warp.loop_stack[k].iter));
  }
  const int64_t words_per_lane = std::max<int64_t>(int64_t{1}, smem.bytes / int64_t{4});
  const int64_t num_phases = words_per_lane;
  const int64_t lanes_per_phase = int64_t{32} / num_phases;
  const bool dedup = (op.kind == OpKind::SharedLoad);

  int64_t total_rounds = 0;
  for (int64_t ph = 0; ph < num_phases; ++ph) {
    const int64_t lo = ph * lanes_per_phase;
    const int64_t hi = std::min<int64_t>(active_lanes, (ph + 1) * lanes_per_phase);
    if (lo >= hi) {
      continue;
    }
    int32_t bank_counts[32]{};
    Int128 seen128[32]{};
    std::size_t n_seen = 0;
    for (int64_t l = lo; l < hi; ++l) {
      const Int128 addr128 = Int128::add(base128, Int128::mul_i64(smem.lane, l));
      if (Int128::lt(addr128, Int128::from_i64(0))) {
        err = "template " + std::to_string(cta.template_idx) + " role " +
              std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
              ": runtime negative shared memory address";
        return false;
      }
      for (int64_t j = 0; j < words_per_lane; ++j) {
        const Int128 wbyte = Int128::add(addr128, Int128::from_i64(j * int64_t{4}));
        const Int128 word128{
            wbyte.hi >> 2, (wbyte.lo >> 2) | (static_cast<uint64_t>(wbyte.hi) << 62)};
        if (dedup) {
          bool found = false;
          for (std::size_t k = 0; k < n_seen; ++k) {
            if (seen128[k].hi == word128.hi && seen128[k].lo == word128.lo) {
              found = true;
              break;
            }
          }
          if (found) {
            continue;
          }
          seen128[n_seen++] = word128;
        }
        const std::size_t bank = static_cast<std::size_t>(word128.lo & uint64_t{31});
        ++bank_counts[bank];
      }
    }
    int32_t ph_max = 0;
    for (std::size_t b = 0; b < std::size_t{32}; ++b) {
      if (bank_counts[b] > ph_max) {
        ph_max = bank_counts[b];
      }
    }
    total_rounds += static_cast<int64_t>(ph_max);
  }
  rounds_out = total_rounds;
  return true;
}

inline bool eval_smem_op_timing(const LoweredPlan& plan,
                                const TemplateSpec& tmpl,
                                const CtaState& cta,
                                WarpState& warp,
                                const HotOp& hop,
                                int64_t unit_interval,
                                int64_t unit_latency,
                                int64_t& eff_interval,
                                int64_t& eff_latency,
                                std::string& err) {
  if (warp.smem_cached) {
    eff_interval = warp.cached_smem_interval;
    eff_latency = warp.cached_smem_latency;
    return true;
  }
  int64_t rounds = 0;
  if (hop.smem_fast != 0) {
    rounds = static_cast<int64_t>((warp.warp_idx < hop.tmpl_full_warps) ? hop.smem_rounds_full
                                                                        : hop.smem_rounds_tail);
  } else {
    const OpSpec& op = tmpl.ops[static_cast<std::size_t>(warp.pc)];
    if (!compute_smem_conflict_rounds(plan, tmpl, op, cta, warp, rounds, err)) {
      return false;
    }
  }
  eff_interval = std::max<int64_t>(unit_interval, rounds);
  eff_latency = unit_latency + (eff_interval - unit_interval);
  warp.cached_smem_interval = eff_interval;
  warp.cached_smem_latency = eff_latency;
  warp.smem_cached = true;
  return true;
}

inline void reset_loop_slots(const HotOp& loop_hop, const OpSpec& loop_op, WarpState& warp) {
  if (warp.use_token_mask) {
    warp.visible_mask &= ~loop_hop.deps_mask;
    if (warp.pending_tokens > 0) {
      for (int32_t slot : loop_op.body_slots) {
        ++warp.slot_gen[static_cast<std::size_t>(slot)];
      }
    }
    return;
  }
  for (int32_t slot : loop_op.body_slots) {
    warp.slot_visible[static_cast<std::size_t>(slot)] = 0;
    ++warp.slot_gen[static_cast<std::size_t>(slot)];
  }
}

WarpStepStatus advance_zero_cost(const LoweredPlan& plan,
                                 const TemplateSpec& tmpl,
                                 SmState& sm,
                                 CtaState& cta,
                                 WarpState& warp,
                                 int64_t now,
                                 std::vector<std::vector<int32_t>>& free_waiter_vecs,
                                 bool& commit_became_scheduled,
                                 std::string& err) {
  commit_became_scheduled = false;
  if (warp.finished) {
    return WarpStepStatus::Finished;
  }
  if (warp.waiting_barrier) {
    if (now < warp.barrier_eligible_at) {
      return WarpStepStatus::BarrierBlocked;
    }
    warp.waiting_barrier = false;
    warp.barrier_eligible_at = kInfCycle;
    invalidate_warp_step_caches(warp);
  }

  while (true) {
    while (!warp.loop_stack.empty() && warp.pc == warp.loop_stack.back().body_end) {
      LoopFrame& top = warp.loop_stack.back();
      if (top.remaining > 0) {
        --top.remaining;
        ++top.iter;
        reset_loop_slots(cta.hot_ops[static_cast<std::size_t>(top.loop_op_idx)], tmpl.ops[static_cast<std::size_t>(top.loop_op_idx)], warp);
        warp.pc = top.body_start;
      } else {
        warp.loop_stack.pop_back();
        warp.boundary_pc =
            warp.loop_stack.empty() ? warp.role_end : warp.loop_stack.back().body_end;
      }
      invalidate_warp_step_caches(warp);
    }

    if (warp.loop_stack.empty() && warp.pc == warp.role_end) {
      warp.finished = true;
      invalidate_warp_step_caches(warp);
      --cta.unfinished_warps;
      return WarpStepStatus::Finished;
    }

    const OpSpec& op = tmpl.ops[static_cast<std::size_t>(warp.pc)];
    switch (op.kind) {
      case OpKind::Wait: {
        const HotOp& wait_hop = cta.hot_ops[static_cast<std::size_t>(warp.pc)];
        if (wait_hop.has_deps == uint8_t{1}) {
          if ((wait_hop.deps_mask & ~warp.visible_mask) != uint64_t{0}) {
            return WarpStepStatus::DepTokBlocked;
          }
        } else if (wait_hop.has_deps != uint8_t{0}) {
          bool ready = true;
          for (int32_t dep : op.deps) {
            if (warp.slot_visible[static_cast<std::size_t>(dep)] == 0) {
              ready = false;
              break;
            }
          }
          if (!ready) {
            return WarpStepStatus::DepTokBlocked;
          }
        }
        ++warp.pc;
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::Loop: {
        int64_t count = op.a;
        if (op.d == 1) {
          if (!eval_index_spec(plan, op.idx, cta, warp, 0, "loop count", count, err)) {
            return WarpStepStatus::Error;
          }
          if (count < 0) {
            err = "template " + std::to_string(cta.template_idx) + " role " +
                  std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                  ": negative dynamic loop count (" + std::to_string(count) + ")";
            return WarpStepStatus::Error;
          }
        }
        if (count == 0 || op.b == 0) {
          warp.pc += 1 + static_cast<int32_t>(op.b);
        } else {
          reset_loop_slots(cta.hot_ops[static_cast<std::size_t>(warp.pc)], op, warp);
          LoopFrame frame;
          frame.loop_op_idx = warp.pc;
          frame.body_start = warp.pc + 1;
          frame.body_end = warp.pc + 1 + static_cast<int32_t>(op.b);
          frame.iter = 0;
          frame.remaining = count - 1;
          warp.loop_stack.push_back(frame);
          warp.pc = frame.body_start;
          warp.boundary_pc = frame.body_end;
        }
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::Barrier: {
        ++warp.pc;
        warp.waiting_barrier = true;
        warp.barrier_eligible_at = kInfCycle;
        invalidate_warp_step_caches(warp);
        BarrierState& bar = cta.barriers[static_cast<std::size_t>(op.a)];
        bar.open_waiters.push_back(warp.warp_idx);
        if (static_cast<int64_t>(bar.open_waiters.size()) == op.b) {
          PendingBarrierRelease rel;
          rel.cta = &cta;
          rel.participant_warps = op.b;
          if (!free_waiter_vecs.empty()) {
            rel.warp_indices.swap(free_waiter_vecs.back());
            free_waiter_vecs.pop_back();
          }
          rel.warp_indices.swap(bar.open_waiters);
          bar.open_waiters.clear();
          sm.pending_barrier_releases.push_back(std::move(rel));
        }
        return WarpStepStatus::BarrierBlocked;
      }
      case OpKind::PanelAcquire: {
        if (!warp.slot_cached) {
          if (!eval_slot_spec(op.slot, cta, warp, warp.cached_slot, err)) {
            return WarpStepStatus::Error;
          }
          warp.slot_cached = true;
        }
        const int32_t s_idx = warp.cached_slot;
        const PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_write_gen[static_cast<std::size_t>(s_idx)] ||
            now < slot.free_at || slot.commit_scheduled) {
          return WarpStepStatus::DepPanelBlocked;
        }
        ++warp.pc;
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::PanelCommit: {
        if (!warp.slot_cached) {
          if (!eval_slot_spec(op.slot, cta, warp, warp.cached_slot, err)) {
            return WarpStepStatus::Error;
          }
          warp.slot_cached = true;
        }
        const int32_t s_idx = warp.cached_slot;
        PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_write_gen[static_cast<std::size_t>(s_idx)] ||
            now < slot.free_at) {
          return WarpStepStatus::DepPanelBlocked;
        }
        if (slot.commit_scheduled) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": panel_commit on slot " + std::to_string(s_idx) +
                " with commit already scheduled";
          return WarpStepStatus::Error;
        }
        if (slot.producers_arrived > 0 &&
            (slot.expected_producers != op.a || slot.expected_readers != op.b)) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": conflicting panel_commit counts on slot " + std::to_string(s_idx);
          return WarpStepStatus::Error;
        }
        slot.expected_producers = op.a;
        slot.expected_readers = op.b;
        ++warp.slot_write_gen[static_cast<std::size_t>(s_idx)];
        ++slot.producers_arrived;
        if (slot.producers_arrived == op.a) {
          slot.commit_scheduled = true;
          commit_became_scheduled = true;
          ++cta.pending_panel_events;
          push_sm_panel(sm, PanelEvent{now + int64_t{1}, PanelEventKind::Commit, &cta, s_idx, slot.gen});
        }
        ++warp.pc;
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::PanelWait: {
        if (!warp.slot_cached) {
          if (!eval_slot_spec(op.slot, cta, warp, warp.cached_slot, err)) {
            return WarpStepStatus::Error;
          }
          warp.slot_cached = true;
        }
        const int32_t s_idx = warp.cached_slot;
        const PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_read_gen[static_cast<std::size_t>(s_idx)] ||
            !slot.data_ready) {
          return WarpStepStatus::DepPanelBlocked;
        }
        ++warp.pc;
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::PanelRelease: {
        if (!warp.slot_cached) {
          if (!eval_slot_spec(op.slot, cta, warp, warp.cached_slot, err)) {
            return WarpStepStatus::Error;
          }
          warp.slot_cached = true;
        }
        const int32_t s_idx = warp.cached_slot;
        PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_read_gen[static_cast<std::size_t>(s_idx)] || !slot.committed) {
          return WarpStepStatus::DepPanelBlocked;
        }
        if (slot.free_scheduled) {
          err = "template " + std::to_string(cta.template_idx) + " role " +
                std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                ": panel_release on slot " + std::to_string(s_idx) +
                " with free already scheduled";
          return WarpStepStatus::Error;
        }
        ++warp.slot_read_gen[static_cast<std::size_t>(s_idx)];
        ++slot.readers_arrived;
        if (slot.readers_arrived == slot.expected_readers) {
          slot.free_scheduled = true;
          ++cta.pending_panel_events;
          push_sm_panel(sm, PanelEvent{now + int64_t{1}, PanelEventKind::Free, &cta, s_idx, slot.gen});
        }
        ++warp.pc;
        invalidate_warp_step_caches(warp);
        break;
      }
      case OpKind::Issue:
      case OpKind::Shuffle:
      case OpKind::SharedLoad:
      case OpKind::SharedStore:
      case OpKind::Atomic:
      case OpKind::Load:
      case OpKind::Store:
      case OpKind::CpAsync:
        return WarpStepStatus::AtExec;
    }
  }
}

bool try_place_warps(const Profile& profile,
                     const SmState& sm,
                     const TemplateSpec& tmpl,
                     std::vector<int64_t>& next_part_regs_used,
                     std::vector<int32_t>& warp_partitions) {
  if (sm.blocks_used > profile.max_blocks_per_sm - 1 ||
      sm.warps_used > profile.max_warps_per_sm - tmpl.occupancy.warps_per_cta ||
      sm.smem_used > profile.smem_per_sm - tmpl.occupancy.smem_per_cta) {
    return false;
  }

  const int64_t regs_per_partition = profile.regs_per_sm / profile.partitions;
  const int64_t reg_per_warp = tmpl.occupancy.reg_per_warp;
  const int64_t warps = tmpl.occupancy.warps_per_cta;
  const int64_t num_parts = profile.partitions;

  next_part_regs_used = sm.part_regs_used;
  warp_partitions.resize(static_cast<std::size_t>(warps));

  for (int64_t w = 0; w < warps; ++w) {
    int64_t best_p = 0;
    for (int64_t p = 1; p < num_parts; ++p) {
      if (next_part_regs_used[static_cast<std::size_t>(p)] <
          next_part_regs_used[static_cast<std::size_t>(best_p)]) {
        best_p = p;
      }
    }
    if (next_part_regs_used[static_cast<std::size_t>(best_p)] > regs_per_partition - reg_per_warp) {
      return false;
    }
    next_part_regs_used[static_cast<std::size_t>(best_p)] += reg_per_warp;
    warp_partitions[static_cast<std::size_t>(w)] = static_cast<int32_t>(best_p);
  }
  return true;
}

std::unique_ptr<CtaState> make_cta(const Profile& profile,
                                   const TemplateSpec& tmpl,
                                   const HotOp* hot_ops,
                                   int32_t sm_idx,
                                   int32_t grid_idx,
                                   int32_t template_idx,
                                   int64_t cta_idx,
                                   uint64_t admission_seq,
                                   int64_t eligible_at,
                                   const std::vector<int32_t>& warp_partitions) {
  auto cta = std::make_unique<CtaState>();
  cta->hot_ops = hot_ops;
  cta->sm_idx = sm_idx;
  cta->grid_idx = grid_idx;
  cta->template_idx = template_idx;
  cta->cta_idx = cta_idx;
  cta->admission_seq = admission_seq;
  cta->eligible_at = eligible_at;
  cta->unfinished_warps = tmpl.occupancy.warps_per_cta;
  cta->total_pending_tokens = 0;
  cta->pending_async_ops = 0;
  cta->pending_panel_events = 0;
  cta->barriers.resize(static_cast<std::size_t>(profile.barriers_per_cta));
  cta->panel_slots.resize(static_cast<std::size_t>(tmpl.panel_slots));
  cta->warps.reserve(static_cast<std::size_t>(tmpl.occupancy.warps_per_cta));

  const bool small_parts = (profile.partitions <= 64);
  int32_t warp_idx = 0;
  for (std::size_t r = 0; r < tmpl.roles.size(); ++r) {
    const RoleSpec& role = tmpl.roles[r];
    for (int64_t k = 0; k < role.warps; ++k) {
      WarpState w;
      w.warp_idx = warp_idx;
      w.role_idx = static_cast<int32_t>(r);
      const int32_t p = warp_partitions[static_cast<std::size_t>(warp_idx)];
      w.partition = p;
      ++warp_idx;
      w.pc = static_cast<int32_t>(role.first_op);
      w.role_end = static_cast<int32_t>(role.first_op + role.op_count);
      w.boundary_pc = w.role_end;
      w.group_idx = 0;
      w.visible_mask = uint64_t{0};
      w.use_token_mask = (role.token_slots <= 64);
      if (!w.use_token_mask) {
        w.slot_visible.assign(static_cast<std::size_t>(role.token_slots), 0);
      }
      w.slot_gen.assign(static_cast<std::size_t>(role.token_slots), 0);
      w.slot_write_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
      w.slot_read_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
      cta->warps.push_back(std::move(w));
      if (small_parts) {
        cta->used_part_mask |= (uint64_t{1} << static_cast<uint32_t>(p));
      } else {
        const uint32_t pu = static_cast<uint32_t>(p);
        if (std::find(cta->used_parts_large.begin(), cta->used_parts_large.end(), pu) ==
            cta->used_parts_large.end()) {
          cta->used_parts_large.push_back(pu);
        }
      }
    }
  }
  return cta;
}

std::string build_deadlock_message(int64_t now,
                                   const std::vector<SmState>& sms,
                                   const std::vector<GridRuntime>& grids) {
  int64_t barrier_warps = 0;
  int64_t dep_warps = 0;
  int64_t memq_warps = 0;
  int64_t other_warps = 0;
  for (const SmState& sm : sms) {
    for (const PartitionState& part : sm.partitions) {
      for (const WarpHot& wh : part.hot) {
        if (wh.finished != 0) {
          continue;
        }
        if (wh.last_skippable == SkippableState::Barrier) {
          ++barrier_warps;
        } else if (wh.last_skippable == SkippableState::Dependency) {
          ++dep_warps;
        } else if (wh.last_skippable == SkippableState::MemoryQueue) {
          ++memq_warps;
        } else {
          ++other_warps;
        }
      }
    }
  }
  int64_t incomplete_grids = 0;
  for (const GridRuntime& g : grids) {
    if (!g.completed) {
      ++incomplete_grids;
    }
  }

  std::vector<std::string> parts;
  if (barrier_warps > 0) {
    parts.push_back(std::to_string(barrier_warps) + " warp(s) waiting at barrier");
  }
  if (dep_warps > 0) {
    parts.push_back(std::to_string(dep_warps) + " warp(s) waiting on dependency");
  }
  if (memq_warps > 0) {
    parts.push_back(std::to_string(memq_warps) + " warp(s) waiting on memory_queue");
  }
  if (other_warps > 0) {
    parts.push_back(std::to_string(other_warps) + " warp(s) stalled");
  }
  if (parts.empty()) {
    parts.push_back(std::to_string(incomplete_grids) + " incomplete grid(s) with no pending events");
  }
  std::string msg = "deadlock at cycle " + std::to_string(now) + ": ";
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) {
      msg += ", ";
    }
    msg += parts[i];
  }
  return msg;
}

void add_skippable_stall(StallTotals& totals, SkippableState state, int64_t cycles) {
  switch (state) {
    case SkippableState::None:
      break;
    case SkippableState::Launch:
      totals.launch += cycles;
      break;
    case SkippableState::Dependency:
      totals.dependency += cycles;
      break;
    case SkippableState::Barrier:
      totals.barrier += cycles;
      break;
    case SkippableState::MemoryQueue:
      totals.memory_queue += cycles;
      break;
    case SkippableState::UnitBusy:
      totals.unit_busy += cycles;
      break;
  }
}

inline void bitmask_set(std::vector<uint64_t>& words, std::size_t idx) {
  words[idx >> 6] |= (uint64_t{1} << (idx & std::size_t{63}));
}

inline void bitmask_clear(std::vector<uint64_t>& words, std::size_t idx) {
  words[idx >> 6] &= ~(uint64_t{1} << (idx & std::size_t{63}));
}

struct EngineContext {
  const LoweredPlan& plan;
  EngineOutput& out;
  std::vector<SmState>& sms;
  std::vector<std::vector<int32_t>>& free_waiter_vecs;
  std::vector<PendingMemOp>& mem_op_pool;
  std::vector<uint32_t>& free_mem_op_ids;
  bool small_parts = true;
  bool has_sm_scoped_units = false;
  bool has_l1_loads = false;
  std::vector<PureLane> scratch_lanes;
  std::vector<CoalescedSector> scratch_miss_sectors;
  std::vector<L1Waiter> scratch_waiters;

  void set_part_dirty(int32_t sm_idx, int32_t part_idx) {
    const std::size_t su = static_cast<std::size_t>(sm_idx);
    const std::size_t pu = static_cast<std::size_t>(part_idx);
    SmState& sm = sms[su];
    PartitionState& part = sm.partitions[pu];
    if (!part.dirty) {
      part.dirty = true;
      if (small_parts) {
        sm.dirty_part_lo |= (uint64_t{1} << static_cast<uint32_t>(pu));
      } else {
        bitmask_set(sm.dirty_part_extra, pu);
      }
    }
  }

  void clear_part_dirty(int32_t sm_idx, int32_t part_idx) {
    const std::size_t su = static_cast<std::size_t>(sm_idx);
    const std::size_t pu = static_cast<std::size_t>(part_idx);
    SmState& sm = sms[su];
    PartitionState& part = sm.partitions[pu];
    if (part.dirty) {
      part.dirty = false;
      if (small_parts) {
        sm.dirty_part_lo &= ~(uint64_t{1} << static_cast<uint32_t>(pu));
      } else {
        bitmask_clear(sm.dirty_part_extra, pu);
      }
    }
  }

  void wake_sleeping_warp(PartitionState& part,
                          WarpHot& wh,
                          uint32_t part_slot,
                          int64_t target_cycle) {
    if (wh.sleeping != 0) {
      const int64_t skipped = (target_cycle - int64_t{1}) - wh.block_until;
      if (skipped > 0) {
        add_skippable_stall(
            out.templates[static_cast<std::size_t>(wh.template_idx)].stalls,
            wh.last_skippable,
            skipped);
      }
      wh.sleeping = 0;
      wh.block_until =
          (wh.fast_state == WarpFastState::Barrier) ? wh.warp->barrier_eligible_at : int64_t{0};
      if (part.use_sleep_mask) {
        part.active_mask |= (uint64_t{1} << part_slot);
      }
    }
  }

  void disable_sleep_mask(PartitionState& part, int64_t target_cycle) {
    if (!part.use_sleep_mask) {
      return;
    }
    for (std::size_t i = 0; i < part.hot.size(); ++i) {
      if (part.hot[i].sleeping != 0) {
        wake_sleeping_warp(part, part.hot[i], static_cast<uint32_t>(i), target_cycle);
      }
    }
    part.use_sleep_mask = false;
    part.active_mask = uint64_t{0};
  }

  inline void thaw_partition_core(SmState& sm, std::size_t pu, int64_t target_cycle, bool update_min_pw) {
    PartitionState& part = sm.partitions[pu];
    if (!part.frozen) {
      return;
    }
    const int64_t skipped = (target_cycle - int64_t{1}) - part.frozen_since;
    if (skipped > 0) {
      if (part.uniform_template_idx >= 0) {
        StallTotals& st =
            out.templates[static_cast<std::size_t>(part.uniform_template_idx)].stalls;
        if (part.use_sleep_mask) {
          const uint64_t fp = part.frozen_packed;
          if (fp != uint64_t{0}) {
            st.launch += skipped * static_cast<int64_t>(fp & uint64_t{0xff});
            st.dependency += skipped * static_cast<int64_t>((fp >> 8) & uint64_t{0xff});
            st.barrier += skipped * static_cast<int64_t>((fp >> 16) & uint64_t{0xff});
            st.memory_queue += skipped * static_cast<int64_t>((fp >> 24) & uint64_t{0xff});
            st.unit_busy += skipped * static_cast<int64_t>((fp >> 32) & uint64_t{0xff});
          }
        } else {
          st.launch += skipped * part.frozen_counts[0];
          st.dependency += skipped * part.frozen_counts[1];
          st.barrier += skipped * part.frozen_counts[2];
          st.memory_queue += skipped * part.frozen_counts[3];
          st.unit_busy += skipped * part.frozen_counts[4];
        }
      } else {
        for (const WarpHot& wh : part.hot) {
          if (wh.sleeping != 0) {
            continue;
          }
          add_skippable_stall(
              out.templates[static_cast<std::size_t>(wh.template_idx)].stalls,
              wh.last_skippable,
              skipped);
        }
      }
    }
    const bool was_ub_mem =
        (part.frozen_unit_busy_max_sec > 0 || part.frozen_has_memq || part.frozen_has_ca);
    part.frozen = false;
    part.frozen_has_memq = false;
    part.frozen_has_cp = false;
    part.frozen_has_ca = false;
    part.frozen_unit_busy_max_sec = 0;
    part.frozen_memq_min_sec = kInfCycle;
    part.pure_until =
        (was_ub_mem && plan.profile.partitions > int64_t{1}) ? int64_t{0} : int64_t{-1};
    const int64_t old_pw = sm.part_wake_at[pu];
    sm.part_wake_at[pu] = kInfCycle;
    if (update_min_pw && old_pw == sm.min_part_wake) {
      int64_t mpw = kInfCycle;
      for (int64_t pw : sm.part_wake_at) {
        if (pw < mpw) {
          mpw = pw;
        }
      }
      sm.min_part_wake = mpw;
    }
  }

  void thaw_partition_only(int32_t sm_idx, int32_t part_idx, int64_t target_cycle) {
    thaw_partition_core(sms[static_cast<std::size_t>(sm_idx)], static_cast<std::size_t>(part_idx), target_cycle, true);
  }

  void wake_partition(int32_t sm_idx, int32_t part_idx, int64_t target_cycle) {
    const std::size_t su = static_cast<std::size_t>(sm_idx);
    const std::size_t pu = static_cast<std::size_t>(part_idx);
    PartitionState& part = sms[su].partitions[pu];
    part.pure_until = -1;
    if (part.hot.empty()) {
      part.frozen = false;
      part.frozen_has_memq = false;
      part.frozen_has_cp = false;
      part.frozen_has_ca = false;
      return;
    }
    thaw_partition_only(sm_idx, part_idx, target_cycle);
    set_part_dirty(sm_idx, part_idx);
  }

  void wake_cta_partitions(const CtaState& cta, int64_t target_cycle) {
    if (small_parts) {
      uint64_t m = cta.used_part_mask;
      while (m != uint64_t{0}) {
        const uint32_t p = ctz64(m);
        m &= (m - uint64_t{1});
        wake_partition(cta.sm_idx, static_cast<int32_t>(p), target_cycle);
      }
    } else {
      for (uint32_t p : cta.used_parts_large) {
        wake_partition(cta.sm_idx, static_cast<int32_t>(p), target_cycle);
      }
    }
  }
};

void flush_sm_defer_mask_and_deliver(EngineContext& ctx,
                                     SmState& sm,
                                     int32_t s_i32,
                                     uint64_t which_mask,
                                     int64_t target_t,
                                     bool post_phase2);

void check_unit_busy_memq_wakes(EngineContext& ctx, SmState& sm, int32_t s_i32, int32_t p_i32,
                                int64_t now) {
  if (sm.unit_busy_mem_frozen_parts.empty()) {
    return;
  }
  std::size_t wb = 0;
  const int64_t q_now = sm.port.queued_sectors();
  const int64_t q_cap = ctx.plan.memory.sm_queue_sectors;
  for (std::size_t ui = 0; ui < sm.unit_busy_mem_frozen_parts.size(); ++ui) {
    const uint32_t qu = sm.unit_busy_mem_frozen_parts[ui];
    PartitionState& qp = sm.partitions[qu];
    if (!qp.frozen || qp.frozen_unit_busy_max_sec <= 0) {
      qp.in_ub_mem_list = false;
      continue;
    }
    if (q_now + qp.frozen_unit_busy_max_sec > q_cap) {
      if (static_cast<int32_t>(qu) > p_i32) {
        qp.in_ub_mem_list = false;
        ctx.wake_partition(s_i32, static_cast<int32_t>(qu), now);
      } else {
        if (std::find(sm.wake_next_cycle_parts.begin(), sm.wake_next_cycle_parts.end(), qu) ==
            sm.wake_next_cycle_parts.end()) {
          sm.wake_next_cycle_parts.push_back(qu);
        }
        sm.unit_busy_mem_frozen_parts[wb++] = qu;
      }
    } else {
      sm.unit_busy_mem_frozen_parts[wb++] = qu;
    }
  }
  sm.unit_busy_mem_frozen_parts.resize(wb);
}

void check_ca_l1_wakes(EngineContext& ctx,
                       SmState& sm,
                       int32_t s_i32,
                       int32_t p_i32,
                       int64_t now) {
  if (sm.ca_frozen_parts.empty()) {
    return;
  }
  std::size_t wb = 0;
  for (std::size_t i = 0; i < sm.ca_frozen_parts.size(); ++i) {
    const uint32_t qu = sm.ca_frozen_parts[i];
    PartitionState& qp = sm.partitions[qu];
    if (!qp.frozen || !qp.frozen_has_ca) {
      qp.in_ca_list = false;
      continue;
    }
    if (static_cast<int32_t>(qu) > p_i32) {
      qp.in_ca_list = false;
      ctx.wake_partition(s_i32, static_cast<int32_t>(qu), now);
    } else {
      if (std::find(sm.wake_next_cycle_parts.begin(), sm.wake_next_cycle_parts.end(), qu) ==
          sm.wake_next_cycle_parts.end()) {
        sm.wake_next_cycle_parts.push_back(qu);
      }
      sm.ca_frozen_parts[wb++] = qu;
    }
  }
  sm.ca_frozen_parts.resize(wb);
}

inline void cache_hot_unit_ptr_after_deps(const PartitionState& part,
                                          const HotOp& hop,
                                          WarpHot& wh) {
  if (hop.is_smem_op != 0) {
    return;
  }
  const PartUnitRef& uref = part.unit_refs[static_cast<std::size_t>(hop.a)];
  if (uref.single_free != nullptr) {
    wh.cached_unit_ptr = uref.single_free;
    wh.cached_interval = static_cast<int32_t>(uref.interval);
    wh.cached_latency = static_cast<int32_t>(uref.latency);
    wh.cached_c = hop.c;
    wh.group_rem = hop.b;
  }
}

inline void put_warp_to_sleep(PartitionState& part,
                               WarpHot& wh,
                               std::size_t idx,
                               int64_t sleep_since) {
  wh.sleeping = 1;
  wh.block_until = sleep_since;
  part.active_mask &= ~(uint64_t{1} << static_cast<uint32_t>(idx));
}

StepOutcome step_warp_zero_cost(EngineContext& ctx,
                                PartitionState& part,
                                WarpHot& wh,
                                int32_t s_i32,
                                int64_t now,
                                bool post_grant,
                                std::string& err) {
  CtaState& cta = *wh.cta;
  WarpState& warp = *wh.warp;
  SmState& sm = ctx.sms[static_cast<std::size_t>(s_i32)];
  const TemplateSpec& tmpl = ctx.plan.templates[static_cast<std::size_t>(wh.template_idx)];
  bool commit_became_scheduled = false;
  const WarpStepStatus status = advance_zero_cost(ctx.plan,
                                                  tmpl,
                                                  sm,
                                                  cta,
                                                  warp,
                                                  now,
                                                  ctx.free_waiter_vecs,
                                                  commit_became_scheduled,
                                                  err);
  if (commit_became_scheduled && status != WarpStepStatus::Error) {
    if (ctx.small_parts) {
      uint64_t m = cta.used_part_mask;
      while (m != uint64_t{0}) {
        const uint32_t p = ctz64(m);
        m &= (m - uint64_t{1});
        PartitionState& cp = sm.partitions[p];
        cp.pure_until = -1;
        if ((sm.defer.mask & (uint64_t{1} << p)) != uint64_t{0} && cp.pure_has_mem) {
          if (static_cast<int32_t>(p) > warp.partition) {
            flush_sm_defer_mask_and_deliver(ctx, sm, cta.sm_idx, uint64_t{1} << p, now, true);
          } else if (sm.defer.until[p] > now + int64_t{1}) {
            sm.defer.until[p] = now + int64_t{1};
            if (now + int64_t{1} < sm.defer.min_until) {
              sm.defer.min_until = now + int64_t{1};
            }
          }
        } else if (static_cast<int32_t>(p) > warp.partition && cp.frozen) {
          ctx.wake_partition(cta.sm_idx, static_cast<int32_t>(p), now);
        }
      }
    } else {
      for (uint32_t p : cta.used_parts_large) {
        sm.partitions[p].pure_until = -1;
        if (static_cast<int32_t>(p) > warp.partition && sm.partitions[p].frozen) {
          ctx.wake_partition(cta.sm_idx, static_cast<int32_t>(p), now);
        }
      }
    }
  }
  if (status == WarpStepStatus::Error) {
    return StepOutcome::Error;
  }
  if (status == WarpStepStatus::Finished) {
    wh.last_skippable = SkippableState::None;
    wh.finished = 1;
    if (cta_ready_to_retire(cta)) {
      sm.any_retirable_flag = true;
    }
    return StepOutcome::Finished;
  }
  if (status == WarpStepStatus::DepTokBlocked) {
    wh.fast_state = WarpFastState::DepTok;
    wh.last_skippable = SkippableState::Dependency;
    return post_grant ? StepOutcome::AtExec : StepOutcome::Dependency;
  }
  if (status == WarpStepStatus::DepPanelBlocked) {
    if (wh.fast_state != WarpFastState::DepPanel) {
      ++part.dep_panel_count;
    }
    wh.fast_state = WarpFastState::DepPanel;
    wh.last_skippable = SkippableState::Dependency;
    return post_grant ? StepOutcome::AtExec : StepOutcome::Dependency;
  }
  if (status == WarpStepStatus::BarrierBlocked) {
    wh.fast_state = WarpFastState::Barrier;
    wh.block_until = warp.barrier_eligible_at;
    wh.last_skippable = SkippableState::Barrier;
    return post_grant ? StepOutcome::AtExec : StepOutcome::Barrier;
  }
  wh.at_exec = 1;
  const HotOp& hop = cta.hot_ops[static_cast<std::size_t>(warp.pc)];
  wh.is_mem_op = hop.is_mem_op;
  wh.deps_pending = hop.has_deps;
  if (hop.has_deps == uint8_t{1}) {
    if ((hop.deps_mask & ~warp.visible_mask) != uint64_t{0}) {
      wh.fast_state = WarpFastState::DepTok;
      wh.last_skippable = SkippableState::Dependency;
      return post_grant ? StepOutcome::AtExec : StepOutcome::Dependency;
    }
    wh.deps_pending = 0;
  } else if (hop.has_deps != uint8_t{0}) {
    const std::vector<int32_t>& deps = tmpl.ops[static_cast<std::size_t>(warp.pc)].deps;
    for (int32_t d : deps) {
      if (warp.slot_visible[static_cast<std::size_t>(d)] == 0) {
        wh.fast_state = WarpFastState::DepTok;
        wh.last_skippable = SkippableState::Dependency;
        return post_grant ? StepOutcome::AtExec : StepOutcome::Dependency;
      }
    }
    wh.deps_pending = 0;
  }
  if (hop.is_mem_op == 0) {
    cache_hot_unit_ptr_after_deps(part, hop, wh);
  }
  return StepOutcome::AtExec;
}

inline StepOutcome advance_post_grant(EngineContext& ctx,
                                      PartitionState& part,
                                      WarpHot& wh,
                                      int32_t s_i32,
                                      int64_t now,
                                      std::string& err) {
  WarpState& warp = *wh.warp;
  const CtaState& cta = *wh.cta;
  if (warp.pc < warp.boundary_pc) {
    const HotOp& next_hop = cta.hot_ops[static_cast<std::size_t>(warp.pc)];
    if (next_hop.is_exec != 0) {
      wh.at_exec = 1;
      wh.is_mem_op = next_hop.is_mem_op;
      wh.deps_pending = next_hop.has_deps;
      if (next_hop.has_deps == uint8_t{1}) {
        if ((next_hop.deps_mask & ~warp.visible_mask) != uint64_t{0}) {
          wh.fast_state = WarpFastState::DepTok;
          wh.last_skippable = SkippableState::Dependency;
          return StepOutcome::AtExec;
        }
        wh.deps_pending = 0;
      } else if (next_hop.has_deps != uint8_t{0}) {
        const std::vector<int32_t>& deps =
            ctx.plan.templates[static_cast<std::size_t>(wh.template_idx)]
                .ops[static_cast<std::size_t>(warp.pc)]
                .deps;
        for (int32_t d : deps) {
          if (warp.slot_visible[static_cast<std::size_t>(d)] == 0) {
            wh.fast_state = WarpFastState::DepTok;
            wh.last_skippable = SkippableState::Dependency;
            return StepOutcome::AtExec;
          }
        }
        wh.deps_pending = 0;
      }
      if (next_hop.is_mem_op == 0) {
        cache_hot_unit_ptr_after_deps(part, next_hop, wh);
      }
      return StepOutcome::AtExec;
    }
  }
  return step_warp_zero_cost(ctx, part, wh, s_i32, now, true, err);
}

StepOutcome step_warp_slow_exec(EngineContext& ctx,
                                SmState& sm,
                                PartitionState& part,
                                WarpHot& wh,
                                const HotOp& hop,
                                int32_t s_i32,
                                int32_t p_i32,
                                std::size_t idx,
                                int64_t now,
                                int64_t slots_left,
                                std::string& err) {
  CtaState& cta = *wh.cta;
  WarpState& warp = *wh.warp;
  const LoweredPlan& plan = ctx.plan;
  const MemoryProfile& mem_prof = plan.memory;

  // Check if a cached Load/Store UnitBusy guard still holds cleanly (unless MemoryQueue overrides).
  if (hop.kind != OpKind::CpAsync && hop.is_ca_load == 0 && now < warp.unit_blocked_until) {
    const int64_t nsec = static_cast<int64_t>(warp.cached_sectors.size());
    if (nsec > 0 && sm.port.queued_sectors() + nsec > mem_prof.sm_queue_sectors) {
      wh.last_skippable = SkippableState::MemoryQueue;
      return StepOutcome::MemoryQueue;
    }
    wh.block_until = warp.unit_blocked_until;
    wh.last_skippable = SkippableState::UnitBusy;
    return StepOutcome::UnitBusy;
  }

  int32_t cp_panel_slot = 0;
  if (hop.kind == OpKind::CpAsync) {
    if (!warp.slot_cached) {
      const OpSpec& op =
          plan.templates[static_cast<std::size_t>(wh.template_idx)]
              .ops[static_cast<std::size_t>(warp.pc)];
      if (!eval_slot_spec(op.slot, cta, warp, warp.cached_slot, err)) {
        return StepOutcome::Error;
      }
      warp.slot_cached = true;
    }
    cp_panel_slot = warp.cached_slot;
    const PanelSlot& pslot = cta.panel_slots[static_cast<std::size_t>(cp_panel_slot)];
    if (pslot.gen != warp.slot_write_gen[static_cast<std::size_t>(cp_panel_slot)] ||
        now < pslot.free_at || pslot.commit_scheduled) {
      err = "template " + std::to_string(wh.template_idx) + " role " +
            std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
            ": cp_async panel slot " + std::to_string(cp_panel_slot) +
            " not owned for writing";
      return StepOutcome::Error;
    }
  }

  if (!warp.mem_cached) {
    const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(wh.template_idx)];
    const OpSpec& op = tmpl.ops[static_cast<std::size_t>(warp.pc)];
    if (!coalesce_mem_op(plan,
                         plan.buffers[static_cast<std::size_t>(hop.b)],
                         tmpl,
                         op,
                         cta,
                         warp,
                         warp.cached_sectors,
                         warp.cached_useful_bytes,
                         err)) {
      return StepOutcome::Error;
    }
    warp.mem_cached = true;
  }

  const int64_t needed_port_slots =
      (hop.is_ca_load != 0 && ctx.has_l1_loads && sm.l1.enabled())
          ? sm.l1.count_misses(sm.smem_used, warp.cached_sectors)
          : static_cast<int64_t>(warp.cached_sectors.size());
  if (hop.is_ca_load != 0) {
    warp.cached_ca_misses = static_cast<int32_t>(needed_port_slots);
  }
  if (needed_port_slots > 0 &&
      sm.port.queued_sectors() + needed_port_slots > mem_prof.sm_queue_sectors) {
    wh.last_skippable = SkippableState::MemoryQueue;
    return StepOutcome::MemoryQueue;
  }

  const PartUnitRef& uref = part.unit_refs[static_cast<std::size_t>(hop.a)];
  int32_t free_inst = -1;
  int64_t earliest_free = kInfCycle;
  int64_t* target_free_slot = nullptr;

  if (uref.single_free != nullptr) {
    const int64_t ft = *uref.single_free;
    if (ft <= now) {
      free_inst = 0;
      target_free_slot = uref.single_free;
    } else {
      earliest_free = ft;
    }
  } else {
    int64_t* const fv = uref.insts;
    const std::size_t cnt = static_cast<std::size_t>(uref.inst_count);
    for (std::size_t inst = 0; inst < cnt; ++inst) {
      const int64_t ft = fv[inst];
      if (ft <= now) {
        free_inst = static_cast<int32_t>(inst);
        target_free_slot = &fv[inst];
        break;
      }
      if (ft < earliest_free) {
        earliest_free = ft;
      }
    }
  }

  if (free_inst < 0) {
    wh.last_skippable = SkippableState::UnitBusy;
    wh.block_until = earliest_free;
    if (hop.kind != OpKind::CpAsync && hop.is_ca_load == 0) {
      warp.unit_blocked_until = earliest_free;
    }
    return StepOutcome::UnitBusy;
  }

  if (slots_left == 0) {
    wh.last_skippable = SkippableState::None;
    return StepOutcome::IssueSlot;
  }

  // Grant Memory Op.
  *target_free_slot = now + uref.interval;
  if (plan.profile.arbitration == Arbitration::RoundRobin) {
    part.rr_pos = idx + std::size_t{1};
  }

  wh.last_skippable = SkippableState::None;
  warp.unit_blocked_until = 0;
  ctx.out.memory.useful_bytes += warp.cached_useful_bytes;

  if (hop.kind == OpKind::CpAsync) {
    if (hop.c >= 0) {
      const int32_t slot = hop.c;
      ++warp.pending_tokens;
      ++cta.total_pending_tokens;
      push_part_token(sm,
                      part,
                      p_i32,
                      TokenEvent{now + uref.latency,
                                 &cta,
                                 warp.warp_idx,
                                 slot,
                                 warp.slot_gen[static_cast<std::size_t>(slot)]});
    }
    PanelSlot& pslot = cta.panel_slots[static_cast<std::size_t>(cp_panel_slot)];
    ++pslot.pending_copies;
    ++cta.pending_async_ops;

    if (warp.cached_sectors.empty()) {
      push_sm_panel(sm,
                    PanelEvent{now + uref.latency,
                               PanelEventKind::CopyComplete,
                               &cta,
                               cp_panel_slot,
                               pslot.gen});
    } else {
      uint32_t mop_id = 0;
      if (!ctx.free_mem_op_ids.empty()) {
        mop_id = ctx.free_mem_op_ids.back();
        ctx.free_mem_op_ids.pop_back();
      } else {
        mop_id = static_cast<uint32_t>(ctx.mem_op_pool.size());
        ctx.mem_op_pool.emplace_back();
      }
      PendingMemOp& mop = ctx.mem_op_pool[static_cast<std::size_t>(mop_id)];
      mop.cta = &cta;
      mop.gen = pslot.gen;
      mop.warp_idx = warp.warp_idx;
      mop.slot = -1;
      mop.part_idx = p_i32;
      mop.panel_slot = cp_panel_slot;
      mop.is_cp_async = true;

      const std::size_t nsec = warp.cached_sectors.size();
      for (std::size_t si = 0; si < nsec; ++si) {
        const CoalescedSector& sec = warp.cached_sectors[si];
        sm.port.push_back(
            PortSector{sec.addr, now, sec.mask, mop_id, uint64_t{0}, false, sec.new_line,
                       si + 1 == nsec, false},
            mem_prof.sm_queue_sectors);
      }
      ++sm.port_state_ver;
      if (!sm.unit_busy_mem_frozen_parts.empty()) {
        check_unit_busy_memq_wakes(ctx, sm, s_i32, p_i32, now);
      }
    }
  } else {
    ++warp.pending_tokens;
    ++cta.total_pending_tokens;
    const int32_t tok_slot = hop.c;
    const uint64_t tok_gen =
        (hop.c >= 0) ? warp.slot_gen[static_cast<std::size_t>(hop.c)] : uint64_t{0};

    if (warp.cached_sectors.empty()) {
      push_part_token(sm,
                      part,
                      p_i32,
                      TokenEvent{now + uref.latency, &cta, warp.warp_idx, tok_slot, tok_gen});
    } else if (hop.is_ca_load != 0 && ctx.has_l1_loads && sm.l1.enabled()) {
      const std::size_t nsec = warp.cached_sectors.size();
      const int32_t aw = sm.l1.active_ways(sm.smem_used);
      if (aw == 0) {
        sm.l1.misses += static_cast<int64_t>(nsec);
        uint32_t mop_id = 0;
        if (!ctx.free_mem_op_ids.empty()) {
          mop_id = ctx.free_mem_op_ids.back();
          ctx.free_mem_op_ids.pop_back();
        } else {
          mop_id = static_cast<uint32_t>(ctx.mem_op_pool.size());
          ctx.mem_op_pool.emplace_back();
        }
        PendingMemOp& mop = ctx.mem_op_pool[static_cast<std::size_t>(mop_id)];
        mop.cta = &cta;
        mop.gen = tok_gen;
        mop.max_ret = 0;
        mop.warp_idx = warp.warp_idx;
        mop.slot = tok_slot;
        mop.part_idx = p_i32;
        mop.panel_slot = 0;
        mop.pending_resolutions = 0;
        mop.is_cp_async = false;
        mop.is_ca_load = false;
        for (std::size_t si = 0; si < nsec; ++si) {
          const CoalescedSector& sec = warp.cached_sectors[si];
          sm.port.push_back(
              PortSector{sec.addr, now, sec.mask, mop_id, uint64_t{0}, false, sec.new_line,
                         si + 1 == nsec, false},
              mem_prof.sm_queue_sectors);
        }
        ++sm.port_state_ver;
        if (!sm.unit_busy_mem_frozen_parts.empty()) {
          check_unit_busy_memq_wakes(ctx, sm, s_i32, p_i32, now);
        }
      } else {
        uint32_t mop_id = 0;
        if (!ctx.free_mem_op_ids.empty()) {
          mop_id = ctx.free_mem_op_ids.back();
          ctx.free_mem_op_ids.pop_back();
        } else {
          mop_id = static_cast<uint32_t>(ctx.mem_op_pool.size());
          ctx.mem_op_pool.emplace_back();
        }
        PendingMemOp& mop = ctx.mem_op_pool[static_cast<std::size_t>(mop_id)];
        mop.cta = &cta;
        mop.gen = tok_gen;
        mop.max_ret = 0;
        mop.warp_idx = warp.warp_idx;
        mop.slot = tok_slot;
        mop.part_idx = p_i32;
        mop.panel_slot = 0;
        mop.pending_resolutions = 0;
        mop.is_cp_async = false;
        mop.is_ca_load = true;

        ctx.scratch_miss_sectors.clear();
        const std::size_t ways_cap = static_cast<std::size_t>(sm.l1.cfg.ways);
        const int64_t hit_floor = now + plan.l1.hit_cycles;
        for (std::size_t si = 0; si < nsec; ++si) {
          const CoalescedSector& cs = warp.cached_sectors[si];
          const std::size_t s_idx = static_cast<std::size_t>((cs.addr >> 7) & sm.l1.set_mask);
          const uint64_t tag = cs.addr & ~uint64_t{127};
          const uint32_t sec_num = static_cast<uint32_t>((cs.addr >> 5) & uint64_t{3});
          const int32_t limit =
              std::min<int32_t>(static_cast<int32_t>(sm.l1.set_counts[s_idx]), aw);
          L1Line* ways = sm.l1.lines_flat.data() + s_idx * ways_cap;
          int32_t found_pos = -1;
          for (int32_t wi = 0; wi < limit; ++wi) {
            if (ways[wi].tag == tag) {
              found_pos = wi;
              break;
            }
          }
          if (found_pos >= 0 && ways[found_pos].sectors[sec_num].valid) {
            SmL1Cache::promote_line(ways, found_pos);
            const L1Sector& l1s = ways[0].sectors[sec_num];
            if (l1s.ready_at <= now) {
              ++sm.l1.hits;
              if (hit_floor > mop.max_ret) {
                mop.max_ret = hit_floor;
              }
            } else {
              ++sm.l1.merges;
              if (l1s.ready_at < kInfCycle) {
                const int64_t mret = std::max<int64_t>(hit_floor, l1s.ready_at);
                if (mret > mop.max_ret) {
                  mop.max_ret = mret;
                }
              } else {
                sm.l1.waiters[l1s.fill_id].push_back(L1Waiter{mop_id, hit_floor});
                ++mop.pending_resolutions;
              }
            }
          } else {
            ctx.scratch_miss_sectors.push_back(cs);
          }
        }

        bool allocated_or_evicted = false;
        bool has_prev_line = false;
        uint64_t prev_line = 0;
        for (const CoalescedSector& ms : ctx.scratch_miss_sectors) {
          ++sm.l1.misses;
          const std::size_t s_idx = static_cast<std::size_t>((ms.addr >> 7) & sm.l1.set_mask);
          const uint64_t tag = ms.addr & ~uint64_t{127};
          const uint32_t sec_num = static_cast<uint32_t>((ms.addr >> 5) & uint64_t{3});
          const int32_t sc_cnt = static_cast<int32_t>(sm.l1.set_counts[s_idx]);
          const int32_t limit = std::min<int32_t>(sc_cnt, aw);
          L1Line* ways = sm.l1.lines_flat.data() + s_idx * ways_cap;
          int32_t found_pos = -1;
          for (int32_t wi = 0; wi < limit; ++wi) {
            if (ways[wi].tag == tag) {
              found_pos = wi;
              break;
            }
          }
          L1Line* target_line = nullptr;
          if (found_pos >= 0) {
            SmL1Cache::promote_line(ways, found_pos);
            target_line = &ways[0];
          } else if (sc_cnt < aw) {
            for (int32_t wi = sc_cnt; wi > 0; --wi) {
              ways[wi] = ways[wi - 1];
            }
            ways[0] = L1Line{tag, {}};
            sm.l1.set_counts[s_idx] = static_cast<uint8_t>(sc_cnt + 1);
            target_line = &ways[0];
          } else {
            int32_t victim_pos = -1;
            for (int32_t wi = sc_cnt - 1; wi >= 0; --wi) {
              if (!ways[wi].has_pending_fill(now)) {
                victim_pos = wi;
                break;
              }
            }
            if (victim_pos >= 0) {
              for (int32_t wi = victim_pos; wi > 0; --wi) {
                ways[wi] = ways[wi - 1];
              }
              ways[0] = L1Line{tag, {}};
              target_line = &ways[0];
            }
          }
          uint64_t fill_id = 0;
          if (target_line != nullptr) {
            fill_id = sm.l1.next_fill_id++;
            L1Sector& l1s = target_line->sectors[sec_num];
            l1s.valid = true;
            l1s.ready_at = kInfCycle;
            l1s.fill_id = fill_id;
            allocated_or_evicted = true;
          }
          const bool nl = !has_prev_line || (tag != prev_line);
          has_prev_line = true;
          prev_line = tag;
          ++mop.pending_resolutions;
          sm.port.push_back(
              PortSector{ms.addr, now, ms.mask, mop_id, fill_id, false, nl, false, true},
              mem_prof.sm_queue_sectors);
        }

        if (!ctx.scratch_miss_sectors.empty()) {
          ++sm.port_state_ver;
          if (!sm.unit_busy_mem_frozen_parts.empty()) {
            check_unit_busy_memq_wakes(ctx, sm, s_i32, p_i32, now);
          }
        }
        if (allocated_or_evicted && !sm.ca_frozen_parts.empty()) {
          check_ca_l1_wakes(ctx, sm, s_i32, p_i32, now);
        }
        if (mop.pending_resolutions == 0) {
          push_part_token(
              sm, part, p_i32, TokenEvent{mop.max_ret, &cta, warp.warp_idx, tok_slot, tok_gen});
          ctx.free_mem_op_ids.push_back(mop_id);
        }
      }
    } else {
      const bool is_write = (hop.kind == OpKind::Store);
      if (is_write && ctx.has_l1_loads && sm.l1.enabled()) {
        if (sm.l1.write_invalidate(sm.smem_used, warp.cached_sectors) &&
            !sm.ca_frozen_parts.empty()) {
          check_ca_l1_wakes(ctx, sm, s_i32, p_i32, now);
        }
      }
      uint32_t mop_id = 0;
      if (!ctx.free_mem_op_ids.empty()) {
        mop_id = ctx.free_mem_op_ids.back();
        ctx.free_mem_op_ids.pop_back();
      } else {
        mop_id = static_cast<uint32_t>(ctx.mem_op_pool.size());
        ctx.mem_op_pool.emplace_back();
      }
      PendingMemOp& mop = ctx.mem_op_pool[static_cast<std::size_t>(mop_id)];
      mop.cta = &cta;
      mop.gen = tok_gen;
      mop.max_ret = 0;
      mop.warp_idx = warp.warp_idx;
      mop.slot = tok_slot;
      mop.part_idx = p_i32;
      mop.panel_slot = 0;
      mop.pending_resolutions = 0;
      mop.is_cp_async = false;
      mop.is_ca_load = false;

      const std::size_t nsec = warp.cached_sectors.size();
      for (std::size_t si = 0; si < nsec; ++si) {
        const CoalescedSector& sec = warp.cached_sectors[si];
        sm.port.push_back(
            PortSector{sec.addr, now, sec.mask, mop_id, uint64_t{0}, is_write, sec.new_line,
                       si + 1 == nsec, false},
            mem_prof.sm_queue_sectors);
      }
      ++sm.port_state_ver;
      if (!sm.unit_busy_mem_frozen_parts.empty()) {
        check_unit_busy_memq_wakes(ctx, sm, s_i32, p_i32, now);
      }
    }
  }

  ++warp.pc;
  warp.group_idx = 0;
  wh.at_exec = 0;
  wh.cached_unit_ptr = nullptr;
  wh.is_mem_op = 0;
  wh.deps_pending = 0;
  invalidate_warp_step_caches(warp);
  const StepOutcome post_res = advance_post_grant(ctx, part, wh, s_i32, now, err);
  if (post_res == StepOutcome::Error) {
    return StepOutcome::Error;
  }
  return StepOutcome::Issued;
}

inline void add_nonuniform_outcome(EngineContext& ctx, int32_t tmpl_idx, StepOutcome st) {
  StallTotals& totals = ctx.out.templates[static_cast<std::size_t>(tmpl_idx)].stalls;
  switch (st) {
    case StepOutcome::AtExec:
    case StepOutcome::Finished:
    case StepOutcome::Error:
      break;
    case StepOutcome::Issued:
      ++totals.issued;
      break;
    case StepOutcome::Launch:
      ++totals.launch;
      break;
    case StepOutcome::Dependency:
      ++totals.dependency;
      break;
    case StepOutcome::Barrier:
      ++totals.barrier;
      break;
    case StepOutcome::MemoryQueue:
      ++totals.memory_queue;
      break;
    case StepOutcome::UnitBusy:
      ++totals.unit_busy;
      break;
    case StepOutcome::IssueSlot:
      ++totals.issue_slot;
      break;
  }
}

StepOutcome step_warp_multi_issue(EngineContext& ctx,
                                  PartitionState& part,
                                  WarpHot& wh,
                                  const HotOp& hop,
                                  int64_t eff_interval,
                                  int64_t eff_latency,
                                  int32_t s_i32,
                                  std::size_t idx,
                                  int64_t now,
                                  int64_t slots_left,
                                  int64_t& earliest_free_out,
                                  std::string& err) {
  const PartUnitRef& uref = part.unit_refs[static_cast<std::size_t>(hop.a)];
  int64_t* target_free_slot = nullptr;
  int64_t earliest_free = kInfCycle;
  int64_t* const fv = uref.insts;
  const std::size_t cnt = static_cast<std::size_t>(uref.inst_count);
  for (std::size_t inst = 0; inst < cnt; ++inst) {
    const int64_t ft = fv[inst];
    if (ft <= now) {
      target_free_slot = &fv[inst];
      break;
    }
    if (ft < earliest_free) {
      earliest_free = ft;
    }
  }

  if (target_free_slot == nullptr) {
    wh.fast_state = WarpFastState::UnitBusyIssue;
    wh.block_until = earliest_free;
    wh.last_skippable = SkippableState::UnitBusy;
    earliest_free_out = earliest_free;
    return StepOutcome::UnitBusy;
  }

  if (slots_left == 0) {
    wh.last_skippable = SkippableState::None;
    return StepOutcome::IssueSlot;
  }

  *target_free_slot = now + eff_interval;
  if (ctx.plan.profile.arbitration == Arbitration::RoundRobin) {
    part.rr_pos = idx + std::size_t{1};
  }
  wh.last_skippable = SkippableState::None;

  WarpState& warp = *wh.warp;
  CtaState& cta = *wh.cta;
  ++warp.group_idx;
  if (warp.group_idx == hop.b) {
    if (hop.c >= 0) {
      const int32_t slot = hop.c;
      ++warp.pending_tokens;
      ++cta.total_pending_tokens;
      push_part_token(ctx.sms[static_cast<std::size_t>(s_i32)],
                      part,
                      warp.partition,
                      TokenEvent{now + eff_latency,
                                 &cta,
                                 warp.warp_idx,
                                 slot,
                                 warp.slot_gen[static_cast<std::size_t>(slot)]});
    }
    ++warp.pc;
    warp.group_idx = 0;
    wh.at_exec = 0;
    wh.cached_unit_ptr = nullptr;
    wh.is_mem_op = 0;
    wh.deps_pending = 0;
    invalidate_warp_step_caches(warp);
    const StepOutcome post_res = advance_post_grant(ctx, part, wh, s_i32, now, err);
    if (post_res == StepOutcome::Error) {
      return StepOutcome::Error;
    }
  }
  return StepOutcome::Issued;
}

template <bool Uniform, bool UseMask>
void compact_finished_partition(EngineContext& ctx,
                                PartitionState& part,
                                int32_t s_i32,
                                int32_t p_i32) {
  std::size_t wr = 0;
  std::size_t new_rr = 0;
  const std::size_t old_sz = part.hot.size();
  int32_t new_tmpl = -1;
  uint64_t new_mask = uint64_t{0};
  for (std::size_t rd = 0; rd < old_sz; ++rd) {
    if (rd == part.rr_pos) {
      new_rr = wr;
    }
    if (part.hot[rd].finished == 0) {
      if (wr != rd) {
        part.hot[wr] = part.hot[rd];
      }
      part.hot[wr].warp->part_slot = static_cast<uint32_t>(wr);
      if constexpr (UseMask) {
        if (part.hot[wr].sleeping == 0) {
          new_mask |= (uint64_t{1} << static_cast<uint32_t>(wr));
        }
      }
      if constexpr (!Uniform) {
        const int32_t wt = part.hot[wr].template_idx;
        if (new_tmpl == -1) {
          new_tmpl = wt;
        } else if (new_tmpl != wt) {
          new_tmpl = -2;
        }
      }
      ++wr;
    }
  }
  if (part.rr_pos == old_sz) {
    new_rr = wr;
  }
  part.hot.resize(wr);
  part.rr_pos = new_rr;
  if constexpr (UseMask) {
    part.active_mask = new_mask;
  }
  if (wr == std::size_t{0}) {
    part.uniform_template_idx = -1;
    part.dep_panel_count = 0;
    part.use_sleep_mask = true;
    part.active_mask = uint64_t{0};
    ctx.clear_part_dirty(s_i32, p_i32);
    return;
  }
  if constexpr (!Uniform) {
    part.uniform_template_idx = new_tmpl;
  }
}

inline void freeze_partition_fast(EngineContext& ctx,
                                  SmState& sm,
                                  PartitionState& part,
                                  int32_t s_i32,
                                  int32_t p_i32,
                                  int64_t now,
                                  int64_t local_wake,
                                  bool has_memq,
                                  bool has_cp,
                                  bool has_ca,
                                  int64_t unit_busy_max_sec,
                                  int64_t memq_min_sec) {
  part.frozen = true;
  part.frozen_since = now;
  part.frozen_has_memq = has_memq;
  part.frozen_has_cp = has_cp;
  part.frozen_has_ca = has_ca;
  part.frozen_unit_busy_max_sec = unit_busy_max_sec;
  part.frozen_memq_min_sec = memq_min_sec;
  const bool is_mem_freeze = (has_memq || unit_busy_max_sec > 0 || has_cp || has_ca);
  part.pure_until = !is_mem_freeze
                        ? local_wake
                        : ((ctx.plan.profile.partitions > int64_t{1}) ? int64_t{0} : int64_t{-1});
  part.pure_has_mem = is_mem_freeze;
  sm.part_wake_at[static_cast<std::size_t>(p_i32)] = local_wake;
  if (local_wake < sm.min_part_wake) {
    sm.min_part_wake = local_wake;
  }
  if (local_wake < sm.earliest_phase1_cycle) {
    sm.earliest_phase1_cycle = local_wake;
  }
  if (has_memq && !part.in_memq_list) {
    part.in_memq_list = true;
    sm.memq_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
  }
  if (unit_busy_max_sec > 0 && !part.in_ub_mem_list) {
    part.in_ub_mem_list = true;
    sm.unit_busy_mem_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
  }
  if (has_ca && !part.in_ca_list) {
    part.in_ca_list = true;
    sm.ca_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
  }
  ctx.clear_part_dirty(s_i32, p_i32);
}

bool step_partition_fast_cold(EngineContext& ctx,
                              SmState& sm,
                              PartitionState& part,
                              WarpHot& wh,
                              const HotOp& hop,
                              int32_t s_i32,
                              int32_t p_i32,
                              std::size_t idx,
                              int64_t now,
                              int64_t& slots_left,
                              int64_t& local_wake,
                              int64_t& unit_busy_max_sec,
                              int64_t& memq_min_sec,
                              uint64_t& sc,
                              std::string& err) {
  constexpr uint64_t kIncIssued = uint64_t{1};
  constexpr uint64_t kIncUb = uint64_t{1} << 8;
  constexpr uint64_t kIncMemq = uint64_t{1} << 32;
  constexpr uint64_t kIncSlot = uint64_t{1} << 40;
  constexpr uint64_t kIncGrantUb = uint64_t{1} << 48;
  constexpr uint64_t kFlagCanFreeze = uint64_t{1} << 56;
  constexpr uint64_t kFlagGrantCanFreeze = uint64_t{1} << 57;
  constexpr uint64_t kFlagPushedMem = uint64_t{1} << 58;
  constexpr uint64_t kFlagAnyFinished = uint64_t{1} << 59;
  constexpr uint64_t kFlagHasMemq = uint64_t{1} << 60;
  constexpr uint64_t kFlagHasCp = uint64_t{1} << 61;
  constexpr uint64_t kFlagNonPure = uint64_t{1} << 62;
  constexpr uint64_t kFlagHasCa = uint64_t{1} << 63;

  if (wh.is_mem_op == uint8_t{3}) {
    const PanelSlot& pslot =
        wh.cta->panel_slots[static_cast<std::size_t>(wh.warp->cached_slot)];
    if (pslot.gen != wh.warp->slot_write_gen[static_cast<std::size_t>(wh.warp->cached_slot)] ||
        now < pslot.free_at || pslot.commit_scheduled) {
      wh.is_mem_op = uint8_t{1};
      wh.group_rem = 0;
    } else {
      const int64_t nsec = static_cast<int64_t>(wh.group_rem);
      if (sm.port.queued_sectors() + nsec > ctx.plan.memory.sm_queue_sectors) {
        sc |= kFlagHasMemq | kFlagHasCp;
        if (nsec < memq_min_sec) {
          memq_min_sec = nsec;
        }
        sc += kIncMemq;
        return true;
      }
      wh.is_mem_op = uint8_t{1};
      wh.group_rem = 0;
    }
  } else if (wh.is_mem_op == uint8_t{2}) {
    const int64_t nsec = static_cast<int64_t>(wh.group_rem);
    if (sm.port.queued_sectors() + nsec > ctx.plan.memory.sm_queue_sectors) {
      sc |= kFlagHasMemq;
      if (nsec < memq_min_sec) {
        memq_min_sec = nsec;
      }
      sc += kIncMemq;
      return true;
    }
    wh.is_mem_op = uint8_t{1};
    wh.group_rem = 0;
  } else if (wh.is_mem_op == uint8_t{1} && hop.kind != OpKind::CpAsync && hop.is_ca_load == 0 &&
             now < wh.warp->unit_blocked_until) {
    const int64_t nsec = static_cast<int64_t>(wh.warp->cached_sectors.size());
    sc |= kFlagNonPure;
    if (nsec > 0 && sm.port.queued_sectors() + nsec > ctx.plan.memory.sm_queue_sectors) {
      sc |= kFlagHasMemq;
      if (nsec < memq_min_sec) {
        memq_min_sec = nsec;
      }
      wh.last_skippable = SkippableState::MemoryQueue;
      wh.is_mem_op = uint8_t{2};
      wh.group_rem = static_cast<int32_t>(nsec);
      sc += kIncMemq;
    } else {
      if (nsec > unit_busy_max_sec) {
        unit_busy_max_sec = nsec;
      }
      wh.block_until = wh.warp->unit_blocked_until;
      wh.last_skippable = SkippableState::UnitBusy;
      if (wh.block_until < local_wake) {
        local_wake = wh.block_until;
      }
      sc += kIncUb;
    }
    return true;
  }
  if (wh.is_mem_op != 0) {
    const StepOutcome sout =
        step_warp_slow_exec(ctx, sm, part, wh, hop, s_i32, p_i32, idx, now, slots_left, err);
    if (sout == StepOutcome::Error) {
      return false;
    }
    if (sout == StepOutcome::Issued) {
      --slots_left;
      sc &= ~kFlagCanFreeze;
      sc |= kFlagPushedMem;
      sc += kIncIssued;
      if (wh.finished != 0) {
        sc |= kFlagAnyFinished;
      } else if (wh.fast_state >= WarpFastState::DepTok ||
                 (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
        put_warp_to_sleep(part, wh, idx, now);
      } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
                 wh.cached_unit_ptr != nullptr && *wh.cached_unit_ptr > now + int64_t{1}) {
        wh.fast_state = WarpFastState::UnitBusyIssue;
        wh.block_until = *wh.cached_unit_ptr;
        wh.last_skippable = SkippableState::UnitBusy;
        sc += kIncGrantUb;
        if (wh.block_until < local_wake) {
          local_wake = wh.block_until;
        }
      } else {
        sc &= ~kFlagGrantCanFreeze;
        if (wh.at_exec == 0 || wh.is_mem_op != 0 || wh.cached_unit_ptr == nullptr) {
          sc |= kFlagNonPure;
        }
      }
    } else if (sout == StepOutcome::MemoryQueue) {
      sc |= kFlagHasMemq;
      const int64_t msec =
          (hop.is_ca_load != 0) ? static_cast<int64_t>(wh.warp->cached_ca_misses)
                                : static_cast<int64_t>(wh.warp->cached_sectors.size());
      if (msec < memq_min_sec) {
        memq_min_sec = msec;
      }
      if (hop.kind == OpKind::CpAsync) {
        wh.is_mem_op = uint8_t{3};
        sc |= kFlagHasCp;
        wh.group_rem = static_cast<int32_t>(msec);
      } else if (hop.is_ca_load != 0) {
        wh.is_mem_op = uint8_t{1};
        sc |= kFlagHasCa;
      } else {
        wh.is_mem_op = uint8_t{2};
        wh.group_rem = static_cast<int32_t>(msec);
      }
      sc += kIncMemq;
    } else if (sout == StepOutcome::UnitBusy) {
      const int64_t nsec = static_cast<int64_t>(wh.warp->cached_sectors.size());
      if (nsec > unit_busy_max_sec) {
        unit_busy_max_sec = nsec;
      }
      if (wh.block_until < local_wake) {
        local_wake = wh.block_until;
      }
      if (hop.kind == OpKind::CpAsync) {
        sc |= kFlagHasCp;
      } else if (hop.is_ca_load != 0) {
        sc |= kFlagHasCa;
      }
      sc |= kFlagNonPure;
      sc += kIncUb;
    } else if (sout == StepOutcome::IssueSlot) {
      sc &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
      sc |= kFlagNonPure;
      sc += kIncSlot;
    }
    return true;
  }

  const PartUnitRef& uref = part.unit_refs[static_cast<std::size_t>(hop.a)];
  int64_t eff_interval = uref.interval;
  int64_t eff_latency = uref.latency;
  if (hop.is_smem_op != 0) {
    if (!eval_smem_op_timing(ctx.plan,
                             ctx.plan.templates[static_cast<std::size_t>(wh.template_idx)],
                             *wh.cta,
                             *wh.warp,
                             hop,
                             eff_interval,
                             eff_latency,
                             eff_interval,
                             eff_latency,
                             err)) {
      return false;
    }
  }
  int64_t earliest_multi = kInfCycle;
  const StepOutcome mout = step_warp_multi_issue(
      ctx, part, wh, hop, eff_interval, eff_latency, s_i32, idx, now, slots_left, earliest_multi, err);
  if (mout == StepOutcome::Error) {
    return false;
  }
  if (mout == StepOutcome::UnitBusy) {
    sc |= kFlagNonPure;
    sc += kIncUb;
    if (earliest_multi < local_wake) {
      local_wake = earliest_multi;
    }
  } else if (mout == StepOutcome::IssueSlot) {
    sc &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
    sc |= kFlagNonPure;
    sc += kIncSlot;
  } else {
    --slots_left;
    sc &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
    sc += kIncIssued;
    if (wh.finished != 0) {
      sc |= kFlagAnyFinished;
    } else if (wh.fast_state >= WarpFastState::DepTok ||
               (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
      put_warp_to_sleep(part, wh, idx, now);
    } else {
      sc |= kFlagNonPure;
    }
  }
  return true;
}

bool step_partition_fast(EngineContext& ctx,
                         SmState& sm,
                         PartitionState& part,
                         int32_t s_i32,
                         int32_t p_i32,
                         int64_t now,
                         std::string& err) {
  const std::size_t n_warps = part.hot.size();
  if (n_warps == std::size_t{0}) {
    ctx.clear_part_dirty(s_i32, p_i32);
    return true;
  }

  const LoweredPlan& plan = ctx.plan;
  const Profile& profile = plan.profile;
  const bool is_rr = (profile.arbitration == Arbitration::RoundRobin);
  const std::size_t start_pos =
      (is_rr && part.rr_pos < n_warps) ? part.rr_pos : std::size_t{0};

  // Packed counters + flags inside one 64-bit register `sc`:
  // bytes 0..5: issued, unit_busy, barrier, launch, mem_queue, issue_slot
  // byte 6: grant_f_ub; byte 7: flags (bits 56..63).
  constexpr uint64_t kIncIssued = uint64_t{1};
  constexpr uint64_t kIncUb = uint64_t{1} << 8;
  constexpr uint64_t kIncBar = uint64_t{1} << 16;
  constexpr uint64_t kIncLaunch = uint64_t{1} << 24;
  constexpr uint64_t kIncSlot = uint64_t{1} << 40;
  constexpr uint64_t kIncGrantUb = uint64_t{1} << 48;
  constexpr uint64_t kFlagCanFreeze = uint64_t{1} << 56;
  constexpr uint64_t kFlagGrantCanFreeze = uint64_t{1} << 57;
  constexpr uint64_t kFlagPushedMem = uint64_t{1} << 58;
  constexpr uint64_t kFlagAnyFinished = uint64_t{1} << 59;
  constexpr uint64_t kFlagHasMemq = uint64_t{1} << 60;
  constexpr uint64_t kFlagHasCp = uint64_t{1} << 61;
  constexpr uint64_t kFlagNonPure = uint64_t{1} << 62;
  constexpr uint64_t kFlagHasCa = uint64_t{1} << 63;
  part.pure_until = -1;
  uint64_t sc = kFlagCanFreeze | kFlagGrantCanFreeze;
  int64_t slots_left = profile.issue_per_partition;
  int64_t local_wake = kInfCycle;
  int64_t unit_busy_max_sec = 0;
  int64_t memq_min_sec = kInfCycle;

  WarpHot* const hot_arr = part.hot.data();
  uint64_t work_mask = part.active_mask;
  if (start_pos != std::size_t{0}) {
    const uint32_t sp = static_cast<uint32_t>(start_pos);
    const uint32_t nw = static_cast<uint32_t>(n_warps);
    const uint64_t lo_bits = work_mask & ((uint64_t{1} << sp) - uint64_t{1});
    work_mask = (work_mask >> sp) | (lo_bits << (nw - sp));
  }

  while (work_mask != uint64_t{0}) {
    const std::size_t bit = static_cast<std::size_t>(ctz64(work_mask));
    work_mask &= (work_mask - uint64_t{1});
    std::size_t idx = bit + start_pos;
    if (idx >= n_warps) {
      idx -= n_warps;
    }

    WarpHot& wh = hot_arr[idx];
    const WarpFastState fs = wh.fast_state;
    if (fs != WarpFastState::Eval) {
      if (fs == WarpFastState::UnitBusyIssue) {
        if (now < wh.block_until) {
          if (wh.block_until < local_wake) {
            local_wake = wh.block_until;
          }
          if (wh.block_until <= now + int64_t{2} &&
              (wh.cached_unit_ptr == nullptr ||
               (wh.group_rem == 1 &&
                wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0))) {
            sc |= kFlagNonPure;
          }
          sc += kIncUb;
          continue;
        }
        wh.fast_state = WarpFastState::Eval;
        if (wh.cached_unit_ptr != nullptr) {
          goto fast_unit_check;
        }
      } else if (fs <= WarpFastState::Barrier) {
        if (now < wh.block_until) {
          if (wh.block_until < local_wake) {
            local_wake = wh.block_until;
          }
          if (wh.block_until <= now + int64_t{2}) {
            sc |= kFlagNonPure;
          }
          sc += (fs == WarpFastState::Launch) ? kIncLaunch : kIncBar;
          continue;
        }
        wh.fast_state = WarpFastState::Eval;
      } else {
        put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        continue;
      }
    }

    if (wh.at_exec == 0) {
      const StepOutcome zc = step_warp_zero_cost(ctx, part, wh, s_i32, now, false, err);
      if (zc == StepOutcome::Error) {
        return false;
      }
      if (zc == StepOutcome::Finished) {
        sc |= kFlagAnyFinished;
        continue;
      }
      if (zc == StepOutcome::Dependency) {
        if (part.min_tok <= now + int64_t{2} || !wh.warp->use_token_mask) {
          sc |= kFlagNonPure;
        }
        put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        continue;
      }
      if (zc == StepOutcome::Barrier) {
        if (wh.block_until == kInfCycle) {
          put_warp_to_sleep(part, wh, idx, now - int64_t{1});
          continue;
        }
        sc += kIncBar;
        if (wh.block_until < local_wake) {
          local_wake = wh.block_until;
        }
        if (wh.block_until <= now + int64_t{2}) {
          sc |= kFlagNonPure;
        }
        continue;
      }
    }

    if (wh.deps_pending != 0) {
      const WarpState& cwarp = *wh.warp;
      const HotOp& dhop = wh.cta->hot_ops[static_cast<std::size_t>(cwarp.pc)];
      bool dep_blocked = false;
      if (wh.deps_pending == uint8_t{1}) {
        dep_blocked = ((dhop.deps_mask & ~cwarp.visible_mask) != uint64_t{0});
      } else {
        const std::vector<int32_t>& deps =
            plan.templates[static_cast<std::size_t>(wh.template_idx)]
                .ops[static_cast<std::size_t>(cwarp.pc)]
                .deps;
        for (int32_t dep : deps) {
          if (cwarp.slot_visible[static_cast<std::size_t>(dep)] == 0) {
            dep_blocked = true;
            break;
          }
        }
      }
      if (dep_blocked) {
        wh.fast_state = WarpFastState::DepTok;
        wh.last_skippable = SkippableState::Dependency;
        if (part.min_tok <= now + int64_t{2} || !cwarp.use_token_mask) {
          sc |= kFlagNonPure;
        }
        put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        continue;
      }
      wh.deps_pending = 0;
      if (wh.is_mem_op == 0) {
        cache_hot_unit_ptr_after_deps(part, dhop, wh);
      }
    }

  fast_unit_check:
    int64_t* const cptr = wh.cached_unit_ptr;
    if (cptr != nullptr) {
      const int64_t ft = *cptr;
      if (ft > now) {
        wh.fast_state = WarpFastState::UnitBusyIssue;
        wh.block_until = ft;
        wh.last_skippable = SkippableState::UnitBusy;
        sc += kIncUb;
        if (ft < local_wake) {
          local_wake = ft;
        }
        if (ft <= now + int64_t{2} && wh.group_rem == 1 &&
            wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0) {
          sc |= kFlagNonPure;
        }
        continue;
      }
      if (slots_left == 0) {
        wh.last_skippable = SkippableState::None;
        sc += kIncSlot;
        sc &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
        if (wh.group_rem == 1 &&
            wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0) {
          sc |= kFlagNonPure;
        }
        continue;
      }

      --slots_left;
      sc &= ~kFlagCanFreeze;
      *cptr = now + static_cast<int64_t>(wh.cached_interval);
      if (is_rr) {
        part.rr_pos = idx + std::size_t{1};
      }
      wh.last_skippable = SkippableState::None;
      sc += kIncIssued;

      if (--wh.group_rem > 0) {
        const int64_t ft_after = *cptr;
        if (ft_after > now + int64_t{1}) {
          wh.fast_state = WarpFastState::UnitBusyIssue;
          wh.block_until = ft_after;
          wh.last_skippable = SkippableState::UnitBusy;
          sc += kIncGrantUb;
          if (ft_after < local_wake) {
            local_wake = ft_after;
          }
          if (ft_after <= now + int64_t{2} && wh.group_rem == 1 &&
              wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0) {
            sc |= kFlagNonPure;
          }
        } else {
          sc &= ~kFlagGrantCanFreeze;
          if (wh.group_rem == 1 &&
              wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0) {
            sc |= kFlagNonPure;
          }
        }
        continue;
      }

      WarpState& warp = *wh.warp;
      CtaState& cta = *wh.cta;
      if (wh.cached_c >= 0) {
        const int32_t slot = wh.cached_c;
        ++warp.pending_tokens;
        ++cta.total_pending_tokens;
        push_part_token_active(sm,
                               part,
                               TokenEvent{now + static_cast<int64_t>(wh.cached_latency),
                                          &cta,
                                          warp.warp_idx,
                                          slot,
                                          warp.slot_gen[static_cast<std::size_t>(slot)]});
      }
      const int32_t next_pc = ++warp.pc;
      warp.cached_pure_tail_lb = -1;
      warp.group_idx = 0;
      if (next_pc < warp.boundary_pc) {
        const HotOp& nh = cta.hot_ops[static_cast<std::size_t>(next_pc)];
        if (nh.is_exec != 0) {
          wh.at_exec = 1;
          wh.is_mem_op = nh.is_mem_op;
          if (nh.has_deps == uint8_t{1}) {
            if ((nh.deps_mask & ~warp.visible_mask) != uint64_t{0}) {
              wh.cached_unit_ptr = nullptr;
              wh.deps_pending = 1;
              wh.fast_state = WarpFastState::DepTok;
              wh.last_skippable = SkippableState::Dependency;
              put_warp_to_sleep(part, wh, idx, now);
              continue;
            }
          } else if (nh.has_deps != uint8_t{0}) {
            wh.cached_unit_ptr = nullptr;
            wh.deps_pending = nh.has_deps;
            const std::vector<int32_t>& deps =
                plan.templates[static_cast<std::size_t>(wh.template_idx)]
                    .ops[static_cast<std::size_t>(next_pc)]
                    .deps;
            bool dep_fail = false;
            for (int32_t d : deps) {
              if (warp.slot_visible[static_cast<std::size_t>(d)] == 0) {
                dep_fail = true;
                break;
              }
            }
            if (dep_fail) {
              wh.fast_state = WarpFastState::DepTok;
              wh.last_skippable = SkippableState::Dependency;
              put_warp_to_sleep(part, wh, idx, now);
              continue;
            }
          }
          wh.deps_pending = 0;
          if (nh.is_mem_op == 0 && nh.is_smem_op == 0) {
            const PartUnitRef& nuref = part.unit_refs[static_cast<std::size_t>(nh.a)];
            int64_t* const ncptr = nuref.single_free;
            wh.cached_unit_ptr = ncptr;
            if (ncptr != nullptr) {
              wh.cached_interval = nuref.interval;
              wh.cached_latency = static_cast<int32_t>(nuref.latency);
              wh.cached_c = nh.c;
              wh.group_rem = nh.b;
              const int64_t nft = *ncptr;
              if (nft <= now + int64_t{2} && nh.b == 1 && nh.is_terminal_pure != 0) {
                sc |= kFlagNonPure;
              }
              if (nft > now + int64_t{1}) {
                wh.fast_state = WarpFastState::UnitBusyIssue;
                wh.block_until = nft;
                wh.last_skippable = SkippableState::UnitBusy;
                sc += kIncGrantUb;
                if (nft < local_wake) {
                  local_wake = nft;
                }
                continue;
              }
            } else {
              sc |= kFlagNonPure;
            }
          } else {
            wh.cached_unit_ptr = nullptr;
            sc |= kFlagNonPure;
          }
          sc &= ~kFlagGrantCanFreeze;
          continue;
        }
      }
      wh.at_exec = 0;
      wh.cached_unit_ptr = nullptr;
      wh.is_mem_op = 0;
      wh.deps_pending = 0;
      const StepOutcome post_res = step_warp_zero_cost(ctx, part, wh, s_i32, now, true, err);
      if (post_res == StepOutcome::Error) {
        return false;
      }
      if (post_res == StepOutcome::Finished) {
        sc |= kFlagAnyFinished;
      } else if (wh.fast_state >= WarpFastState::DepTok ||
                 (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
        put_warp_to_sleep(part, wh, idx, now);
      } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
                 wh.cached_unit_ptr != nullptr && *wh.cached_unit_ptr > now + int64_t{1}) {
        wh.fast_state = WarpFastState::UnitBusyIssue;
        wh.block_until = *wh.cached_unit_ptr;
        wh.last_skippable = SkippableState::UnitBusy;
        sc += kIncGrantUb;
        if (wh.block_until < local_wake) {
          local_wake = wh.block_until;
        }
        if (wh.block_until <= now + int64_t{2} && wh.group_rem == 1 &&
            wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0) {
          sc |= kFlagNonPure;
        }
      } else {
        sc &= ~kFlagGrantCanFreeze;
        if (wh.at_exec == 0 || wh.is_mem_op != 0 || wh.cached_unit_ptr == nullptr ||
            (wh.fast_state == WarpFastState::Barrier && wh.block_until <= now + int64_t{2}) ||
            (wh.fast_state == WarpFastState::Eval && wh.group_rem == 1 &&
             wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].is_terminal_pure != 0)) {
          sc |= kFlagNonPure;
        }
      }
      continue;
    }

    const HotOp& hop = wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)];
    if (!step_partition_fast_cold(ctx,
                                  sm,
                                  part,
                                  wh,
                                  hop,
                                  s_i32,
                                  p_i32,
                                  idx,
                                  now,
                                  slots_left,
                                  local_wake,
                                  unit_busy_max_sec,
                                  memq_min_sec,
                                  sc,
                                  err)) {
      return false;
    }
  }

  if ((sc & uint64_t{0xff}) != uint64_t{0} && now > sm.last_grant_cycle) {
    sm.last_grant_cycle = now;
  }
  if ((sc & uint64_t{0x0000ffffffffffff}) != uint64_t{0}) {
    StallTotals& st = ctx.out.templates[static_cast<std::size_t>(part.uniform_template_idx)].stalls;
    st.issued += static_cast<int64_t>(sc & uint64_t{0xff});
    st.unit_busy += static_cast<int64_t>((sc >> 8) & uint64_t{0xff});
    st.barrier += static_cast<int64_t>((sc >> 16) & uint64_t{0xff});
    st.launch += static_cast<int64_t>((sc >> 24) & uint64_t{0xff});
    st.memory_queue += static_cast<int64_t>((sc >> 32) & uint64_t{0xff});
    st.issue_slot += static_cast<int64_t>((sc >> 40) & uint64_t{0xff});
  }

  if ((sc & kFlagAnyFinished) != uint64_t{0}) {
    compact_finished_partition<true, true>(ctx, part, s_i32, p_i32);
    if (part.hot.empty()) {
      return true;
    }
  }

  if ((sc & kFlagCanFreeze) == uint64_t{0} && (sc & kFlagGrantCanFreeze) != uint64_t{0} &&
      (sc & kFlagPushedMem) != uint64_t{0} &&
      ((ctx.has_l1_loads && (sc & kFlagHasCa) != uint64_t{0}) ||
       (unit_busy_max_sec > 0 &&
        sm.port.queued_sectors() + unit_busy_max_sec > plan.memory.sm_queue_sectors))) {
    sc &= ~kFlagGrantCanFreeze;
  }

  if (part.min_tok < local_wake) {
    local_wake = part.min_tok;
  }
  if ((sc & (kFlagCanFreeze | kFlagGrantCanFreeze)) != uint64_t{0} &&
      local_wake > now + int64_t{1}) {
    const bool has_memq_now = ((sc & kFlagHasMemq) != uint64_t{0});
    const bool has_cp_now = ((sc & kFlagHasCp) != uint64_t{0});
    const bool has_ca_now = ((sc & kFlagHasCa) != uint64_t{0});
    const uint64_t base_ub = (sc >> 8) & uint64_t{0xff};
    const uint64_t gr_ub = (sc >> 48) & uint64_t{0xff};
    const uint64_t f_ub = ((sc & kFlagCanFreeze) != uint64_t{0}) ? base_ub : (base_ub + gr_ub);
    part.frozen_packed = ((sc >> 24) & uint64_t{0xff}) |
                         (((sc >> 16) & uint64_t{0xff}) << 16) |
                         (((sc >> 32) & uint64_t{0xff}) << 24) |
                         (f_ub << 32);
    freeze_partition_fast(ctx,
                          sm,
                          part,
                          s_i32,
                          p_i32,
                          now,
                          local_wake,
                          has_memq_now,
                          has_cp_now,
                          has_ca_now,
                          unit_busy_max_sec,
                          memq_min_sec);
  } else if ((sc & kFlagNonPure) != uint64_t{0} && (sc & kFlagAnyFinished) == uint64_t{0}) {
    part.pure_until = 0;
  }
  return true;
}

template <bool Uniform, bool UseMask>
bool step_partition_impl(EngineContext& ctx, int32_t s_i32, int32_t p_i32, int64_t now,
                         std::string& err) {
  const LoweredPlan& plan = ctx.plan;
  const Profile& profile = plan.profile;
  SmState& sm = ctx.sms[static_cast<std::size_t>(s_i32)];
  PartitionState& part = sm.partitions[static_cast<std::size_t>(p_i32)];
  const std::size_t n_warps = part.hot.size();
  if (n_warps == std::size_t{0}) {
    ctx.clear_part_dirty(s_i32, p_i32);
    return true;
  }

  const bool is_rr = (profile.arbitration == Arbitration::RoundRobin);
  const std::size_t start_pos =
      (is_rr && part.rr_pos < n_warps) ? part.rr_pos : std::size_t{0};

  constexpr uint32_t kFlagCanFreeze = 1u << 0;
  constexpr uint32_t kFlagGrantCanFreeze = 1u << 1;
  constexpr uint32_t kFlagPushedMem = 1u << 2;
  constexpr uint32_t kFlagAnyFinished = 1u << 3;
  constexpr uint32_t kFlagHasMemq = 1u << 4;
  constexpr uint32_t kFlagAnyGrant = 1u << 5;
  constexpr uint32_t kFlagHasCp = 1u << 6;
  constexpr uint32_t kFlagHasCa = 1u << 7;
  part.pure_until = -1;

  int64_t slots_left = profile.issue_per_partition;
  uint32_t flags = kFlagCanFreeze | (UseMask ? kFlagGrantCanFreeze : 0u);
  int64_t local_wake = kInfCycle;
  int64_t unit_busy_max_sec = 0;
  int64_t memq_min_sec = kInfCycle;

  int64_t l_launch = 0;
  int64_t l_issued = 0;
  int64_t l_dep = 0;
  int64_t l_bar = 0;
  int64_t l_memq = 0;
  int64_t l_ub = 0;
  int64_t l_slot = 0;
  int64_t grant_f_ub = 0;

  WarpHot* const hot_arr = part.hot.data();

  uint64_t hi_mask = uint64_t{0};
  uint64_t lo_mask = uint64_t{0};
  if constexpr (UseMask) {
    hi_mask = part.active_mask & ((~uint64_t{0}) << static_cast<uint32_t>(start_pos));
    lo_mask = part.active_mask ^ hi_mask;
  }
  std::size_t step = 0;

  while (true) {
    std::size_t idx = 0;
    if constexpr (UseMask) {
      if (hi_mask != uint64_t{0}) {
        idx = static_cast<std::size_t>(ctz64(hi_mask));
        hi_mask &= (hi_mask - uint64_t{1});
      } else if (lo_mask != uint64_t{0}) {
        idx = static_cast<std::size_t>(ctz64(lo_mask));
        lo_mask &= (lo_mask - uint64_t{1});
      } else {
        break;
      }
    } else {
      if (step >= n_warps) {
        break;
      }
      idx = (start_pos + step < n_warps) ? (start_pos + step) : (start_pos + step - n_warps);
      ++step;
    }

    WarpHot& wh = hot_arr[idx];

    const WarpFastState fs = wh.fast_state;
    if (fs != WarpFastState::Eval) {
      if (fs <= WarpFastState::UnitBusyIssue) {
        if (now < wh.block_until) {
          if (wh.block_until < local_wake) {
            local_wake = wh.block_until;
          }
          if constexpr (Uniform) {
            if (fs == WarpFastState::Launch) {
              ++l_launch;
            } else if (fs == WarpFastState::Barrier) {
              ++l_bar;
            } else {
              ++l_ub;
            }
          } else {
            StallTotals& dst = ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls;
            if (fs == WarpFastState::Launch) {
              ++dst.launch;
            } else if (fs == WarpFastState::Barrier) {
              ++dst.barrier;
            } else {
              ++dst.unit_busy;
            }
          }
          continue;
        }
        wh.fast_state = WarpFastState::Eval;
      } else {
        if constexpr (UseMask) {
          put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        } else if constexpr (Uniform) {
          ++l_dep;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.dependency;
        }
        continue;
      }
    }

    if (wh.at_exec == 0) {
      const StepOutcome zc = step_warp_zero_cost(ctx, part, wh, s_i32, now, false, err);
      if (zc == StepOutcome::Error) {
        return false;
      }
      if (zc == StepOutcome::Finished) {
        flags |= kFlagAnyFinished;
        continue;
      }
      if (zc == StepOutcome::Dependency) {
        if constexpr (UseMask) {
          put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        } else if constexpr (Uniform) {
          ++l_dep;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.dependency;
        }
        continue;
      }
      if (zc == StepOutcome::Barrier) {
        if constexpr (UseMask) {
          if (wh.block_until == kInfCycle) {
            put_warp_to_sleep(part, wh, idx, now - int64_t{1});
            continue;
          }
        }
        if constexpr (Uniform) {
          ++l_bar;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.barrier;
        }
        if (wh.block_until < local_wake) {
          local_wake = wh.block_until;
        }
        continue;
      }
    }

    if (wh.deps_pending != 0) {
      const WarpState& cwarp = *wh.warp;
      const HotOp& dhop = wh.cta->hot_ops[static_cast<std::size_t>(cwarp.pc)];
      bool dep_blocked = false;
      if (wh.deps_pending == uint8_t{1}) {
        dep_blocked = ((dhop.deps_mask & ~cwarp.visible_mask) != uint64_t{0});
      } else {
        const std::vector<int32_t>& deps =
            plan.templates[static_cast<std::size_t>(wh.template_idx)]
                .ops[static_cast<std::size_t>(cwarp.pc)]
                .deps;
        for (int32_t dep : deps) {
          if (cwarp.slot_visible[static_cast<std::size_t>(dep)] == 0) {
            dep_blocked = true;
            break;
          }
        }
      }
      if (dep_blocked) {
        wh.fast_state = WarpFastState::DepTok;
        wh.last_skippable = SkippableState::Dependency;
        if constexpr (UseMask) {
          put_warp_to_sleep(part, wh, idx, now - int64_t{1});
        } else if constexpr (Uniform) {
          ++l_dep;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.dependency;
        }
        continue;
      }
      wh.deps_pending = 0;
      if (wh.is_mem_op == 0) {
        cache_hot_unit_ptr_after_deps(part, dhop, wh);
      }
    }

    int64_t* const cptr = wh.cached_unit_ptr;
    if (cptr != nullptr) {
      const int64_t ft = *cptr;
      if (ft > now) {
        wh.fast_state = WarpFastState::UnitBusyIssue;
        wh.block_until = ft;
        wh.last_skippable = SkippableState::UnitBusy;
        if constexpr (Uniform) {
          ++l_ub;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.unit_busy;
        }
        if (ft < local_wake) {
          local_wake = ft;
        }
        continue;
      }
      if (slots_left == 0) {
        wh.last_skippable = SkippableState::None;
        if constexpr (Uniform) {
          ++l_slot;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.issue_slot;
        }
        flags &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
        continue;
      }

      --slots_left;
      flags = (flags & ~kFlagCanFreeze) | kFlagAnyGrant;
      *cptr = now + static_cast<int64_t>(wh.cached_interval);
      if (is_rr) {
        part.rr_pos = idx + std::size_t{1};
      }
      wh.last_skippable = SkippableState::None;
      if constexpr (Uniform) {
        ++l_issued;
      } else {
        ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.issued;
      }

      if (--wh.group_rem > 0) {
        const int64_t ft_after = *cptr;
        if (ft_after > now + int64_t{1}) {
          wh.fast_state = WarpFastState::UnitBusyIssue;
          wh.block_until = ft_after;
          wh.last_skippable = SkippableState::UnitBusy;
          if constexpr (UseMask) {
            ++grant_f_ub;
            if (ft_after < local_wake) {
              local_wake = ft_after;
            }
          }
        } else {
          flags &= ~kFlagGrantCanFreeze;
        }
        continue;
      }

      WarpState& warp = *wh.warp;
      CtaState& cta = *wh.cta;
      if (wh.cached_c >= 0) {
        const int32_t slot = wh.cached_c;
        ++warp.pending_tokens;
        ++cta.total_pending_tokens;
        push_part_token_active(sm,
                               part,
                               TokenEvent{now + static_cast<int64_t>(wh.cached_latency),
                                          &cta,
                                          warp.warp_idx,
                                          slot,
                                          warp.slot_gen[static_cast<std::size_t>(slot)]});
      }
      ++warp.pc;
      warp.group_idx = 0;
      wh.at_exec = 0;
      wh.cached_unit_ptr = nullptr;
      wh.is_mem_op = 0;
      wh.deps_pending = 0;
      invalidate_warp_step_caches(warp);
      const StepOutcome post_res = advance_post_grant(ctx, part, wh, s_i32, now, err);
      if (post_res == StepOutcome::Error) {
        return false;
      }
      if (post_res == StepOutcome::Finished) {
        flags |= kFlagAnyFinished;
      } else if (wh.fast_state >= WarpFastState::DepTok ||
                 (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
        if constexpr (UseMask) {
          put_warp_to_sleep(part, wh, idx, now);
        }
      } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
                 wh.cached_unit_ptr != nullptr && *wh.cached_unit_ptr > now + int64_t{1}) {
        wh.fast_state = WarpFastState::UnitBusyIssue;
        wh.block_until = *wh.cached_unit_ptr;
        wh.last_skippable = SkippableState::UnitBusy;
        if constexpr (UseMask) {
          ++grant_f_ub;
          if (wh.block_until < local_wake) {
            local_wake = wh.block_until;
          }
        }
      } else {
        flags &= ~kFlagGrantCanFreeze;
      }
      continue;
    }

    CtaState& cta = *wh.cta;
    WarpState& warp = *wh.warp;
    const HotOp& hop = cta.hot_ops[static_cast<std::size_t>(warp.pc)];

    if (wh.is_mem_op == uint8_t{3}) {
      const PanelSlot& pslot =
          cta.panel_slots[static_cast<std::size_t>(warp.cached_slot)];
      if (pslot.gen != warp.slot_write_gen[static_cast<std::size_t>(warp.cached_slot)] ||
          now < pslot.free_at || pslot.commit_scheduled) {
        wh.is_mem_op = uint8_t{1};
        wh.group_rem = 0;
      } else {
        const int64_t nsec = static_cast<int64_t>(wh.group_rem);
        if (sm.port.queued_sectors() + nsec > plan.memory.sm_queue_sectors) {
          flags |= kFlagHasMemq | kFlagHasCp;
          if (nsec < memq_min_sec) memq_min_sec = nsec;
          if constexpr (Uniform) {
            ++l_memq;
          } else {
            ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.memory_queue;
          }
          continue;
        }
        wh.is_mem_op = uint8_t{1};
        wh.group_rem = 0;
      }
    } else if (wh.is_mem_op == uint8_t{2}) {
      const int64_t nsec = static_cast<int64_t>(wh.group_rem);
      if (sm.port.queued_sectors() + nsec > plan.memory.sm_queue_sectors) {
        flags |= kFlagHasMemq;
        if (nsec < memq_min_sec) memq_min_sec = nsec;
        if constexpr (Uniform) {
          ++l_memq;
        } else {
          ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.memory_queue;
        }
        continue;
      }
      wh.is_mem_op = uint8_t{1};
      wh.group_rem = 0;
    }
    if (wh.is_mem_op != 0) {
      const StepOutcome sout =
          step_warp_slow_exec(ctx, sm, part, wh, hop, s_i32, p_i32, idx, now, slots_left, err);
      if (sout == StepOutcome::Error) {
        return false;
      }
      if (sout == StepOutcome::Issued) {
        --slots_left;
        flags = (flags & ~kFlagCanFreeze) | kFlagPushedMem | kFlagAnyGrant;
        if constexpr (Uniform) {
          ++l_issued;
        } else {
          add_nonuniform_outcome(ctx, wh.template_idx, sout);
        }
        if (wh.finished != 0) {
          flags |= kFlagAnyFinished;
        } else if (wh.fast_state >= WarpFastState::DepTok ||
                   (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
          if constexpr (UseMask) {
            put_warp_to_sleep(part, wh, idx, now);
          }
        } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
                   wh.cached_unit_ptr != nullptr && *wh.cached_unit_ptr > now + int64_t{1}) {
          wh.fast_state = WarpFastState::UnitBusyIssue;
          wh.block_until = *wh.cached_unit_ptr;
          wh.last_skippable = SkippableState::UnitBusy;
          if constexpr (UseMask) {
            ++grant_f_ub;
            if (wh.block_until < local_wake) {
              local_wake = wh.block_until;
            }
          }
        } else {
          flags &= ~kFlagGrantCanFreeze;
        }
      } else if (sout == StepOutcome::MemoryQueue) {
        flags |= kFlagHasMemq;
        const int64_t msec =
            (hop.is_ca_load != 0) ? static_cast<int64_t>(warp.cached_ca_misses)
                                  : static_cast<int64_t>(warp.cached_sectors.size());
        if (msec < memq_min_sec) memq_min_sec = msec;
        if (hop.kind == OpKind::CpAsync) {
          wh.is_mem_op = uint8_t{3};
          flags |= kFlagHasCp;
          wh.group_rem = static_cast<int32_t>(msec);
        } else if (hop.is_ca_load != 0) {
          wh.is_mem_op = uint8_t{1};
          flags |= kFlagHasCa;
        } else {
          wh.is_mem_op = uint8_t{2};
          wh.group_rem = static_cast<int32_t>(msec);
        }
        if constexpr (Uniform) {
          ++l_memq;
        } else {
          add_nonuniform_outcome(ctx, wh.template_idx, sout);
        }
      } else if (sout == StepOutcome::UnitBusy) {
        const int64_t nsec = static_cast<int64_t>(warp.cached_sectors.size());
        if (nsec > unit_busy_max_sec) {
          unit_busy_max_sec = nsec;
        }
        if (wh.block_until < local_wake) {
          local_wake = wh.block_until;
        }
        if (hop.kind == OpKind::CpAsync) {
          flags |= kFlagHasCp;
        } else if (hop.is_ca_load != 0) {
          flags |= kFlagHasCa;
        }
        if constexpr (Uniform) {
          ++l_ub;
        } else {
          add_nonuniform_outcome(ctx, wh.template_idx, sout);
        }
      } else if (sout == StepOutcome::IssueSlot) {
        flags &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
        if constexpr (Uniform) {
          ++l_slot;
        } else {
          add_nonuniform_outcome(ctx, wh.template_idx, sout);
        }
      }
      continue;
    }

    // Multi-instance Issue / Shuffle / SharedMemory fallback.
    const PartUnitRef& uref = part.unit_refs[static_cast<std::size_t>(hop.a)];
    int64_t eff_interval = uref.interval;
    int64_t eff_latency = uref.latency;
    if (hop.is_smem_op != 0) {
      if (!eval_smem_op_timing(plan,
                               plan.templates[static_cast<std::size_t>(wh.template_idx)],
                               cta,
                               warp,
                               hop,
                               eff_interval,
                               eff_latency,
                               eff_interval,
                               eff_latency,
                               err)) {
        return false;
      }
    }
    int64_t earliest_multi = kInfCycle;
    const StepOutcome mout = step_warp_multi_issue(
        ctx, part, wh, hop, eff_interval, eff_latency, s_i32, idx, now, slots_left, earliest_multi, err);
    if (mout == StepOutcome::Error) {
      return false;
    }
    if (mout == StepOutcome::UnitBusy) {
      if constexpr (Uniform) {
        ++l_ub;
      } else {
        ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.unit_busy;
      }
      if (earliest_multi < local_wake) {
        local_wake = earliest_multi;
      }
    } else if (mout == StepOutcome::IssueSlot) {
      if constexpr (Uniform) {
        ++l_slot;
      } else {
        ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.issue_slot;
      }
      flags &= ~(kFlagCanFreeze | kFlagGrantCanFreeze);
    } else {
      --slots_left;
      flags = (flags & ~(kFlagCanFreeze | kFlagGrantCanFreeze)) | kFlagAnyGrant;
      if constexpr (Uniform) {
        ++l_issued;
      } else {
        ++ctx.out.templates[static_cast<std::size_t>(wh.template_idx)].stalls.issued;
      }
      if (wh.finished != 0) {
        flags |= kFlagAnyFinished;
      } else if (wh.fast_state >= WarpFastState::DepTok ||
                 (wh.fast_state == WarpFastState::Barrier && wh.block_until == kInfCycle)) {
        if constexpr (UseMask) {
          put_warp_to_sleep(part, wh, idx, now);
        }
      }
    }
  }

  if ((l_issued > 0 || (flags & kFlagAnyGrant) != 0u) && now > sm.last_grant_cycle) {
    sm.last_grant_cycle = now;
  }

  if constexpr (Uniform) {
    StallTotals& st = ctx.out.templates[static_cast<std::size_t>(part.uniform_template_idx)].stalls;
    if (l_launch != 0) {
      st.launch += l_launch;
    }
    if (l_issued != 0) {
      st.issued += l_issued;
    }
    if (l_dep != 0) {
      st.dependency += l_dep;
    }
    if (l_bar != 0) {
      st.barrier += l_bar;
    }
    if (l_memq != 0) {
      st.memory_queue += l_memq;
    }
    if (l_ub != 0) {
      st.unit_busy += l_ub;
    }
    if (l_slot != 0) {
      st.issue_slot += l_slot;
    }
  }

  if ((flags & kFlagAnyFinished) != 0u) {
    compact_finished_partition<Uniform, UseMask>(ctx, part, s_i32, p_i32);
    if (part.hot.empty()) {
      return true;
    }
  }

  if ((flags & kFlagCanFreeze) == 0u && UseMask && (flags & kFlagGrantCanFreeze) != 0u &&
      (flags & kFlagPushedMem) != 0u &&
      ((ctx.has_l1_loads && (flags & kFlagHasCa) != 0u) ||
       (unit_busy_max_sec > 0 &&
        sm.port.queued_sectors() + unit_busy_max_sec > plan.memory.sm_queue_sectors))) {
    flags &= ~kFlagGrantCanFreeze;
  }

  if (part.min_tok < local_wake) {
    local_wake = part.min_tok;
  }
  const bool can_freeze_now =
      ((flags & kFlagCanFreeze) != 0u) || (UseMask && (flags & kFlagGrantCanFreeze) != 0u);
  if (can_freeze_now && local_wake > now + int64_t{1}) {
    const bool has_memq_now = ((flags & kFlagHasMemq) != 0u);
    if constexpr (Uniform) {
      const int64_t fub = ((flags & kFlagCanFreeze) != 0u) ? l_ub : (l_ub + grant_f_ub);
      if constexpr (UseMask) {
        part.frozen_packed = static_cast<uint64_t>(l_launch) |
                             (static_cast<uint64_t>(l_dep) << 8) |
                             (static_cast<uint64_t>(l_bar) << 16) |
                             (static_cast<uint64_t>(l_memq) << 24) |
                             (static_cast<uint64_t>(fub) << 32);
      } else {
        part.frozen_counts[0] = l_launch;
        part.frozen_counts[1] = l_dep;
        part.frozen_counts[2] = l_bar;
        part.frozen_counts[3] = l_memq;
        part.frozen_counts[4] = fub;
      }
    } else if (part.uniform_template_idx >= 0) {
      int64_t fc[5]{};
      for (const WarpHot& wh : part.hot) {
        if (wh.sleeping != 0) {
          continue;
        }
        switch (wh.last_skippable) {
          case SkippableState::Launch:
            ++fc[0];
            break;
          case SkippableState::Dependency:
            ++fc[1];
            break;
          case SkippableState::Barrier:
            ++fc[2];
            break;
          case SkippableState::MemoryQueue:
            ++fc[3];
            break;
          case SkippableState::UnitBusy:
            ++fc[4];
            break;
          case SkippableState::None:
            break;
        }
      }
      if constexpr (UseMask) {
        part.frozen_packed = static_cast<uint64_t>(fc[0]) |
                             (static_cast<uint64_t>(fc[1]) << 8) |
                             (static_cast<uint64_t>(fc[2]) << 16) |
                             (static_cast<uint64_t>(fc[3]) << 24) |
                             (static_cast<uint64_t>(fc[4]) << 32);
      } else {
        for (int i = 0; i < 5; ++i) {
          part.frozen_counts[i] = fc[i];
        }
      }
    }

    part.frozen = true;
    part.frozen_since = now;
    part.frozen_has_memq = has_memq_now;
    part.frozen_has_cp = ((flags & kFlagHasCp) != 0u);
    part.frozen_has_ca = ((flags & kFlagHasCa) != 0u);
    part.frozen_unit_busy_max_sec = unit_busy_max_sec;
    part.frozen_memq_min_sec = memq_min_sec;
    sm.part_wake_at[static_cast<std::size_t>(p_i32)] = local_wake;
    if (local_wake < sm.min_part_wake) {
      sm.min_part_wake = local_wake;
    }
    if (local_wake < sm.earliest_phase1_cycle) {
      sm.earliest_phase1_cycle = local_wake;
    }
    if (has_memq_now && !part.in_memq_list) {
      part.in_memq_list = true;
      sm.memq_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
    }
    if (unit_busy_max_sec > 0 && !part.in_ub_mem_list) {
      part.in_ub_mem_list = true;
      sm.unit_busy_mem_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
    }
    if (part.frozen_has_ca && !part.in_ca_list) {
      part.in_ca_list = true;
      sm.ca_frozen_parts.push_back(static_cast<uint32_t>(p_i32));
    }
    ctx.clear_part_dirty(s_i32, p_i32);
  }
  return true;
}

bool step_partition_slow(EngineContext& ctx, int32_t s_i32, int32_t p_i32, int64_t now,
                         std::string& err) {
  PartitionState& part =
      ctx.sms[static_cast<std::size_t>(s_i32)].partitions[static_cast<std::size_t>(p_i32)];
  if (part.frozen) {
    ctx.thaw_partition_only(s_i32, p_i32, now);
  }
  if (part.uniform_template_idx >= 0) {
    if (part.use_sleep_mask) {
      return step_partition_fast(
          ctx, ctx.sms[static_cast<std::size_t>(s_i32)], part, s_i32, p_i32, now, err);
    }
    return step_partition_impl<true, false>(ctx, s_i32, p_i32, now, err);
  }
  if (part.use_sleep_mask) {
    return step_partition_impl<false, true>(ctx, s_i32, p_i32, now, err);
  }
  return step_partition_impl<false, false>(ctx, s_i32, p_i32, now, err);
}

void flush_sm_defer_mask(EngineContext& ctx,
                         SmState& sm,
                         int32_t s_i32,
                         uint64_t which_mask,
                         int64_t target_t);

inline void deliver_due_tokens_on_part(EngineContext& ctx,
                                       SmState& sm,
                                       int32_t s_i32,
                                       std::size_t pu,
                                       int64_t t,
                                       bool post_phase2) {
  PartitionState& p = sm.partitions[pu];
  if (p.min_tok > t) {
    return;
  }
  int64_t new_p_min = kInfCycle;
  std::size_t wr = 0;
  for (std::size_t ti = 0; ti < p.toks.size(); ++ti) {
    const TokenEvent ev = p.toks[ti];
    if (ev.cycle <= t) {
      WarpState& w = ev.cta->warps[static_cast<std::size_t>(ev.warp_idx)];
      --w.pending_tokens;
      --ev.cta->total_pending_tokens;
      if (ev.slot >= 0 && w.slot_gen[static_cast<std::size_t>(ev.slot)] == ev.gen) {
        if (w.use_token_mask) {
          w.visible_mask |= (uint64_t{1} << static_cast<uint32_t>(ev.slot));
        } else {
          w.slot_visible[static_cast<std::size_t>(ev.slot)] = 1;
        }
        if (!w.finished) {
          WarpHot& wh = p.hot[w.part_slot];
          bool skip_wake = false;
          if (wh.fast_state == WarpFastState::DepTok && w.use_token_mask) {
            const HotOp& dhop = ev.cta->hot_ops[static_cast<std::size_t>(w.pc)];
            if (wh.at_exec != 0 && wh.deps_pending == uint8_t{1}) {
              if ((dhop.deps_mask & ~w.visible_mask) != uint64_t{0}) {
                if (wh.sleeping != 0) {
                  skip_wake = true;
                }
              } else {
                wh.deps_pending = 0;
                wh.fast_state = WarpFastState::Eval;
                if (wh.is_mem_op == 0) {
                  cache_hot_unit_ptr_after_deps(p, dhop, wh);
                }
              }
            } else if (wh.sleeping != 0 && wh.at_exec == 0 &&
                       dhop.kind == OpKind::Wait && dhop.has_deps == uint8_t{1}) {
              if ((dhop.deps_mask & ~w.visible_mask) != uint64_t{0}) {
                skip_wake = true;
              }
            }
          }
          if (!skip_wake) {
            ctx.wake_partition(s_i32, w.partition, t);
            if (wh.sleeping != 0) {
              ctx.wake_sleeping_warp(p, wh, w.part_slot, t);
            }
            if (wh.fast_state == WarpFastState::DepTok) {
              wh.fast_state = WarpFastState::Eval;
            }
            if (wh.at_exec == 0 || wh.is_mem_op != 0) {
              p.pure_until = 0;
            }
          }
        }
      }
      if (cta_ready_to_retire(*ev.cta)) {
        if (post_phase2) {
          sm.any_retirable_flag = true;
        } else {
          sm.retire_cycle = std::min<int64_t>(sm.retire_cycle, t);
        }
      }
    } else {
      if (ev.cycle < new_p_min) {
        new_p_min = ev.cycle;
      }
      p.toks[wr++] = ev;
    }
  }
  p.toks.resize(wr);
  p.min_tok = new_p_min;
}

void run_sm_phase1(EngineContext& ctx,
                   SmState& sm,
                   int32_t s_i32,
                   int64_t t,
                   uint64_t skip_tok_mask = uint64_t{0}) {
  if (t >= sm.next_heap_cycle) {
    while (!sm.panel_heap.empty() && sm.panel_heap.front().cycle <= t) {
      std::pop_heap(sm.panel_heap.begin(), sm.panel_heap.end(), std::greater<PanelEvent>{});
      const PanelEvent ev = sm.panel_heap.back();
      sm.panel_heap.pop_back();
      PanelSlot& slot = ev.cta->panel_slots[static_cast<std::size_t>(ev.slot_idx)];
      bool changed = false;
      switch (ev.kind) {
        case PanelEventKind::Commit:
          --ev.cta->pending_panel_events;
          if (slot.gen == ev.gen) {
            slot.committed = true;
            slot.data_ready = (slot.pending_copies == 0);
            changed = true;
          }
          break;
        case PanelEventKind::CopyComplete:
          --ev.cta->pending_async_ops;
          if (slot.gen == ev.gen) {
            --slot.pending_copies;
            slot.data_ready = (slot.committed && slot.pending_copies == 0);
            changed = slot.data_ready;
          }
          break;
        case PanelEventKind::Free:
          --ev.cta->pending_panel_events;
          if (slot.gen == ev.gen) {
            slot.gen = ev.gen + uint64_t{1};
            slot.free_at = t;
            slot.committed = false;
            slot.commit_scheduled = false;
            slot.free_scheduled = false;
            slot.data_ready = false;
            slot.producers_arrived = 0;
            slot.expected_producers = 0;
            slot.readers_arrived = 0;
            slot.expected_readers = 0;
            slot.pending_copies = 0;
            changed = true;
          }
          break;
      }
      if (changed) {
        if (ctx.small_parts) {
          uint64_t pm = ev.cta->used_part_mask;
          while (pm != uint64_t{0}) {
            const uint32_t p = ctz64(pm);
            pm &= (pm - uint64_t{1});
            PartitionState& wp = sm.partitions[p];
            if ((sm.defer.mask & (uint64_t{1} << p)) != uint64_t{0}) {
              if (wp.pure_has_mem) {
                flush_sm_defer_mask(ctx, sm, s_i32, uint64_t{1} << p, t);
              }
            } else if (wp.dep_panel_count != 0u || wp.frozen_has_cp) {
              ctx.wake_partition(s_i32, static_cast<int32_t>(p), t);
            }
          }
        } else {
          for (uint32_t p : ev.cta->used_parts_large) {
            PartitionState& wp = sm.partitions[p];
            if (wp.dep_panel_count != 0u || wp.frozen_has_cp) {
              ctx.wake_partition(s_i32, static_cast<int32_t>(p), t);
            }
          }
        }
        for (const WarpState& w : ev.cta->warps) {
          if (!w.finished) {
            PartitionState& wp = sm.partitions[static_cast<std::size_t>(w.partition)];
            if (wp.dep_panel_count == 0u) {
              continue;
            }
            WarpHot& wh = wp.hot[w.part_slot];
            if (wh.fast_state == WarpFastState::DepPanel) {
              if (ctx.small_parts &&
                  (sm.defer.mask & (uint64_t{1} << static_cast<uint32_t>(w.partition))) !=
                      uint64_t{0}) {
                flush_sm_defer_mask(
                    ctx, sm, s_i32, uint64_t{1} << static_cast<uint32_t>(w.partition), t);
              } else if (wp.frozen || !wp.dirty) {
                ctx.wake_partition(s_i32, w.partition, t);
              }
              WarpHot& wh_after = wp.hot[w.part_slot];
              if (wh_after.sleeping != 0) {
                ctx.wake_sleeping_warp(wp, wh_after, w.part_slot, t);
              }
              wh_after.fast_state = WarpFastState::Eval;
              --wp.dep_panel_count;
            }
          }
        }
      }
      if (cta_ready_to_retire(*ev.cta)) {
        sm.retire_cycle = std::min<int64_t>(sm.retire_cycle, t);
      }
    }

    sm.next_heap_cycle = sm.panel_heap.empty() ? kInfCycle : sm.panel_heap.front().cycle;
    if (ctx.small_parts && skip_tok_mask != uint64_t{0}) {
      skip_tok_mask = sm.defer.mask;
    }
  }

  if (t >= sm.min_tok) {
    int64_t new_sm_min = kInfCycle;
    for (std::size_t pu = 0; pu < sm.partitions.size(); ++pu) {
      PartitionState& p = sm.partitions[pu];
      if (skip_tok_mask != uint64_t{0} && pu < std::size_t{64} &&
          (skip_tok_mask & (uint64_t{1} << static_cast<uint32_t>(pu))) != uint64_t{0}) {
        continue;
      }
      deliver_due_tokens_on_part(ctx, sm, s_i32, pu, t, false);
      if (p.min_tok < new_sm_min) {
        new_sm_min = p.min_tok;
      }
    }
    sm.min_tok = new_sm_min;
  }

  if (sm.min_part_wake <= t) {
    int64_t mpw = kInfCycle;
    for (std::size_t pu = 0; pu < sm.part_wake_at.size(); ++pu) {
      const int64_t pw = sm.part_wake_at[pu];
      if (pw <= t) {
        PartitionState& part = sm.partitions[pu];
        if (part.frozen) {
          if (!part.hot.empty()) {
            if (part.uniform_template_idx >= 0 && part.use_sleep_mask) {
              const int64_t skipped = (t - int64_t{1}) - part.frozen_since;
              if (skipped > 0 && part.frozen_packed != uint64_t{0}) {
                const uint64_t fp = part.frozen_packed;
                StallTotals& st =
                    ctx.out.templates[static_cast<std::size_t>(part.uniform_template_idx)].stalls;
                st.launch += skipped * static_cast<int64_t>(fp & uint64_t{0xff});
                st.dependency += skipped * static_cast<int64_t>((fp >> 8) & uint64_t{0xff});
                st.barrier += skipped * static_cast<int64_t>((fp >> 16) & uint64_t{0xff});
                st.memory_queue += skipped * static_cast<int64_t>((fp >> 24) & uint64_t{0xff});
                st.unit_busy += skipped * static_cast<int64_t>((fp >> 32) & uint64_t{0xff});
              }
              const bool was_ub_mem =
                  (part.frozen_unit_busy_max_sec > 0 || part.frozen_has_memq || part.frozen_has_ca);
              part.frozen = false;
              part.frozen_has_memq = false;
              part.frozen_has_cp = false;
              part.frozen_has_ca = false;
              part.frozen_unit_busy_max_sec = 0;
              part.frozen_memq_min_sec = kInfCycle;
              part.pure_until =
                  (was_ub_mem && ctx.plan.profile.partitions > int64_t{1}) ? int64_t{0} : int64_t{-1};
              sm.part_wake_at[pu] = kInfCycle;
            } else {
              ctx.thaw_partition_core(sm, pu, t, false);
            }
            ctx.set_part_dirty(s_i32, static_cast<int32_t>(pu));
          } else {
            part.frozen = false;
            part.frozen_has_memq = false;
            part.frozen_has_cp = false;
            part.frozen_has_ca = false;
            part.pure_until = -1;
            sm.part_wake_at[pu] = kInfCycle;
          }
        } else {
          sm.part_wake_at[pu] = kInfCycle;
        }
      } else if (pw < mpw) {
        mpw = pw;
      }
    }
    sm.min_part_wake = mpw;
  }
  sm.earliest_phase1_cycle = std::min<int64_t>(
      sm.min_part_wake, std::min<int64_t>(sm.next_heap_cycle, sm.min_tok));
  sm.phase1_done_at = t;
}

void run_sm_phase5(EngineContext& ctx, SmState& sm, int32_t s_i32, int64_t t) {
  if (sm.pending_barrier_releases.empty()) {
    return;
  }
  const Profile& profile = ctx.plan.profile;
  for (PendingBarrierRelease& rel : sm.pending_barrier_releases) {
    const int64_t delay =
        profile.barrier_release_cycles + profile.barrier_cycles_per_warp * rel.participant_warps;
    const int64_t release_at = t + delay;
    for (int32_t w_idx : rel.warp_indices) {
      WarpState& w = rel.cta->warps[static_cast<std::size_t>(w_idx)];
      PartitionState& wp = sm.partitions[static_cast<std::size_t>(w.partition)];
      wp.pure_until = -1;
      WarpHot& wh = wp.hot[w.part_slot];
      const bool was_sleeping = (wh.sleeping != 0);
      if (delay == 0 || was_sleeping) {
        ctx.wake_partition(s_i32, w.partition, t);
      }
      if (was_sleeping) {
        ctx.wake_sleeping_warp(wp, wh, w.part_slot, t);
      }
      w.barrier_eligible_at = release_at;
      wh.block_until = release_at;
      if (delay == 0) {
        wh.fast_state = WarpFastState::Eval;
      } else if (!was_sleeping && wp.frozen &&
                 release_at < sm.part_wake_at[static_cast<std::size_t>(w.partition)]) {
        sm.part_wake_at[static_cast<std::size_t>(w.partition)] = release_at;
        if (release_at < sm.min_part_wake) {
          sm.min_part_wake = release_at;
        }
        if (release_at < sm.earliest_phase1_cycle) {
          sm.earliest_phase1_cycle = release_at;
        }
      }
    }
    rel.warp_indices.clear();
    ctx.free_waiter_vecs.push_back(std::move(rel.warp_indices));
  }
  sm.pending_barrier_releases.clear();
}

bool run_sm_phase6a(EngineContext& ctx, SmState& sm, int32_t s_i32, int64_t t, std::string& err) {
  if (ctx.small_parts) {
    int64_t p_off = 0;
    const int64_t num_parts = ctx.plan.profile.partitions;
    while (p_off < num_parts) {
      const uint64_t rem_p = sm.dirty_part_lo >> static_cast<uint32_t>(p_off);
      if (rem_p == uint64_t{0}) {
        break;
      }
      const int64_t p_idx = p_off + static_cast<int64_t>(ctz64(rem_p));
      p_off = p_idx + 1;
      PartitionState& part = sm.partitions[static_cast<std::size_t>(p_idx)];
      if ((!part.frozen && part.uniform_template_idx >= 0 && part.use_sleep_mask)
              ? !step_partition_fast(ctx, sm, part, s_i32, static_cast<int32_t>(p_idx), t, err)
              : !step_partition_slow(ctx, s_i32, static_cast<int32_t>(p_idx), t, err)) {
        return false;
      }
    }
  } else {
    const std::size_t num_part_words = sm.dirty_part_extra.size();
    for (std::size_t pwi = 0; pwi < num_part_words; ++pwi) {
      std::size_t p_off = 0;
      while (p_off < std::size_t{64}) {
        const uint64_t rem_p = sm.dirty_part_extra[pwi] >> static_cast<uint32_t>(p_off);
        if (rem_p == uint64_t{0}) {
          break;
        }
        const std::size_t p_bit = p_off + static_cast<std::size_t>(ctz64(rem_p));
        p_off = p_bit + std::size_t{1};
        const std::size_t pu = (pwi << 6) + p_bit;
        PartitionState& part = sm.partitions[pu];
        if ((!part.frozen && part.uniform_template_idx >= 0 && part.use_sleep_mask)
                ? !step_partition_fast(ctx, sm, part, s_i32, static_cast<int32_t>(pu), t, err)
                : !step_partition_slow(ctx, s_i32, static_cast<int32_t>(pu), t, err)) {
          return false;
        }
      }
    }
  }
  if (!sm.wake_next_cycle_parts.empty()) {
    for (uint32_t pu : sm.wake_next_cycle_parts) {
      ctx.wake_partition(s_i32, static_cast<int32_t>(pu), t + int64_t{1});
    }
    sm.wake_next_cycle_parts.clear();
  }
  return true;
}

int64_t sm_next_local_cycle(SmState& sm, bool small_parts, int64_t t) {
  if (!sm.pending_barrier_releases.empty()) {
    return t + int64_t{1};
  }
  if (small_parts) {
    if (sm.dirty_part_lo != uint64_t{0}) {
      return t + int64_t{1};
    }
  } else {
    for (uint64_t w : sm.dirty_part_extra) {
      if (w != uint64_t{0}) {
        return t + int64_t{1};
      }
    }
  }
  int64_t nxt = std::min<int64_t>(
      sm.min_part_wake, std::min<int64_t>(sm.next_heap_cycle, sm.min_tok));
  sm.earliest_phase1_cycle = nxt;
  if (sm.defer.min_until < nxt) {
    nxt = sm.defer.min_until;
  }
  return nxt;
}

constexpr int64_t kMaxPureTailCycles = int64_t{1} << 60;

inline int64_t sat_mul_pos(int64_t a, int64_t b) {
  if (a <= 0 || b <= 0) {
    return 0;
  }
  if (a > kMaxPureTailCycles / b) {
    return kMaxPureTailCycles;
  }
  return a * b;
}

inline int64_t sat_add_cap(int64_t a, int64_t b) {
  if (a >= kMaxPureTailCycles - b) {
    return kMaxPureTailCycles;
  }
  return a + b;
}

inline int64_t compute_memq_wake_for_sec(const SmState& sm,
                                         const MemoryProfile& mem_prof,
                                         int64_t outer_now,
                                         int64_t sec) {
  const int64_t q_now = sm.port.queued_sectors();
  const int64_t q_cap = mem_prof.sm_queue_sectors;
  if (q_now + sec <= q_cap) {
    return outer_now + int64_t{1};
  }
  const int64_t need = (q_now + sec) - q_cap;
  if (need > int64_t{1000000}) {
    return outer_now + int64_t{1};
  }
  const int64_t c_retry = static_cast<int64_t>(sm.port.retry_at);
  const int64_t c1 = std::max<int64_t>(
      outer_now, std::max<int64_t>(c_retry, sm.port.next_q / int64_t{65536}));
  const int64_t base_q = std::max<int64_t>(sm.port.next_q, c1 * int64_t{65536});
  if ((need - int64_t{1}) > (kInfCycle - base_q) / mem_prof.sm_sector_q16) {
    return outer_now + int64_t{1};
  }
  const int64_t q_before = base_q + (need - int64_t{1}) * mem_prof.sm_sector_q16;
  return (q_before / int64_t{65536}) + int64_t{1};
}

inline int64_t compute_memq_list_limit(const SmState& sm,
                                       const MemoryProfile& mem_prof,
                                       int64_t outer_now) {
  int64_t min_sec = kInfCycle;
  for (uint32_t qu : sm.memq_frozen_parts) {
    const PartitionState& mp = sm.partitions[qu];
    if (mp.frozen && mp.frozen_has_memq && mp.frozen_memq_min_sec < min_sec) {
      min_sec = mp.frozen_memq_min_sec;
    }
  }
  if (min_sec == kInfCycle) {
    return kInfCycle;
  }
  return compute_memq_wake_for_sec(sm, mem_prof, outer_now, min_sec);
}

struct RangeLbResult {
  bool hit_ext = true;
  bool post_out = false;
  int64_t cyc = 0;
};

RangeLbResult compute_range_lb(const std::vector<OpSpec>& ops,
                               const std::vector<HotOp>& hops,
                               const std::vector<UnitSpec>& units,
                               int32_t start,
                               int32_t end,
                               bool post_in) {
  int64_t cyc = 0;
  bool post = post_in;
  int32_t j = start;
  while (j < end) {
    const HotOp& h = hops[static_cast<std::size_t>(j)];
    if (h.kind == OpKind::Wait) {
      if (h.has_deps <= uint8_t{1}) {
        ++j;
        continue;
      }
      return RangeLbResult{true, post, cyc};
    }
    if (h.kind == OpKind::Loop) {
      if (ops[static_cast<std::size_t>(j)].d == 1) {
        return RangeLbResult{true, post, cyc};
      }
      if (h.b == 0 || h.a == 0) {
        j += int32_t{1} + h.b;
        continue;
      }
      const int idx = post ? 1 : 0;
      const bool b_ext = (h.loop_body_ext[idx] != 0);
      const int64_t b_cyc = h.loop_body_cyc[idx];
      const bool b_post = (h.loop_body_post[idx] != 0);
      if (b_ext) {
        return RangeLbResult{true, b_post, sat_add_cap(cyc, b_cyc)};
      }
      cyc = sat_add_cap(cyc, b_cyc);
      if (h.a > 1) {
        const int idx2 = b_post ? 1 : 0;
        if (h.loop_body_ext[idx2] != 0) {
          return RangeLbResult{true, (h.loop_body_post[idx2] != 0),
                               sat_add_cap(cyc, h.loop_body_cyc[idx2])};
        }
        cyc = sat_add_cap(cyc, sat_mul_pos(static_cast<int64_t>(h.a - 1), h.loop_body_cyc[idx2]));
        post = (h.loop_body_post[idx2] != 0);
      } else {
        post = b_post;
      }
      j += int32_t{1} + h.b;
      continue;
    }
    if (h.kind == OpKind::Issue || h.kind == OpKind::Shuffle ||
        h.kind == OpKind::SharedLoad || h.kind == OpKind::SharedStore ||
        h.kind == OpKind::Atomic) {
      if (h.pure_issue == 0 || h.has_deps > uint8_t{1}) {
        return RangeLbResult{true, false, post ? sat_add_cap(cyc, int64_t{1}) : cyc};
      }
      const int64_t first_delay = post ? int64_t{1} : int64_t{0};
      const int64_t span =
          sat_mul_pos(static_cast<int64_t>(h.b) - int64_t{1},
                      units[static_cast<std::size_t>(h.a)].interval);
      cyc = sat_add_cap(cyc, sat_add_cap(first_delay, span));
      post = true;
      ++j;
      continue;
    }
    if (h.kind == OpKind::Load || h.kind == OpKind::Store || h.kind == OpKind::CpAsync) {
      return RangeLbResult{true, false, post ? sat_add_cap(cyc, int64_t{1}) : cyc};
    }
    return RangeLbResult{true, post, cyc};
  }
  return RangeLbResult{false, post, cyc};
}

inline int64_t propagate_loop_stack_lb(WarpState& warp,
                                       const HotOp* hops,
                                       const HotOp& hop,
                                       int64_t base_t,
                                       int64_t cap) {
  int64_t tail = warp.cached_pure_tail_lb;
  if (tail < 0) {
    if (base_t >= cap) {
      return cap;
    }
    int64_t cur = hop.lb_after_fin;
    if (hop.lb_hit_ext == 0 && cur < kMaxPureTailCycles) {
      bool post = (hop.lb_end_post != 0);
      for (std::size_t idx = warp.loop_stack.size(); idx > std::size_t{0}; --idx) {
        const LoopFrame& frame = warp.loop_stack[idx - std::size_t{1}];
        const HotOp& lh = hops[static_cast<std::size_t>(frame.loop_op_idx)];
        if (frame.remaining > 0) {
          const int p_idx = post ? 1 : 0;
          cur = sat_add_cap(cur, lh.loop_body_cyc[p_idx]);
          if (lh.loop_body_ext[p_idx] != 0 || cur >= kMaxPureTailCycles) {
            break;
          }
          bool bpost = (lh.loop_body_post[p_idx] != 0);
          if (frame.remaining > 1) {
            const int p_idx2 = bpost ? 1 : 0;
            if (lh.loop_body_ext[p_idx2] != 0) {
              cur = sat_add_cap(cur, lh.loop_body_cyc[p_idx2]);
              break;
            }
            cur = sat_add_cap(
                cur, sat_mul_pos(frame.remaining - int64_t{1}, lh.loop_body_cyc[p_idx2]));
            if (cur >= kMaxPureTailCycles) {
              break;
            }
            bpost = (lh.loop_body_post[p_idx2] != 0);
          }
          post = bpost;
        }
        const int a_idx = post ? 1 : 0;
        cur = sat_add_cap(cur, lh.loop_after_cyc[a_idx]);
        if (lh.loop_after_ext[a_idx] != 0 || cur >= kMaxPureTailCycles) {
          break;
        }
        post = (lh.loop_after_post[a_idx] != 0);
      }
    }
    warp.cached_pure_tail_lb = cur;
    tail = cur;
  }
  (void)cap;
  return sat_add_cap(base_t, tail);
}

inline int64_t compute_warp_pure_horizon(WarpState& warp,
                                         const HotOp* hops,
                                         const HotOp& hop,
                                         int64_t t,
                                         int64_t unit_free,
                                         int32_t group_rem,
                                         int32_t interval,
                                         int64_t cap) {
  const int64_t first_t = std::max<int64_t>(t, unit_free);
  const int64_t rem_span = sat_mul_pos(static_cast<int64_t>(group_rem) - int64_t{1},
                                       static_cast<int64_t>(interval));
  const int64_t bt = sat_add_cap(first_t, rem_span);
  if (hop.lb_hit_ext != 0) {
    return sat_add_cap(bt, hop.lb_after_fin);
  }
  return propagate_loop_stack_lb(warp, hops, hop, bt, cap);
}

int64_t recompute_part_pure_until(const EngineContext& ctx,
                                  const SmState& sm,
                                  PartitionState& p,
                                  std::size_t pu,
                                  int64_t outer_now,
                                  int64_t t,
                                  int64_t cap) {
  const MemoryProfile& mem_prof = ctx.plan.memory;
  p.pure_port_ver = sm.port_state_ver;
  p.pure_outer_now = outer_now;
  if (p.hot.empty()) {
    p.pure_until = p.min_tok;
    p.pure_has_mem = false;
    return p.min_tok;
  }
  auto frozen_has_cp_unready = [](const PartitionState& part, int64_t cur_t) -> bool {
    if (!part.frozen_has_cp) {
      return false;
    }
    for (const WarpHot& wh : part.hot) {
      if (wh.sleeping == 0 && wh.is_mem_op == uint8_t{1}) {
        return true;
      }
      if (wh.sleeping == 0 && wh.is_mem_op == uint8_t{3}) {
        const PanelSlot& ps = wh.cta->panel_slots[static_cast<std::size_t>(wh.warp->cached_slot)];
        if (ps.gen != wh.warp->slot_write_gen[static_cast<std::size_t>(wh.warp->cached_slot)] ||
            cur_t < ps.free_at || ps.commit_scheduled) {
          return true;
        }
      }
    }
    return false;
  };
  if (!p.use_sleep_mask || p.uniform_template_idx < 0) {
    if (p.frozen) {
      int64_t pw = sm.part_wake_at[pu];
      bool has_mem = false;
      if (p.frozen_unit_busy_max_sec > 0 || p.frozen_has_ca || frozen_has_cp_unready(p, t)) {
        p.pure_until = 0;
        p.pure_has_mem = true;
        return 0;
      }
      if (p.frozen_has_cp) {
        has_mem = true;
      }
      if (p.frozen_has_memq) {
        has_mem = true;
        if (p.frozen_memq_min_sec < kInfCycle) {
          const int64_t mql =
              compute_memq_wake_for_sec(sm, mem_prof, outer_now, p.frozen_memq_min_sec);
          if (mql < pw) {
            pw = mql;
          }
        }
      }
      if (p.min_tok < pw) {
        pw = p.min_tok;
      }
      p.pure_until = pw;
      p.pure_has_mem = has_mem;
      return pw;
    }
    p.pure_until = 0;
    p.pure_has_mem = false;
    return 0;
  }

  if (p.frozen &&
      (p.frozen_unit_busy_max_sec > 0 || p.frozen_has_memq || p.frozen_has_cp ||
       p.frozen_has_ca)) {
    int64_t pw = sm.part_wake_at[pu];
    if (p.frozen_unit_busy_max_sec > 0 || p.frozen_has_ca || frozen_has_cp_unready(p, t)) {
      p.pure_until = 0;
      p.pure_has_mem = true;
      return 0;
    }
    if (p.frozen_has_memq && p.frozen_memq_min_sec < kInfCycle) {
      const int64_t mql =
          compute_memq_wake_for_sec(sm, mem_prof, outer_now, p.frozen_memq_min_sec);
      if (mql < pw) {
        pw = mql;
      }
    }
    if (p.min_tok < pw) {
      pw = p.min_tok;
    }
    p.pure_until = pw;
    p.pure_has_mem = true;
    return pw;
  }

  int64_t p_safe = kInfCycle;
  int64_t eff_cap = cap;
  bool has_mem = false;
  bool has_cp_memq = false;
  int64_t ub_max_sec = 0;
  uint64_t m = p.active_mask;
  while (m != uint64_t{0}) {
    const uint32_t bit = ctz64(m);
    m &= (m - uint64_t{1});
    const WarpHot& wh = p.hot[bit];
    if (wh.fast_state == WarpFastState::Launch || wh.fast_state == WarpFastState::Barrier) {
      if (t < wh.block_until) {
        if (wh.block_until < p_safe) {
          p_safe = wh.block_until;
        }
      } else {
        p_safe = 0;
        break;
      }
    } else if (wh.fast_state == WarpFastState::DepTok ||
               wh.fast_state == WarpFastState::DepPanel || wh.at_exec == 0 ||
               wh.deps_pending != 0) {
      p_safe = 0;
      break;
    } else if (wh.is_mem_op >= uint8_t{2}) {
      has_mem = true;
      if (wh.is_mem_op == uint8_t{3}) {
        has_cp_memq = true;
        const PanelSlot& ps =
            wh.cta->panel_slots[static_cast<std::size_t>(wh.warp->cached_slot)];
        if (ps.gen != wh.warp->slot_write_gen[static_cast<std::size_t>(wh.warp->cached_slot)] ||
            t < ps.free_at || ps.commit_scheduled) {
          p_safe = 0;
          break;
        }
      }
      const int64_t mql =
          compute_memq_wake_for_sec(sm, mem_prof, outer_now, static_cast<int64_t>(wh.group_rem));
      if (mql <= t + int64_t{1}) {
        p_safe = 0;
        break;
      }
      if (mql < p_safe) {
        p_safe = mql;
      }
    } else if (wh.is_mem_op != 0) {
      has_mem = true;
      p_safe = 0;
      (void)ub_max_sec;
      break;
    } else {
      const HotOp* hops = wh.cta->hot_ops;
      const HotOp& hop = hops[static_cast<std::size_t>(wh.warp->pc)];
      if (wh.cached_unit_ptr == nullptr || hop.pure_issue == 0) {
        if (p.frozen && wh.fast_state == WarpFastState::UnitBusyIssue && t < wh.block_until) {
          if (wh.block_until < p_safe) {
            p_safe = wh.block_until;
          }
        } else {
          p_safe = 0;
          break;
        }
      } else {
        const int64_t wt = compute_warp_pure_horizon(
            *wh.warp, hops, hop, t, *wh.cached_unit_ptr, wh.group_rem, wh.cached_interval, eff_cap);
        if (wt <= t + int64_t{1}) {
          p_safe = 0;
          break;
        }
        if (wt < p_safe) {
          p_safe = wt;
          if (p_safe < eff_cap) {
            eff_cap = p_safe;
          }
        }
      }
    }
    if (p_safe <= t + int64_t{1}) {
      p_safe = 0;
      break;
    }
  }

  if (p_safe > t + int64_t{1} && p.min_tok < p_safe) {
    for (const TokenEvent& ev : p.toks) {
      if (ev.cycle >= p_safe) {
        continue;
      }
      WarpState& ew = ev.cta->warps[static_cast<std::size_t>(ev.warp_idx)];
      if (ew.finished) {
        if (ev.cycle < p_safe) {
          p_safe = ev.cycle;
        }
        continue;
      }
      const WarpHot& ewh = p.hot[ew.part_slot];
      if (ewh.sleeping == 0) {
        if (ewh.is_mem_op != 0 || ewh.at_exec == 0 || ewh.deps_pending != 0 ||
            (ewh.fast_state != WarpFastState::Eval &&
             ewh.fast_state != WarpFastState::UnitBusyIssue)) {
          // Safe conservative clamp if an unwaited token hits a non-issue warp.
          if (ev.cycle < p_safe) {
            p_safe = ev.cycle;
          }
        } else if (ewh.cached_unit_ptr == nullptr ||
                   ewh.cta->hot_ops[static_cast<std::size_t>(ew.pc)].pure_issue == 0) {
          if (ev.cycle < p_safe) {
            p_safe = ev.cycle;
          }
        }
      } else if (ewh.fast_state == WarpFastState::DepTok && ewh.is_mem_op == 0 &&
                 ew.use_token_mask) {
        const HotOp* hops = ewh.cta->hot_ops;
        const HotOp& dhop = hops[static_cast<std::size_t>(ew.pc)];
        int64_t wt = ev.cycle;
        if (ewh.at_exec == 0) {
          if (dhop.kind == OpKind::Wait && dhop.has_deps <= uint8_t{1}) {
            wt = propagate_loop_stack_lb(ew, hops, dhop, ev.cycle, eff_cap);
          }
        } else if (dhop.pure_issue != 0 && dhop.has_deps <= uint8_t{1}) {
          const PartUnitRef& uref = p.unit_refs[static_cast<std::size_t>(dhop.a)];
          wt = compute_warp_pure_horizon(
              ew, hops, dhop, ev.cycle, *uref.single_free, dhop.b, uref.interval, eff_cap);
        }
        if (wt < p_safe) {
          p_safe = wt;
          if (p_safe < eff_cap) {
            eff_cap = p_safe;
          }
        }
      } else {
        if (ev.cycle < p_safe) {
          p_safe = ev.cycle;
        }
      }
      if (p_safe <= t + int64_t{1}) {
        p_safe = 0;
        break;
      }
    }
  }

  p.pure_until = p_safe;
  p.pure_has_mem = has_mem;
  (void)has_cp_memq;
  (void)ub_max_sec;
  return p_safe;
}

inline void reset_pure_loop_slots(const OpSpec& lop,
                                  const HotOp& lhop,
                                  WarpState& warp,
                                  PureLane& ln) {
  ln.vis &= ~lhop.deps_mask;
  if (warp.pending_tokens + static_cast<int64_t>(ln.loc_pend) > 0) {
    for (int32_t slot : lop.body_slots) {
      ++warp.slot_gen[static_cast<std::size_t>(slot)];
    }
  }
}

inline void pure_push_tok_gen(PartitionState& part,
                              WarpHot& wh,
                              int64_t vis_at,
                              int32_t slot,
                              uint64_t gen) {
  WarpState& warp = *wh.warp;
  CtaState& cta = *wh.cta;
  ++warp.pending_tokens;
  ++cta.total_pending_tokens;
  part.toks.push_back(TokenEvent{vis_at, &cta, warp.warp_idx, slot, gen});
  if (vis_at < part.min_tok) {
    part.min_tok = vis_at;
  }
}

inline void pure_emit_tok(PartitionState& part,
                          WarpHot& wh,
                          PureLane& ln,
                          int64_t vis_at,
                          int64_t safe_end) {
  WarpState& warp = *wh.warp;
  const uint64_t gen = warp.slot_gen[static_cast<std::size_t>(ln.c)];
  if (vis_at < safe_end && ln.tok_at == kInfCycle) {
    ln.tok_at = vis_at;
    ln.tok_slot = ln.c;
    ln.tok_gen = gen;
    ++ln.loc_pend;
  } else {
    pure_push_tok_gen(part, wh, vis_at, ln.c, gen);
  }
}

inline void pure_advance_after_pc(const TemplateSpec& tmpl,
                                  const PartUnitRef* unit_refs,
                                  WarpState& warp,
                                  PureLane& ln,
                                  int64_t cur_cyc,
                                  bool from_grant) {
  warp.cached_pure_tail_lb = -1;
  const HotOp* hops = ln.hops;
  int32_t npc = ln.pc;
  while (true) {
    while (!warp.loop_stack.empty() && npc == warp.boundary_pc) {
      LoopFrame& top = warp.loop_stack.back();
      if (top.remaining > 0) {
        --top.remaining;
        ++top.iter;
        const std::size_t lidx = static_cast<std::size_t>(top.loop_op_idx);
        reset_pure_loop_slots(tmpl.ops[lidx], hops[lidx], warp, ln);
        npc = top.body_start;
      } else {
        warp.loop_stack.pop_back();
        warp.boundary_pc =
            warp.loop_stack.empty() ? warp.role_end : warp.loop_stack.back().body_end;
      }
    }
    if (npc == warp.boundary_pc) {
      ln.pc = npc;
      ln.is_mem = 3;
      ln.rem = 0;
      return;
    }
    const HotOp& nh = hops[static_cast<std::size_t>(npc)];
    if (nh.kind == OpKind::Loop) {
      if (nh.b == 0 || nh.a == 0) {
        npc += int32_t{1} + nh.b;
        continue;
      }
      reset_pure_loop_slots(tmpl.ops[static_cast<std::size_t>(npc)], nh, warp, ln);
      LoopFrame frame;
      frame.loop_op_idx = npc;
      frame.body_start = npc + int32_t{1};
      frame.body_end = npc + int32_t{1} + nh.b;
      frame.iter = 0;
      frame.remaining = static_cast<int64_t>(nh.a) - int64_t{1};
      warp.loop_stack.push_back(frame);
      npc = frame.body_start;
      warp.boundary_pc = frame.body_end;
      continue;
    }
    if (nh.kind == OpKind::Wait) {
      if ((nh.deps_mask & ~ln.vis) != uint64_t{0}) {
        ln.pc = npc;
        ln.waiting = 1;
        ln.wait_exec = 0;
        ln.need = nh.deps_mask;
        ln.dep_since = from_grant ? cur_cyc : (cur_cyc - int64_t{1});
        return;
      }
      ++npc;
      continue;
    }
    if (nh.is_exec == 0) {
      ln.pc = npc;
      ln.is_mem = 3;
      ln.rem = 0;
      return;
    }
    ln.pc = npc;
    if (nh.is_mem_op != 0 || nh.pure_issue == 0) {
      ln.is_mem = (nh.is_mem_op != 0) ? uint8_t{1} : uint8_t{2};
      ln.rem = 0;
      if (nh.has_deps == uint8_t{1} && (nh.deps_mask & ~ln.vis) != uint64_t{0}) {
        ln.waiting = 1;
        ln.wait_exec = 1;
        ln.need = nh.deps_mask;
        ln.dep_since = from_grant ? cur_cyc : (cur_cyc - int64_t{1});
      }
      return;
    }
    if (nh.has_deps == uint8_t{1} && (nh.deps_mask & ~ln.vis) != uint64_t{0}) {
      ln.waiting = 1;
      ln.wait_exec = 1;
      ln.need = nh.deps_mask;
      ln.dep_since = from_grant ? cur_cyc : (cur_cyc - int64_t{1});
      return;
    }
    const PartUnitRef& nref = unit_refs[static_cast<std::size_t>(nh.a)];
    ln.cptr = nref.single_free;
    ln.interval = nref.interval;
    ln.lat = static_cast<int32_t>(nref.latency);
    ln.c = nh.c;
    ln.rem = nh.b;
    return;
  }
}

inline void pure_deliver_inline(const TemplateSpec& tmpl,
                                const PartUnitRef* unit_refs,
                                WarpHot* hot_arr,
                                PureLane& ln,
                                int64_t cur_t,
                                int64_t& l_dep) {
  WarpState& warp = *hot_arr[ln.part_idx].warp;
  const uint64_t gen = ln.tok_gen;
  const int32_t slot = ln.tok_slot;
  --ln.loc_pend;
  ln.tok_at = kInfCycle;
  if (warp.slot_gen[static_cast<std::size_t>(slot)] == gen) {
    ln.vis |= (uint64_t{1} << static_cast<uint32_t>(slot));
    if (ln.waiting != 0 && (ln.need & ~ln.vis) == uint64_t{0}) {
      l_dep += (cur_t - int64_t{1}) - ln.dep_since;
      ln.waiting = 0;
      if (ln.wait_exec != 0) {
        if (ln.is_mem == 0) {
          const HotOp& nh = ln.hops[static_cast<std::size_t>(ln.pc)];
          const PartUnitRef& nref = unit_refs[static_cast<std::size_t>(nh.a)];
          ln.cptr = nref.single_free;
          ln.interval = nref.interval;
          ln.lat = static_cast<int32_t>(nref.latency);
          ln.c = nh.c;
          ln.rem = nh.b;
        }
      } else {
        ++ln.pc;
        pure_advance_after_pc(tmpl, unit_refs, warp, ln, cur_t, false);
      }
    }
  }
}

inline void pure_deliver_toks(const TemplateSpec& tmpl,
                              const PartUnitRef* unit_refs,
                              WarpHot* hot_arr,
                              PureLane* lanes,
                              const uint8_t* slot_to_lane,
                              PartitionState& part,
                              int64_t cur_t,
                              int64_t& l_dep) {
  int64_t new_min = kInfCycle;
  uint64_t woke_mask = 0;
  std::size_t wr = 0;
  for (std::size_t i = 0; i < part.toks.size(); ++i) {
    const TokenEvent tk = part.toks[i];
    if (tk.cycle <= cur_t) {
      WarpState& warp = tk.cta->warps[static_cast<std::size_t>(tk.warp_idx)];
      --warp.pending_tokens;
      --tk.cta->total_pending_tokens;
      if (tk.slot >= 0 && warp.slot_gen[static_cast<std::size_t>(tk.slot)] == tk.gen) {
        const uint32_t k = static_cast<uint32_t>(slot_to_lane[warp.part_slot]);
        PureLane& ln = lanes[k];
        ln.vis |= (uint64_t{1} << static_cast<uint32_t>(tk.slot));
        if (ln.waiting != 0) {
          woke_mask |= (uint64_t{1} << k);
        }
      }
    } else {
      if (tk.cycle < new_min) {
        new_min = tk.cycle;
      }
      part.toks[wr++] = tk;
    }
  }
  part.toks.resize(wr);
  part.min_tok = new_min;

  while (woke_mask != uint64_t{0}) {
    const uint32_t wk = ctz64(woke_mask);
    woke_mask &= (woke_mask - uint64_t{1});
    PureLane& ln = lanes[wk];
    if ((ln.need & ~ln.vis) == uint64_t{0}) {
      l_dep += (cur_t - int64_t{1}) - ln.dep_since;
      ln.waiting = 0;
      if (ln.wait_exec != 0) {
        if (ln.is_mem == 0) {
          const HotOp& nh = ln.hops[static_cast<std::size_t>(ln.pc)];
          const PartUnitRef& nref = unit_refs[static_cast<std::size_t>(nh.a)];
          ln.cptr = nref.single_free;
          ln.interval = nref.interval;
          ln.lat = static_cast<int32_t>(nref.latency);
          ln.c = nh.c;
          ln.rem = nh.b;
        }
      } else {
        ++ln.pc;
        pure_advance_after_pc(tmpl, unit_refs, *hot_arr[ln.part_idx].warp, ln, cur_t, false);
      }
    }
  }
}

inline int64_t calc_pure_gk(int64_t avail, int64_t iv, int32_t rem_i32) {
  if (rem_i32 == 1 || avail <= iv) {
    return int64_t{1};
  }
  if (iv == int64_t{1}) {
    return std::min<int64_t>(avail, static_cast<int64_t>(rem_i32));
  }
  const int64_t rem = static_cast<int64_t>(rem_i32);
  if (avail > (rem - int64_t{1}) * iv) {
    return rem;
  }
  return (avail - int64_t{1}) / iv + int64_t{1};
}

void run_pure_part_1(PartitionState& part,
                     const TemplateSpec& tmpl,
                     const PartUnitRef* unit_refs,
                     WarpHot* hot_arr,
                     PureLane& l0,
                     const uint8_t* slot_to_lane,
                     int64_t t,
                     int64_t safe_end,
                     int64_t& l_issued,
                     int64_t& l_dep,
                     int64_t& l_ub,
                     int32_t& last_grant_k,
                     int64_t& last_grant_t) {
  int64_t t_cur = t;
  int64_t loc_issued = 0;
  int64_t loc_dep = 0;
  int64_t loc_ub = 0;
  int64_t loc_last_t = -1;
  while (t_cur < safe_end && l0.is_mem == 0) {
    if (l0.tok_at <= t_cur) {
      pure_deliver_inline(tmpl, unit_refs, hot_arr, l0, t_cur, loc_dep);
      if (l0.is_mem != 0) {
        break;
      }
    }
    if (t_cur >= part.min_tok) {
      pure_deliver_toks(tmpl, unit_refs, hot_arr, &l0, slot_to_lane, part, t_cur, loc_dep);
      if (l0.is_mem != 0) {
        break;
      }
    }
    const int64_t next_tok = (l0.tok_at < part.min_tok) ? l0.tok_at : part.min_tok;
    const int64_t seg_end = (safe_end < next_tok) ? safe_end : next_tok;
    if (l0.waiting != 0) {
      t_cur = seg_end;
      continue;
    }
    const int64_t next_g = std::max<int64_t>(t_cur, *l0.cptr);
    if (next_g >= seg_end) {
      loc_ub += (seg_end - t_cur);
      t_cur = seg_end;
      continue;
    }
    const int64_t iv = static_cast<int64_t>(l0.interval);
    const int64_t gk = calc_pure_gk(seg_end - next_g, iv, l0.rem);
    const int64_t last_g = next_g + (gk - int64_t{1}) * iv;
    *l0.cptr = next_g + gk * iv;
    l0.rem -= static_cast<int32_t>(gk);
    loc_issued += gk;
    loc_last_t = last_g;
    if (l0.rem > 0) {
      loc_ub += (seg_end - t_cur) - gk;
      t_cur = seg_end;
      continue;
    }
    loc_ub += (last_g + int64_t{1} - t_cur) - gk;
    t_cur = last_g + int64_t{1};
    if (l0.c >= 0) {
      pure_emit_tok(part, hot_arr[l0.part_idx], l0, last_g + static_cast<int64_t>(l0.lat), safe_end);
    }
    ++l0.pc;
    pure_advance_after_pc(tmpl, unit_refs, *hot_arr[l0.part_idx].warp, l0, last_g, true);
  }
  if (l0.tok_at < kInfCycle) {
    pure_push_tok_gen(part, hot_arr[l0.part_idx], l0.tok_at, l0.tok_slot, l0.tok_gen);
    l0.tok_at = kInfCycle;
    l0.loc_pend = 0;
  }
  l_issued += loc_issued;
  l_dep += loc_dep;
  l_ub += loc_ub;
  if (loc_last_t >= 0) {
    last_grant_k = 0;
    last_grant_t = loc_last_t;
  }
}

void run_pure_part_2(PartitionState& part,
                     const TemplateSpec& tmpl,
                     const PartUnitRef* unit_refs,
                     WarpHot* hot_arr,
                     PureLane* ls,
                     const uint8_t* slot_to_lane,
                     bool is_rr,
                     int64_t t,
                     int64_t safe_end,
                     int64_t& l_issued,
                     int64_t& l_dep,
                     int64_t& l_ub,
                     int64_t& l_slot,
                     int32_t& last_grant_k,
                     int64_t& last_grant_t) {
  const std::size_t n_warps = part.hot.size();
  const std::size_t start_pos =
      (is_rr && part.rr_pos < n_warps) ? part.rr_pos : std::size_t{0};
  PureLane* const loc_ls = ls;
  uint32_t first =
      (is_rr && start_pos > loc_ls[0].part_idx && start_pos <= loc_ls[1].part_idx) ? 1u : 0u;
  int64_t t_cur = t;
  int64_t loc_issued = 0;
  int64_t loc_dep = 0;
  int64_t loc_ub = 0;
  int64_t loc_slot = 0;
  int32_t loc_last_k = -1;
  int64_t loc_last_t = -1;

  while (t_cur < safe_end) {
    if (loc_ls[0].tok_at <= t_cur) {
      pure_deliver_inline(tmpl, unit_refs, hot_arr, loc_ls[0], t_cur, loc_dep);
    }
    if (loc_ls[1].tok_at <= t_cur) {
      pure_deliver_inline(tmpl, unit_refs, hot_arr, loc_ls[1], t_cur, loc_dep);
    }
    if (t_cur >= part.min_tok) {
      pure_deliver_toks(tmpl, unit_refs, hot_arr, loc_ls, slot_to_lane, part, t_cur, loc_dep);
    }
    const int64_t min_loc =
        (loc_ls[0].tok_at < loc_ls[1].tok_at) ? loc_ls[0].tok_at : loc_ls[1].tok_at;
    const int64_t next_tok = (min_loc < part.min_tok) ? min_loc : part.min_tok;
    const int64_t seg_end = (safe_end < next_tok) ? safe_end : next_tok;

    const bool w0_wait = (loc_ls[0].waiting != 0 || loc_ls[0].is_mem != 0);
    const bool w1_wait = (loc_ls[1].waiting != 0 || loc_ls[1].is_mem != 0);
    if (w0_wait && w1_wait) {
      t_cur = seg_end;
      continue;
    }
    if (w0_wait != w1_wait) {
      const uint32_t u = w0_wait ? 1u : 0u;
      PureLane& lu = loc_ls[u];
      const int64_t next_g = std::max<int64_t>(t_cur, *lu.cptr);
      if (next_g >= seg_end) {
        loc_ub += (seg_end - t_cur);
        t_cur = seg_end;
        continue;
      }
      const int64_t iv = static_cast<int64_t>(lu.interval);
      const int64_t gk = calc_pure_gk(seg_end - next_g, iv, lu.rem);
      const int64_t last_g = next_g + (gk - int64_t{1}) * iv;
      *lu.cptr = next_g + gk * iv;
      lu.rem -= static_cast<int32_t>(gk);
      loc_issued += gk;
      loc_last_k = static_cast<int32_t>(u);
      loc_last_t = last_g;
      if (is_rr) {
        first = u ^ 1u;
      }
      if (lu.rem > 0) {
        loc_ub += (seg_end - t_cur) - gk;
        t_cur = seg_end;
        continue;
      }
      loc_ub += (last_g + int64_t{1} - t_cur) - gk;
      t_cur = last_g + int64_t{1};
      if (lu.c >= 0) {
        pure_emit_tok(
            part, hot_arr[lu.part_idx], lu, last_g + static_cast<int64_t>(lu.lat), safe_end);
      }
      ++lu.pc;
      pure_advance_after_pc(tmpl, unit_refs, *hot_arr[lu.part_idx].warp, lu, last_g, true);
      continue;
    }

    if (loc_ls[0].cptr == loc_ls[1].cptr) {
      int64_t* const shared_cp = loc_ls[0].cptr;
      int64_t f = *shared_cp;
      int32_t rem0 = loc_ls[0].rem;
      int32_t rem1 = loc_ls[1].rem;
      int64_t iv0 = static_cast<int64_t>(loc_ls[0].interval);
      int64_t iv1 = static_cast<int64_t>(loc_ls[1].interval);
      while (t_cur < seg_end) {
        if (f > t_cur) {
          if (f >= seg_end) {
            loc_ub += (seg_end - t_cur) * int64_t{2};
            t_cur = seg_end;
            break;
          }
          loc_ub += (f - t_cur) * int64_t{2};
          t_cur = f;
        }
        const int64_t avail = seg_end - t_cur;
        const int64_t r0 = static_cast<int64_t>(rem0) - int64_t{1};
        const int64_t r1 = static_cast<int64_t>(rem1) - int64_t{1};
        if (is_rr && iv0 == iv1 && r0 > 0 && r1 > 0 && avail >= int64_t{2} * iv0) {
          const int64_t pairs =
              std::min<int64_t>(avail / (int64_t{2} * iv0), std::min<int64_t>(r0, r1));
          const int64_t span = pairs * int64_t{2} * iv0;
          rem0 -= static_cast<int32_t>(pairs);
          rem1 -= static_cast<int32_t>(pairs);
          loc_issued += pairs * int64_t{2};
          loc_ub += (span - pairs) * int64_t{2};
          f = t_cur + span;
          loc_last_k = static_cast<int32_t>(first ^ 1u);
          loc_last_t = f - iv0;
          t_cur = f;
          continue;
        }
        if (!is_rr && r0 > 0 && avail >= iv0) {
          const int64_t gk = std::min<int64_t>(avail / iv0, r0);
          const int64_t span = gk * iv0;
          rem0 -= static_cast<int32_t>(gk);
          loc_issued += gk;
          loc_ub += int64_t{2} * span - gk;
          f = t_cur + span;
          loc_last_k = 0;
          loc_last_t = f - iv0;
          t_cur = f;
          continue;
        }
        const uint32_t w = first;
        f = t_cur + ((w == 0u) ? iv0 : iv1);
        ++loc_issued;
        ++loc_ub;
        loc_last_k = static_cast<int32_t>(w);
        loc_last_t = t_cur;
        if (is_rr) {
          first = w ^ 1u;
        }
        ++t_cur;
        int32_t& rw = (w == 0u) ? rem0 : rem1;
        if (--rw == 0) {
          PureLane& lw = loc_ls[w];
          if (lw.c >= 0) {
            pure_emit_tok(
                part,
                hot_arr[lw.part_idx],
                lw,
                (t_cur - int64_t{1}) + static_cast<int64_t>(lw.lat),
                safe_end);
          }
          ++lw.pc;
          pure_advance_after_pc(
              tmpl, unit_refs, *hot_arr[lw.part_idx].warp, lw, t_cur - int64_t{1}, true);
          if (lw.waiting == 0 && lw.is_mem == 0 && lw.cptr == shared_cp && lw.tok_at >= seg_end &&
              part.min_tok >= seg_end) {
            rw = lw.rem;
            if (w == 0u) {
              iv0 = static_cast<int64_t>(lw.interval);
            } else {
              iv1 = static_cast<int64_t>(lw.interval);
            }
            continue;
          }
          loc_ls[(w == 0u) ? 1u : 0u].rem = (w == 0u) ? rem1 : rem0;
          *shared_cp = f;
          goto loop_done_same;
        }
      }
      *shared_cp = f;
      loc_ls[0].rem = rem0;
      loc_ls[1].rem = rem1;
    loop_done_same:;
    } else {
      int64_t* cp0 = loc_ls[0].cptr;
      int64_t* cp1 = loc_ls[1].cptr;
      int64_t f0 = *cp0;
      int64_t f1 = *cp1;
      int32_t rem0 = loc_ls[0].rem;
      int32_t rem1 = loc_ls[1].rem;
      int64_t iv0 = static_cast<int64_t>(loc_ls[0].interval);
      int64_t iv1 = static_cast<int64_t>(loc_ls[1].interval);
      while (t_cur < seg_end) {
        if (f0 > t_cur && f1 > t_cur) {
          const int64_t fmin = (f0 < f1) ? f0 : f1;
          if (fmin >= seg_end) {
            loc_ub += (seg_end - t_cur) * int64_t{2};
            t_cur = seg_end;
            break;
          }
          loc_ub += (fmin - t_cur) * int64_t{2};
          t_cur = fmin;
        }
        if ((f0 <= t_cur) != (f1 <= t_cur)) {
          const uint32_t u = (f0 <= t_cur) ? 0u : 1u;
          const int64_t fv = (u == 0u) ? f1 : f0;
          const int64_t block_end = (fv < seg_end) ? fv : seg_end;
          const int64_t iv = (u == 0u) ? iv0 : iv1;
          int32_t& ru = (u == 0u) ? rem0 : rem1;
          const int64_t gk = calc_pure_gk(block_end - t_cur, iv, ru);
          const int64_t last_g = t_cur + (gk - int64_t{1}) * iv;
          if (u == 0u) {
            f0 = t_cur + gk * iv;
          } else {
            f1 = t_cur + gk * iv;
          }
          ru -= static_cast<int32_t>(gk);
          loc_issued += gk;
          loc_last_k = static_cast<int32_t>(u);
          loc_last_t = last_g;
          if (is_rr) {
            first = u ^ 1u;
          }
          if (ru > 0) {
            const int64_t dt = block_end - t_cur;
            loc_ub += dt + (dt - gk);
            t_cur = block_end;
            continue;
          }
          const int64_t dt = (last_g + int64_t{1}) - t_cur;
          loc_ub += dt + (dt - gk);
          t_cur = last_g + int64_t{1};
          PureLane& lu = loc_ls[u];
          if (lu.c >= 0) {
            pure_emit_tok(
                part, hot_arr[lu.part_idx], lu, last_g + static_cast<int64_t>(lu.lat), safe_end);
          }
          ++lu.pc;
          pure_advance_after_pc(tmpl, unit_refs, *hot_arr[lu.part_idx].warp, lu, last_g, true);
          int64_t* const ocp = (u == 0u) ? cp1 : cp0;
          if (lu.waiting == 0 && lu.is_mem == 0 && lu.cptr != ocp && lu.tok_at >= seg_end &&
              part.min_tok >= seg_end) {
            if (u == 0u) {
              *cp0 = f0;
              cp0 = lu.cptr;
              f0 = *cp0;
              iv0 = static_cast<int64_t>(lu.interval);
              rem0 = lu.rem;
            } else {
              *cp1 = f1;
              cp1 = lu.cptr;
              f1 = *cp1;
              iv1 = static_cast<int64_t>(lu.interval);
              rem1 = lu.rem;
            }
            continue;
          }
          *cp0 = f0;
          *cp1 = f1;
          loc_ls[u ^ 1u].rem = (u == 0u) ? rem1 : rem0;
          goto loop_done_diff;
        }
        const int64_t r0 = static_cast<int64_t>(rem0) - int64_t{1};
        const int64_t r1 = static_cast<int64_t>(rem1) - int64_t{1};
        const int64_t avail = seg_end - t_cur;
        if (iv0 == 1 && iv1 == 1) {
          if (is_rr && r0 > 0 && r1 > 0 && avail >= int64_t{2}) {
            const int64_t pairs = std::min<int64_t>(avail >> 1, std::min<int64_t>(r0, r1));
            const int64_t span = pairs * int64_t{2};
            rem0 -= static_cast<int32_t>(pairs);
            rem1 -= static_cast<int32_t>(pairs);
            loc_issued += span;
            loc_slot += span;
            if (first == 0u) {
              f0 = t_cur + span - int64_t{1};
              f1 = t_cur + span;
            } else {
              f1 = t_cur + span - int64_t{1};
              f0 = t_cur + span;
            }
            loc_last_k = static_cast<int32_t>(first ^ 1u);
            loc_last_t = t_cur + span - int64_t{1};
            t_cur += span;
            continue;
          }
          if (!is_rr && r0 > 0) {
            const int64_t gk = std::min<int64_t>(avail, r0);
            rem0 -= static_cast<int32_t>(gk);
            loc_issued += gk;
            loc_slot += gk;
            f0 = t_cur + gk;
            loc_last_k = 0;
            loc_last_t = t_cur + gk - int64_t{1};
            t_cur += gk;
            continue;
          }
        } else if (!is_rr && iv0 == 1 && r0 > 0) {
          const int64_t gk = std::min<int64_t>(avail, r0);
          rem0 -= static_cast<int32_t>(gk);
          loc_issued += gk;
          loc_slot += gk;
          f0 = t_cur + gk;
          loc_last_k = 0;
          loc_last_t = t_cur + gk - int64_t{1};
          t_cur += gk;
          continue;
        } else if (is_rr && (iv0 == 1 || iv1 == 1)) {
          const uint32_t u = (iv0 == 1) ? 0u : 1u;
          const uint32_t v = u ^ 1u;
          const int64_t iv_v = (v == 0u) ? iv0 : iv1;
          if (first == v && avail >= iv_v) {
            const int64_t rv = (v == 0u) ? r0 : r1;
            const int64_t ru = (u == 0u) ? r0 : r1;
            const int64_t ivm1 = iv_v - int64_t{1};
            if (rv >= int64_t{1} && ru >= ivm1) {
              const int64_t u_cap = (ivm1 == int64_t{1}) ? ru : (ru / ivm1);
              const int64_t p = std::min<int64_t>(avail / iv_v, std::min<int64_t>(rv, u_cap));
              if (p > 0) {
                const int64_t span = p * iv_v;
                if (v == 0u) {
                  rem0 -= static_cast<int32_t>(p);
                  rem1 -= static_cast<int32_t>(p * ivm1);
                } else {
                  rem1 -= static_cast<int32_t>(p);
                  rem0 -= static_cast<int32_t>(p * ivm1);
                }
                loc_issued += span;
                loc_slot += p;
                loc_ub += p * ivm1;
                f0 = t_cur + span;
                f1 = t_cur + span;
                loc_last_k = static_cast<int32_t>(u);
                loc_last_t = t_cur + span - int64_t{1};
                first = v;
                t_cur += span;
                continue;
              }
            }
          }
        }
        const uint32_t winner = first;
        if (winner == 0u) {
          f0 = t_cur + iv0;
        } else {
          f1 = t_cur + iv1;
        }
        ++loc_issued;
        ++loc_slot;
        loc_last_k = static_cast<int32_t>(winner);
        loc_last_t = t_cur;
        if (is_rr) {
          first = winner ^ 1u;
        }
        ++t_cur;
        int32_t& rw = (winner == 0u) ? rem0 : rem1;
        if (--rw == 0) {
          PureLane& lw = loc_ls[winner];
          if (lw.c >= 0) {
            pure_emit_tok(
                part,
                hot_arr[lw.part_idx],
                lw,
                (t_cur - int64_t{1}) + static_cast<int64_t>(lw.lat),
                safe_end);
          }
          ++lw.pc;
          pure_advance_after_pc(
              tmpl, unit_refs, *hot_arr[lw.part_idx].warp, lw, t_cur - int64_t{1}, true);
          int64_t* const ocp = (winner == 0u) ? cp1 : cp0;
          if (lw.waiting == 0 && lw.is_mem == 0 && lw.cptr != ocp && lw.tok_at >= seg_end &&
              part.min_tok >= seg_end) {
            if (winner == 0u) {
              *cp0 = f0;
              cp0 = lw.cptr;
              f0 = *cp0;
              iv0 = static_cast<int64_t>(lw.interval);
              rem0 = lw.rem;
            } else {
              *cp1 = f1;
              cp1 = lw.cptr;
              f1 = *cp1;
              iv1 = static_cast<int64_t>(lw.interval);
              rem1 = lw.rem;
            }
            continue;
          }
          *cp0 = f0;
          *cp1 = f1;
          loc_ls[winner ^ 1u].rem = (winner == 0u) ? rem1 : rem0;
          goto loop_done_diff;
        }
      }
      *cp0 = f0;
      *cp1 = f1;
      loc_ls[0].rem = rem0;
      loc_ls[1].rem = rem1;
    loop_done_diff:;
    }
  }
  for (uint32_t k = 0; k < 2u; ++k) {
    if (loc_ls[k].tok_at < kInfCycle) {
      pure_push_tok_gen(
          part, hot_arr[loc_ls[k].part_idx], loc_ls[k].tok_at, loc_ls[k].tok_slot, loc_ls[k].tok_gen);
      loc_ls[k].tok_at = kInfCycle;
      loc_ls[k].loc_pend = 0;
    }
  }
  l_issued += loc_issued;
  l_dep += loc_dep;
  l_ub += loc_ub;
  l_slot += loc_slot;
  if (loc_last_k >= 0) {
    last_grant_k = loc_last_k;
    last_grant_t = loc_last_t;
  }
}

void run_pure_part_n(PartitionState& part,
                     const TemplateSpec& tmpl,
                     const PartUnitRef* unit_refs,
                     WarpHot* hot_arr,
                     PureLane* ls,
                     uint32_t n_issue,
                     const uint8_t* slot_to_lane,
                     bool is_rr,
                     int64_t issue_cap,
                     int64_t t,
                     int64_t safe_end,
                     int64_t& l_issued,
                     int64_t& l_dep,
                     int64_t& l_ub,
                     int64_t& l_slot,
                     int32_t& last_grant_k,
                     int64_t& last_grant_t) {
  const std::size_t n_warps = part.hot.size();
  const std::size_t start_pos =
      (is_rr && part.rr_pos < n_warps) ? part.rr_pos : std::size_t{0};
  uint32_t rr_cur = 0;
  if (is_rr) {
    for (uint32_t wk = 0; wk < n_issue; ++wk) {
      if (ls[wk].part_idx >= start_pos) {
        rr_cur = wk;
        break;
      }
    }
  }
  int64_t t_cur = t;
  int64_t loc_issued = 0;
  int64_t loc_dep = 0;
  int64_t loc_ub = 0;
  int64_t loc_slot = 0;
  int32_t loc_last_k = -1;
  int64_t loc_last_t = -1;
  while (t_cur < safe_end) {
    int64_t min_loc = kInfCycle;
    for (uint32_t wk = 0; wk < n_issue; ++wk) {
      if (ls[wk].tok_at <= t_cur) {
        pure_deliver_inline(tmpl, unit_refs, hot_arr, ls[wk], t_cur, loc_dep);
      }
      if (ls[wk].tok_at < min_loc) {
        min_loc = ls[wk].tok_at;
      }
    }
    if (t_cur >= part.min_tok) {
      pure_deliver_toks(tmpl, unit_refs, hot_arr, ls, slot_to_lane, part, t_cur, loc_dep);
    }
    const int64_t next_tok = (min_loc < part.min_tok) ? min_loc : part.min_tok;
    const int64_t seg_end = (safe_end < next_tok) ? safe_end : next_tok;
    int64_t min_busy_ft = kInfCycle;
    int64_t n_act = 0;
    int64_t n_ready = 0;
    uint32_t single_ready_wk = 0u;
    for (uint32_t wk = 0; wk < n_issue; ++wk) {
      if (ls[wk].waiting != 0 || ls[wk].is_mem != 0) {
        continue;
      }
      ++n_act;
      const int64_t ft = *ls[wk].cptr;
      if (ft <= t_cur) {
        ++n_ready;
        single_ready_wk = wk;
      } else if (ft < min_busy_ft) {
        min_busy_ft = ft;
      }
    }
    if (n_act == 0) {
      t_cur = seg_end;
      continue;
    }
    if (n_ready == 0) {
      const int64_t t_next = (min_busy_ft < seg_end) ? min_busy_ft : seg_end;
      loc_ub += (t_next - t_cur) * n_act;
      t_cur = t_next;
      continue;
    }
    if (n_ready == 1) {
      const int64_t block_end = (min_busy_ft < seg_end) ? min_busy_ft : seg_end;
      PureLane& lu = ls[single_ready_wk];
      const int64_t iv = static_cast<int64_t>(lu.interval);
      const int64_t gk = calc_pure_gk(block_end - t_cur, iv, lu.rem);
      const int64_t last_g = t_cur + (gk - int64_t{1}) * iv;
      *lu.cptr = t_cur + gk * iv;
      lu.rem -= static_cast<int32_t>(gk);
      loc_issued += gk;
      loc_last_k = static_cast<int32_t>(single_ready_wk);
      loc_last_t = last_g;
      if (is_rr) {
        rr_cur = (single_ready_wk + 1u == n_issue) ? 0u : (single_ready_wk + 1u);
      }
      if (lu.rem > 0) {
        const int64_t dt = block_end - t_cur;
        loc_ub += (n_act - int64_t{1}) * dt + (dt - gk);
        t_cur = block_end;
        continue;
      }
      const int64_t dt = (last_g + int64_t{1}) - t_cur;
      loc_ub += (n_act - int64_t{1}) * dt + (dt - gk);
      t_cur = last_g + int64_t{1};
      if (lu.c >= 0) {
        pure_emit_tok(part, hot_arr[lu.part_idx], lu, last_g + static_cast<int64_t>(lu.lat), safe_end);
      }
      ++lu.pc;
      pure_advance_after_pc(tmpl, unit_refs, *hot_arr[lu.part_idx].warp, lu, last_g, true);
      continue;
    }
    if (issue_cap == int64_t{1}) {
      const uint32_t start_k = is_rr ? rr_cur : 0u;
      uint32_t win = 0u;
      for (uint32_t off = 0; off < n_issue; ++off) {
        uint32_t wk = start_k + off;
        if (wk >= n_issue) {
          wk -= n_issue;
        }
        PureLane& lw = ls[wk];
        if (lw.waiting == 0 && lw.is_mem == 0 && *lw.cptr <= t_cur) {
          win = wk;
          break;
        }
      }
      PureLane& lw = ls[win];
      int64_t* const win_cptr = lw.cptr;
      *win_cptr = t_cur + static_cast<int64_t>(lw.interval);
      ++loc_issued;
      int64_t same_ready = 0;
      for (uint32_t wk = 0; wk < n_issue; ++wk) {
        if (wk != win && ls[wk].waiting == 0 && ls[wk].is_mem == 0 && ls[wk].cptr == win_cptr) {
          ++same_ready;
        }
      }
      loc_slot += (n_ready - int64_t{1}) - same_ready;
      loc_ub += (n_act - n_ready) + same_ready;
      loc_last_k = static_cast<int32_t>(win);
      loc_last_t = t_cur;
      if (is_rr) {
        rr_cur = (win + 1u == n_issue) ? 0u : (win + 1u);
      }
      if (--lw.rem == 0) {
        if (lw.c >= 0) {
          pure_emit_tok(part, hot_arr[lw.part_idx], lw, t_cur + static_cast<int64_t>(lw.lat), safe_end);
        }
        ++lw.pc;
        pure_advance_after_pc(tmpl, unit_refs, *hot_arr[lw.part_idx].warp, lw, t_cur, true);
      }
      ++t_cur;
      continue;
    }
    int64_t slots = issue_cap;
    const uint32_t start_k = is_rr ? rr_cur : 0u;
    for (uint32_t off = 0; off < n_issue; ++off) {
      uint32_t wk = start_k + off;
      if (wk >= n_issue) {
        wk -= n_issue;
      }
      PureLane& lw = ls[wk];
      if (lw.waiting != 0 || lw.is_mem != 0) {
        continue;
      }
      if (*lw.cptr > t_cur) {
        ++loc_ub;
        continue;
      }
      if (slots == 0) {
        ++loc_slot;
        continue;
      }
      --slots;
      *lw.cptr = t_cur + static_cast<int64_t>(lw.interval);
      ++loc_issued;
      loc_last_k = static_cast<int32_t>(wk);
      loc_last_t = t_cur;
      if (is_rr) {
        rr_cur = (wk + 1u == n_issue) ? 0u : (wk + 1u);
      }
      if (--lw.rem == 0) {
        if (lw.c >= 0) {
          pure_emit_tok(part, hot_arr[lw.part_idx], lw, t_cur + static_cast<int64_t>(lw.lat), safe_end);
        }
        ++lw.pc;
        pure_advance_after_pc(tmpl, unit_refs, *hot_arr[lw.part_idx].warp, lw, t_cur, true);
      }
    }
    ++t_cur;
  }
  for (uint32_t wk = 0; wk < n_issue; ++wk) {
    if (ls[wk].tok_at < kInfCycle) {
      pure_push_tok_gen(
          part, hot_arr[ls[wk].part_idx], ls[wk].tok_at, ls[wk].tok_slot, ls[wk].tok_gen);
      ls[wk].tok_at = kInfCycle;
      ls[wk].loc_pend = 0;
    }
  }
  l_issued += loc_issued;
  l_dep += loc_dep;
  l_ub += loc_ub;
  l_slot += loc_slot;
  if (loc_last_k >= 0) {
    last_grant_k = loc_last_k;
    last_grant_t = loc_last_t;
  }
}

inline void recompute_sm_tok_min(SmState& sm, uint64_t exclude_mask) {
  int64_t new_sm_tok_min = kInfCycle;
  for (std::size_t pu = 0; pu < sm.partitions.size(); ++pu) {
    if (exclude_mask != uint64_t{0} && pu < std::size_t{64} &&
        (exclude_mask & (uint64_t{1} << static_cast<uint32_t>(pu))) != uint64_t{0}) {
      continue;
    }
    if (sm.partitions[pu].min_tok < new_sm_tok_min) {
      new_sm_tok_min = sm.partitions[pu].min_tok;
    }
  }
  sm.min_tok = new_sm_tok_min;
  sm.earliest_phase1_cycle =
      std::min<int64_t>(sm.min_part_wake, std::min<int64_t>(sm.next_heap_cycle, sm.min_tok));
}

void flush_pure_partition(EngineContext& ctx,
                          SmState& sm,
                          int32_t s_i32,
                          std::size_t pu,
                          int64_t t0,
                          int64_t t1,
                          bool mark_dirty) {
  PartitionState& part = sm.partitions[pu];
  if (part.hot.empty()) {
    return;
  }
  if (part.frozen) {
    if (sm.part_wake_at[pu] >= t1) {
      return;
    }
    ctx.thaw_partition_core(sm, pu, t0, true);
    ctx.set_part_dirty(s_i32, static_cast<int32_t>(pu));
  } else if (mark_dirty) {
    ctx.set_part_dirty(s_i32, static_cast<int32_t>(pu));
  }

  const Profile& profile = ctx.plan.profile;
  const bool is_rr = (profile.arbitration == Arbitration::RoundRobin);
  const int64_t issue_cap = profile.issue_per_partition;
  const int64_t dt_all = t1 - t0;
  const TemplateSpec& tmpl =
      ctx.plan.templates[static_cast<std::size_t>(part.uniform_template_idx)];
  StallTotals& st =
      ctx.out.templates[static_cast<std::size_t>(part.uniform_template_idx)].stalls;
  WarpHot* const hot_arr = part.hot.data();

  const bool has_in_toks = (part.min_tok < t1);
  if (has_in_toks) {
    const uint64_t all_warps_mask =
        (part.hot.size() >= std::size_t{64})
            ? ~uint64_t{0}
            : ((uint64_t{1} << static_cast<uint32_t>(part.hot.size())) - uint64_t{1});
    if (part.active_mask != all_warps_mask) {
      for (const TokenEvent& ev : part.toks) {
        if (ev.cycle < t1) {
          WarpState& ew = ev.cta->warps[static_cast<std::size_t>(ev.warp_idx)];
          if (!ew.finished) {
            WarpHot& ewh = hot_arr[ew.part_slot];
            if (ewh.sleeping != 0 && ewh.fast_state == WarpFastState::DepTok &&
                ewh.is_mem_op == 0 && ew.use_token_mask) {
              ewh.sleeping = 0;
              part.active_mask |= (uint64_t{1} << ew.part_slot);
            }
          }
        }
      }
    }
  }

  PureLane small_lanes[4];
  PureLane* lanes_ptr = small_lanes;
  uint8_t slot_to_lane[64];
  uint32_t n_issue = 0;

  int64_t pass_launch = 0;
  int64_t pass_bar = 0;
  int64_t pass_memq = 0;
  int64_t pass_ub = 0;

  uint64_t m = part.active_mask;
  while (m != uint64_t{0}) {
    const uint32_t bit = ctz64(m);
    m &= (m - uint64_t{1});
    WarpHot& wh = hot_arr[bit];
    if (wh.fast_state == WarpFastState::Launch) {
      ++pass_launch;
    } else if (wh.fast_state == WarpFastState::Barrier) {
      ++pass_bar;
    } else if (wh.is_mem_op >= uint8_t{2}) {
      ++pass_memq;
    } else if (wh.is_mem_op != 0 ||
               (wh.fast_state == WarpFastState::UnitBusyIssue &&
                (wh.cached_unit_ptr == nullptr ||
                 wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].pure_issue == 0))) {
      ++pass_ub;
    } else {
      if (n_issue == 4u) {
        if (ctx.scratch_lanes.size() < std::size_t{64}) {
          ctx.scratch_lanes.resize(std::size_t{64});
        }
        for (uint32_t k = 0; k < 4u; ++k) {
          ctx.scratch_lanes[k] = small_lanes[k];
        }
        lanes_ptr = ctx.scratch_lanes.data();
      }
      PureLane& ln = lanes_ptr[n_issue];
      ln.part_idx = bit;
      ln.pc = wh.warp->pc;
      ln.hops = wh.cta->hot_ops;
      ln.vis = wh.warp->visible_mask;
      ln.tok_at = kInfCycle;
      ln.tok_gen = 0;
      ln.tok_slot = -1;
      ln.loc_pend = 0;
      ln.is_mem = 0;
      if (wh.fast_state == WarpFastState::DepTok) {
        const HotOp& dhop = ln.hops[static_cast<std::size_t>(ln.pc)];
        ln.waiting = 1;
        ln.wait_exec = wh.at_exec;
        ln.is_mem = (wh.at_exec != 0 && dhop.pure_issue == 0) ? uint8_t{2} : uint8_t{0};
        ln.need = dhop.deps_mask;
        ln.dep_since = wh.block_until;
      } else {
        ln.waiting = 0;
        ln.wait_exec = 1;
        ln.need = uint64_t{0};
        ln.dep_since = 0;
        ln.rem = wh.group_rem;
        ln.cptr = wh.cached_unit_ptr;
        ln.interval = wh.cached_interval;
        ln.lat = wh.cached_latency;
        ln.c = wh.cached_c;
      }
      slot_to_lane[bit] = static_cast<uint8_t>(n_issue);
      ++n_issue;
    }
  }

  if (pass_launch != 0) {
    st.launch += pass_launch * dt_all;
  }
  if (pass_bar != 0) {
    st.barrier += pass_bar * dt_all;
  }
  if (pass_memq != 0) {
    st.memory_queue += pass_memq * dt_all;
  }
  if (pass_ub != 0) {
    st.unit_busy += pass_ub * dt_all;
  }

  if (n_issue == 0u) {
    part.pure_until = -1;
    if (t1 - int64_t{1} > sm.last_active_cycle) {
      sm.last_active_cycle = t1 - int64_t{1};
    }
    return;
  }

  part.pure_until = -1;

  int64_t l_issued = 0;
  int64_t l_dep = 0;
  int64_t l_ub = 0;
  int64_t l_slot = 0;
  int32_t last_grant_k = -1;
  int64_t last_grant_t = -1;
  const PartUnitRef* const unit_refs = part.unit_refs.data();

  if (n_issue == 1u) {
    run_pure_part_1(part, tmpl, unit_refs, hot_arr, lanes_ptr[0], slot_to_lane, t0, t1,
                    l_issued, l_dep, l_ub, last_grant_k, last_grant_t);
  } else if (n_issue == 2u && issue_cap == int64_t{1}) {
    run_pure_part_2(part, tmpl, unit_refs, hot_arr, lanes_ptr, slot_to_lane, is_rr, t0,
                    t1, l_issued, l_dep, l_ub, l_slot, last_grant_k, last_grant_t);
  } else {
    run_pure_part_n(part, tmpl, unit_refs, hot_arr, lanes_ptr, n_issue, slot_to_lane, is_rr,
                    issue_cap, t0, t1, l_issued, l_dep, l_ub, l_slot, last_grant_k,
                    last_grant_t);
  }

  if (l_issued != 0) {
    st.issued += l_issued;
  }
  if (l_dep != 0) {
    st.dependency += l_dep;
  }
  if (l_ub != 0) {
    st.unit_busy += l_ub;
  }
  if (l_slot != 0) {
    st.issue_slot += l_slot;
  }
  if (last_grant_t > sm.last_grant_cycle) {
    sm.last_grant_cycle = last_grant_t;
  }
  if (is_rr && last_grant_k >= 0) {
    part.rr_pos = static_cast<std::size_t>(lanes_ptr[last_grant_k].part_idx) + std::size_t{1};
  }

  bool any_mem_ready = false;
  for (uint32_t wk = 0; wk < n_issue; ++wk) {
    const PureLane& ln = lanes_ptr[wk];
    WarpHot& wh = hot_arr[ln.part_idx];
    wh.warp->pc = ln.pc;
    wh.warp->visible_mask = ln.vis;
    if (ln.is_mem != 0) {
      wh.at_exec = (ln.is_mem <= uint8_t{2}) ? uint8_t{1} : uint8_t{0};
      wh.cached_unit_ptr = nullptr;
      wh.is_mem_op = (ln.is_mem == uint8_t{1}) ? uint8_t{1} : uint8_t{0};
      wh.group_rem = 0;
      if (ln.waiting != 0) {
        wh.deps_pending = 1;
        wh.fast_state = WarpFastState::DepTok;
        wh.last_skippable = SkippableState::Dependency;
        put_warp_to_sleep(part, wh, ln.part_idx, ln.dep_since);
      } else {
        wh.deps_pending = 0;
        wh.fast_state = WarpFastState::Eval;
        wh.last_skippable = SkippableState::None;
        any_mem_ready = true;
      }
      continue;
    }
    if (ln.waiting != 0) {
      wh.at_exec = ln.wait_exec;
      wh.deps_pending = (ln.wait_exec != 0) ? uint8_t{1} : uint8_t{0};
      wh.cached_unit_ptr = nullptr;
      wh.is_mem_op = 0;
      wh.fast_state = WarpFastState::DepTok;
      wh.last_skippable = SkippableState::Dependency;
      put_warp_to_sleep(part, wh, ln.part_idx, ln.dep_since);
      continue;
    }
    wh.at_exec = 1;
    wh.is_mem_op = 0;
    wh.deps_pending = 0;
    wh.group_rem = ln.rem;
    wh.cached_unit_ptr = ln.cptr;
    wh.cached_interval = ln.interval;
    wh.cached_latency = ln.lat;
    wh.cached_c = ln.c;
    const int64_t ft_end = (ln.cptr != nullptr) ? *ln.cptr : int64_t{0};
    if (ft_end > t1) {
      wh.fast_state = WarpFastState::UnitBusyIssue;
      wh.block_until = ft_end;
      wh.last_skippable = SkippableState::UnitBusy;
    } else {
      wh.fast_state = WarpFastState::Eval;
      wh.last_skippable = SkippableState::None;
    }
  }
  if (any_mem_ready) {
    part.pure_until = 0;
  }
  if (t1 - int64_t{1} > sm.last_active_cycle) {
    sm.last_active_cycle = t1 - int64_t{1};
  }
}

inline void refresh_sm_defer_min(SmDeferState& ds) {
  int64_t md = kInfCycle;
  uint64_t dm = ds.mask;
  while (dm != uint64_t{0}) {
    const uint32_t q = ctz64(dm);
    dm &= (dm - uint64_t{1});
    if (ds.until[q] < md) {
      md = ds.until[q];
    }
  }
  ds.min_until = md;
}

void flush_sm_defer_mask(EngineContext& ctx,
                         SmState& sm,
                         int32_t s_i32,
                         uint64_t which_mask,
                         int64_t target_t) {
  SmDeferState& ds = sm.defer;
  uint64_t fm = ds.mask & which_mask;
  if (fm == uint64_t{0}) {
    return;
  }
  ds.mask &= ~fm;
  int64_t new_min_tok = sm.min_tok;
  while (fm != uint64_t{0}) {
    const uint32_t pu = ctz64(fm);
    fm &= (fm - uint64_t{1});
    if (target_t > ds.since[pu]) {
      flush_pure_partition(ctx, sm, s_i32, pu, ds.since[pu], target_t, true);
    } else {
      ctx.set_part_dirty(s_i32, static_cast<int32_t>(pu));
    }
    const int64_t pmt = sm.partitions[pu].min_tok;
    if (pmt < new_min_tok) {
      new_min_tok = pmt;
    }
  }
  sm.min_tok = new_min_tok;
  sm.earliest_phase1_cycle =
      std::min<int64_t>(sm.min_part_wake, std::min<int64_t>(sm.next_heap_cycle, sm.min_tok));
  refresh_sm_defer_min(ds);
  if (sm.phase1_done_at == target_t) {
    sm.phase1_done_at = -1;
  }
  if (target_t < sm.next_cycle) {
    sm.next_cycle = target_t;
  }
}

void flush_sm_defer_mask_and_deliver(EngineContext& ctx,
                                     SmState& sm,
                                     int32_t s_i32,
                                     uint64_t which_mask,
                                     int64_t target_t,
                                     bool post_phase2) {
  const uint64_t fm = sm.defer.mask & which_mask;
  if (fm == uint64_t{0}) {
    return;
  }
  flush_sm_defer_mask(ctx, sm, s_i32, fm, target_t);
  bool delivered_any = false;
  uint64_t m = fm;
  while (m != uint64_t{0}) {
    const uint32_t pu = ctz64(m);
    m &= (m - uint64_t{1});
    if (sm.partitions[pu].min_tok <= target_t) {
      deliver_due_tokens_on_part(ctx, sm, s_i32, pu, target_t, post_phase2);
      delivered_any = true;
    }
  }
  if (delivered_any) {
    recompute_sm_tok_min(sm, sm.defer.mask);
  }
}

inline void flush_sm_defer_due(EngineContext& ctx,
                               SmState& sm,
                               int32_t s_i32,
                               int64_t target_t) {
  const SmDeferState& ds = sm.defer;
  if (ds.mask == uint64_t{0} || target_t < ds.min_until) {
    return;
  }
  uint64_t due_m = uint64_t{0};
  uint64_t dm = ds.mask;
  while (dm != uint64_t{0}) {
    const uint32_t q = ctz64(dm);
    dm &= (dm - uint64_t{1});
    if (ds.until[q] <= target_t) {
      due_m |= (uint64_t{1} << q);
    }
  }
  if (due_m != uint64_t{0}) {
    flush_sm_defer_mask(ctx, sm, s_i32, due_m, target_t);
  }
}

int64_t try_run_sm_pure_window(EngineContext& ctx,
                               SmState& sm,
                               int32_t s_i32,
                               int64_t outer_now,
                               int64_t burst_limit,
                               int64_t t) {
  const std::size_t num_parts = sm.partitions.size();
  int64_t safe_end = std::min<int64_t>(burst_limit, sm.next_heap_cycle);
  if (safe_end <= t + int64_t{1}) {
    return -1;
  }

  uint64_t dirty_rec_mask = uint64_t{0};
  for (std::size_t pu = 0; pu < num_parts; ++pu) {
    PartitionState& p = sm.partitions[pu];
    if (p.hot.empty()) {
      if (p.min_tok < safe_end) {
        safe_end = p.min_tok;
        if (safe_end <= t + int64_t{1}) {
          return -1;
        }
      }
      continue;
    }
    const int64_t pu_until = p.pure_until;
    if (pu_until < 0 ||
        (p.pure_has_mem && (p.pure_port_ver != sm.port_state_ver || p.pure_outer_now != outer_now))) {
      dirty_rec_mask |= (uint64_t{1} << static_cast<uint32_t>(pu));
    } else if (pu_until < safe_end) {
      safe_end = pu_until;
      if (safe_end <= t + int64_t{1}) {
        return -1;
      }
    }
  }
  while (dirty_rec_mask != uint64_t{0}) {
    const uint32_t pu = ctz64(dirty_rec_mask);
    dirty_rec_mask &= (dirty_rec_mask - uint64_t{1});
    const int64_t pu_until =
        recompute_part_pure_until(ctx, sm, sm.partitions[pu], pu, outer_now, t, safe_end);
    if (pu_until < safe_end) {
      safe_end = pu_until;
      if (safe_end <= t + int64_t{1}) {
        return -1;
      }
    }
  }

  if (safe_end <= t + int64_t{1} || safe_end >= kInfCycle) {
    return -1;
  }

  // Pass 2: each partition runs independently across [t, safe_end).
  for (std::size_t pu = 0; pu < num_parts; ++pu) {
    flush_pure_partition(ctx, sm, s_i32, pu, t, safe_end, false);
  }

  recompute_sm_tok_min(sm, uint64_t{0});
  return safe_end;
}

struct ZcUbResult {
  bool reach_end = true;
  uint8_t max_sec = 0;
};

ZcUbResult compute_range_zc_ub(const std::vector<OpSpec>& ops,
                               const std::vector<HotOp>& hops,
                               int32_t start,
                               int32_t end) {
  int32_t j = start;
  uint8_t mx = 0;
  while (j < end) {
    const HotOp& h = hops[static_cast<std::size_t>(j)];
    if (h.kind == OpKind::Issue || h.kind == OpKind::Shuffle ||
        h.kind == OpKind::SharedLoad || h.kind == OpKind::SharedStore ||
        h.kind == OpKind::Atomic || h.kind == OpKind::Barrier) {
      return ZcUbResult{false, mx};
    }
    if (h.kind == OpKind::Load || h.kind == OpKind::Store || h.kind == OpKind::CpAsync) {
      if (h.max_sectors > mx) {
        mx = h.max_sectors;
      }
      return ZcUbResult{false, mx};
    }
    if (h.kind == OpKind::Loop) {
      if (h.b == 0) {
        ++j;
        continue;
      }
      if (ops[static_cast<std::size_t>(j)].d == 0 && h.a == 0) {
        j = h.loop_end;
        continue;
      }
      if (h.loop_zc_body_sec > mx) {
        mx = h.loop_zc_body_sec;
      }
      if (ops[static_cast<std::size_t>(j)].d == 0 && h.a >= 1 && h.loop_zc_body_reach == 0) {
        return ZcUbResult{false, mx};
      }
      j = h.loop_end;
      continue;
    }
    ++j;
  }
  return ZcUbResult{true, mx};
}

inline int64_t compute_warp_zc_exec_ub(const WarpState& warp, const HotOp* hops) {
  uint8_t mx = 0;
  if (warp.pc < warp.boundary_pc) {
    const HotOp& h = hops[static_cast<std::size_t>(warp.pc)];
    mx = h.zc_exec_sec;
    if (h.zc_reach_end == 0) {
      return static_cast<int64_t>(mx);
    }
  }
  for (std::size_t idx = warp.loop_stack.size(); idx > std::size_t{0}; --idx) {
    const LoopFrame& frame = warp.loop_stack[idx - std::size_t{1}];
    const HotOp& lh = hops[static_cast<std::size_t>(frame.loop_op_idx)];
    if (frame.remaining > 0) {
      if (lh.loop_zc_body_sec > mx) {
        mx = lh.loop_zc_body_sec;
      }
      if (lh.loop_zc_body_reach == 0) {
        return static_cast<int64_t>(mx);
      }
    }
    if (lh.loop_zc_after_sec > mx) {
      mx = lh.loop_zc_after_sec;
    }
    if (lh.loop_zc_after_reach == 0) {
      return static_cast<int64_t>(mx);
    }
  }
  return static_cast<int64_t>(mx);
}

int64_t compute_op_max_sectors(const LoweredPlan& plan, const OpSpec& op) {
  if (op.kind != OpKind::Load && op.kind != OpKind::Store && op.kind != OpKind::CpAsync) {
    return 0;
  }
  if (op.kind == OpKind::CpAsync && op.mem.bytes >= 32) {
    return op.mem.bytes / int64_t{32};
  }
  int64_t max_lanes = 32;
  if (!op.mem.lanes_is_idx) {
    max_lanes = std::min<int64_t>(int64_t{32}, op.mem.lanes);
  } else {
    const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(op.mem.lanes_idx.array)];
    if (arr.max_val >= 0 && arr.max_val < max_lanes) {
      max_lanes = arr.max_val;
    }
  }
  if (max_lanes <= 0) {
    return 0;
  }
  if (!op.mem.has_gather && op.mem.lanes_is_idx == 0 && op.mem.lane != 0) {
    const int64_t abs_stride = (op.mem.lane < 0) ? -op.mem.lane : op.mem.lane;
    if (abs_stride <= 16) {
      const int64_t span = abs_stride * (max_lanes - int64_t{1}) + op.mem.bytes;
      const int64_t contiguous_ub = (span + int64_t{31}) / int64_t{32} + int64_t{1};
      return std::min<int64_t>(max_lanes, contiguous_ub);
    }
  }
  return max_lanes;
}

int64_t sm_upper_bound_cycle_sectors(const SmState& sm,
                                     const MemoryProfile& mem_prof,
                                     int64_t issue_per_partition,
                                     const std::vector<int64_t>& max_tmpl_sectors,
                                     int64_t max_plan_op_sectors,
                                     int64_t outer_now,
                                     int64_t t,
                                     uint64_t deferred_mask = uint64_t{0},
                                     int64_t rem_q = kInfCycle) {
  if (max_plan_op_sectors == 0) {
    return 0;
  }
  const int64_t full_part_ub = (issue_per_partition + int64_t{1}) * max_plan_op_sectors;
  if (!sm.pending_barrier_releases.empty() || sm.min_tok <= t ||
      (!sm.panel_heap.empty() && sm.panel_heap.front().cycle <= t)) {
    const int64_t np = static_cast<int64_t>(sm.partitions.size());
    return ((np - int64_t{1}) * issue_per_partition + (issue_per_partition + int64_t{1})) *
           max_plan_op_sectors;
  }
  bool memq_bounds_computed = false;
  int64_t memq_block_lo = kInfCycle;
  int64_t memq_block_hi = -1;
  auto ensure_memq_bounds = [&]() {
    if (memq_bounds_computed) {
      return;
    }
    memq_bounds_computed = true;
    if (t <= outer_now) {
      memq_block_lo = 1;
      memq_block_hi = kInfCycle;
      return;
    }
    const int64_t q_now = sm.port.queued_sectors();
    const int64_t q_cap = mem_prof.sm_queue_sectors;
    const int64_t c_retry = static_cast<int64_t>(sm.port.retry_at);
    const int64_t c1 = std::max<int64_t>(
        outer_now, std::max<int64_t>(c_retry, sm.port.next_q / int64_t{65536}));
    const int64_t base_q = std::max<int64_t>(sm.port.next_q, c1 * int64_t{65536});
    const int64_t max_valid_need = std::min<int64_t>(
        int64_t{1000000}, (kInfCycle - base_q) / mem_prof.sm_sector_q16 + int64_t{1});
    if (t <= kInfCycle / int64_t{65536}) {
      const int64_t target_q = t * int64_t{65536};
      const int64_t min_need =
          (base_q >= target_q)
              ? int64_t{1}
              : ((target_q - base_q + mem_prof.sm_sector_q16 - int64_t{1}) /
                     mem_prof.sm_sector_q16 +
                 int64_t{1});
      if (min_need <= max_valid_need) {
        memq_block_lo = (q_cap - q_now) + min_need;
        memq_block_hi = (q_cap - q_now) + max_valid_need;
      }
    }
  };
  int64_t running_push_ub = 0;
  int64_t max_check_total = 0;
  for (std::size_t p = 0; p < sm.partitions.size(); ++p) {
    if (deferred_mask != uint64_t{0} && p < std::size_t{64} &&
        (deferred_mask & (uint64_t{1} << static_cast<uint32_t>(p))) != uint64_t{0}) {
      continue;
    }
    const PartitionState& part = sm.partitions[p];
    if (!part.dirty && sm.part_wake_at[p] > t) {
      continue;
    }
    if (!part.pure_has_mem && part.pure_until > t) {
      continue;
    }
    if (!part.use_sleep_mask) {
      const int64_t check_total = running_push_ub + full_part_ub;
      if (check_total > max_check_total) {
        max_check_total = check_total;
        if (max_check_total > rem_q) {
          return max_check_total;
        }
      }
      running_push_ub += issue_per_partition * max_plan_op_sectors;
      continue;
    }
    uint64_t mask = part.active_mask;
    if (mask == uint64_t{0}) {
      continue;
    }
    if (issue_per_partition == int64_t{1}) {
      int64_t max1 = 0;
      int64_t max2 = 0;
      while (mask != uint64_t{0}) {
        const uint32_t bit = ctz64(mask);
        mask &= (mask - uint64_t{1});
        const WarpHot& wh = part.hot[bit];
        if (wh.fast_state != WarpFastState::Eval && wh.fast_state <= WarpFastState::UnitBusyIssue &&
            t < wh.block_until) {
          continue;
        }
        if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 && wh.is_mem_op == 0) {
          continue;
        }
        if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
            wh.is_mem_op >= uint8_t{2}) {
          bool ok_memq = true;
          if (wh.is_mem_op == uint8_t{3}) {
            const PanelSlot& ps =
                wh.cta->panel_slots[static_cast<std::size_t>(wh.warp->cached_slot)];
            if (ps.gen != wh.warp->slot_write_gen[static_cast<std::size_t>(wh.warp->cached_slot)] ||
                t < ps.free_at || ps.commit_scheduled) {
              ok_memq = false;
            }
          }
          if (ok_memq) {
            ensure_memq_bounds();
            const int64_t nsec = static_cast<int64_t>(wh.group_rem);
            if (nsec >= memq_block_lo && nsec <= memq_block_hi) {
              continue;
            }
          }
        }
        int64_t wsec = 0;
        if (wh.fast_state == WarpFastState::UnitBusyIssue) {
          wsec = 0;
        } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 && wh.is_mem_op != 0) {
          if (wh.warp->mem_cached) {
            wsec = static_cast<int64_t>(wh.warp->cached_sectors.size());
          } else {
            wsec = static_cast<int64_t>(
                wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].max_sectors);
          }
        } else if (wh.fast_state == WarpFastState::Eval ||
                   (wh.fast_state <= WarpFastState::Barrier && t >= wh.block_until)) {
          wsec = compute_warp_zc_exec_ub(*wh.warp, wh.cta->hot_ops);
        } else {
          wsec = max_tmpl_sectors[static_cast<std::size_t>(wh.template_idx)];
        }
        if (wsec > max1) {
          max2 = max1;
          max1 = wsec;
        } else if (wsec > max2) {
          max2 = wsec;
        }
      }
      if (max1 > 0) {
        const int64_t check_total = running_push_ub + max1 + max2;
        if (check_total > max_check_total) {
          max_check_total = check_total;
          if (max_check_total > rem_q) {
            return max_check_total;
          }
        }
        running_push_ub += max1;
      }
    } else {
      int64_t active_cap = 0;
      int64_t p_max = 0;
      while (mask != uint64_t{0}) {
        const uint32_t bit = ctz64(mask);
        mask &= (mask - uint64_t{1});
        const WarpHot& wh = part.hot[bit];
        if (wh.fast_state != WarpFastState::Eval && wh.fast_state <= WarpFastState::UnitBusyIssue &&
            t < wh.block_until) {
          continue;
        }
        if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 && wh.is_mem_op == 0) {
          continue;
        }
        if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 &&
            wh.is_mem_op >= uint8_t{2}) {
          bool ok_memq = true;
          if (wh.is_mem_op == uint8_t{3}) {
            const PanelSlot& ps =
                wh.cta->panel_slots[static_cast<std::size_t>(wh.warp->cached_slot)];
            if (ps.gen != wh.warp->slot_write_gen[static_cast<std::size_t>(wh.warp->cached_slot)] ||
                t < ps.free_at || ps.commit_scheduled) {
              ok_memq = false;
            }
          }
          if (ok_memq) {
            ensure_memq_bounds();
            const int64_t nsec = static_cast<int64_t>(wh.group_rem);
            if (nsec >= memq_block_lo && nsec <= memq_block_hi) {
              continue;
            }
          }
        }
        int64_t wsec = 0;
        if (wh.fast_state == WarpFastState::UnitBusyIssue) {
          wsec = 0;
        } else if (wh.fast_state == WarpFastState::Eval && wh.at_exec == 1 && wh.is_mem_op != 0) {
          if (wh.warp->mem_cached) {
            wsec = static_cast<int64_t>(wh.warp->cached_sectors.size());
          } else {
            wsec = static_cast<int64_t>(
                wh.cta->hot_ops[static_cast<std::size_t>(wh.warp->pc)].max_sectors);
          }
        } else if (wh.fast_state == WarpFastState::Eval ||
                   (wh.fast_state <= WarpFastState::Barrier && t >= wh.block_until)) {
          wsec = compute_warp_zc_exec_ub(*wh.warp, wh.cta->hot_ops);
        } else {
          wsec = max_tmpl_sectors[static_cast<std::size_t>(wh.template_idx)];
        }
        if (wsec > 0) {
          ++active_cap;
          if (wsec > p_max) {
            p_max = wsec;
          }
        }
      }
      if (active_cap > 0) {
        const int64_t check_cnt = std::min<int64_t>(issue_per_partition + int64_t{1}, active_cap);
        const int64_t push_cnt = std::min<int64_t>(issue_per_partition, active_cap);
        const int64_t check_total = running_push_ub + check_cnt * p_max;
        if (check_total > max_check_total) {
          max_check_total = check_total;
          if (max_check_total > rem_q) {
            return max_check_total;
          }
        }
        running_push_ub += push_cnt * p_max;
      }
    }
  }
  if (!sm.unit_busy_mem_frozen_parts.empty()) {
    int64_t max_ub_mem_sec = 0;
    for (uint32_t qu : sm.unit_busy_mem_frozen_parts) {
      const PartitionState& qp = sm.partitions[qu];
      if (qp.frozen && qp.frozen_unit_busy_max_sec > max_ub_mem_sec) {
        max_ub_mem_sec = qp.frozen_unit_busy_max_sec;
      }
    }
    if (max_ub_mem_sec > 0 && running_push_ub > 0) {
      const int64_t ub_mem_total = running_push_ub + max_ub_mem_sec;
      if (ub_mem_total > max_check_total) {
        max_check_total = ub_mem_total;
      }
    }
  }
  if (!sm.ca_frozen_parts.empty() && running_push_ub > 0) {
    int64_t active_ca = 0;
    for (uint32_t qu : sm.ca_frozen_parts) {
      if (sm.partitions[qu].frozen) {
        ++active_ca;
      }
    }
    if (active_ca > 0) {
      const int64_t ca_total = running_push_ub + active_ca * full_part_ub;
      if (ca_total > max_check_total) {
        max_check_total = ca_total;
      }
    }
  }
  return max_check_total;
}

bool sm_can_accept_any_cta(const Profile& profile,
                           SmState& sm,
                           const LoweredPlan& plan,
                           const std::vector<int64_t>& remaining_ctas_by_tmpl,
                           int64_t total_remaining_ctas,
                           uint64_t remaining_tmpl_version,
                           std::vector<int64_t>& scratch_regs,
                           std::vector<int32_t>& scratch_parts) {
  if (total_remaining_ctas == 0) {
    return false;
  }
  if (sm.checked_tmpl_version == remaining_tmpl_version) {
    return sm.cached_can_accept;
  }
  bool can = false;
  for (std::size_t t = 0; t < remaining_ctas_by_tmpl.size(); ++t) {
    if (remaining_ctas_by_tmpl[t] > 0 &&
        try_place_warps(profile, sm, plan.templates[t], scratch_regs, scratch_parts)) {
      can = true;
      break;
    }
  }
  sm.checked_tmpl_version = remaining_tmpl_version;
  sm.cached_can_accept = can;
  return can;
}

struct SmTimingWheel {
  std::size_t words_per_slot = 0;
  std::vector<uint64_t> slots;
  uint64_t occupied_mask = 0;

  void init(std::size_t num_sm_words) {
    words_per_slot = num_sm_words;
    slots.assign(std::size_t{64} * num_sm_words, uint64_t{0});
    occupied_mask = uint64_t{0};
  }

  inline void set(int64_t cycle, std::size_t su) {
    const uint32_t slot = static_cast<uint32_t>(cycle) & 63u;
    slots[static_cast<std::size_t>(slot) * words_per_slot + (su >> 6)] |=
        (uint64_t{1} << (su & std::size_t{63}));
    occupied_mask |= (uint64_t{1} << slot);
  }

  inline int64_t next_after(int64_t now) const {
    if (occupied_mask == uint64_t{0}) {
      return kInfCycle;
    }
    const uint32_t base = static_cast<uint32_t>(now) & 63u;
    const uint64_t rot =
        (base == 0u) ? occupied_mask
                     : ((occupied_mask >> base) | (occupied_mask << (64u - base)));
    return now + static_cast<int64_t>(ctz64(rot));
  }
};

inline void schedule_port_wake(
    std::size_t su,
    SmState& sm,
    int64_t now,
    int64_t pw,
    std::vector<int64_t>& sm_port_cycles,
    std::vector<uint64_t>& port_due_now_words,
    SmTimingWheel& port_wheel,
    std::priority_queue<SmWakeEvent, std::vector<SmWakeEvent>, std::greater<SmWakeEvent>>&
        port_wake_heap) {
  ++sm.port_sched_gen;
  sm_port_cycles[su] = pw;
  if (pw <= now) {
    bitmask_set(port_due_now_words, su);
  } else if (pw < kInfCycle) {
    const int64_t delta = pw - now;
    if (delta < int64_t{64}) {
      port_wheel.set(pw, su);
    } else {
      port_wake_heap.push(SmWakeEvent{pw, static_cast<int32_t>(su), sm.port_sched_gen});
    }
  }
}

inline void schedule_sm_wake(
    std::size_t su,
    SmState& sm,
    int64_t now,
    std::vector<uint64_t>& due_next_words,
    SmTimingWheel& sm_wheel,
    std::priority_queue<SmWakeEvent, std::vector<SmWakeEvent>, std::greater<SmWakeEvent>>&
        sm_wake_heap) {
  ++sm.sched_gen;
  const int64_t gw =
      std::min<int64_t>(sm.next_cycle, std::min<int64_t>(sm.retire_cycle, sm.err_cycle));
  if (gw == now + int64_t{1}) {
    bitmask_set(due_next_words, su);
  } else if (gw < kInfCycle) {
    const int64_t delta = gw - now;
    if (delta > 0 && delta < int64_t{64}) {
      sm_wheel.set(gw, su);
    } else {
      sm_wake_heap.push(SmWakeEvent{gw, static_cast<int32_t>(su), sm.sched_gen});
    }
  }
}

bool run_sm_burst(EngineContext& ctx,
                  SmState& sm,
                  std::size_t su,
                  int64_t now,
                  int64_t min_l2_return_cycles,
                  int64_t worst_case_sm_sectors,
                  const std::vector<int64_t>& max_tmpl_sectors,
                  int64_t max_plan_op_sectors,
                  bool sm_accepts,
                  std::vector<int64_t>& sm_port_cycles,
                  std::vector<uint64_t>& port_due_now_words,
                  SmTimingWheel& port_wheel,
                  std::priority_queue<SmWakeEvent,
                                      std::vector<SmWakeEvent>,
                                      std::greater<SmWakeEvent>>& port_wake_heap,
                  std::string& err) {
  const Profile& profile = ctx.plan.profile;
  const MemoryProfile& mem_prof = ctx.plan.memory;
  const int32_t s_i32 = static_cast<int32_t>(su);
  constexpr int64_t kDispatchQ16Scale = int64_t{65536};
  const bool can_ever_burst =
      sm.retire_cycle == kInfCycle && sm.err_cycle == kInfCycle &&
      sm.pending_blocks_return == 0 && !sm_accepts;
  int64_t burst_limit = sm.port.empty() ? kInfCycle : (now + min_l2_return_cycles);
  if (can_ever_burst && !sm.memq_frozen_parts.empty()) {
    const int64_t mql = compute_memq_list_limit(sm, mem_prof, now);
    if (mql < burst_limit) {
      burst_limit = mql;
    }
  }

  if (can_ever_burst && ctx.small_parts && sm.pending_barrier_releases.empty() &&
      sm.wake_next_cycle_parts.empty() && profile.partitions > int64_t{1}) {
    SmDeferState& ds = sm.defer;

    int64_t t = now;
    while (true) {
      if (t > now) {
        if (ds.mask != uint64_t{0}) {
          if (!sm.pending_barrier_releases.empty()) {
            flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, t);
          } else if (t >= ds.min_until) {
            flush_sm_defer_due(ctx, sm, s_i32, t);
          }
        }
        if (t >= sm.earliest_phase1_cycle && sm.phase1_done_at != t) {
          run_sm_phase1(ctx, sm, s_i32, t, ds.mask);
          if (sm.retire_cycle <= t) {
            flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, t);
            sm.next_cycle = t;
            break;
          }
        }
      }

      sm.last_active_cycle = t;
      const bool was_port_empty = sm.port.empty();
      run_sm_phase5(ctx, sm, s_i32, t);

      if (sm.pending_barrier_releases.empty() && sm.dirty_part_lo != uint64_t{0}) {
        uint64_t cand = sm.dirty_part_lo;
        bool deferred_any = false;
        bool need_tok_rec = false;
        while (cand != uint64_t{0}) {
          const uint32_t pu = ctz64(cand);
          cand &= (cand - uint64_t{1});
          PartitionState& p = sm.partitions[pu];
          if (p.frozen || p.hot.empty() || !p.use_sleep_mask || p.uniform_template_idx < 0) {
            continue;
          }
          int64_t pu_until = p.pure_until;
          if (pu_until == 0) {
            continue;
          }
          if (pu_until < 0 ||
              (p.pure_has_mem &&
               (p.pure_port_ver != sm.port_state_ver || p.pure_outer_now != now))) {
            pu_until = recompute_part_pure_until(ctx, sm, p, pu, now, t, kInfCycle);
          }
          if (pu_until > t + int64_t{1} && pu_until < kInfCycle) {
            const uint64_t pbit = uint64_t{1} << pu;
            ds.mask |= pbit;
            ds.since[pu] = t;
            ds.until[pu] = pu_until;
            if (pu_until < ds.min_until) {
              ds.min_until = pu_until;
            }
            ctx.clear_part_dirty(s_i32, static_cast<int32_t>(pu));
            if (p.min_tok == sm.min_tok && sm.min_tok < kInfCycle) {
              need_tok_rec = true;
            }
            deferred_any = true;
          }
        }
        if (need_tok_rec) {
          recompute_sm_tok_min(sm, ds.mask);
        }
        (void)deferred_any;
      }

      if (sm.dirty_part_lo != uint64_t{0} || !sm.wake_next_cycle_parts.empty()) {
        if (!run_sm_phase6a(ctx, sm, s_i32, t, err)) {
          if (t == now) {
            return false;
          }
          flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, t);
          sm.pending_err = err;
          sm.err_cycle = t;
          sm.next_cycle = kInfCycle;
          break;
        }
      }

      if (!sm.port.empty() && was_port_empty) {
        int64_t pw = std::max<int64_t>(t, static_cast<int64_t>(sm.port.retry_at));
        pw = std::max<int64_t>(pw, sm.port.next_q / kDispatchQ16Scale);
        schedule_port_wake(
            su, sm, now, pw, sm_port_cycles, port_due_now_words, port_wheel, port_wake_heap);
        if (t + min_l2_return_cycles < burst_limit) {
          burst_limit = t + min_l2_return_cycles;
        }
      }

      if (sm.any_retirable_flag) {
        sm.any_retirable_flag = false;
        flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, t + int64_t{1});
        sm.retire_cycle = std::min<int64_t>(sm.retire_cycle, t + int64_t{1});
        sm.next_cycle = t + int64_t{1};
        break;
      }

      if (!sm.memq_frozen_parts.empty()) {
        const int64_t mql = compute_memq_list_limit(sm, mem_prof, now);
        if (mql < burst_limit) {
          burst_limit = mql;
        }
      }

      const int64_t nxt = sm_next_local_cycle(sm, ctx.small_parts, t);
      if (nxt == kInfCycle || nxt >= burst_limit) {
        sm.next_cycle = nxt;
        break;
      }
      if (!sm.port.empty() &&
          (nxt > sm_port_cycles[su] ||
           sm.port.queued_sectors() + worst_case_sm_sectors > mem_prof.sm_queue_sectors)) {
        bool skip_ub = false;
        if (nxt < sm.earliest_phase1_cycle && nxt < ds.min_until &&
            sm.pending_barrier_releases.empty() && sm.unit_busy_mem_frozen_parts.empty() &&
            sm.ca_frozen_parts.empty()) {
          int64_t n_live = 0;
          const std::size_t np = sm.partitions.size();
          for (std::size_t q = 0; q < np; ++q) {
            if ((ds.mask & (uint64_t{1} << static_cast<uint32_t>(q))) != uint64_t{0}) {
              continue;
            }
            const PartitionState& qp = sm.partitions[q];
            if (qp.hot.empty() || (!qp.dirty && sm.part_wake_at[q] > nxt) ||
                (!qp.pure_has_mem && qp.pure_until > nxt)) {
              continue;
            }
            ++n_live;
          }
          const int64_t live_ub =
              (n_live == 0)
                  ? int64_t{0}
                  : (((n_live - int64_t{1}) * profile.issue_per_partition +
                      (profile.issue_per_partition + int64_t{1})) *
                     max_plan_op_sectors);
          if (sm.port.queued_sectors() + live_ub <= mem_prof.sm_queue_sectors) {
            skip_ub = true;
          }
        }
        if (!skip_ub) {
          if (ds.mask != uint64_t{0}) {
            if (!sm.pending_barrier_releases.empty()) {
              flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, nxt);
            } else if (nxt >= ds.min_until) {
              flush_sm_defer_due(ctx, sm, s_i32, nxt);
            }
          }
          if (nxt >= sm.earliest_phase1_cycle && sm.phase1_done_at != nxt) {
            run_sm_phase1(ctx, sm, s_i32, nxt, ds.mask);
            if (sm.retire_cycle <= nxt) {
              flush_sm_defer_mask(ctx, sm, s_i32, ds.mask, nxt);
              sm.next_cycle = nxt;
              break;
            }
          }
          const int64_t ub_sec = sm_upper_bound_cycle_sectors(
              sm, mem_prof, profile.issue_per_partition, max_tmpl_sectors,
              max_plan_op_sectors, now, nxt, ds.mask,
              mem_prof.sm_queue_sectors - sm.port.queued_sectors());
          if (sm.port.queued_sectors() + ub_sec > mem_prof.sm_queue_sectors) {
            sm.next_cycle = nxt;
            break;
          }
        }
      }
      sm.next_cycle = nxt;
      t = nxt;
    }
    return true;
  }

  if (sm.defer.mask != uint64_t{0}) {
    flush_sm_defer_mask_and_deliver(ctx, sm, s_i32, sm.defer.mask, now, true);
  }

  int64_t t = now;
  while (true) {
    if (t > now && t >= sm.earliest_phase1_cycle && sm.phase1_done_at != t) {
      run_sm_phase1(ctx, sm, s_i32, t);
      if (sm.retire_cycle <= t) {
        sm.next_cycle = t;
        break;
      }
    }
    if (can_ever_burst && ctx.small_parts && sm.pending_barrier_releases.empty() &&
        t < burst_limit - int64_t{1} && t < sm.next_heap_cycle - int64_t{1}) {
      const int64_t jumped_to = try_run_sm_pure_window(ctx, sm, s_i32, now, burst_limit, t);
      if (jumped_to > t) {
        if (jumped_to >= burst_limit) {
          sm.next_cycle = sm_next_local_cycle(sm, ctx.small_parts, jumped_to - int64_t{1});
          break;
        }
        if (!sm.port.empty() &&
            (jumped_to > sm_port_cycles[su] ||
             sm.port.queued_sectors() + worst_case_sm_sectors > mem_prof.sm_queue_sectors)) {
          if (jumped_to >= sm.earliest_phase1_cycle && sm.phase1_done_at != jumped_to) {
            run_sm_phase1(ctx, sm, s_i32, jumped_to);
            if (sm.retire_cycle <= jumped_to) {
              sm.next_cycle = jumped_to;
              break;
            }
          }
          const int64_t ub_sec = sm_upper_bound_cycle_sectors(
              sm, mem_prof, profile.issue_per_partition, max_tmpl_sectors,
              max_plan_op_sectors, now, jumped_to);
          if (sm.port.queued_sectors() + ub_sec > mem_prof.sm_queue_sectors) {
            sm.next_cycle = sm_next_local_cycle(sm, ctx.small_parts, jumped_to - int64_t{1});
            break;
          }
        }
        t = jumped_to;
        continue;
      }
    }
    sm.last_active_cycle = t;
    const bool was_port_empty = sm.port.empty();
    run_sm_phase5(ctx, sm, s_i32, t);
    if (!run_sm_phase6a(ctx, sm, s_i32, t, err)) {
      if (t == now) {
        return false;
      }
      sm.pending_err = err;
      sm.err_cycle = t;
      sm.next_cycle = kInfCycle;
      break;
    }

    if (!sm.port.empty() && was_port_empty) {
      int64_t pw = std::max<int64_t>(t, static_cast<int64_t>(sm.port.retry_at));
      pw = std::max<int64_t>(pw, sm.port.next_q / kDispatchQ16Scale);
      schedule_port_wake(
          su, sm, now, pw, sm_port_cycles, port_due_now_words, port_wheel, port_wake_heap);
      if (t + min_l2_return_cycles < burst_limit) {
        burst_limit = t + min_l2_return_cycles;
      }
    }

    if (sm.any_retirable_flag) {
      sm.any_retirable_flag = false;
      sm.retire_cycle = std::min<int64_t>(sm.retire_cycle, t + int64_t{1});
      sm.next_cycle = t + int64_t{1};
      break;
    }

    if (can_ever_burst && !sm.memq_frozen_parts.empty()) {
      const int64_t mql = compute_memq_list_limit(sm, mem_prof, now);
      if (mql < burst_limit) {
        burst_limit = mql;
      }
    }

    const int64_t nxt = sm_next_local_cycle(sm, ctx.small_parts, t);
    sm.next_cycle = nxt;
    if (!can_ever_burst || nxt == kInfCycle || nxt >= burst_limit) {
      break;
    }
    if (!sm.port.empty() &&
        (nxt > sm_port_cycles[su] ||
         sm.port.queued_sectors() + worst_case_sm_sectors > mem_prof.sm_queue_sectors)) {
      if (nxt >= sm.earliest_phase1_cycle && sm.phase1_done_at != nxt) {
        run_sm_phase1(ctx, sm, s_i32, nxt);
        if (sm.retire_cycle <= nxt) {
          sm.next_cycle = nxt;
          break;
        }
      }
      const int64_t ub_sec = sm_upper_bound_cycle_sectors(
          sm, mem_prof, profile.issue_per_partition, max_tmpl_sectors, max_plan_op_sectors, now, nxt);
      if (sm.port.queued_sectors() + ub_sec > mem_prof.sm_queue_sectors) {
        break;
      }
    }
    t = nxt;
  }
  return true;
}

}  // namespace

bool run_engine(const LoweredPlan& plan, EngineOutput& out, std::string& err) {
  const Profile& profile = plan.profile;
  const MemoryProfile& mem_prof = plan.memory;
  const std::size_t num_units = plan.units.size();
  const std::size_t num_templates = plan.templates.size();
  const std::size_t num_grids = plan.grids.size();

  memory::L2Config l2_cfg;
  l2_cfg.core_mhz = static_cast<uint64_t>(profile.core_mhz);
  l2_cfg.l2_mhz = static_cast<uint64_t>(mem_prof.l2_mhz);
  l2_cfg.partitions = static_cast<uint64_t>(mem_prof.l2_partitions);
  l2_cfg.sets = static_cast<uint64_t>(mem_prof.l2_sets);
  l2_cfg.ways = static_cast<uint64_t>(mem_prof.l2_ways);
  l2_cfg.mshrs = static_cast<uint64_t>(mem_prof.l2_mshrs);
  l2_cfg.merge_limit = static_cast<uint64_t>(mem_prof.l2_merge_limit);
  l2_cfg.lookup_queue = static_cast<uint64_t>(mem_prof.l2_lookup_queue);
  l2_cfg.hash = mem_prof.l2_hash;
  l2_cfg.dram_channels = static_cast<uint64_t>(mem_prof.dram_channels);
  l2_cfg.rop_cycles = static_cast<uint64_t>(mem_prof.rop_cycles);
  l2_cfg.dram_latency_q16 = static_cast<uint64_t>(mem_prof.dram_latency_q16);
  l2_cfg.dram_service_q16 = static_cast<uint64_t>(mem_prof.dram_service_q16);
  l2_cfg.writeback_entries = static_cast<uint64_t>(mem_prof.l2_writeback_entries);
  l2_cfg.dram_banks = static_cast<uint64_t>(mem_prof.dram_banks);
  l2_cfg.dram_row_bytes = static_cast<uint64_t>(mem_prof.dram_row_bytes);
  l2_cfg.dram_row_miss_q16 = static_cast<uint64_t>(mem_prof.dram_row_miss_q16);
  l2_cfg.dram_row_window = static_cast<uint64_t>(mem_prof.dram_row_window);
  memory::L2Cache l2(l2_cfg);

  out = EngineOutput{};
  out.emit_v3_output = (plan.version >= 5);
  out.grids.resize(num_grids);
  out.templates.resize(num_templates);
  for (std::size_t t = 0; t < num_templates; ++t) {
    out.templates[t].occupancy = plan.templates[t].occupancy.occupancy;
    out.templates[t].limit = plan.templates[t].occupancy.limit;
  }
  out.ctas_per_sm.assign(static_cast<std::size_t>(profile.sms), 0);

  bool has_l1_loads = false;
  std::vector<int64_t> max_tmpl_sectors(num_templates, 0);
  int64_t max_plan_op_sectors = 0;
  std::vector<std::vector<HotOp>> hot_ops_by_tmpl(num_templates);
  for (std::size_t t = 0; t < num_templates; ++t) {
    const TemplateSpec& tmpl = plan.templates[t];
    const std::vector<OpSpec>& ops = tmpl.ops;
    std::vector<HotOp>& hops = hot_ops_by_tmpl[t];
    hops.resize(ops.size());
    std::vector<int32_t> op_boundary(ops.size(), 0);
    std::vector<int32_t> loop_ends;
    const int32_t full_warps = static_cast<int32_t>(tmpl.threads / profile.warp_size);
    const int64_t tail_threads = tmpl.threads % profile.warp_size;
    for (const RoleSpec& role : tmpl.roles) {
      const bool use_mask = (role.token_slots <= 64);
      const std::size_t end_op = static_cast<std::size_t>(role.first_op + role.op_count);
      loop_ends.clear();
      for (std::size_t i = static_cast<std::size_t>(role.first_op); i < end_op; ++i) {
        while (!loop_ends.empty() && static_cast<int32_t>(i) >= loop_ends.back()) {
          loop_ends.pop_back();
        }
        op_boundary[i] =
            loop_ends.empty() ? static_cast<int32_t>(end_op) : loop_ends.back();
        const OpSpec& op = ops[i];
        HotOp& h = hops[i];
        h.kind = op.kind;
        h.tmpl_full_warps = full_warps;
        h.is_mem_op = (op.kind == OpKind::Load || op.kind == OpKind::Store ||
                       op.kind == OpKind::CpAsync)
                          ? uint8_t{1}
                          : uint8_t{0};
        h.is_smem_op = (op.kind == OpKind::SharedLoad || op.kind == OpKind::SharedStore ||
                        op.kind == OpKind::Atomic)
                           ? uint8_t{1}
                           : uint8_t{0};
        h.is_ca_load = (op.kind == OpKind::Load && op.d != 0) ? uint8_t{1} : uint8_t{0};
        if (h.is_ca_load != 0) {
          has_l1_loads = true;
        }
        h.is_exec = (op.kind == OpKind::Issue || op.kind == OpKind::Shuffle ||
                     h.is_smem_op != 0 || h.is_mem_op != 0)
                        ? uint8_t{1}
                        : uint8_t{0};
        h.a = static_cast<int32_t>(op.a);
        h.b = static_cast<int32_t>(op.b);
        h.c = static_cast<int32_t>(op.c);
        if (h.is_smem_op != 0 && op.smem.can_use_static_rounds) {
          int64_t rf = 0;
          int64_t rt = 0;
          std::string tmp_err;
          const int64_t fl = std::min<int64_t>(op.smem.lanes, int64_t{32});
          const int64_t tl = (tail_threads == 0) ? fl : std::min<int64_t>(op.smem.lanes, tail_threads);
          if (compute_smem_rounds_for_base(op.kind, op.smem, op.smem.static_base_sample, fl, rf,
                                           0, static_cast<int32_t>(t), static_cast<int32_t>(i),
                                           tmp_err) &&
              compute_smem_rounds_for_base(op.kind, op.smem, op.smem.static_base_sample, tl, rt,
                                           0, static_cast<int32_t>(t), static_cast<int32_t>(i),
                                           tmp_err)) {
            h.smem_fast = uint8_t{1};
            h.smem_rounds_full = static_cast<int32_t>(rf);
            h.smem_rounds_tail = static_cast<int32_t>(rt);
          }
        }
        if (op.kind == OpKind::Loop) {
          h.has_deps = uint8_t{0};
          if (op.b > 0) {
            h.loop_end = static_cast<int32_t>(i) + int32_t{1} + static_cast<int32_t>(op.b);
            loop_ends.push_back(h.loop_end);
          }
          if (use_mask) {
            uint64_t bmask = 0;
            for (int32_t slot : op.body_slots) {
              bmask |= (uint64_t{1} << static_cast<uint32_t>(slot));
            }
            h.deps_mask = bmask;
          }
        } else if (op.deps.empty()) {
          h.has_deps = uint8_t{0};
          h.deps_mask = uint64_t{0};
        } else if (use_mask) {
          h.has_deps = uint8_t{1};
          uint64_t dmask = 0;
          for (int32_t dep : op.deps) {
            dmask |= (uint64_t{1} << static_cast<uint32_t>(dep));
          }
          h.deps_mask = dmask;
        } else {
          h.has_deps = uint8_t{2};
          h.deps_mask = uint64_t{0};
        }
        h.pure_issue = (use_mask && (op.kind == OpKind::Issue || op.kind == OpKind::Shuffle) &&
                        plan.units[static_cast<std::size_t>(op.a)].scope == UnitScope::Partition &&
                        plan.units[static_cast<std::size_t>(op.a)].count == 1)
                           ? uint8_t{1}
                           : uint8_t{0};
        const int64_t sec_ub = compute_op_max_sectors(plan, op);
        h.max_sectors = static_cast<uint8_t>(sec_ub);
        if (sec_ub > max_tmpl_sectors[t]) {
          max_tmpl_sectors[t] = sec_ub;
        }
        if (sec_ub > max_plan_op_sectors) {
          max_plan_op_sectors = sec_ub;
        }
      }
      for (std::size_t idx_rev = end_op; idx_rev > static_cast<std::size_t>(role.first_op);
           --idx_rev) {
        const std::size_t i = idx_rev - std::size_t{1};
        HotOp& h = hops[i];
        if (h.kind == OpKind::Loop && h.b > 0) {
          const RangeLbResult b0 =
              compute_range_lb(ops, hops, plan.units, static_cast<int32_t>(i) + int32_t{1}, h.loop_end, false);
          const RangeLbResult b1 =
              compute_range_lb(ops, hops, plan.units, static_cast<int32_t>(i) + int32_t{1}, h.loop_end, true);
          h.loop_body_ext[0] = b0.hit_ext ? uint8_t{1} : uint8_t{0};
          h.loop_body_post[0] = b0.post_out ? uint8_t{1} : uint8_t{0};
          h.loop_body_cyc[0] = b0.cyc;
          h.loop_body_ext[1] = b1.hit_ext ? uint8_t{1} : uint8_t{0};
          h.loop_body_post[1] = b1.post_out ? uint8_t{1} : uint8_t{0};
          h.loop_body_cyc[1] = b1.cyc;
          const RangeLbResult a0 =
              compute_range_lb(ops, hops, plan.units, h.loop_end, op_boundary[i], false);
          const RangeLbResult a1 =
              compute_range_lb(ops, hops, plan.units, h.loop_end, op_boundary[i], true);
          h.loop_after_ext[0] = a0.hit_ext ? uint8_t{1} : uint8_t{0};
          h.loop_after_post[0] = a0.post_out ? uint8_t{1} : uint8_t{0};
          h.loop_after_cyc[0] = a0.cyc;
          h.loop_after_ext[1] = a1.hit_ext ? uint8_t{1} : uint8_t{0};
          h.loop_after_post[1] = a1.post_out ? uint8_t{1} : uint8_t{0};
          h.loop_after_cyc[1] = a1.cyc;
          const ZcUbResult zb =
              compute_range_zc_ub(ops, hops, static_cast<int32_t>(i) + int32_t{1}, h.loop_end);
          h.loop_zc_body_sec = zb.max_sec;
          h.loop_zc_body_reach = zb.reach_end ? uint8_t{1} : uint8_t{0};
          const ZcUbResult za = compute_range_zc_ub(ops, hops, h.loop_end, op_boundary[i]);
          h.loop_zc_after_sec = za.max_sec;
          h.loop_zc_after_reach = za.reach_end ? uint8_t{1} : uint8_t{0};
        }
        const ZcUbResult zcur =
            compute_range_zc_ub(ops, hops, static_cast<int32_t>(i), op_boundary[i]);
        h.zc_exec_sec = zcur.max_sec;
        h.zc_reach_end = zcur.reach_end ? uint8_t{1} : uint8_t{0};
        if (h.pure_issue != 0 && h.has_deps <= uint8_t{1}) {
          const RangeLbResult af = compute_range_lb(
              ops, hops, plan.units, static_cast<int32_t>(i) + int32_t{1}, op_boundary[i], true);
          h.lb_hit_ext = af.hit_ext ? uint8_t{1} : uint8_t{0};
          h.lb_end_post = af.post_out ? uint8_t{1} : uint8_t{0};
          h.lb_after_fin = af.cyc;
          h.is_terminal_pure = (af.hit_ext && af.cyc == 0) ? uint8_t{1} : uint8_t{0};
        } else if (use_mask && h.kind == OpKind::Wait && h.has_deps <= uint8_t{1}) {
          const RangeLbResult aw = compute_range_lb(
              ops, hops, plan.units, static_cast<int32_t>(i) + int32_t{1}, op_boundary[i], false);
          h.lb_hit_ext = aw.hit_ext ? uint8_t{1} : uint8_t{0};
          h.lb_end_post = aw.post_out ? uint8_t{1} : uint8_t{0};
          h.lb_after_fin = aw.cyc;
        }
      }
    }
  }
  bool has_sm_scoped_units = false;
  for (const UnitSpec& u : plan.units) {
    if (u.scope == UnitScope::Sm) {
      has_sm_scoped_units = true;
      break;
    }
  }
  const int64_t min_l2_return_cycles = mem_prof.rop_cycles + mem_prof.return_cycles + int64_t{1};
  const int64_t worst_case_sm_sectors = ((profile.partitions - int64_t{1}) * profile.issue_per_partition +
      (profile.issue_per_partition + int64_t{1})) * max_plan_op_sectors;

  std::vector<int64_t> remaining_ctas_by_tmpl(num_templates, 0);
  int64_t total_remaining_ctas = 0;
  for (std::size_t g = 0; g < num_grids; ++g) {
    const std::size_t tidx = static_cast<std::size_t>(plan.grids[g].template_idx);
    remaining_ctas_by_tmpl[tidx] += plan.grids[g].ctas;
    total_remaining_ctas += plan.grids[g].ctas;
  }
  uint64_t remaining_tmpl_version = 1;

  std::vector<GridRuntime> grids(num_grids);
  std::unordered_map<int64_t, int32_t> stream_last;
  for (std::size_t g = 0; g < num_grids; ++g) {
    const GridSpec& spec = plan.grids[g];
    std::vector<int32_t> preds = spec.after;
    auto [it, inserted] = stream_last.emplace(spec.stream, static_cast<int32_t>(g));
    if (!inserted) {
      const int32_t s_prev = it->second;
      it->second = static_cast<int32_t>(g);
      if (std::find(preds.begin(), preds.end(), s_prev) == preds.end()) {
        preds.push_back(s_prev);
      }
    }
    grids[g].remaining_deps = static_cast<int64_t>(preds.size());
    for (int32_t p : preds) {
      grids[static_cast<std::size_t>(p)].dependents.push_back(static_cast<int32_t>(g));
    }
  }

  const bool small_parts = (profile.partitions <= 64);
  const std::size_t num_part_words =
      small_parts ? std::size_t{0} : ((static_cast<std::size_t>(profile.partitions) + 63u) >> 6);
  std::vector<SmState> sms(static_cast<std::size_t>(profile.sms));
  for (SmState& sm : sms) {
    sm.part_regs_used.assign(static_cast<std::size_t>(profile.partitions), 0);
    sm.pending_part_regs_return.assign(static_cast<std::size_t>(profile.partitions), 0);
    sm.part_wake_at.assign(static_cast<std::size_t>(profile.partitions), kInfCycle);
    sm.panel_heap.reserve(std::size_t{32});
    sm.partitions.resize(static_cast<std::size_t>(profile.partitions));
    if (!small_parts) {
      sm.dirty_part_extra.assign(num_part_words, uint64_t{0});
    }
    const std::size_t num_resources = plan.resources.size();
    std::size_t total_insts = 0;
    sm.sm_unit_off.assign(num_resources, 0);
    sm.part_unit_off.assign(static_cast<std::size_t>(profile.partitions) * num_resources, 0);
    for (std::size_t r = 0; r < num_resources; ++r) {
      const ResourceSpec& res = plan.resources[r];
      const std::size_t cnt = static_cast<std::size_t>(res.count);
      if (res.scope == UnitScope::Sm) {
        sm.sm_unit_off[r] = total_insts;
        total_insts += cnt;
      } else {
        for (int64_t p = 0; p < profile.partitions; ++p) {
          sm.part_unit_off[static_cast<std::size_t>(p) * num_resources + r] = total_insts;
          total_insts += cnt;
        }
      }
    }
    sm.unit_pool.assign(total_insts, 0);
    for (int64_t p = 0; p < profile.partitions; ++p) {
      PartitionState& part = sm.partitions[static_cast<std::size_t>(p)];
      part.toks.reserve(std::size_t{16});
      part.unit_refs.resize(num_units);
      for (std::size_t u = 0; u < num_units; ++u) {
        const UnitSpec& unit = plan.units[u];
        const std::size_t rid = static_cast<std::size_t>(unit.resource_id);
        const std::size_t off =
            (unit.scope == UnitScope::Sm)
                ? sm.sm_unit_off[rid]
                : sm.part_unit_off[static_cast<std::size_t>(p) * num_resources + rid];
        int64_t* base = sm.unit_pool.data() + off;
        part.unit_refs[u].insts = base;
        part.unit_refs[u].inst_count = static_cast<int32_t>(unit.count);
        part.unit_refs[u].single_free = (unit.count == 1) ? base : nullptr;
        part.unit_refs[u].interval = static_cast<int32_t>(unit.interval);
        part.unit_refs[u].latency = unit.latency;
      }
    }
    sm.port.init(mem_prof.sm_queue_sectors);
    if (has_l1_loads && plan.l1.smem_total_bytes > 0) {
      sm.l1.init(plan.l1);
    }
  }

  const std::size_t sm_words_count = (static_cast<std::size_t>(profile.sms) + 63u) >> 6;
  std::vector<uint64_t> due_now_words(sm_words_count, uint64_t{0});
  std::vector<uint64_t> due_next_words(sm_words_count, uint64_t{0});
  std::vector<uint64_t> port_due_now_words(sm_words_count, uint64_t{0});
  std::vector<int64_t> sm_port_cycles(static_cast<std::size_t>(profile.sms), kInfCycle);

  SmTimingWheel sm_wheel;
  sm_wheel.init(sm_words_count);
  SmTimingWheel port_wheel;
  port_wheel.init(sm_words_count);
  std::priority_queue<SmWakeEvent, std::vector<SmWakeEvent>, std::greater<SmWakeEvent>>
      sm_wake_heap;
  std::priority_queue<SmWakeEvent, std::vector<SmWakeEvent>, std::greater<SmWakeEvent>>
      port_wake_heap;
  std::priority_queue<GridDispatchEvent,
                      std::vector<GridDispatchEvent>,
                      std::greater<GridDispatchEvent>>
      grid_dispatch_heap;

  std::vector<int32_t> ready_to_launch;
  for (std::size_t g = 0; g < num_grids; ++g) {
    if (grids[g].remaining_deps == 0) {
      ready_to_launch.push_back(static_cast<int32_t>(g));
    }
  }
  std::vector<int32_t> active_dispatch_grids;
  std::vector<std::vector<int32_t>> free_waiter_vecs;
  std::vector<PendingMemOp> mem_op_pool;
  std::vector<uint32_t> free_mem_op_ids;
  mem_op_pool.reserve(std::size_t{256});

  std::vector<int32_t> remaining_dispatch_grids;
  std::vector<int64_t> candidate_part_regs(static_cast<std::size_t>(profile.partitions), 0);
  std::vector<int32_t> candidate_warp_parts;
  std::vector<int64_t> chosen_part_regs(static_cast<std::size_t>(profile.partitions), 0);
  std::vector<int32_t> chosen_warp_parts;
  std::vector<uint8_t> checked_tmpl(num_templates, 0);

  EngineContext ctx{
      plan,
      out,
      sms,
      free_waiter_vecs,
      mem_op_pool,
      free_mem_op_ids,
      small_parts,
      has_sm_scoped_units,
      has_l1_loads,
      {},
      {},
      {},
  };

  const int64_t earliest_launch = plan.graph_launch ? profile.graph_launch_cycles : int64_t{0};

  int64_t last_sm = profile.sms - 1;
  int64_t next_dispatch_q = 0;
  constexpr int64_t kDispatchQ16Scale = int64_t{65536};
  int64_t device_resident_ctas = 0;
  std::size_t completed_grids = 0;
  int64_t now = 0;

  while (true) {
    const uint32_t cur_slot = static_cast<uint32_t>(now) & 63u;
    if ((sm_wheel.occupied_mask & (uint64_t{1} << cur_slot)) != uint64_t{0}) {
      uint64_t* const wptr = sm_wheel.slots.data() + static_cast<std::size_t>(cur_slot) * sm_words_count;
      for (std::size_t wi = 0; wi < sm_words_count; ++wi) {
        due_now_words[wi] |= wptr[wi];
        wptr[wi] = uint64_t{0};
      }
      sm_wheel.occupied_mask &= ~(uint64_t{1} << cur_slot);
    }
    while (!sm_wake_heap.empty() && sm_wake_heap.top().cycle <= now) {
      const SmWakeEvent ev = sm_wake_heap.top();
      sm_wake_heap.pop();
      const std::size_t su = static_cast<std::size_t>(ev.sm_idx);
      if (sms[su].sched_gen == ev.sched_gen) {
        bitmask_set(due_now_words, su);
      }
    }

    // Phase 1: Per-SM completions & partition wakeups for SMs at `now`.
    bool any_retire_at_now = false;
    for (std::size_t wi = 0; wi < due_now_words.size(); ++wi) {
      uint64_t m = due_now_words[wi];
      while (m != uint64_t{0}) {
        const uint32_t bit = ctz64(m);
        m &= (m - uint64_t{1});
        const std::size_t su = (wi << 6) + static_cast<std::size_t>(bit);
        SmState& sm = sms[su];
        if (sm.defer.mask != uint64_t{0}) {
          const int32_t su_i32 = static_cast<int32_t>(su);
          if (!sm.pending_barrier_releases.empty() ||
              sm.retire_cycle <= now || sm.err_cycle <= now) {
            flush_sm_defer_mask(ctx, sm, su_i32, sm.defer.mask, now);
          } else if (now >= sm.defer.min_until) {
            flush_sm_defer_due(ctx, sm, su_i32, now);
          }
        }
        if (sm.next_cycle == now && sm.phase1_done_at != now) {
          if (now >= sm.earliest_phase1_cycle) {
            run_sm_phase1(ctx, sm, static_cast<int32_t>(su), now, sm.defer.mask);
          } else {
            sm.phase1_done_at = now;
          }
        }
        if (sm.retire_cycle == now) {
          any_retire_at_now = true;
        }
      }
    }

    // Phase 2: Retirement.
    bool any_cta_retired = false;
    if (any_retire_at_now) {
      for (std::size_t wi = 0; wi < due_now_words.size(); ++wi) {
        uint64_t m = due_now_words[wi];
        while (m != uint64_t{0}) {
          const uint32_t bit = ctz64(m);
          m &= (m - uint64_t{1});
          const std::size_t su = (wi << 6) + static_cast<std::size_t>(bit);
          SmState& sm = sms[su];
          if (sm.retire_cycle != now) {
            continue;
          }
          sm.retire_cycle = kInfCycle;
          std::size_t write_idx = 0;
          for (std::size_t read_idx = 0; read_idx < sm.resident_ctas.size(); ++read_idx) {
            auto& cta_ptr = sm.resident_ctas[read_idx];
            if (cta_ready_to_retire(*cta_ptr)) {
              any_cta_retired = true;
              --device_resident_ctas;
              const TemplateSpec& tmpl =
                  plan.templates[static_cast<std::size_t>(cta_ptr->template_idx)];
              sm.pending_blocks_return += 1;
              sm.pending_warps_return += tmpl.occupancy.warps_per_cta;
              sm.pending_smem_return += tmpl.occupancy.smem_per_cta;
              for (const WarpState& w : cta_ptr->warps) {
                sm.pending_part_regs_return[static_cast<std::size_t>(w.partition)] +=
                    tmpl.occupancy.reg_per_warp;
              }

              GridRuntime& gr = grids[static_cast<std::size_t>(cta_ptr->grid_idx)];
              ++gr.ctas_retired;
              if (gr.ctas_retired ==
                  plan.grids[static_cast<std::size_t>(cta_ptr->grid_idx)].ctas) {
                gr.completed = true;
                gr.end_cycle = now;
                ++completed_grids;
                for (int32_t dep_g : gr.dependents) {
                  GridRuntime& dep_gr = grids[static_cast<std::size_t>(dep_g)];
                  --dep_gr.remaining_deps;
                  if (dep_gr.remaining_deps == 0) {
                    ready_to_launch.push_back(dep_g);
                  }
                }
              }
            } else {
              if (write_idx != read_idx) {
                sm.resident_ctas[write_idx] = std::move(sm.resident_ctas[read_idx]);
              }
              ++write_idx;
            }
          }
          sm.resident_ctas.resize(write_idx);
        }
      }
    }

    if (completed_grids == num_grids) {
      out.cycles = now;
      break;
    }

    // Phase 3: Grid launch.
    if (now >= earliest_launch && !ready_to_launch.empty()) {
      std::sort(ready_to_launch.begin(), ready_to_launch.end());
      for (int32_t g : ready_to_launch) {
        GridRuntime& gr = grids[static_cast<std::size_t>(g)];
        if (!gr.launchable) {
          gr.launchable = true;
          const int64_t dispatch_ready = now + profile.grid_launch_cycles;
          grid_dispatch_heap.push(GridDispatchEvent{dispatch_ready, g});
        }
      }
      ready_to_launch.clear();
    }

    // Phase 4: CTA dispatch.
    bool added_dispatch_grid = false;
    while (!grid_dispatch_heap.empty() && grid_dispatch_heap.top().cycle <= now) {
      active_dispatch_grids.push_back(grid_dispatch_heap.top().grid_idx);
      grid_dispatch_heap.pop();
      added_dispatch_grid = true;
    }
    if (added_dispatch_grid) {
      std::sort(active_dispatch_grids.begin(), active_dispatch_grids.end());
    }

    const int64_t cycle_start_q = now * kDispatchQ16Scale;
    const int64_t cycle_end_q = (now + int64_t{1}) * kDispatchQ16Scale;
    remaining_dispatch_grids.clear();
    for (std::size_t idx = 0; idx < active_dispatch_grids.size(); ++idx) {
      const int32_t g = active_dispatch_grids[idx];
      const GridSpec& gspec = plan.grids[static_cast<std::size_t>(g)];
      GridRuntime& gr = grids[static_cast<std::size_t>(g)];
      const std::size_t tidx = static_cast<std::size_t>(gspec.template_idx);
      const TemplateSpec& tmpl = plan.templates[tidx];

      while (next_dispatch_q < cycle_end_q && gr.ctas_dispatched < gspec.ctas) {
        int64_t chosen_sm = -1;
        for (int64_t offset = 1; offset <= profile.sms; ++offset) {
          const int64_t sm_idx = (last_sm + offset) % profile.sms;
          if (try_place_warps(profile,
                              sms[static_cast<std::size_t>(sm_idx)],
                              tmpl,
                              candidate_part_regs,
                              candidate_warp_parts)) {
            chosen_sm = sm_idx;
            chosen_part_regs.swap(candidate_part_regs);
            chosen_warp_parts.swap(candidate_warp_parts);
            break;
          }
        }
        if (chosen_sm < 0) {
          break;
        }

        const int32_t chosen_sm_i32 = static_cast<int32_t>(chosen_sm);
        const std::size_t chosen_su = static_cast<std::size_t>(chosen_sm);
        SmState& sm = sms[chosen_su];
        if (sm.defer.mask != uint64_t{0}) {
          flush_sm_defer_mask_and_deliver(ctx, sm, chosen_sm_i32, sm.defer.mask, now, true);
        }
        sm.blocks_used += 1;
        sm.warps_used += tmpl.occupancy.warps_per_cta;
        sm.smem_used += tmpl.occupancy.smem_per_cta;
        sm.part_regs_used.swap(chosen_part_regs);
        sm.checked_tmpl_version = 0;
        if (has_l1_loads && sm.l1.enabled()) {
          if (sm.l1.shrink_to_active_ways(sm.smem_used) && !sm.ca_frozen_parts.empty()) {
            check_ca_l1_wakes(ctx, sm, chosen_sm_i32, -1, now);
          }
        }

        const uint64_t seq = sm.next_admission_seq++;
        const int64_t eligible_at = now + profile.cta_launch_cycles;
        auto cta = make_cta(profile,
                            tmpl,
                            hot_ops_by_tmpl[tidx].data(),
                            chosen_sm_i32,
                            g,
                            gspec.template_idx,
                            gr.ctas_dispatched,
                            seq,
                            eligible_at,
                            chosen_warp_parts);

        if (small_parts) {
          uint64_t pm = cta->used_part_mask;
          while (pm != uint64_t{0}) {
            const uint32_t p = ctz64(pm);
            pm &= (pm - uint64_t{1});
            if (!sm.partitions[p].hot.empty()) {
              ctx.thaw_partition_only(chosen_sm_i32, static_cast<int32_t>(p), now);
            }
          }
        } else {
          for (uint32_t p : cta->used_parts_large) {
            if (!sm.partitions[p].hot.empty()) {
              ctx.thaw_partition_only(chosen_sm_i32, static_cast<int32_t>(p), now);
            }
          }
        }

        CtaState* cta_raw = cta.get();
        const bool launch_delayed = (profile.cta_launch_cycles > 0);
        for (WarpState& w : cta_raw->warps) {
          PartitionState& part = sm.partitions[static_cast<std::size_t>(w.partition)];
          if (part.use_sleep_mask && part.hot.size() == std::size_t{64}) {
            ctx.disable_sleep_mask(part, now);
          }
          w.part_slot = static_cast<uint32_t>(part.hot.size());
          if (part.hot.empty()) {
            part.uniform_template_idx = gspec.template_idx;
          } else if (part.uniform_template_idx != gspec.template_idx) {
            part.uniform_template_idx = -2;
          }
          WarpHot wh;
          wh.block_until = eligible_at;
          wh.cta = cta_raw;
          wh.warp = &w;
          wh.cached_unit_ptr = nullptr;
          wh.cached_interval = 0;
          wh.cached_latency = 0;
          wh.cached_c = -1;
          wh.group_rem = 0;
          wh.template_idx = gspec.template_idx;
          wh.fast_state = launch_delayed ? WarpFastState::Launch : WarpFastState::Eval;
          wh.at_exec = 0;
          wh.last_skippable =
              launch_delayed ? SkippableState::Launch : SkippableState::None;
          wh.finished = 0;
          wh.is_mem_op = 0;
          wh.deps_pending = 0;
          wh.sleeping = 0;
          part.hot.push_back(wh);
          if (part.use_sleep_mask) {
            part.active_mask |= (uint64_t{1} << w.part_slot);
          }
        }
        if (small_parts) {
          uint64_t pm = cta->used_part_mask;
          while (pm != uint64_t{0}) {
            const uint32_t p = ctz64(pm);
            pm &= (pm - uint64_t{1});
            sm.partitions[p].pure_until = -1;
            ctx.set_part_dirty(chosen_sm_i32, static_cast<int32_t>(p));
          }
        } else {
          for (uint32_t p : cta->used_parts_large) {
            sm.partitions[p].pure_until = -1;
            ctx.set_part_dirty(chosen_sm_i32, static_cast<int32_t>(p));
          }
        }

        sm.resident_ctas.push_back(std::move(cta));
        if (sm.next_cycle > now) {
          sm.next_cycle = now;
          ++sm.sched_gen;
        }
        bitmask_set(due_now_words, chosen_su);

        last_sm = chosen_sm;
        next_dispatch_q = std::max<int64_t>(next_dispatch_q, cycle_start_q) + profile.cta_dispatch_q16;
        ++out.ctas_per_sm[chosen_su];
        ++device_resident_ctas;
        if (gr.start_cycle < 0) {
          gr.start_cycle = now;
        }
        ++gr.ctas_dispatched;
        --remaining_ctas_by_tmpl[tidx];
        --total_remaining_ctas;
        if (remaining_ctas_by_tmpl[tidx] == 0) {
          ++remaining_tmpl_version;
        }
      }

      if (gr.ctas_dispatched < gspec.ctas) {
        remaining_dispatch_grids.push_back(g);
      }
    }
    active_dispatch_grids.swap(remaining_dispatch_grids);
    if (device_resident_ctas > out.peak_resident_ctas) {
      out.peak_resident_ctas = device_resident_ctas;
    }

    int64_t dispatch_wake_cycle = kInfCycle;
    if (next_dispatch_q >= cycle_end_q && !active_dispatch_grids.empty()) {
      checked_tmpl.assign(num_templates, 0);
      for (int32_t g : active_dispatch_grids) {
        const int32_t tidx = plan.grids[static_cast<std::size_t>(g)].template_idx;
        if (checked_tmpl[static_cast<std::size_t>(tidx)] != 0) {
          continue;
        }
        checked_tmpl[static_cast<std::size_t>(tidx)] = 1;
        const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(tidx)];
        for (int64_t s = 0; s < profile.sms; ++s) {
          if (try_place_warps(profile,
                              sms[static_cast<std::size_t>(s)],
                              tmpl,
                              candidate_part_regs,
                              candidate_warp_parts)) {
            dispatch_wake_cycle = next_dispatch_q / kDispatchQ16Scale;
            break;
          }
        }
        if (dispatch_wake_cycle != kInfCycle) {
          break;
        }
      }
    }

    // Phase 5 & Phase 6a: Per-SM barrier release and partition issue (with SM-local burst).
    std::fill(due_next_words.begin(), due_next_words.end(), uint64_t{0});
    for (std::size_t wi = 0; wi < due_now_words.size(); ++wi) {
      uint64_t m = due_now_words[wi];
      due_now_words[wi] = uint64_t{0};
      while (m != uint64_t{0}) {
        const uint32_t s_bit = ctz64(m);
        m &= (m - uint64_t{1});
        const std::size_t su = (wi << 6) + static_cast<std::size_t>(s_bit);
        SmState& sm = sms[su];

        if (sm.err_cycle == now) {
          err = sm.pending_err;
          return false;
        }
        if (sm.resident_ctas.empty()) {
          sm.next_cycle = kInfCycle;
          continue;
        }
        if (sm.next_cycle != now) {
          schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
          continue;
        }

        const bool sm_accepts = sm_can_accept_any_cta(profile,
                                                      sm,
                                                      plan,
                                                      remaining_ctas_by_tmpl,
                                                      total_remaining_ctas,
                                                      remaining_tmpl_version,
                                                      candidate_part_regs,
                                                      candidate_warp_parts);
        if (!run_sm_burst(ctx,
                          sm,
                          su,
                          now,
                          min_l2_return_cycles,
                          worst_case_sm_sectors,
                          max_tmpl_sectors,
                          max_plan_op_sectors,
                          sm_accepts,
                          sm_port_cycles,
                          port_due_now_words,
                          port_wheel,
                          port_wake_heap,
                          err)) {
          return false;
        }

        schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
      }
    }

    // End of phase 6: active SM request ports submit in ascending SM index order.
    if ((port_wheel.occupied_mask & (uint64_t{1} << cur_slot)) != uint64_t{0}) {
      uint64_t* const pwptr =
          port_wheel.slots.data() + static_cast<std::size_t>(cur_slot) * sm_words_count;
      for (std::size_t wi = 0; wi < sm_words_count; ++wi) {
        port_due_now_words[wi] |= pwptr[wi];
        pwptr[wi] = uint64_t{0};
      }
      port_wheel.occupied_mask &= ~(uint64_t{1} << cur_slot);
    }
    while (!port_wake_heap.empty() && port_wake_heap.top().cycle <= now) {
      const SmWakeEvent ev = port_wake_heap.top();
      port_wake_heap.pop();
      const std::size_t su = static_cast<std::size_t>(ev.sm_idx);
      if (sms[su].port_sched_gen == ev.sched_gen) {
        bitmask_set(port_due_now_words, su);
      }
    }
    bool any_port_accepted = false;
    const uint64_t now_u = static_cast<uint64_t>(now);
    for (std::size_t wi = 0; wi < port_due_now_words.size(); ++wi) {
      uint64_t pmask = port_due_now_words[wi];
      port_due_now_words[wi] = uint64_t{0};
      while (pmask != uint64_t{0}) {
        const uint32_t s_bit = ctz64(pmask);
        pmask &= (pmask - uint64_t{1});
        const std::size_t su = (wi << 6) + static_cast<std::size_t>(s_bit);
        if (sm_port_cycles[su] > now) {
          continue;
        }
        SmState& sm = sms[su];
        SmRequestPort& port = sm.port;
        bool sm_accepted = false;

        while (!port.empty() && port.front().push_cycle <= now && now_u >= port.retry_at &&
               port.next_q < cycle_end_q) {
          const PortSector& front = port.front();
          const memory::Answer ans =
              l2.access(now_u, front.addr, front.is_write, front.write_mask);
          if (ans.outcome == memory::Outcome::Retry) {
            ++out.memory.retries;
            port.retry_at = ans.ready;
            break;
          }

          sm_accepted = true;
          any_port_accepted = true;
          const int64_t line_extra = front.new_line ? mem_prof.sm_line_q16 : int64_t{0};
          port.next_q = std::max<int64_t>(port.next_q, cycle_start_q) +
                        mem_prof.sm_sector_q16 + line_extra;
          if (front.is_write) {
            ++out.memory.store_sectors;
          } else {
            ++out.memory.load_sectors;
          }
          switch (ans.outcome) {
            case memory::Outcome::Hit:
              ++out.memory.l2_hits;
              break;
            case memory::Outcome::Merge:
              ++out.memory.l2_merges;
              break;
            case memory::Outcome::Miss:
              ++out.memory.l2_misses;
              break;
            case memory::Outcome::Retry:
              break;
          }

          const int64_t ret_cycle = static_cast<int64_t>(ans.ready) + mem_prof.return_cycles;
          if (front.is_ca_load) {
            const uint32_t mop_id = front.mem_op_id;
            const uint64_t sec_addr = front.addr;
            const uint64_t fill_id = front.l1_fill_id;
            PendingMemOp& mop = mem_op_pool[static_cast<std::size_t>(mop_id)];
            if (ret_cycle > mop.max_ret) {
              mop.max_ret = ret_cycle;
            }
            --mop.pending_resolutions;
            if (mop.pending_resolutions == 0) {
              const int32_t mpart_idx = mop.part_idx;
              const int64_t ev_cycle = mop.max_ret;
              push_part_token(sm,
                              sm.partitions[static_cast<std::size_t>(mpart_idx)],
                              mpart_idx,
                              TokenEvent{ev_cycle, mop.cta, mop.warp_idx, mop.slot, mop.gen});
              if (ev_cycle < sm.next_cycle) {
                sm.next_cycle = ev_cycle;
                schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
              }
              free_mem_op_ids.push_back(mop_id);
            }
            if (fill_id != uint64_t{0}) {
              sm.l1.resolve_fill(
                  sec_addr, fill_id, ret_cycle, sm.smem_used, ctx.scratch_waiters);
              for (const L1Waiter& wtr : ctx.scratch_waiters) {
                PendingMemOp& wmop = mem_op_pool[static_cast<std::size_t>(wtr.mop_id)];
                const int64_t wret = std::max<int64_t>(wtr.hit_floor, ret_cycle);
                if (wret > wmop.max_ret) {
                  wmop.max_ret = wret;
                }
                --wmop.pending_resolutions;
                if (wmop.pending_resolutions == 0) {
                  const int32_t wpart_idx = wmop.part_idx;
                  const int64_t ev_cycle = wmop.max_ret;
                  push_part_token(sm,
                                  sm.partitions[static_cast<std::size_t>(wpart_idx)],
                                  wpart_idx,
                                  TokenEvent{ev_cycle, wmop.cta, wmop.warp_idx, wmop.slot, wmop.gen});
                  if (ev_cycle < sm.next_cycle) {
                    sm.next_cycle = ev_cycle;
                    schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
                  }
                  free_mem_op_ids.push_back(wtr.mop_id);
                }
              }
            }
          } else {
            if (ret_cycle > sm.cur_mop_max_ret) {
              sm.cur_mop_max_ret = ret_cycle;
            }
            if (front.is_last) {
              const PendingMemOp& mop = mem_op_pool[static_cast<std::size_t>(front.mem_op_id)];
              const int64_t ev_cycle = sm.cur_mop_max_ret;
              sm.cur_mop_max_ret = 0;
              if (mop.is_cp_async) {
                push_sm_panel(sm,
                              PanelEvent{ev_cycle,
                                         PanelEventKind::CopyComplete,
                                         mop.cta,
                                         mop.panel_slot,
                                         mop.gen});
              } else {
                const int32_t mpart_idx = mop.part_idx;
                push_part_token(sm,
                                sm.partitions[static_cast<std::size_t>(mpart_idx)],
                                mpart_idx,
                                TokenEvent{ev_cycle, mop.cta, mop.warp_idx, mop.slot, mop.gen});
              }
              if (ev_cycle < sm.next_cycle) {
                sm.next_cycle = ev_cycle;
                schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
              }
              free_mem_op_ids.push_back(front.mem_op_id);
            }
          }

          port.pop_front();
        }
        if (sm_accepted) {
          ++sm.port_state_ver;
        }

        if (port.empty()) {
          sm_port_cycles[su] = kInfCycle;
          ++sm.port_sched_gen;
        } else {
          int64_t pw = std::max<int64_t>(now + int64_t{1}, port.front().push_cycle);
          pw = std::max<int64_t>(pw, static_cast<int64_t>(port.retry_at));
          pw = std::max<int64_t>(pw, port.next_q / kDispatchQ16Scale);
          schedule_port_wake(
              su, sm, now, pw, sm_port_cycles, port_due_now_words, port_wheel, port_wake_heap);
        }
        if (sm_accepted && !sm.memq_frozen_parts.empty()) {
          const int32_t sm_i32 = static_cast<int32_t>(su);
          const int64_t q_after = port.queued_sectors();
          const int64_t q_cap = mem_prof.sm_queue_sectors;
          const int64_t wake_c =
              std::max<int64_t>(now + int64_t{1}, sm.last_active_cycle + int64_t{1});
          bool woke_any_memq = false;
          std::size_t mq_wr = 0;
          for (std::size_t mi = 0; mi < sm.memq_frozen_parts.size(); ++mi) {
            const uint32_t pu = sm.memq_frozen_parts[mi];
            PartitionState& mp = sm.partitions[pu];
            if (!mp.frozen || !mp.frozen_has_memq) {
              mp.in_memq_list = false;
              continue;
            }
            if (q_after + mp.frozen_memq_min_sec <= q_cap) {
              mp.in_memq_list = false;
              ctx.wake_partition(sm_i32, static_cast<int32_t>(pu), wake_c);
              woke_any_memq = true;
            } else {
              sm.memq_frozen_parts[mq_wr++] = pu;
            }
          }
          sm.memq_frozen_parts.resize(mq_wr);
          if (woke_any_memq && wake_c < sm.next_cycle) {
            sm.next_cycle = wake_c;
            schedule_sm_wake(su, sm, now, due_next_words, sm_wheel, sm_wake_heap);
          }
        }
      }
    }

    // End of cycle: return retiring CTAs' resources to SM ledgers.
    if (any_cta_retired) {
      for (SmState& sm : sms) {
        if (sm.pending_blocks_return > 0) {
          sm.blocks_used -= sm.pending_blocks_return;
          sm.warps_used -= sm.pending_warps_return;
          sm.smem_used -= sm.pending_smem_return;
          sm.pending_blocks_return = 0;
          sm.pending_warps_return = 0;
          sm.pending_smem_return = 0;
          sm.checked_tmpl_version = 0;
          for (int64_t p = 0; p < profile.partitions; ++p) {
            sm.part_regs_used[static_cast<std::size_t>(p)] -=
                sm.pending_part_regs_return[static_cast<std::size_t>(p)];
            sm.pending_part_regs_return[static_cast<std::size_t>(p)] = 0;
          }
        }
      }
    }

    bool any_due_next = false;
    for (uint64_t w : due_next_words) {
      if (w != uint64_t{0}) {
        any_due_next = true;
        break;
      }
    }

    const bool force_next_cycle = any_cta_retired || any_port_accepted || any_due_next;
    int64_t next_event = force_next_cycle ? (now + int64_t{1}) : kInfCycle;
    if (!force_next_cycle) {
      if (now < earliest_launch && !ready_to_launch.empty() && earliest_launch < next_event) {
        next_event = earliest_launch;
      }
      if (dispatch_wake_cycle < next_event) {
        next_event = dispatch_wake_cycle;
      }
      if (!grid_dispatch_heap.empty() && grid_dispatch_heap.top().cycle < next_event) {
        next_event = grid_dispatch_heap.top().cycle;
      }
      const int64_t wheel_next = sm_wheel.next_after(now);
      if (wheel_next < next_event) {
        next_event = wheel_next;
      }
      while (!sm_wake_heap.empty()) {
        const SmWakeEvent& top = sm_wake_heap.top();
        if (sms[static_cast<std::size_t>(top.sm_idx)].sched_gen != top.sched_gen) {
          sm_wake_heap.pop();
        } else {
          if (top.cycle < next_event) {
            next_event = top.cycle;
          }
          break;
        }
      }
      const int64_t pwheel_next = port_wheel.next_after(now);
      if (pwheel_next < next_event) {
        next_event = pwheel_next;
      }
      while (!port_wake_heap.empty()) {
        const SmWakeEvent& top = port_wake_heap.top();
        if (sms[static_cast<std::size_t>(top.sm_idx)].port_sched_gen != top.sched_gen) {
          port_wake_heap.pop();
        } else {
          if (top.cycle < next_event) {
            next_event = top.cycle;
          }
          break;
        }
      }

      if (next_event == kInfCycle) {
        int64_t dl_cycle = now;
        for (const SmState& sm : sms) {
          if (sm.last_active_cycle > dl_cycle) {
            dl_cycle = sm.last_active_cycle;
          }
          if (sm.last_grant_cycle >= 0 && sm.last_grant_cycle + int64_t{1} > dl_cycle) {
            dl_cycle = sm.last_grant_cycle + int64_t{1};
          }
          for (int64_t ft : sm.unit_pool) {
            if (ft > dl_cycle) {
              dl_cycle = ft;
            }
          }
        }
        err = build_deadlock_message(dl_cycle, sms, grids);
        return false;
      }
    }

    due_now_words.swap(due_next_words);
    now = next_event;
  }

  for (std::size_t g = 0; g < num_grids; ++g) {
    out.grids[g].start = grids[g].start_cycle;
    out.grids[g].end = grids[g].end_cycle;
  }
  if (has_l1_loads) {
    int64_t l1_h = 0;
    int64_t l1_mrg = 0;
    int64_t l1_ms = 0;
    for (const SmState& sm : sms) {
      l1_h += sm.l1.hits;
      l1_mrg += sm.l1.merges;
      l1_ms += sm.l1.misses;
    }
    out.memory.l1_hits = l1_h;
    out.memory.l1_merges = l1_mrg;
    out.memory.l1_misses = l1_ms;
  }
  out.memory.dram_read_sectors = static_cast<int64_t>(l2.dram_reads());
  out.memory.dram_write_sectors = static_cast<int64_t>(l2.dram_writes());
  return true;
}

std::string format_run_json(const EngineOutput& out) {
  std::ostringstream os;
  os << "{\"schema\":\""
     << (out.emit_v3_output ? "andante.sm120.engine-output.v3" : "andante.sm120.engine-output.v2")
     << "\",\"cycles\":" << out.cycles << ",\"grids\":[";
  for (std::size_t i = 0; i < out.grids.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    os << "{\"start\":" << out.grids[i].start << ",\"end\":" << out.grids[i].end << '}';
  }
  os << "],\"templates\":[";
  for (std::size_t i = 0; i < out.templates.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    const TemplateOutput& t = out.templates[i];
    os << "{\"occupancy\":" << t.occupancy << ",\"limit\":\"" << t.limit << "\""
       << ",\"stalls\":{\"launch\":" << t.stalls.launch << ",\"issued\":" << t.stalls.issued
       << ",\"dependency\":" << t.stalls.dependency << ",\"barrier\":" << t.stalls.barrier
       << ",\"memory_queue\":" << t.stalls.memory_queue << ",\"unit_busy\":" << t.stalls.unit_busy
       << ",\"issue_slot\":" << t.stalls.issue_slot << "}}";
  }
  os << "],\"ctas_per_sm\":[";
  for (std::size_t i = 0; i < out.ctas_per_sm.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    os << out.ctas_per_sm[i];
  }
  os << "],\"peak_resident_ctas\":" << out.peak_resident_ctas << ",\"memory\":{";
  if (out.emit_v3_output) {
    os << "\"l1_hits\":" << out.memory.l1_hits << ",\"l1_merges\":" << out.memory.l1_merges
       << ",\"l1_misses\":" << out.memory.l1_misses << ',';
  }
  os << "\"useful_bytes\":" << out.memory.useful_bytes
     << ",\"load_sectors\":" << out.memory.load_sectors
     << ",\"store_sectors\":" << out.memory.store_sectors
     << ",\"l2_hits\":" << out.memory.l2_hits
     << ",\"l2_merges\":" << out.memory.l2_merges
     << ",\"l2_misses\":" << out.memory.l2_misses
     << ",\"retries\":" << out.memory.retries
     << ",\"dram_read_sectors\":" << out.memory.dram_read_sectors
     << ",\"dram_write_sectors\":" << out.memory.dram_write_sectors << "}}";
  return os.str();
}

std::string format_occupancy_json(const LoweredPlan& plan) {
  std::ostringstream os;
  os << "{\"schema\":\"andante.sm120.occupancy.v1\",\"templates\":[";
  for (std::size_t i = 0; i < plan.templates.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    const OccupancyInfo& occ = plan.templates[i].occupancy;
    os << "{\"occupancy\":" << occ.occupancy << ",\"limit\":\"" << occ.limit << "\"}";
  }
  os << "]}";
  return os.str();
}

}  // namespace andante::sm120
