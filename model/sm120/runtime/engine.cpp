#include "engine.hpp"

#include "memory/l2.hpp"

#include <algorithm>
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

enum class WarpStepStatus {
  Finished,
  DepBlocked,
  BarrierBlocked,
  AtExec,
  Error,
};

enum class SkippableState {
  None,
  Launch,
  Dependency,
  Barrier,
  MemoryQueue,
  UnitBusy,
};

struct LoopFrame {
  int32_t loop_op_idx = 0;
  int32_t body_start = 0;
  int32_t body_end = 0;
  int64_t iter = 0;
  int64_t remaining = 0;
};

struct WarpState {
  int32_t warp_idx = 0;
  int32_t role_idx = 0;
  int32_t partition = 0;
  int32_t pc = 0;
  int32_t role_end = 0;
  int64_t group_idx = 0;
  bool finished = false;
  bool waiting_barrier = false;
  int64_t barrier_eligible_at = kInfCycle;
  int64_t pending_tokens = 0;
  SkippableState last_skippable = SkippableState::None;
  std::vector<uint8_t> slot_visible;
  std::vector<uint64_t> slot_gen;
  std::vector<uint64_t> slot_write_gen;
  std::vector<uint64_t> slot_read_gen;
  std::vector<LoopFrame> loop_stack;
};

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
  int32_t grid_idx = 0;
  int32_t template_idx = 0;
  int64_t cta_idx = 0;
  uint64_t admission_seq = 0;
  int64_t eligible_at = 0;
  int64_t unfinished_warps = 0;
  int64_t total_pending_tokens = 0;
  int64_t pending_async_ops = 0;
  int64_t pending_panel_events = 0;
  std::vector<WarpState> warps;
  std::vector<BarrierState> barriers;
  std::vector<PanelSlot> panel_slots;
};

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

struct UnitFreeEvent {
  int64_t cycle = 0;
  bool is_sm_scoped = false;
  int32_t sm_idx = 0;
  int32_t part_idx = 0;
  int32_t unit_idx = 0;
  int32_t inst_idx = 0;

  bool operator>(const UnitFreeEvent& other) const { return cycle > other.cycle; }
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
  bool is_write = false;
  bool new_line = false;
  uint32_t write_mask = 0;
  uint32_t mem_op_id = 0;
};

struct PendingMemOp {
  CtaState* cta = nullptr;
  int32_t warp_idx = 0;
  int32_t slot = -1;
  uint64_t gen = 0;
  bool is_cp_async = false;
  int32_t panel_slot = 0;
  int64_t unaccepted_sectors = 0;
  int64_t max_return_cycle = 0;
};

struct SmRequestPort {
  std::vector<PortSector> ring;
  std::size_t head = 0;
  std::size_t count = 0;
  int64_t next_q = 0;
  uint64_t retry_at = 0;

  void init(int64_t max_capacity) {
    const std::size_t initial =
        std::min<std::size_t>(static_cast<std::size_t>(max_capacity), std::size_t{1024});
    ring.resize(initial);
    head = 0;
    count = 0;
    next_q = 0;
    retry_at = 0;
  }

  bool empty() const { return count == std::size_t{0}; }

  int64_t queued_sectors() const { return static_cast<int64_t>(count); }

  const PortSector& front() const { return ring[head]; }

  void push_back(const PortSector& sec, int64_t max_capacity) {
    if (count == ring.size()) {
      const std::size_t cap_limit = static_cast<std::size_t>(max_capacity);
      const std::size_t new_cap =
          std::min<std::size_t>(cap_limit, ring.empty() ? std::size_t{64} : ring.size() * 2);
      std::vector<PortSector> grown(new_cap);
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t pos =
            (head + i < ring.size()) ? (head + i) : (head + i - ring.size());
        grown[i] = ring[pos];
      }
      ring.swap(grown);
      head = 0;
    }
    const std::size_t tail =
        (head + count < ring.size()) ? (head + count) : (head + count - ring.size());
    ring[tail] = sec;
    ++count;
  }

  void pop_front() {
    head = (head + std::size_t{1} == ring.size()) ? std::size_t{0} : (head + std::size_t{1});
    --count;
  }
};

struct PartitionArbState {
  bool has_last_issued = false;
  uint64_t last_cta_seq = 0;
  int32_t last_warp_idx = 0;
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
  std::vector<PartitionArbState> partitions;
  // [unit_idx][inst_idx] for SM-scoped units
  std::vector<std::vector<uint8_t>> sm_unit_busy;
  // [part_idx][unit_idx][inst_idx] for partition-scoped units
  std::vector<std::vector<std::vector<uint8_t>>> part_unit_busy;
  SmRequestPort port;
};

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

struct CoalescedSector {
  uint64_t addr = 0;
  uint32_t mask = 0;
};

struct WarpRef {
  CtaState* cta = nullptr;
  WarpState* warp = nullptr;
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
  Int128 idx = Int128::from_i64(spec.offset);
  idx = Int128::add(idx, Int128::mul_i64(spec.cta, cta.cta_idx / spec.cta_div));
  idx = Int128::add(idx, Int128::mul_i64(spec.warp, static_cast<int64_t>(warp.warp_idx)));
  idx = Int128::add(idx, Int128::mul_i64(spec.lane, lane));
  for (std::size_t k = 0; k < spec.loop_coeffs.size(); ++k) {
    idx = Int128::add(idx, Int128::mul_i64(spec.loop_coeffs[k], warp.loop_stack[k].iter));
  }

  const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(spec.array)];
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
      if (!eval_index_spec(plan, op.mem.gather.index, cta, warp, l, "gather", gval, err)) {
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
    const uint64_t uend = uaddr + static_cast<uint64_t>(op.mem.bytes) - uint64_t{1};
    const uint64_t sec_start = uaddr >> 5;
    const uint64_t sec_end = uend >> 5;
    for (uint64_t s = sec_start; s <= sec_end; ++s) {
      const uint32_t lo = (s == sec_start) ? static_cast<uint32_t>(uaddr & uint64_t{31}) : 0u;
      const uint32_t hi = (s == sec_end) ? static_cast<uint32_t>(uend & uint64_t{31}) : 31u;
      const uint32_t len = hi - lo + 1u;
      const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
      out_sectors.push_back(CoalescedSector{s << 5, mask});
    }
  }

  if (active_lanes > 1 && out_sectors.size() > std::size_t{1}) {
    std::sort(out_sectors.begin(), out_sectors.end(),
              [](const CoalescedSector& a, const CoalescedSector& b) { return a.addr < b.addr; });
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 0; read_idx < out_sectors.size(); ++read_idx) {
      if (write_idx > 0 && out_sectors[write_idx - 1].addr == out_sectors[read_idx].addr) {
        out_sectors[write_idx - 1].mask |= out_sectors[read_idx].mask;
      } else {
        out_sectors[write_idx++] = out_sectors[read_idx];
      }
    }
    out_sectors.resize(write_idx);
  }
  return true;
}

void reset_loop_slots(const OpSpec& loop_op, WarpState& warp) {
  for (int32_t slot : loop_op.body_slots) {
    warp.slot_visible[static_cast<std::size_t>(slot)] = 0;
    ++warp.slot_gen[static_cast<std::size_t>(slot)];
  }
}

using PanelEventQueue =
    std::priority_queue<PanelEvent, std::vector<PanelEvent>, std::greater<PanelEvent>>;

WarpStepStatus advance_zero_cost(const LoweredPlan& plan,
                                 const TemplateSpec& tmpl,
                                 CtaState& cta,
                                 WarpState& warp,
                                 int64_t now,
                                 std::vector<PendingBarrierRelease>& pending_barriers,
                                 PanelEventQueue& panel_events,
                                 std::string& err) {
  if (warp.finished) {
    return WarpStepStatus::Finished;
  }
  if (warp.waiting_barrier) {
    if (now < warp.barrier_eligible_at) {
      return WarpStepStatus::BarrierBlocked;
    }
    warp.waiting_barrier = false;
    warp.barrier_eligible_at = kInfCycle;
  }

  while (true) {
    while (!warp.loop_stack.empty() && warp.pc == warp.loop_stack.back().body_end) {
      LoopFrame& top = warp.loop_stack.back();
      if (top.remaining > 0) {
        --top.remaining;
        ++top.iter;
        reset_loop_slots(tmpl.ops[static_cast<std::size_t>(top.loop_op_idx)], warp);
        warp.pc = top.body_start;
      } else {
        warp.loop_stack.pop_back();
      }
    }

    if (warp.loop_stack.empty() && warp.pc == warp.role_end) {
      warp.finished = true;
      --cta.unfinished_warps;
      return WarpStepStatus::Finished;
    }

    const OpSpec& op = tmpl.ops[static_cast<std::size_t>(warp.pc)];
    switch (op.kind) {
      case OpKind::Wait: {
        bool ready = true;
        for (int32_t dep : op.deps) {
          if (warp.slot_visible[static_cast<std::size_t>(dep)] == 0) {
            ready = false;
            break;
          }
        }
        if (!ready) {
          return WarpStepStatus::DepBlocked;
        }
        ++warp.pc;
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
          reset_loop_slots(op, warp);
          LoopFrame frame;
          frame.loop_op_idx = warp.pc;
          frame.body_start = warp.pc + 1;
          frame.body_end = warp.pc + 1 + static_cast<int32_t>(op.b);
          frame.iter = 0;
          frame.remaining = count - 1;
          warp.loop_stack.push_back(frame);
          warp.pc = frame.body_start;
        }
        break;
      }
      case OpKind::Barrier: {
        ++warp.pc;
        warp.waiting_barrier = true;
        warp.barrier_eligible_at = kInfCycle;
        BarrierState& bar = cta.barriers[static_cast<std::size_t>(op.a)];
        bar.open_waiters.push_back(warp.warp_idx);
        if (static_cast<int64_t>(bar.open_waiters.size()) == op.b) {
          PendingBarrierRelease rel;
          rel.cta = &cta;
          rel.participant_warps = op.b;
          rel.warp_indices = std::move(bar.open_waiters);
          bar.open_waiters.clear();
          pending_barriers.push_back(std::move(rel));
        }
        return WarpStepStatus::BarrierBlocked;
      }
      case OpKind::PanelAcquire: {
        int32_t s_idx = 0;
        if (!eval_slot_spec(op.slot, cta, warp, s_idx, err)) {
          return WarpStepStatus::Error;
        }
        const PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_write_gen[static_cast<std::size_t>(s_idx)] ||
            now < slot.free_at || slot.commit_scheduled) {
          return WarpStepStatus::DepBlocked;
        }
        ++warp.pc;
        break;
      }
      case OpKind::PanelCommit: {
        int32_t s_idx = 0;
        if (!eval_slot_spec(op.slot, cta, warp, s_idx, err)) {
          return WarpStepStatus::Error;
        }
        PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_write_gen[static_cast<std::size_t>(s_idx)] ||
            now < slot.free_at) {
          return WarpStepStatus::DepBlocked;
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
          ++cta.pending_panel_events;
          panel_events.push(
              PanelEvent{now + int64_t{1}, PanelEventKind::Commit, &cta, s_idx, slot.gen});
        }
        ++warp.pc;
        break;
      }
      case OpKind::PanelWait: {
        int32_t s_idx = 0;
        if (!eval_slot_spec(op.slot, cta, warp, s_idx, err)) {
          return WarpStepStatus::Error;
        }
        const PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_read_gen[static_cast<std::size_t>(s_idx)] ||
            !slot.data_ready) {
          return WarpStepStatus::DepBlocked;
        }
        ++warp.pc;
        break;
      }
      case OpKind::PanelRelease: {
        int32_t s_idx = 0;
        if (!eval_slot_spec(op.slot, cta, warp, s_idx, err)) {
          return WarpStepStatus::Error;
        }
        PanelSlot& slot = cta.panel_slots[static_cast<std::size_t>(s_idx)];
        if (slot.gen != warp.slot_read_gen[static_cast<std::size_t>(s_idx)] || !slot.committed) {
          return WarpStepStatus::DepBlocked;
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
          panel_events.push(
              PanelEvent{now + int64_t{1}, PanelEventKind::Free, &cta, s_idx, slot.gen});
        }
        ++warp.pc;
        break;
      }
      case OpKind::Issue:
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
                                   int32_t grid_idx,
                                   int32_t template_idx,
                                   int64_t cta_idx,
                                   uint64_t admission_seq,
                                   int64_t eligible_at,
                                   const std::vector<int32_t>& warp_partitions) {
  auto cta = std::make_unique<CtaState>();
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

  int32_t warp_idx = 0;
  for (std::size_t r = 0; r < tmpl.roles.size(); ++r) {
    const RoleSpec& role = tmpl.roles[r];
    for (int64_t k = 0; k < role.warps; ++k) {
      WarpState w;
      w.warp_idx = warp_idx;
      w.role_idx = static_cast<int32_t>(r);
      w.partition = warp_partitions[static_cast<std::size_t>(warp_idx)];
      ++warp_idx;
      w.pc = static_cast<int32_t>(role.first_op);
      w.role_end = static_cast<int32_t>(role.first_op + role.op_count);
      w.group_idx = 0;
      w.slot_visible.assign(static_cast<std::size_t>(role.token_slots), 0);
      w.slot_gen.assign(static_cast<std::size_t>(role.token_slots), 0);
      w.slot_write_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
      w.slot_read_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
      cta->warps.push_back(std::move(w));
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
    for (const auto& cta : sm.resident_ctas) {
      for (const WarpState& w : cta->warps) {
        if (w.finished) {
          continue;
        }
        if (w.last_skippable == SkippableState::Barrier) {
          ++barrier_warps;
        } else if (w.last_skippable == SkippableState::Dependency) {
          ++dep_warps;
        } else if (w.last_skippable == SkippableState::MemoryQueue) {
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
  out.grids.resize(num_grids);
  out.templates.resize(num_templates);
  for (std::size_t t = 0; t < num_templates; ++t) {
    out.templates[t].occupancy = plan.templates[t].occupancy.occupancy;
    out.templates[t].limit = plan.templates[t].occupancy.limit;
  }
  out.ctas_per_sm.assign(static_cast<std::size_t>(profile.sms), 0);

  // Build grid dependency DAG (stream predecessor + explicit after list).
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

  std::vector<SmState> sms(static_cast<std::size_t>(profile.sms));
  for (SmState& sm : sms) {
    sm.part_regs_used.assign(static_cast<std::size_t>(profile.partitions), 0);
    sm.pending_part_regs_return.assign(static_cast<std::size_t>(profile.partitions), 0);
    sm.partitions.resize(static_cast<std::size_t>(profile.partitions));
    sm.sm_unit_busy.resize(num_units);
    sm.part_unit_busy.assign(static_cast<std::size_t>(profile.partitions),
                             std::vector<std::vector<uint8_t>>(num_units));
    for (std::size_t u = 0; u < num_units; ++u) {
      const UnitSpec& unit = plan.units[u];
      if (unit.scope == UnitScope::Sm) {
        sm.sm_unit_busy[u].assign(static_cast<std::size_t>(unit.count), 0);
      } else {
        for (int64_t p = 0; p < profile.partitions; ++p) {
          sm.part_unit_busy[static_cast<std::size_t>(p)][u].assign(static_cast<std::size_t>(unit.count), 0);
        }
      }
    }
    sm.port.init(mem_prof.sm_queue_sectors);
  }

  std::priority_queue<TokenEvent, std::vector<TokenEvent>, std::greater<TokenEvent>> token_events;
  PanelEventQueue panel_events;
  std::priority_queue<UnitFreeEvent, std::vector<UnitFreeEvent>, std::greater<UnitFreeEvent>>
      unit_events;
  std::priority_queue<GridDispatchEvent,
                      std::vector<GridDispatchEvent>,
                      std::greater<GridDispatchEvent>>
      grid_dispatch_heap;
  std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>> wakeup_cycles;

  std::vector<int32_t> ready_to_launch;
  for (std::size_t g = 0; g < num_grids; ++g) {
    if (grids[g].remaining_deps == 0) {
      ready_to_launch.push_back(static_cast<int32_t>(g));
    }
  }
  std::vector<int32_t> active_dispatch_grids;
  std::vector<PendingBarrierRelease> pending_barrier_releases;
  std::vector<PendingMemOp> mem_op_pool;
  std::vector<uint32_t> free_mem_op_ids;
  mem_op_pool.reserve(std::size_t{256});

  // Hoisted scratch buffers (zero-semantic-change optimization).
  std::vector<CoalescedSector> scratch_sectors;
  scratch_sectors.reserve(std::size_t{64});
  std::vector<int32_t> remaining_dispatch_grids;
  std::vector<int64_t> candidate_part_regs(static_cast<std::size_t>(profile.partitions), 0);
  std::vector<int32_t> candidate_warp_parts;
  std::vector<int64_t> chosen_part_regs(static_cast<std::size_t>(profile.partitions), 0);
  std::vector<int32_t> chosen_warp_parts;
  std::vector<uint8_t> checked_tmpl(num_templates, 0);
  std::vector<WarpRef> eligible_warps;
  eligible_warps.reserve(static_cast<std::size_t>(profile.max_warps_per_sm));

  const int64_t earliest_launch = plan.graph_launch ? profile.graph_launch_cycles : int64_t{0};
  if (earliest_launch > 0) {
    wakeup_cycles.push(earliest_launch);
  }

  int64_t last_sm = profile.sms - 1;
  int64_t next_dispatch_q = 0;
  constexpr int64_t kDispatchQ16Scale = int64_t{65536};
  int64_t device_resident_ctas = 0;
  std::size_t completed_grids = 0;
  int64_t now = 0;

  while (true) {
    while (!wakeup_cycles.empty() && wakeup_cycles.top() <= now) {
      wakeup_cycles.pop();
    }

    // Phase 1: Completions.
    while (!token_events.empty() && token_events.top().cycle == now) {
      const TokenEvent ev = token_events.top();
      token_events.pop();
      WarpState& w = ev.cta->warps[static_cast<std::size_t>(ev.warp_idx)];
      --w.pending_tokens;
      --ev.cta->total_pending_tokens;
      if (ev.slot >= 0 && w.slot_gen[static_cast<std::size_t>(ev.slot)] == ev.gen) {
        w.slot_visible[static_cast<std::size_t>(ev.slot)] = 1;
      }
    }
    while (!panel_events.empty() && panel_events.top().cycle == now) {
      const PanelEvent ev = panel_events.top();
      panel_events.pop();
      PanelSlot& slot = ev.cta->panel_slots[static_cast<std::size_t>(ev.slot_idx)];
      switch (ev.kind) {
        case PanelEventKind::Commit:
          --ev.cta->pending_panel_events;
          if (slot.gen == ev.gen) {
            slot.committed = true;
            slot.data_ready = (slot.pending_copies == 0);
          }
          break;
        case PanelEventKind::CopyComplete:
          --ev.cta->pending_async_ops;
          if (slot.gen == ev.gen) {
            --slot.pending_copies;
            slot.data_ready = (slot.committed && slot.pending_copies == 0);
          }
          break;
        case PanelEventKind::Free:
          --ev.cta->pending_panel_events;
          if (slot.gen == ev.gen) {
            slot.gen = ev.gen + uint64_t{1};
            slot.free_at = now;
            slot.committed = false;
            slot.commit_scheduled = false;
            slot.free_scheduled = false;
            slot.data_ready = false;
            slot.producers_arrived = 0;
            slot.expected_producers = 0;
            slot.readers_arrived = 0;
            slot.expected_readers = 0;
            slot.pending_copies = 0;
          }
          break;
      }
    }
    while (!unit_events.empty() && unit_events.top().cycle == now) {
      const UnitFreeEvent ev = unit_events.top();
      unit_events.pop();
      SmState& sm = sms[static_cast<std::size_t>(ev.sm_idx)];
      if (ev.is_sm_scoped) {
        sm.sm_unit_busy[static_cast<std::size_t>(ev.unit_idx)][static_cast<std::size_t>(ev.inst_idx)] = 0;
      } else {
        sm.part_unit_busy[static_cast<std::size_t>(ev.part_idx)][static_cast<std::size_t>(ev.unit_idx)]
                         [static_cast<std::size_t>(ev.inst_idx)] = 0;
      }
    }

    // Phase 2: Retirement.
    bool any_cta_retired = false;
    for (int64_t s = 0; s < profile.sms; ++s) {
      SmState& sm = sms[static_cast<std::size_t>(s)];
      std::size_t write_idx = 0;
      for (std::size_t read_idx = 0; read_idx < sm.resident_ctas.size(); ++read_idx) {
        auto& cta_ptr = sm.resident_ctas[read_idx];
        if (cta_ready_to_retire(*cta_ptr)) {
          any_cta_retired = true;
          --device_resident_ctas;
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(cta_ptr->template_idx)];
          sm.pending_blocks_return += 1;
          sm.pending_warps_return += tmpl.occupancy.warps_per_cta;
          sm.pending_smem_return += tmpl.occupancy.smem_per_cta;
          for (const WarpState& w : cta_ptr->warps) {
            sm.pending_part_regs_return[static_cast<std::size_t>(w.partition)] +=
                tmpl.occupancy.reg_per_warp;
          }

          GridRuntime& gr = grids[static_cast<std::size_t>(cta_ptr->grid_idx)];
          ++gr.ctas_retired;
          if (gr.ctas_retired == plan.grids[static_cast<std::size_t>(cta_ptr->grid_idx)].ctas) {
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
      const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(gspec.template_idx)];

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

        SmState& sm = sms[static_cast<std::size_t>(chosen_sm)];
        sm.blocks_used += 1;
        sm.warps_used += tmpl.occupancy.warps_per_cta;
        sm.smem_used += tmpl.occupancy.smem_per_cta;
        sm.part_regs_used.swap(chosen_part_regs);

        const uint64_t seq = sm.next_admission_seq++;
        const int64_t eligible_at = now + profile.cta_launch_cycles;
        auto cta = make_cta(profile,
                            tmpl,
                            g,
                            gspec.template_idx,
                            gr.ctas_dispatched,
                            seq,
                            eligible_at,
                            chosen_warp_parts);
        sm.resident_ctas.push_back(std::move(cta));

        if (profile.cta_launch_cycles > 0) {
          wakeup_cycles.push(eligible_at);
        }

        last_sm = chosen_sm;
        next_dispatch_q = std::max<int64_t>(next_dispatch_q, cycle_start_q) + profile.cta_dispatch_q16;
        ++out.ctas_per_sm[static_cast<std::size_t>(chosen_sm)];
        ++device_resident_ctas;
        if (gr.start_cycle < 0) {
          gr.start_cycle = now;
        }
        ++gr.ctas_dispatched;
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

    // Phase 5: Barrier release.
    if (!pending_barrier_releases.empty()) {
      for (const PendingBarrierRelease& rel : pending_barrier_releases) {
        const int64_t delay =
            profile.barrier_release_cycles + profile.barrier_cycles_per_warp * rel.participant_warps;
        const int64_t release_at = now + delay;
        if (delay > 0) {
          wakeup_cycles.push(release_at);
        }
        for (int32_t w_idx : rel.warp_indices) {
          rel.cta->warps[static_cast<std::size_t>(w_idx)].barrier_eligible_at = release_at;
        }
      }
      pending_barrier_releases.clear();
    }

    // Phase 6: Issue.
    bool any_grant_this_cycle = false;
    bool any_cta_ready_to_retire = false;

    for (int64_t s = 0; s < profile.sms; ++s) {
      SmState& sm = sms[static_cast<std::size_t>(s)];
      for (int64_t p = 0; p < profile.partitions; ++p) {
        eligible_warps.clear();

        for (auto& cta_ptr : sm.resident_ctas) {
          CtaState& cta = *cta_ptr;
          const bool cta_eligible = (now >= cta.eligible_at);
          for (WarpState& warp : cta.warps) {
            if (warp.finished) {
              continue;
            }
            if (warp.partition != p) {
              continue;
            }
            if (!cta_eligible) {
              warp.last_skippable = SkippableState::Launch;
              ++out.templates[static_cast<std::size_t>(cta.template_idx)].stalls.launch;
              continue;
            }
            eligible_warps.push_back(WarpRef{&cta, &warp});
          }
        }

        PartitionArbState& arb = sm.partitions[static_cast<std::size_t>(p)];
        if (profile.arbitration == Arbitration::RoundRobin && arb.has_last_issued &&
            eligible_warps.size() > std::size_t{1}) {
          auto it = std::find_if(eligible_warps.begin(), eligible_warps.end(), [&](const WarpRef& r) {
            if (r.cta->admission_seq != arb.last_cta_seq) {
              return r.cta->admission_seq > arb.last_cta_seq;
            }
            return r.warp->warp_idx > arb.last_warp_idx;
          });
          std::rotate(eligible_warps.begin(), it, eligible_warps.end());
        }

        int64_t slots_left = profile.issue_per_partition;
        for (const WarpRef& ref : eligible_warps) {
          CtaState& cta = *ref.cta;
          WarpState& warp = *ref.warp;
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(cta.template_idx)];
          StallTotals& stalls = out.templates[static_cast<std::size_t>(cta.template_idx)].stalls;

          const WarpStepStatus status = advance_zero_cost(
              plan, tmpl, cta, warp, now, pending_barrier_releases, panel_events, err);
          if (status == WarpStepStatus::Error) {
            return false;
          }
          if (status == WarpStepStatus::Finished) {
            warp.last_skippable = SkippableState::None;
            if (cta_ready_to_retire(cta)) {
              any_cta_ready_to_retire = true;
            }
            continue;
          }
          if (status == WarpStepStatus::DepBlocked) {
            warp.last_skippable = SkippableState::Dependency;
            ++stalls.dependency;
            continue;
          }
          if (status == WarpStepStatus::BarrierBlocked) {
            warp.last_skippable = SkippableState::Barrier;
            ++stalls.barrier;
            continue;
          }

          // WarpStepStatus::AtExec (Issue, Load, Store, or CpAsync)
          const OpSpec& op = tmpl.ops[static_cast<std::size_t>(warp.pc)];
          bool dep_blocked = false;
          if (warp.group_idx == 0) {
            for (int32_t dep : op.deps) {
              if (warp.slot_visible[static_cast<std::size_t>(dep)] == 0) {
                dep_blocked = true;
                break;
              }
            }
          }
          if (dep_blocked) {
            warp.last_skippable = SkippableState::Dependency;
            ++stalls.dependency;
            continue;
          }

          int32_t cp_panel_slot = 0;
          if (op.kind == OpKind::CpAsync) {
            if (!eval_slot_spec(op.slot, cta, warp, cp_panel_slot, err)) {
              return false;
            }
            const PanelSlot& pslot = cta.panel_slots[static_cast<std::size_t>(cp_panel_slot)];
            if (pslot.gen != warp.slot_write_gen[static_cast<std::size_t>(cp_panel_slot)] ||
                now < pslot.free_at || pslot.commit_scheduled) {
              err = "template " + std::to_string(cta.template_idx) + " role " +
                    std::to_string(warp.role_idx) + " op " + std::to_string(warp.pc) +
                    ": cp_async panel slot " + std::to_string(cp_panel_slot) +
                    " not owned for writing";
              return false;
            }
          }

          const bool is_mem_op = (op.kind == OpKind::Load || op.kind == OpKind::Store ||
                                  op.kind == OpKind::CpAsync);
          int64_t useful_bytes = 0;
          if (is_mem_op) {
            if (!coalesce_mem_op(plan,
                                 plan.buffers[static_cast<std::size_t>(op.b)],
                                 tmpl,
                                 op,
                                 cta,
                                 warp,
                                 scratch_sectors,
                                 useful_bytes,
                                 err)) {
              return false;
            }
            if (!scratch_sectors.empty() &&
                sm.port.queued_sectors() + static_cast<int64_t>(scratch_sectors.size()) >
                    mem_prof.sm_queue_sectors) {
              warp.last_skippable = SkippableState::MemoryQueue;
              ++stalls.memory_queue;
              continue;
            }
          }

          const std::size_t unit_idx = static_cast<std::size_t>(op.a);
          const UnitSpec& unit = plan.units[unit_idx];
          std::vector<uint8_t>& busy_vec =
              (unit.scope == UnitScope::Sm)
                  ? sm.sm_unit_busy[unit_idx]
                  : sm.part_unit_busy[static_cast<std::size_t>(p)][unit_idx];

          int32_t free_inst = -1;
          for (std::size_t inst = 0; inst < busy_vec.size(); ++inst) {
            if (busy_vec[inst] == 0) {
              free_inst = static_cast<int32_t>(inst);
              break;
            }
          }
          if (free_inst < 0) {
            warp.last_skippable = SkippableState::UnitBusy;
            ++stalls.unit_busy;
            continue;
          }
          if (slots_left == 0) {
            warp.last_skippable = SkippableState::None;
            ++stalls.issue_slot;
            continue;
          }

          // Grant.
          --slots_left;
          busy_vec[static_cast<std::size_t>(free_inst)] = 1;
          unit_events.push(UnitFreeEvent{now + unit.interval,
                                         unit.scope == UnitScope::Sm,
                                         static_cast<int32_t>(s),
                                         static_cast<int32_t>(p),
                                         static_cast<int32_t>(unit_idx),
                                         free_inst});

          arb.has_last_issued = true;
          arb.last_cta_seq = cta.admission_seq;
          arb.last_warp_idx = warp.warp_idx;

          warp.last_skippable = SkippableState::None;
          ++stalls.issued;
          any_grant_this_cycle = true;

          if (op.kind == OpKind::Issue) {
            ++warp.group_idx;
            if (warp.group_idx == op.b) {
              if (op.c >= 0) {
                const int32_t slot = static_cast<int32_t>(op.c);
                ++warp.pending_tokens;
                ++cta.total_pending_tokens;
                token_events.push(TokenEvent{now + unit.latency,
                                             &cta,
                                             warp.warp_idx,
                                             slot,
                                             warp.slot_gen[static_cast<std::size_t>(slot)]});
              }
              ++warp.pc;
              warp.group_idx = 0;
              const WarpStepStatus post_status = advance_zero_cost(
                  plan, tmpl, cta, warp, now, pending_barrier_releases, panel_events, err);
              if (post_status == WarpStepStatus::Error) {
                return false;
              }
              if (post_status == WarpStepStatus::Finished && cta_ready_to_retire(cta)) {
                any_cta_ready_to_retire = true;
              }
            }
          } else if (op.kind == OpKind::CpAsync) {
            out.memory.useful_bytes += useful_bytes;
            if (op.c >= 0) {
              const int32_t slot = static_cast<int32_t>(op.c);
              ++warp.pending_tokens;
              ++cta.total_pending_tokens;
              token_events.push(TokenEvent{now + unit.latency,
                                           &cta,
                                           warp.warp_idx,
                                           slot,
                                           warp.slot_gen[static_cast<std::size_t>(slot)]});
            }
            PanelSlot& pslot = cta.panel_slots[static_cast<std::size_t>(cp_panel_slot)];
            ++pslot.pending_copies;
            ++cta.pending_async_ops;

            if (scratch_sectors.empty()) {
              panel_events.push(PanelEvent{now + unit.latency,
                                           PanelEventKind::CopyComplete,
                                           &cta,
                                           cp_panel_slot,
                                           pslot.gen});
            } else {
              uint32_t mop_id = 0;
              if (!free_mem_op_ids.empty()) {
                mop_id = free_mem_op_ids.back();
                free_mem_op_ids.pop_back();
              } else {
                mop_id = static_cast<uint32_t>(mem_op_pool.size());
                mem_op_pool.emplace_back();
              }
              PendingMemOp& mop = mem_op_pool[static_cast<std::size_t>(mop_id)];
              mop.cta = &cta;
              mop.warp_idx = warp.warp_idx;
              mop.slot = -1;
              mop.gen = pslot.gen;
              mop.is_cp_async = true;
              mop.panel_slot = cp_panel_slot;
              mop.unaccepted_sectors = static_cast<int64_t>(scratch_sectors.size());
              mop.max_return_cycle = 0;

              for (std::size_t s_idx = 0; s_idx < scratch_sectors.size(); ++s_idx) {
                const CoalescedSector& sec = scratch_sectors[s_idx];
                const bool is_new_line =
                    (s_idx == 0) || ((sec.addr & ~uint64_t{127}) !=
                                     (scratch_sectors[s_idx - 1].addr & ~uint64_t{127}));
                sm.port.push_back(PortSector{sec.addr, false, is_new_line, sec.mask, mop_id},
                                  mem_prof.sm_queue_sectors);
              }
            }

            ++warp.pc;
            warp.group_idx = 0;
            const WarpStepStatus post_status = advance_zero_cost(
                plan, tmpl, cta, warp, now, pending_barrier_releases, panel_events, err);
            if (post_status == WarpStepStatus::Error) {
              return false;
            }
            if (post_status == WarpStepStatus::Finished && cta_ready_to_retire(cta)) {
              any_cta_ready_to_retire = true;
            }
          } else {
            // Load or Store
            out.memory.useful_bytes += useful_bytes;
            ++warp.pending_tokens;
            ++cta.total_pending_tokens;
            const int32_t tok_slot = static_cast<int32_t>(op.c);
            const uint64_t tok_gen =
                (op.c >= 0) ? warp.slot_gen[static_cast<std::size_t>(op.c)] : uint64_t{0};

            if (scratch_sectors.empty()) {
              token_events.push(
                  TokenEvent{now + unit.latency, &cta, warp.warp_idx, tok_slot, tok_gen});
            } else {
              uint32_t mop_id = 0;
              if (!free_mem_op_ids.empty()) {
                mop_id = free_mem_op_ids.back();
                free_mem_op_ids.pop_back();
              } else {
                mop_id = static_cast<uint32_t>(mem_op_pool.size());
                mem_op_pool.emplace_back();
              }
              PendingMemOp& mop = mem_op_pool[static_cast<std::size_t>(mop_id)];
              mop.cta = &cta;
              mop.warp_idx = warp.warp_idx;
              mop.slot = tok_slot;
              mop.gen = tok_gen;
              mop.is_cp_async = false;
              mop.panel_slot = 0;
              mop.unaccepted_sectors = static_cast<int64_t>(scratch_sectors.size());
              mop.max_return_cycle = 0;

              const bool is_write = (op.kind == OpKind::Store);
              for (std::size_t s_idx = 0; s_idx < scratch_sectors.size(); ++s_idx) {
                const CoalescedSector& sec = scratch_sectors[s_idx];
                const bool is_new_line =
                    (s_idx == 0) || ((sec.addr & ~uint64_t{127}) !=
                                     (scratch_sectors[s_idx - 1].addr & ~uint64_t{127}));
                sm.port.push_back(PortSector{sec.addr, is_write, is_new_line, sec.mask, mop_id},
                                  mem_prof.sm_queue_sectors);
              }
            }

            ++warp.pc;
            warp.group_idx = 0;
            const WarpStepStatus post_status = advance_zero_cost(
                plan, tmpl, cta, warp, now, pending_barrier_releases, panel_events, err);
            if (post_status == WarpStepStatus::Error) {
              return false;
            }
            if (post_status == WarpStepStatus::Finished && cta_ready_to_retire(cta)) {
              any_cta_ready_to_retire = true;
            }
          }
        }
      }
    }

    // End of phase 6: SM request ports submit in SM index order.
    bool any_port_accepted = false;
    const uint64_t now_u = static_cast<uint64_t>(now);
    for (int64_t s = 0; s < profile.sms; ++s) {
      SmRequestPort& port = sms[static_cast<std::size_t>(s)].port;
      while (!port.empty() && now_u >= port.retry_at && port.next_q < cycle_end_q) {
        const PortSector front = port.front();
        const memory::Answer ans =
            l2.access(now_u, front.addr, front.is_write, front.write_mask);
        if (ans.outcome == memory::Outcome::Retry) {
          ++out.memory.retries;
          port.retry_at = ans.ready;
          break;
        }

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
        PendingMemOp& mop = mem_op_pool[static_cast<std::size_t>(front.mem_op_id)];
        if (ret_cycle > mop.max_return_cycle) {
          mop.max_return_cycle = ret_cycle;
        }
        --mop.unaccepted_sectors;
        if (mop.unaccepted_sectors == 0) {
          if (mop.is_cp_async) {
            panel_events.push(PanelEvent{mop.max_return_cycle,
                                         PanelEventKind::CopyComplete,
                                         mop.cta,
                                         mop.panel_slot,
                                         mop.gen});
          } else {
            token_events.push(
                TokenEvent{mop.max_return_cycle, mop.cta, mop.warp_idx, mop.slot, mop.gen});
          }
          free_mem_op_ids.push_back(front.mem_op_id);
        }

        port.pop_front();
      }
    }

    // End of cycle: return retiring CTAs' resources to SM ledgers.
    for (SmState& sm : sms) {
      sm.blocks_used -= sm.pending_blocks_return;
      sm.warps_used -= sm.pending_warps_return;
      sm.smem_used -= sm.pending_smem_return;
      sm.pending_blocks_return = 0;
      sm.pending_warps_return = 0;
      sm.pending_smem_return = 0;
      for (int64_t p = 0; p < profile.partitions; ++p) {
        sm.part_regs_used[static_cast<std::size_t>(p)] -=
            sm.pending_part_regs_return[static_cast<std::size_t>(p)];
        sm.pending_part_regs_return[static_cast<std::size_t>(p)] = 0;
      }
    }

    // Determine next event cycle.
    const bool force_next_cycle = any_grant_this_cycle || any_cta_retired ||
                                  any_cta_ready_to_retire || !pending_barrier_releases.empty() ||
                                  any_port_accepted;

    int64_t next_event = force_next_cycle ? (now + int64_t{1}) : kInfCycle;
    if (dispatch_wake_cycle < next_event) {
      next_event = dispatch_wake_cycle;
    }
    if (!token_events.empty() && token_events.top().cycle < next_event) {
      next_event = token_events.top().cycle;
    }
    if (!panel_events.empty() && panel_events.top().cycle < next_event) {
      next_event = panel_events.top().cycle;
    }
    if (!unit_events.empty() && unit_events.top().cycle < next_event) {
      next_event = unit_events.top().cycle;
    }
    if (!grid_dispatch_heap.empty() && grid_dispatch_heap.top().cycle < next_event) {
      next_event = grid_dispatch_heap.top().cycle;
    }
    if (!wakeup_cycles.empty() && wakeup_cycles.top() < next_event) {
      next_event = wakeup_cycles.top();
    }
    for (int64_t s = 0; s < profile.sms; ++s) {
      const SmRequestPort& port = sms[static_cast<std::size_t>(s)].port;
      if (!port.empty()) {
        int64_t port_wake =
            std::max<int64_t>(now + int64_t{1}, static_cast<int64_t>(port.retry_at));
        port_wake = std::max<int64_t>(port_wake, port.next_q / kDispatchQ16Scale);
        if (port_wake < next_event) {
          next_event = port_wake;
        }
      }
    }

    if (next_event == kInfCycle) {
      err = build_deadlock_message(now, sms, grids);
      return false;
    }

    const int64_t skipped = next_event - now - 1;
    if (skipped > 0) {
      for (const SmState& sm : sms) {
        for (const auto& cta_ptr : sm.resident_ctas) {
          StallTotals& totals =
              out.templates[static_cast<std::size_t>(cta_ptr->template_idx)].stalls;
          for (const WarpState& w : cta_ptr->warps) {
            if (!w.finished) {
              add_skippable_stall(totals, w.last_skippable, skipped);
            }
          }
        }
      }
    }

    now = next_event;
  }

  for (std::size_t g = 0; g < num_grids; ++g) {
    out.grids[g].start = grids[g].start_cycle;
    out.grids[g].end = grids[g].end_cycle;
  }
  out.memory.dram_read_sectors = static_cast<int64_t>(l2.dram_reads());
  out.memory.dram_write_sectors = static_cast<int64_t>(l2.dram_writes());
  return true;
}

std::string format_run_json(const EngineOutput& out) {
  std::ostringstream os;
  os << "{\"schema\":\"andante.sm120.engine-output.v2\""
     << ",\"cycles\":" << out.cycles << ",\"grids\":[";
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
  os << "],\"peak_resident_ctas\":" << out.peak_resident_ctas
     << ",\"memory\":{\"useful_bytes\":" << out.memory.useful_bytes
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
