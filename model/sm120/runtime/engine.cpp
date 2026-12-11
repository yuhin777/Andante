#include "engine.hpp"

#include "memory/l2.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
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

enum class WarpStepStatus {
  Finished,
  DepBlocked,
  BarrierBlocked,
  AtExec,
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
  std::vector<LoopFrame> loop_stack;
};

struct BarrierState {
  std::vector<int32_t> open_waiters;
};

struct CtaState {
  int32_t grid_idx = 0;
  int32_t template_idx = 0;
  int64_t cta_idx = 0;
  uint64_t admission_seq = 0;
  int64_t eligible_at = 0;
  int64_t unfinished_warps = 0;
  int64_t total_pending_tokens = 0;
  std::vector<WarpState> warps;
  std::vector<BarrierState> barriers;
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
  uint64_t mem_op_id = 0;
};

struct PendingMemOp {
  CtaState* cta = nullptr;
  int32_t warp_idx = 0;
  int32_t slot = -1;
  uint64_t gen = 0;
  int64_t unaccepted_sectors = 0;
  int64_t max_return_cycle = 0;
};

struct SmRequestPort {
  std::deque<PortSector> fifo;
  int64_t queued_sectors = 0;
  int64_t next_q = 0;
  uint64_t retry_at = 0;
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

void coalesce_mem_op(const BufferSpec& buf,
                     const TemplateSpec& tmpl,
                     const OpSpec& op,
                     const CtaState& cta,
                     const WarpState& warp,
                     std::vector<CoalescedSector>& out_sectors,
                     int64_t& out_useful_bytes) {
  out_sectors.clear();
  const int64_t threads_in_warp =
      std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * warp.warp_idx));
  const int64_t active_lanes = std::min<int64_t>(op.mem.lanes, threads_in_warp);
  out_useful_bytes = active_lanes * op.mem.bytes;

  int64_t base_addr = buf.base + op.mem.offset + op.mem.cta * cta.cta_idx +
                      op.mem.warp * static_cast<int64_t>(warp.warp_idx);
  for (std::size_t k = 0; k < op.mem.loop_coeffs.size(); ++k) {
    base_addr += op.mem.loop_coeffs[k] * warp.loop_stack[k].iter;
  }

  for (int64_t l = 0; l < active_lanes; ++l) {
    const uint64_t uaddr = static_cast<uint64_t>(base_addr + op.mem.lane * l);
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

void reset_loop_slots(const OpSpec& loop_op, WarpState& warp) {
  for (int32_t slot : loop_op.body_slots) {
    warp.slot_visible[static_cast<std::size_t>(slot)] = 0;
    ++warp.slot_gen[static_cast<std::size_t>(slot)];
  }
}

WarpStepStatus advance_zero_cost(const TemplateSpec& tmpl,
                                 CtaState& cta,
                                 WarpState& warp,
                                 int64_t now,
                                 std::vector<PendingBarrierRelease>& pending_barriers) {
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
        if (op.b == 0) {
          ++warp.pc;
        } else {
          reset_loop_slots(op, warp);
          LoopFrame frame;
          frame.loop_op_idx = warp.pc;
          frame.body_start = warp.pc + 1;
          frame.body_end = warp.pc + 1 + static_cast<int32_t>(op.b);
          frame.iter = 0;
          frame.remaining = op.a - 1;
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
      case OpKind::Issue:
      case OpKind::Load:
      case OpKind::Store:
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
  cta->barriers.resize(static_cast<std::size_t>(profile.barriers_per_cta));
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
  }

  std::priority_queue<TokenEvent, std::vector<TokenEvent>, std::greater<TokenEvent>> token_events;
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
  std::unordered_map<uint64_t, PendingMemOp> pending_mem_ops;
  uint64_t next_mem_op_id = 0;
  std::vector<CoalescedSector> scratch_sectors;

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
      TokenEvent ev = token_events.top();
      token_events.pop();
      WarpState& w = ev.cta->warps[static_cast<std::size_t>(ev.warp_idx)];
      --w.pending_tokens;
      --ev.cta->total_pending_tokens;
      if (ev.slot >= 0 && w.slot_gen[static_cast<std::size_t>(ev.slot)] == ev.gen) {
        w.slot_visible[static_cast<std::size_t>(ev.slot)] = 1;
      }
    }
    while (!unit_events.empty() && unit_events.top().cycle == now) {
      UnitFreeEvent ev = unit_events.top();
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
        if (cta_ptr->unfinished_warps == 0 && cta_ptr->total_pending_tokens == 0) {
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
    std::vector<int32_t> remaining_dispatch_grids;
    remaining_dispatch_grids.reserve(active_dispatch_grids.size());
    std::vector<int64_t> candidate_part_regs;
    std::vector<int32_t> candidate_warp_parts;
    std::vector<int64_t> chosen_part_regs;
    std::vector<int32_t> chosen_warp_parts;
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
    active_dispatch_grids = std::move(remaining_dispatch_grids);
    if (device_resident_ctas > out.peak_resident_ctas) {
      out.peak_resident_ctas = device_resident_ctas;
    }

    int64_t dispatch_wake_cycle = kInfCycle;
    if (next_dispatch_q >= cycle_end_q && !active_dispatch_grids.empty()) {
      std::vector<uint8_t> checked_tmpl(num_templates, 0);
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
        struct WarpRef {
          CtaState* cta;
          WarpState* warp;
        };
        std::vector<WarpRef> eligible_warps;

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
            eligible_warps.size() > 1) {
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

          const WarpStepStatus status =
              advance_zero_cost(tmpl, cta, warp, now, pending_barrier_releases);
          if (status == WarpStepStatus::Finished) {
            warp.last_skippable = SkippableState::None;
            if (cta.unfinished_warps == 0 && cta.total_pending_tokens == 0) {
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

          // WarpStepStatus::AtExec (Issue, Load, or Store)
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

          const bool is_mem_op = (op.kind == OpKind::Load || op.kind == OpKind::Store);
          int64_t useful_bytes = 0;
          if (is_mem_op) {
            coalesce_mem_op(plan.buffers[static_cast<std::size_t>(op.b)],
                            tmpl,
                            op,
                            cta,
                            warp,
                            scratch_sectors,
                            useful_bytes);
            if (sm.port.queued_sectors + static_cast<int64_t>(scratch_sectors.size()) >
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
              const WarpStepStatus post_status =
                  advance_zero_cost(tmpl, cta, warp, now, pending_barrier_releases);
              if (post_status == WarpStepStatus::Finished && cta.unfinished_warps == 0 &&
                  cta.total_pending_tokens == 0) {
                any_cta_ready_to_retire = true;
              }
            }
          } else {
            // Load or Store (1 group on unit, sectors appended to SM request port).
            out.memory.useful_bytes += useful_bytes;
            const uint64_t mop_id = next_mem_op_id++;
            PendingMemOp mop;
            mop.cta = &cta;
            mop.warp_idx = warp.warp_idx;
            mop.slot = static_cast<int32_t>(op.c);
            mop.gen = (op.c >= 0) ? warp.slot_gen[static_cast<std::size_t>(op.c)] : uint64_t{0};
            mop.unaccepted_sectors = static_cast<int64_t>(scratch_sectors.size());
            mop.max_return_cycle = 0;
            pending_mem_ops.emplace(mop_id, mop);

            ++warp.pending_tokens;
            ++cta.total_pending_tokens;

            const bool is_write = (op.kind == OpKind::Store);
            for (std::size_t s_idx = 0; s_idx < scratch_sectors.size(); ++s_idx) {
              const CoalescedSector& sec = scratch_sectors[s_idx];
              const bool is_new_line =
                  (s_idx == 0) || ((sec.addr & ~uint64_t{127}) !=
                                   (scratch_sectors[s_idx - 1].addr & ~uint64_t{127}));
              sm.port.fifo.push_back(
                  PortSector{sec.addr, is_write, is_new_line, sec.mask, mop_id});
            }
            sm.port.queued_sectors += static_cast<int64_t>(scratch_sectors.size());

            ++warp.pc;
            warp.group_idx = 0;
            const WarpStepStatus post_status =
                advance_zero_cost(tmpl, cta, warp, now, pending_barrier_releases);
            if (post_status == WarpStepStatus::Finished && cta.unfinished_warps == 0 &&
                cta.total_pending_tokens == 0) {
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
      while (!port.fifo.empty() && now_u >= port.retry_at && port.next_q < cycle_end_q) {
        const PortSector front = port.fifo.front();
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
        auto it = pending_mem_ops.find(front.mem_op_id);
        PendingMemOp& mop = it->second;
        if (ret_cycle > mop.max_return_cycle) {
          mop.max_return_cycle = ret_cycle;
        }
        --mop.unaccepted_sectors;
        if (mop.unaccepted_sectors == 0) {
          token_events.push(
              TokenEvent{mop.max_return_cycle, mop.cta, mop.warp_idx, mop.slot, mop.gen});
          pending_mem_ops.erase(it);
        }

        port.fifo.pop_front();
        --port.queued_sectors;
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
      if (!port.fifo.empty()) {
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
