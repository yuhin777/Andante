#ifndef ANDANTE_SM120_RUNTIME_TESTS_V5_TESTS_HPP
#define ANDANTE_SM120_RUNTIME_TESTS_V5_TESTS_HPP

#include "../engine.hpp"
#include "../lowered.hpp"
#include "../memory/l2.hpp"
#include "v4_tests.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace andante::sm120::tests {

namespace v5_detail {

inline std::string make_base_v5_prefix(
    const std::string& l1_line = "l1 512 2 2 2\n",
    const std::string& units_block = "units 2\nunit 1 1 1 2 0\nunit 1 1 2 4 0\n",
    const std::string& mem_line =
        "memory 1000 1 4 4 8 4 16 0 1 0 1 65536 0 65536 0 32 4 1 256 0 0\n",
    const std::string& prof_line =
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") {
  return std::string("andante.sm120.lowered.v5\n") + prof_line + mem_line + l1_line + "interval 0\n" +
         units_block;
}

// Independent small-step cycle-by-cycle v5 oracle (no event jumping, no O(1) SMEM cache,
// no SmDeferState / burst skipping). Used to cross-check runtime v5 paths independently.
inline bool run_v5_cycle_stepped_oracle(const LoweredPlan& plan,
                                        EngineOutput& out,
                                        std::string& err) {
  const Profile& p = plan.profile;
  const MemoryProfile& mp = plan.memory;
  memory::L2Config l2_cfg;
  l2_cfg.core_mhz = static_cast<uint64_t>(p.core_mhz);
  l2_cfg.l2_mhz = static_cast<uint64_t>(mp.l2_mhz);
  l2_cfg.partitions = static_cast<uint64_t>(mp.l2_partitions);
  l2_cfg.sets = static_cast<uint64_t>(mp.l2_sets);
  l2_cfg.ways = static_cast<uint64_t>(mp.l2_ways);
  l2_cfg.mshrs = static_cast<uint64_t>(mp.l2_mshrs);
  l2_cfg.merge_limit = static_cast<uint64_t>(mp.l2_merge_limit);
  l2_cfg.lookup_queue = static_cast<uint64_t>(mp.l2_lookup_queue);
  l2_cfg.hash = mp.l2_hash;
  l2_cfg.dram_channels = static_cast<uint64_t>(mp.dram_channels);
  l2_cfg.rop_cycles = static_cast<uint64_t>(mp.rop_cycles);
  l2_cfg.dram_latency_q16 = static_cast<uint64_t>(mp.dram_latency_q16);
  l2_cfg.dram_service_q16 = static_cast<uint64_t>(mp.dram_service_q16);
  l2_cfg.writeback_entries = static_cast<uint64_t>(mp.l2_writeback_entries);
  l2_cfg.dram_banks = static_cast<uint64_t>(mp.dram_banks);
  l2_cfg.dram_row_bytes = static_cast<uint64_t>(mp.dram_row_bytes);
  l2_cfg.dram_row_miss_q16 = static_cast<uint64_t>(mp.dram_row_miss_q16);
  l2_cfg.dram_row_window = static_cast<uint64_t>(mp.dram_row_window);
  memory::L2Cache l2(l2_cfg);

  out = EngineOutput{};
  out.emit_v3_output = (plan.version >= 5);
  out.grids.resize(plan.grids.size());
  out.templates.resize(plan.templates.size());
  for (std::size_t t = 0; t < plan.templates.size(); ++t) {
    out.templates[t].occupancy = plan.templates[t].occupancy.occupancy;
    out.templates[t].limit = plan.templates[t].occupancy.limit;
  }
  out.ctas_per_sm.assign(static_cast<std::size_t>(p.sms), 0);

  struct OracleLoop {
    int32_t op_idx = 0;
    int32_t start = 0;
    int32_t end = 0;
    int64_t iter = 0;
    int64_t rem = 0;
  };
  struct OracleToken {
    int64_t vis_at = 0;
    int32_t slot = -1;
    uint64_t gen = 0;
  };
  struct OraclePanelSlot {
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
  struct OraclePanelEvent {
    int64_t cycle = 0;
    int kind = 0;  // 0=commit, 1=copy_complete, 2=free
    uint64_t cta_seq = 0;
    int32_t slot_idx = 0;
    uint64_t gen = 0;
  };
  struct OracleWarp {
    int32_t warp_idx = 0;
    int32_t role_idx = 0;
    int32_t partition = 0;
    int32_t pc = 0;
    int32_t role_end = 0;
    int64_t group_idx = 0;
    int64_t smem_eff_int = 0;
    int64_t smem_eff_lat = 0;
    bool finished = false;
    bool waiting_barrier = false;
    int64_t barrier_eligible_at = std::numeric_limits<int64_t>::max();
    int64_t pending_count = 0;
    std::vector<uint8_t> vis;
    std::vector<uint64_t> gen;
    std::vector<uint64_t> write_gen;
    std::vector<uint64_t> read_gen;
    std::vector<OracleToken> inflight;
    std::vector<OracleLoop> stack;
  };
  struct OracleBarrierClosed {
    int64_t warps = 0;
    std::vector<int32_t> waiters;
  };
  struct OracleCta {
    int32_t grid_idx = 0;
    int32_t tmpl_idx = 0;
    int64_t cta_idx = 0;
    uint64_t seq = 0;
    int64_t eligible_at = 0;
    int64_t pending_async_ops = 0;
    int64_t pending_panel_events = 0;
    std::vector<OracleWarp> warps;
    std::vector<std::vector<int32_t>> bar_open;
    std::vector<OracleBarrierClosed> bar_closed;
    std::vector<OraclePanelSlot> panel_slots;
  };
  struct OracleGrid {
    std::vector<int32_t> preds;
    bool launchable = false;
    int64_t dispatch_ready = -1;
    int64_t dispatched = 0;
    int64_t retired = 0;
    int64_t start = -1;
    int64_t end = -1;
    bool completed = false;
  };
  struct OraclePortSector {
    uint64_t addr = 0;
    bool is_write = false;
    bool new_line = false;
    uint32_t write_mask = 0;
    uint64_t mop_id = 0;
    uint64_t fill_id = 0;
    bool is_ca = false;
  };
  struct OracleMemOp {
    std::size_t sm_idx = 0;
    uint64_t cta_seq = 0;
    int32_t warp_idx = 0;
    int32_t slot = -1;
    uint64_t gen = 0;
    int64_t max_ret = 0;
    int64_t rem_resolutions = 0;
    bool is_cp_async = false;
    bool is_ca = false;
    int32_t panel_slot = 0;
    uint64_t panel_gen = 0;
  };
  struct OracleL1Sec {
    bool valid = false;
    bool ready = false;
    int64_t ready_at = 0;
    uint64_t fill_id = 0;
  };
  struct OracleL1Line {
    uint64_t tag = 0;
    std::array<OracleL1Sec, 4> sectors{};
    bool has_pending_fill(int64_t now) const {
      for (const OracleL1Sec& s : sectors) {
        if (s.valid && (!s.ready || s.ready_at > now)) {
          return true;
        }
      }
      return false;
    }
  };
  struct OracleL1Waiter {
    uint64_t mop_id = 0;
    int64_t hit_floor = 0;
  };
  struct OracleSm {
    int64_t blocks = 0;
    int64_t warps = 0;
    std::vector<int64_t> part_regs;
    int64_t smem = 0;
    int64_t ret_blocks = 0;
    int64_t ret_warps = 0;
    std::vector<int64_t> ret_part_regs;
    int64_t ret_smem = 0;
    uint64_t next_seq = 0;
    std::vector<OracleCta> ctas;
    std::vector<bool> has_last;
    std::vector<uint64_t> last_seq;
    std::vector<int32_t> last_warp;
    std::vector<std::vector<int64_t>> sm_res_free;
    std::vector<std::vector<std::vector<int64_t>>> part_res_free;
    std::vector<OraclePanelEvent> panel_events;
    std::deque<OraclePortSector> port_fifo;
    int64_t port_next_q = 0;
    uint64_t port_retry_at = 0;

    bool l1_enabled = false;
    std::vector<std::vector<OracleL1Line>> l1_sets;
    std::unordered_map<uint64_t, std::vector<OracleL1Waiter>> l1_waiters;
    uint64_t l1_next_fill_id = 1;
    int64_t l1_hits = 0;
    int64_t l1_merges = 0;
    int64_t l1_misses = 0;
  };

  auto l1_active_ways = [&](int64_t smem_used) -> int64_t {
    if (plan.l1.smem_total_bytes <= 0) {
      return 0;
    }
    const int64_t avail = plan.l1.smem_total_bytes - smem_used;
    if (avail <= 0) {
      return 0;
    }
    return std::min<int64_t>(plan.l1.ways, avail / (plan.l1.sets * int64_t{128}));
  };

  auto l1_shrink = [&](OracleSm& sm) {
    if (!sm.l1_enabled) {
      return;
    }
    const std::size_t aw = static_cast<std::size_t>(l1_active_ways(sm.smem));
    for (auto& ways : sm.l1_sets) {
      if (ways.size() > aw) {
        ways.resize(aw);
      }
    }
  };

  auto l1_count_misses = [&](const OracleSm& sm,
                             const std::vector<std::pair<uint64_t, uint32_t>>& secs) -> int64_t {
    if (!sm.l1_enabled) {
      return static_cast<int64_t>(secs.size());
    }
    const int64_t aw = l1_active_ways(sm.smem);
    if (aw == 0) {
      return static_cast<int64_t>(secs.size());
    }
    const uint64_t set_mask = static_cast<uint64_t>(plan.l1.sets - 1);
    int64_t misses = 0;
    for (const auto& sc : secs) {
      const std::size_t sidx = static_cast<std::size_t>((sc.first >> 7) & set_mask);
      const uint64_t tag = sc.first & ~uint64_t{127};
      const std::size_t sec_num = static_cast<std::size_t>((sc.first >> 5) & uint64_t{3});
      const auto& ways = sm.l1_sets[sidx];
      const std::size_t lim = std::min<std::size_t>(ways.size(), static_cast<std::size_t>(aw));
      bool hit = false;
      for (std::size_t wi = 0; wi < lim; ++wi) {
        if (ways[wi].tag == tag) {
          hit = ways[wi].sectors[sec_num].valid;
          break;
        }
      }
      if (!hit) {
        ++misses;
      }
    }
    return misses;
  };

  auto l1_invalidate = [&](OracleSm& sm,
                           const std::vector<std::pair<uint64_t, uint32_t>>& secs) {
    if (!sm.l1_enabled) {
      return;
    }
    const int64_t aw = l1_active_ways(sm.smem);
    if (aw == 0) {
      return;
    }
    const uint64_t set_mask = static_cast<uint64_t>(plan.l1.sets - 1);
    for (const auto& sc : secs) {
      const std::size_t sidx = static_cast<std::size_t>((sc.first >> 7) & set_mask);
      const uint64_t tag = sc.first & ~uint64_t{127};
      const std::size_t sec_num = static_cast<std::size_t>((sc.first >> 5) & uint64_t{3});
      auto& ways = sm.l1_sets[sidx];
      const std::size_t lim = std::min<std::size_t>(ways.size(), static_cast<std::size_t>(aw));
      for (std::size_t wi = 0; wi < lim; ++wi) {
        if (ways[wi].tag == tag) {
          ways[wi].sectors[sec_num] = OracleL1Sec{};
          break;
        }
      }
    }
  };

  std::vector<OracleGrid> grids(plan.grids.size());
  for (std::size_t g = 0; g < plan.grids.size(); ++g) {
    grids[g].preds = plan.grids[g].after;
    for (std::size_t k = 0; k < g; ++k) {
      if (plan.grids[k].stream == plan.grids[g].stream) {
        if (std::find(grids[g].preds.begin(), grids[g].preds.end(), static_cast<int32_t>(k)) ==
            grids[g].preds.end()) {
          grids[g].preds.push_back(static_cast<int32_t>(k));
        }
      }
    }
  }

  const bool has_l1 = (plan.version >= 5 && plan.l1.smem_total_bytes > 0);
  std::vector<OracleSm> sms(static_cast<std::size_t>(p.sms));
  for (OracleSm& sm : sms) {
    sm.part_regs.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.ret_part_regs.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.has_last.assign(static_cast<std::size_t>(p.partitions), false);
    sm.last_seq.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.last_warp.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.sm_res_free.resize(plan.resources.size());
    sm.part_res_free.assign(static_cast<std::size_t>(p.partitions),
                            std::vector<std::vector<int64_t>>(plan.resources.size()));
    for (std::size_t r = 0; r < plan.resources.size(); ++r) {
      if (plan.resources[r].scope == UnitScope::Sm) {
        sm.sm_res_free[r].assign(static_cast<std::size_t>(plan.resources[r].count), 0);
      } else {
        for (int64_t part = 0; part < p.partitions; ++part) {
          sm.part_res_free[static_cast<std::size_t>(part)][r].assign(
              static_cast<std::size_t>(plan.resources[r].count), 0);
        }
      }
    }
    if (has_l1) {
      sm.l1_enabled = true;
      sm.l1_sets.resize(static_cast<std::size_t>(plan.l1.sets));
    }
  }

  auto eval_idx = [&](const IndexSpec& sp, const OracleCta& cta, const OracleWarp& w, int64_t lane) -> int64_t {
    const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(sp.array)];
    int64_t idx = sp.offset + sp.cta * (cta.cta_idx / sp.cta_div) +
                  sp.warp * static_cast<int64_t>(w.warp_idx) + sp.lane * lane;
    for (std::size_t k = 0; k < sp.loop_coeffs.size(); ++k) {
      idx += sp.loop_coeffs[k] * w.stack[k].iter;
    }
    if (idx < 0 || idx >= arr.numel) {
      err = "oracle index OOB";
      return std::numeric_limits<int64_t>::min();
    }
    const std::size_t ui = static_cast<std::size_t>(idx);
    return (arr.dtype == ArrayDtype::Int32) ? static_cast<int64_t>(arr.i32[ui]) : arr.i64[ui];
  };

  auto eval_slot = [&](const SlotSpec& sp, const OracleCta& cta, const OracleWarp& w) -> int32_t {
    const int64_t lt = (sp.loop < 0)
                           ? int64_t{0}
                           : ((w.stack[static_cast<std::size_t>(sp.loop)].iter + sp.offset) %
                              sp.mod);
    const int64_t s = sp.base + sp.warp * static_cast<int64_t>(w.warp_idx) + lt;
    if (s < 0 || s >= static_cast<int64_t>(cta.panel_slots.size())) {
      err = "oracle panel slot OOB";
      return -1;
    }
    return static_cast<int32_t>(s);
  };

  auto coalesce_oracle = [&](const TemplateSpec& tmpl,
                             const OpSpec& op,
                             const OracleCta& cta,
                             const OracleWarp& w,
                             std::vector<std::pair<uint64_t, uint32_t>>& out_secs,
                             int64_t& out_ub) -> bool {
    out_secs.clear();
    int64_t lv = op.mem.lanes;
    if (op.mem.lanes_is_idx) {
      lv = eval_idx(op.mem.lanes_idx, cta, w, 0);
      if (!err.empty()) {
        return false;
      }
      const int64_t max_l = (op.kind == OpKind::CpAsync && op.mem.bytes > 16) ? 1 : 32;
      if (lv < 0 || lv > max_l) {
        err = "oracle dynamic lanes OOB";
        return false;
      }
    }
    const int64_t tiw =
        std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * w.warp_idx));
    const int64_t al = std::min<int64_t>(lv, tiw);
    out_ub = al * op.mem.bytes;
    if (al == 0) {
      return true;
    }
    const BufferSpec& buf = plan.buffers[static_cast<std::size_t>(op.b)];
    int64_t base = buf.base + op.mem.offset + op.mem.cta * cta.cta_idx +
                   op.mem.warp * static_cast<int64_t>(w.warp_idx);
    for (std::size_t k = 0; k < op.mem.loop_coeffs.size(); ++k) {
      base += op.mem.loop_coeffs[k] * w.stack[k].iter;
    }
    for (int64_t l = 0; l < al; ++l) {
      int64_t addr = base + op.mem.lane * l;
      if (op.mem.has_gather) {
        const int64_t gv = eval_idx(op.mem.gather.index, cta, w, l);
        if (!err.empty()) {
          return false;
        }
        if (gv < 0) {
          err = "oracle negative gather";
          return false;
        }
        addr += (gv / op.mem.gather.div_val) * op.mem.gather.mul_q +
                (gv % op.mem.gather.div_val) * op.mem.gather.mul_r;
      }
      if (addr < buf.base || addr + op.mem.bytes > buf.base + buf.bytes) {
        err = "oracle buffer OOB";
        return false;
      }
      const uint64_t ua = static_cast<uint64_t>(addr);
      const uint64_t ue = ua + static_cast<uint64_t>(op.mem.bytes) - uint64_t{1};
      for (uint64_t s = ua >> 5; s <= (ue >> 5); ++s) {
        const uint32_t lo = (s == (ua >> 5)) ? static_cast<uint32_t>(ua & uint64_t{31}) : 0u;
        const uint32_t hi = (s == (ue >> 5)) ? static_cast<uint32_t>(ue & uint64_t{31}) : 31u;
        const uint32_t len = hi - lo + 1u;
        const uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
        out_secs.emplace_back(s << 5, mask);
      }
    }
    std::sort(out_secs.begin(), out_secs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::size_t wr = 0;
    for (std::size_t rd = 0; rd < out_secs.size(); ++rd) {
      if (wr > 0 && out_secs[wr - 1].first == out_secs[rd].first) {
        out_secs[wr - 1].second |= out_secs[rd].second;
      } else {
        out_secs[wr++] = out_secs[rd];
      }
    }
    out_secs.resize(wr);
    return true;
  };

  auto smem_rounds_oracle = [&](const TemplateSpec& tmpl,
                                const OpSpec& op,
                                const OracleCta& cta,
                                const OracleWarp& w,
                                int64_t& rounds_out) -> bool {
    int64_t lv = op.smem.lanes;
    if (op.smem.lanes_is_idx) {
      lv = eval_idx(op.smem.lanes_idx, cta, w, 0);
      if (!err.empty()) {
        return false;
      }
      if (lv < 0 || lv > 32) {
        err = "oracle runtime smem lanes OOB";
        return false;
      }
    }
    const int64_t tiw =
        std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * w.warp_idx));
    const int64_t al = std::min<int64_t>(lv, tiw);
    if (al <= 0) {
      rounds_out = 0;
      return true;
    }
    int64_t base = op.smem.offset + op.smem.warp * static_cast<int64_t>(w.warp_idx);
    for (std::size_t k = 0; k < op.smem.loop_coeffs.size(); ++k) {
      base += op.smem.loop_coeffs[k] * w.stack[k].iter;
    }
    const int64_t wpl = std::max<int64_t>(int64_t{1}, op.smem.bytes / int64_t{4});
    const int64_t lpp = int64_t{32} / wpl;
    const bool dedup = (op.kind == OpKind::SharedLoad);
    int64_t total = 0;
    for (int64_t ph = 0; ph < wpl; ++ph) {
      const int64_t lo = ph * lpp;
      const int64_t hi = std::min<int64_t>(al, (ph + 1) * lpp);
      if (lo >= hi) {
        continue;
      }
      int32_t counts[32]{};
      std::unordered_set<int64_t> seen;
      for (int64_t l = lo; l < hi; ++l) {
        const int64_t addr = base + op.smem.lane * l;
        if (addr < 0) {
          err = "oracle runtime negative smem address";
          return false;
        }
        for (int64_t j = 0; j < wpl; ++j) {
          const int64_t word = (addr + int64_t{4} * j) >> 2;
          if (dedup && !seen.insert(word).second) {
            continue;
          }
          ++counts[static_cast<std::size_t>(word & int64_t{31})];
        }
      }
      int32_t mx = 0;
      for (int32_t c : counts) {
        mx = std::max<int32_t>(mx, c);
      }
      total += mx;
    }
    rounds_out = total;
    return true;
  };

  auto zero_cost = [&](const TemplateSpec& tmpl,
                       OracleSm& sm,
                       OracleCta& cta,
                       OracleWarp& w,
                       int64_t now) -> int {
    if (w.finished) {
      return 0;
    }
    if (w.waiting_barrier) {
      if (now < w.barrier_eligible_at) {
        return 2;
      }
      w.waiting_barrier = false;
      w.barrier_eligible_at = std::numeric_limits<int64_t>::max();
    }
    while (true) {
      while (!w.stack.empty() && w.pc == w.stack.back().end) {
        if (w.stack.back().rem > 0) {
          --w.stack.back().rem;
          ++w.stack.back().iter;
          for (int32_t slot :
               tmpl.ops[static_cast<std::size_t>(w.stack.back().op_idx)].body_slots) {
            w.vis[static_cast<std::size_t>(slot)] = 0;
            ++w.gen[static_cast<std::size_t>(slot)];
          }
          w.pc = w.stack.back().start;
        } else {
          w.stack.pop_back();
        }
      }
      if (w.stack.empty() && w.pc == w.role_end) {
        w.finished = true;
        return 0;
      }
      const OpSpec& op = tmpl.ops[static_cast<std::size_t>(w.pc)];
      if (op.kind == OpKind::Wait) {
        bool ok = true;
        for (int32_t d : op.deps) {
          if (w.vis[static_cast<std::size_t>(d)] == 0) {
            ok = false;
            break;
          }
        }
        if (!ok) {
          return 1;
        }
        ++w.pc;
      } else if (op.kind == OpKind::Loop) {
        int64_t cnt = op.a;
        if (op.d == 1) {
          cnt = eval_idx(op.idx, cta, w, 0);
          if (!err.empty()) {
            return -1;
          }
          if (cnt < 0) {
            err = "oracle negative dynamic loop count";
            return -1;
          }
        }
        if (cnt == 0 || op.b == 0) {
          w.pc += 1 + static_cast<int32_t>(op.b);
        } else {
          for (int32_t slot : op.body_slots) {
            w.vis[static_cast<std::size_t>(slot)] = 0;
            ++w.gen[static_cast<std::size_t>(slot)];
          }
          w.stack.push_back(
              OracleLoop{w.pc, w.pc + 1, w.pc + 1 + static_cast<int32_t>(op.b), 0, cnt - 1});
          w.pc = w.pc + 1;
        }
      } else if (op.kind == OpKind::Barrier) {
        ++w.pc;
        w.waiting_barrier = true;
        w.barrier_eligible_at = std::numeric_limits<int64_t>::max();
        auto& open = cta.bar_open[static_cast<std::size_t>(op.a)];
        open.push_back(w.warp_idx);
        if (static_cast<int64_t>(open.size()) == op.b) {
          cta.bar_closed.push_back(OracleBarrierClosed{op.b, std::move(open)});
          open.clear();
        }
        return 2;
      } else if (op.kind == OpKind::PanelAcquire) {
        const int32_t si = eval_slot(op.slot, cta, w);
        if (si < 0) {
          return -1;
        }
        const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(si)];
        if (ps.gen != w.write_gen[static_cast<std::size_t>(si)] || now < ps.free_at ||
            ps.commit_scheduled) {
          return 1;
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelCommit) {
        const int32_t si = eval_slot(op.slot, cta, w);
        if (si < 0) {
          return -1;
        }
        OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(si)];
        if (ps.gen != w.write_gen[static_cast<std::size_t>(si)] || now < ps.free_at) {
          return 1;
        }
        if (ps.commit_scheduled) {
          err = "oracle panel commit already scheduled";
          return -1;
        }
        if (ps.producers_arrived > 0 &&
            (ps.expected_producers != op.a || ps.expected_readers != op.b)) {
          err = "oracle conflicting panel commit";
          return -1;
        }
        ps.expected_producers = op.a;
        ps.expected_readers = op.b;
        ++w.write_gen[static_cast<std::size_t>(si)];
        ++ps.producers_arrived;
        if (ps.producers_arrived == op.a) {
          ps.commit_scheduled = true;
          ++cta.pending_panel_events;
          sm.panel_events.push_back(OraclePanelEvent{now + 1, 0, cta.seq, si, ps.gen});
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelWait) {
        const int32_t si = eval_slot(op.slot, cta, w);
        if (si < 0) {
          return -1;
        }
        const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(si)];
        if (ps.gen != w.read_gen[static_cast<std::size_t>(si)] || !ps.data_ready) {
          return 1;
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelRelease) {
        const int32_t si = eval_slot(op.slot, cta, w);
        if (si < 0) {
          return -1;
        }
        OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(si)];
        if (ps.gen != w.read_gen[static_cast<std::size_t>(si)] || !ps.committed) {
          return 1;
        }
        if (ps.free_scheduled) {
          err = "oracle panel release already scheduled";
          return -1;
        }
        ++w.read_gen[static_cast<std::size_t>(si)];
        ++ps.readers_arrived;
        if (ps.readers_arrived == ps.expected_readers) {
          ps.free_scheduled = true;
          ++cta.pending_panel_events;
          sm.panel_events.push_back(OraclePanelEvent{now + 1, 2, cta.seq, si, ps.gen});
        }
        ++w.pc;
      } else {
        return 3;
      }
    }
  };

  std::unordered_map<uint64_t, OracleMemOp> pending_mops;
  uint64_t next_mop_id = 0;
  int64_t last_sm = p.sms - 1;
  int64_t next_dispatch_q = 0;
  constexpr int64_t kQ16 = int64_t{65536};
  int64_t resident = 0;

  for (int64_t now = 0; now <= 200000; ++now) {
    // Phase 1: Panel events & token visibility.
    for (OracleSm& sm : sms) {
      std::vector<OraclePanelEvent> rem_pe;
      for (const OraclePanelEvent& ev : sm.panel_events) {
        if (ev.cycle == now) {
          for (OracleCta& cta : sm.ctas) {
            if (cta.seq == ev.cta_seq) {
              OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(ev.slot_idx)];
              if (ev.kind == 0) {
                --cta.pending_panel_events;
                if (ps.gen == ev.gen) {
                  ps.committed = true;
                  ps.data_ready = (ps.pending_copies == 0);
                }
              } else if (ev.kind == 1) {
                --cta.pending_async_ops;
                if (ps.gen == ev.gen) {
                  --ps.pending_copies;
                  ps.data_ready = (ps.committed && ps.pending_copies == 0);
                }
              } else if (ev.kind == 2) {
                --cta.pending_panel_events;
                if (ps.gen == ev.gen) {
                  ps.gen = ev.gen + 1;
                  ps.free_at = now;
                  ps.committed = false;
                  ps.commit_scheduled = false;
                  ps.free_scheduled = false;
                  ps.data_ready = false;
                  ps.producers_arrived = 0;
                  ps.expected_producers = 0;
                  ps.readers_arrived = 0;
                  ps.expected_readers = 0;
                  ps.pending_copies = 0;
                }
              }
              break;
            }
          }
        } else {
          rem_pe.push_back(ev);
        }
      }
      sm.panel_events = std::move(rem_pe);

      for (OracleCta& cta : sm.ctas) {
        for (OracleWarp& w : cta.warps) {
          std::vector<OracleToken> rem;
          for (const OracleToken& tok : w.inflight) {
            if (tok.vis_at == now) {
              --w.pending_count;
              if (tok.slot >= 0 && w.gen[static_cast<std::size_t>(tok.slot)] == tok.gen) {
                w.vis[static_cast<std::size_t>(tok.slot)] = 1;
              }
            } else {
              rem.push_back(tok);
            }
          }
          w.inflight = std::move(rem);
        }
      }
    }

    // Phase 2: Retirement.
    std::size_t done_grids = 0;
    for (OracleSm& sm : sms) {
      std::vector<OracleCta> kept;
      for (OracleCta& cta : sm.ctas) {
        bool all_done = (cta.pending_async_ops == 0 && cta.pending_panel_events == 0);
        if (all_done) {
          for (const OracleWarp& w : cta.warps) {
            if (!w.finished || w.pending_count > 0) {
              all_done = false;
              break;
            }
          }
        }
        if (all_done) {
          --resident;
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(cta.tmpl_idx)];
          sm.ret_blocks += 1;
          sm.ret_warps += tmpl.occupancy.warps_per_cta;
          sm.ret_smem += tmpl.occupancy.smem_per_cta;
          for (const OracleWarp& w : cta.warps) {
            sm.ret_part_regs[static_cast<std::size_t>(w.partition)] += tmpl.occupancy.reg_per_warp;
          }
          OracleGrid& gr = grids[static_cast<std::size_t>(cta.grid_idx)];
          ++gr.retired;
          if (gr.retired == plan.grids[static_cast<std::size_t>(cta.grid_idx)].ctas) {
            gr.completed = true;
            gr.end = now;
          }
        } else {
          kept.push_back(std::move(cta));
        }
      }
      sm.ctas = std::move(kept);
    }
    for (const OracleGrid& gr : grids) {
      if (gr.completed) {
        ++done_grids;
      }
    }
    if (done_grids == grids.size()) {
      out.cycles = now;
      for (std::size_t g = 0; g < grids.size(); ++g) {
        out.grids[g].start = grids[g].start;
        out.grids[g].end = grids[g].end;
      }
      for (const OracleSm& sm : sms) {
        out.memory.l1_hits += sm.l1_hits;
        out.memory.l1_merges += sm.l1_merges;
        out.memory.l1_misses += sm.l1_misses;
      }
      out.memory.dram_read_sectors = static_cast<int64_t>(l2.dram_reads());
      out.memory.dram_write_sectors = static_cast<int64_t>(l2.dram_writes());
      return true;
    }

    // Phase 3: Grid launch.
    const int64_t earliest_launch = plan.graph_launch ? p.graph_launch_cycles : int64_t{0};
    if (now >= earliest_launch) {
      for (std::size_t g = 0; g < grids.size(); ++g) {
        if (!grids[g].launchable) {
          bool ok = true;
          for (int32_t pr : grids[g].preds) {
            if (!grids[static_cast<std::size_t>(pr)].completed) {
              ok = false;
              break;
            }
          }
          if (ok) {
            grids[g].launchable = true;
            grids[g].dispatch_ready = now + p.grid_launch_cycles;
          }
        }
      }
    }

    // Phase 4: CTA dispatch.
    const int64_t cycle_start_q = now * kQ16;
    const int64_t cycle_end_q = (now + int64_t{1}) * kQ16;
    for (std::size_t g = 0; g < grids.size(); ++g) {
      OracleGrid& gr = grids[g];
      if (!gr.launchable || gr.dispatch_ready > now) {
        continue;
      }
      const GridSpec& gs = plan.grids[g];
      const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(gs.template_idx)];
      while (next_dispatch_q < cycle_end_q && gr.dispatched < gs.ctas) {
        int64_t chosen = -1;
        std::vector<int64_t> best_regs;
        std::vector<int32_t> best_parts;
        const int64_t regs_per_part = p.regs_per_sm / p.partitions;
        for (int64_t off = 1; off <= p.sms; ++off) {
          const int64_t s = (last_sm + off) % p.sms;
          const OracleSm& sm = sms[static_cast<std::size_t>(s)];
          if (sm.blocks + 1 > p.max_blocks_per_sm ||
              sm.warps + tmpl.occupancy.warps_per_cta > p.max_warps_per_sm ||
              sm.smem + tmpl.occupancy.smem_per_cta > p.smem_per_sm) {
            continue;
          }
          std::vector<int64_t> temp = sm.part_regs;
          std::vector<int32_t> wparts(static_cast<std::size_t>(tmpl.occupancy.warps_per_cta));
          bool fits = true;
          for (int64_t w = 0; w < tmpl.occupancy.warps_per_cta; ++w) {
            int64_t bp = 0;
            for (int64_t q = 1; q < p.partitions; ++q) {
              if (temp[static_cast<std::size_t>(q)] < temp[static_cast<std::size_t>(bp)]) {
                bp = q;
              }
            }
            if (temp[static_cast<std::size_t>(bp)] + tmpl.occupancy.reg_per_warp > regs_per_part) {
              fits = false;
              break;
            }
            temp[static_cast<std::size_t>(bp)] += tmpl.occupancy.reg_per_warp;
            wparts[static_cast<std::size_t>(w)] = static_cast<int32_t>(bp);
          }
          if (fits) {
            chosen = s;
            best_regs = std::move(temp);
            best_parts = std::move(wparts);
            break;
          }
        }
        if (chosen < 0) {
          break;
        }
        OracleSm& sm = sms[static_cast<std::size_t>(chosen)];
        sm.blocks += 1;
        sm.warps += tmpl.occupancy.warps_per_cta;
        sm.part_regs = std::move(best_regs);
        sm.smem += tmpl.occupancy.smem_per_cta;
        l1_shrink(sm);
        OracleCta cta;
        cta.grid_idx = static_cast<int32_t>(g);
        cta.tmpl_idx = gs.template_idx;
        cta.cta_idx = gr.dispatched;
        cta.seq = sm.next_seq++;
        cta.eligible_at = now + p.cta_launch_cycles;
        cta.bar_open.resize(static_cast<std::size_t>(p.barriers_per_cta));
        cta.panel_slots.resize(static_cast<std::size_t>(tmpl.panel_slots));
        int32_t widx = 0;
        for (std::size_t r_idx = 0; r_idx < tmpl.roles.size(); ++r_idx) {
          const RoleSpec& r = tmpl.roles[r_idx];
          for (int64_t k = 0; k < r.warps; ++k) {
            OracleWarp w;
            w.warp_idx = widx;
            w.role_idx = static_cast<int32_t>(r_idx);
            w.partition = best_parts[static_cast<std::size_t>(widx)];
            ++widx;
            w.pc = static_cast<int32_t>(r.first_op);
            w.role_end = static_cast<int32_t>(r.first_op + r.op_count);
            w.vis.assign(static_cast<std::size_t>(r.token_slots), 0);
            w.gen.assign(static_cast<std::size_t>(r.token_slots), 0);
            w.write_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
            w.read_gen.assign(static_cast<std::size_t>(tmpl.panel_slots), 0);
            cta.warps.push_back(std::move(w));
          }
        }
        sm.ctas.push_back(std::move(cta));
        last_sm = chosen;
        next_dispatch_q = std::max<int64_t>(next_dispatch_q, cycle_start_q) + p.cta_dispatch_q16;
        ++out.ctas_per_sm[static_cast<std::size_t>(chosen)];
        ++resident;
        if (gr.start < 0) {
          gr.start = now;
        }
        ++gr.dispatched;
      }
      if (next_dispatch_q >= cycle_end_q) {
        break;
      }
    }
    if (resident > out.peak_resident_ctas) {
      out.peak_resident_ctas = resident;
    }

    // Phase 5: Barrier release.
    for (OracleSm& sm : sms) {
      for (OracleCta& cta : sm.ctas) {
        for (const OracleBarrierClosed& cl : cta.bar_closed) {
          const int64_t rel_at =
              now + p.barrier_release_cycles + p.barrier_cycles_per_warp * cl.warps;
          for (int32_t widx : cl.waiters) {
            cta.warps[static_cast<std::size_t>(widx)].barrier_eligible_at = rel_at;
          }
        }
        cta.bar_closed.clear();
      }
    }

    // Phase 6: Issue.
    std::vector<std::pair<uint64_t, uint32_t>> secs;
    for (std::size_t s = 0; s < sms.size(); ++s) {
      OracleSm& sm = sms[s];
      for (int64_t part = 0; part < p.partitions; ++part) {
        struct Ref {
          OracleCta* cta;
          OracleWarp* w;
        };
        std::vector<Ref> elig;
        for (OracleCta& cta : sm.ctas) {
          for (OracleWarp& w : cta.warps) {
            if (w.finished || w.partition != part) {
              continue;
            }
            if (now < cta.eligible_at) {
              ++out.templates[static_cast<std::size_t>(cta.tmpl_idx)].stalls.launch;
              continue;
            }
            elig.push_back(Ref{&cta, &w});
          }
        }
        if (p.arbitration == Arbitration::RoundRobin &&
            sm.has_last[static_cast<std::size_t>(part)] && elig.size() > 1) {
          const uint64_t lseq = sm.last_seq[static_cast<std::size_t>(part)];
          const int32_t lw = sm.last_warp[static_cast<std::size_t>(part)];
          auto it = std::find_if(elig.begin(), elig.end(), [&](const Ref& r) {
            if (r.cta->seq != lseq) {
              return r.cta->seq > lseq;
            }
            return r.w->warp_idx > lw;
          });
          std::rotate(elig.begin(), it, elig.end());
        }
        int64_t slots = p.issue_per_partition;
        for (const Ref& ref : elig) {
          OracleCta& cta = *ref.cta;
          OracleWarp& w = *ref.w;
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(cta.tmpl_idx)];
          StallTotals& st = out.templates[static_cast<std::size_t>(cta.tmpl_idx)].stalls;
          const int res = zero_cost(tmpl, sm, cta, w, now);
          if (res < 0) {
            return false;
          }
          if (res == 0) {
            continue;
          }
          if (res == 1) {
            ++st.dependency;
            continue;
          }
          if (res == 2) {
            ++st.barrier;
            continue;
          }
          const OpSpec& op = tmpl.ops[static_cast<std::size_t>(w.pc)];
          bool dep = false;
          if (w.group_idx == 0) {
            for (int32_t d : op.deps) {
              if (w.vis[static_cast<std::size_t>(d)] == 0) {
                dep = true;
                break;
              }
            }
          }
          if (dep) {
            ++st.dependency;
            continue;
          }
          const bool is_mem = (op.kind == OpKind::Load || op.kind == OpKind::Store ||
                               op.kind == OpKind::CpAsync);
          const bool is_smem = (op.kind == OpKind::SharedLoad ||
                                op.kind == OpKind::SharedStore || op.kind == OpKind::Atomic);
          int64_t ub = 0;
          int32_t cp_slot = -1;
          const bool is_ca_load = (op.kind == OpKind::Load && op.d == 1 && sm.l1_enabled);
          if (is_mem) {
            if (op.kind == OpKind::CpAsync) {
              cp_slot = eval_slot(op.slot, cta, w);
              if (cp_slot < 0) {
                return false;
              }
              const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(cp_slot)];
              if (ps.gen != w.write_gen[static_cast<std::size_t>(cp_slot)] || now < ps.free_at ||
                  ps.commit_scheduled) {
                err = "oracle cp_async panel ownership violation";
                return false;
              }
            }
            if (!coalesce_oracle(tmpl, op, cta, w, secs, ub)) {
              return false;
            }
            const int64_t needed_slots =
                is_ca_load ? l1_count_misses(sm, secs) : static_cast<int64_t>(secs.size());
            if (needed_slots > 0 &&
                static_cast<int64_t>(sm.port_fifo.size()) + needed_slots > mp.sm_queue_sectors) {
              ++st.memory_queue;
              continue;
            }
          }
          const std::size_t uidx = static_cast<std::size_t>(op.a);
          const UnitSpec& unit = plan.units[uidx];
          const std::size_t ridx = static_cast<std::size_t>(unit.resource_id);
          int64_t eff_int = unit.interval;
          int64_t eff_lat = unit.latency;
          if (is_smem) {
            if (w.group_idx == 0) {
              int64_t rounds = 0;
              if (!smem_rounds_oracle(tmpl, op, cta, w, rounds)) {
                return false;
              }
              w.smem_eff_int = std::max<int64_t>(unit.interval, rounds);
              w.smem_eff_lat = unit.latency + (w.smem_eff_int - unit.interval);
            }
            eff_int = w.smem_eff_int;
            eff_lat = w.smem_eff_lat;
          }
          std::vector<int64_t>& free_vec =
              (unit.scope == UnitScope::Sm)
                  ? sm.sm_res_free[ridx]
                  : sm.part_res_free[static_cast<std::size_t>(part)][ridx];
          int32_t inst = -1;
          for (std::size_t i = 0; i < free_vec.size(); ++i) {
            if (free_vec[i] <= now) {
              inst = static_cast<int32_t>(i);
              break;
            }
          }
          if (inst < 0) {
            ++st.unit_busy;
            continue;
          }
          if (slots == 0) {
            ++st.issue_slot;
            continue;
          }
          --slots;
          free_vec[static_cast<std::size_t>(inst)] = now + eff_int;
          sm.has_last[static_cast<std::size_t>(part)] = true;
          sm.last_seq[static_cast<std::size_t>(part)] = cta.seq;
          sm.last_warp[static_cast<std::size_t>(part)] = w.warp_idx;
          ++st.issued;
          if (!is_mem) {
            ++w.group_idx;
            if (w.group_idx == op.b) {
              if (op.c >= 0) {
                const int32_t slot = static_cast<int32_t>(op.c);
                ++w.pending_count;
                w.inflight.push_back(
                    OracleToken{now + eff_lat, slot, w.gen[static_cast<std::size_t>(slot)]});
              }
              ++w.pc;
              w.group_idx = 0;
              if (zero_cost(tmpl, sm, cta, w, now) < 0) {
                return false;
              }
            }
          } else {
            out.memory.useful_bytes += ub;
            if (op.kind == OpKind::CpAsync) {
              if (op.c >= 0) {
                const int32_t slot = static_cast<int32_t>(op.c);
                ++w.pending_count;
                w.inflight.push_back(
                    OracleToken{now + unit.latency, slot, w.gen[static_cast<std::size_t>(slot)]});
              }
              OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(cp_slot)];
              ++ps.pending_copies;
              ++cta.pending_async_ops;
              if (secs.empty()) {
                sm.panel_events.push_back(
                    OraclePanelEvent{now + unit.latency, 1, cta.seq, cp_slot, ps.gen});
              } else {
                const uint64_t mid = next_mop_id++;
                OracleMemOp mop;
                mop.sm_idx = s;
                mop.cta_seq = cta.seq;
                mop.warp_idx = w.warp_idx;
                mop.slot = -1;
                mop.rem_resolutions = static_cast<int64_t>(secs.size());
                mop.is_cp_async = true;
                mop.panel_slot = cp_slot;
                mop.panel_gen = ps.gen;
                pending_mops.emplace(mid, mop);
                for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
                  const auto& sc = secs[s_idx];
                  const bool nl = (s_idx == 0) ||
                                  ((sc.first & ~uint64_t{127}) !=
                                   (secs[s_idx - 1].first & ~uint64_t{127}));
                  sm.port_fifo.push_back(
                      OraclePortSector{sc.first, false, nl, sc.second, mid, 0, false});
                }
              }
            } else {
              ++w.pending_count;
              const int32_t tslot = static_cast<int32_t>(op.c);
              const uint64_t tgen = (op.c >= 0) ? w.gen[static_cast<std::size_t>(op.c)] : uint64_t{0};
              if (secs.empty()) {
                w.inflight.push_back(OracleToken{now + unit.latency, tslot, tgen});
              } else if (is_ca_load) {
                const int64_t aw = l1_active_ways(sm.smem);
                if (aw == 0) {
                  sm.l1_misses += static_cast<int64_t>(secs.size());
                  const uint64_t mid = next_mop_id++;
                  OracleMemOp mop;
                  mop.sm_idx = s;
                  mop.cta_seq = cta.seq;
                  mop.warp_idx = w.warp_idx;
                  mop.slot = tslot;
                  mop.gen = tgen;
                  mop.rem_resolutions = static_cast<int64_t>(secs.size());
                  pending_mops.emplace(mid, mop);
                  for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
                    const auto& sc = secs[s_idx];
                    const bool nl = (s_idx == 0) ||
                                    ((sc.first & ~uint64_t{127}) !=
                                     (secs[s_idx - 1].first & ~uint64_t{127}));
                    sm.port_fifo.push_back(
                        OraclePortSector{sc.first, false, nl, sc.second, mid, 0, false});
                  }
                } else {
                  const uint64_t mid = next_mop_id++;
                  OracleMemOp mop;
                  mop.sm_idx = s;
                  mop.cta_seq = cta.seq;
                  mop.warp_idx = w.warp_idx;
                  mop.slot = tslot;
                  mop.gen = tgen;
                  mop.is_ca = true;
                  const uint64_t set_mask = static_cast<uint64_t>(plan.l1.sets - 1);
                  const int64_t hit_floor = now + plan.l1.hit_cycles;
                  std::vector<std::pair<uint64_t, uint32_t>> miss_secs;
                  for (const auto& sc : secs) {
                    const std::size_t sidx = static_cast<std::size_t>((sc.first >> 7) & set_mask);
                    const uint64_t tag = sc.first & ~uint64_t{127};
                    const std::size_t sec_num =
                        static_cast<std::size_t>((sc.first >> 5) & uint64_t{3});
                    auto& ways = sm.l1_sets[sidx];
                    int32_t found = -1;
                    const int32_t lim = static_cast<int32_t>(
                        std::min<std::size_t>(ways.size(), static_cast<std::size_t>(aw)));
                    for (int32_t wi = 0; wi < lim; ++wi) {
                      if (ways[static_cast<std::size_t>(wi)].tag == tag) {
                        found = wi;
                        break;
                      }
                    }
                    if (found >= 0 &&
                        ways[static_cast<std::size_t>(found)].sectors[sec_num].valid) {
                      OracleL1Line ln = ways[static_cast<std::size_t>(found)];
                      ways.erase(ways.begin() + found);
                      ways.insert(ways.begin(), ln);
                      const OracleL1Sec& lsec = ways[0].sectors[sec_num];
                      if (lsec.ready && lsec.ready_at <= now) {
                        ++sm.l1_hits;
                        mop.max_ret = std::max<int64_t>(mop.max_ret, hit_floor);
                      } else {
                        ++sm.l1_merges;
                        if (lsec.ready) {
                          mop.max_ret =
                              std::max<int64_t>(mop.max_ret, std::max<int64_t>(hit_floor, lsec.ready_at));
                        } else {
                          sm.l1_waiters[lsec.fill_id].push_back(OracleL1Waiter{mid, hit_floor});
                          ++mop.rem_resolutions;
                        }
                      }
                    } else {
                      miss_secs.push_back(sc);
                    }
                  }
                  bool has_prev = false;
                  uint64_t prev_line = 0;
                  for (const auto& sc : miss_secs) {
                    ++sm.l1_misses;
                    const std::size_t sidx = static_cast<std::size_t>((sc.first >> 7) & set_mask);
                    const uint64_t tag = sc.first & ~uint64_t{127};
                    const std::size_t sec_num =
                        static_cast<std::size_t>((sc.first >> 5) & uint64_t{3});
                    auto& ways = sm.l1_sets[sidx];
                    int32_t found = -1;
                    const int32_t lim = static_cast<int32_t>(
                        std::min<std::size_t>(ways.size(), static_cast<std::size_t>(aw)));
                    for (int32_t wi = 0; wi < lim; ++wi) {
                      if (ways[static_cast<std::size_t>(wi)].tag == tag) {
                        found = wi;
                        break;
                      }
                    }
                    OracleL1Line* tline = nullptr;
                    if (found >= 0) {
                      OracleL1Line ln = ways[static_cast<std::size_t>(found)];
                      ways.erase(ways.begin() + found);
                      ways.insert(ways.begin(), ln);
                      tline = &ways[0];
                    } else if (ways.size() < static_cast<std::size_t>(aw)) {
                      ways.insert(ways.begin(), OracleL1Line{tag, {}});
                      tline = &ways[0];
                    } else {
                      int32_t vpos = -1;
                      for (int32_t wi = static_cast<int32_t>(ways.size()) - 1; wi >= 0; --wi) {
                        if (!ways[static_cast<std::size_t>(wi)].has_pending_fill(now)) {
                          vpos = wi;
                          break;
                        }
                      }
                      if (vpos >= 0) {
                        ways.erase(ways.begin() + vpos);
                        ways.insert(ways.begin(), OracleL1Line{tag, {}});
                        tline = &ways[0];
                      }
                    }
                    uint64_t fid = 0;
                    if (tline != nullptr) {
                      fid = sm.l1_next_fill_id++;
                      tline->sectors[sec_num] = OracleL1Sec{true, false, 0, fid};
                    }
                    const bool nl = !has_prev || (tag != prev_line);
                    has_prev = true;
                    prev_line = tag;
                    ++mop.rem_resolutions;
                    sm.port_fifo.push_back(
                        OraclePortSector{sc.first, false, nl, sc.second, mid, fid, true});
                  }
                  if (mop.rem_resolutions == 0) {
                    w.inflight.push_back(OracleToken{mop.max_ret, mop.slot, mop.gen});
                  } else {
                    pending_mops.emplace(mid, mop);
                  }
                }
              } else {
                const bool is_w = (op.kind == OpKind::Store);
                if (is_w) {
                  l1_invalidate(sm, secs);
                }
                const uint64_t mid = next_mop_id++;
                OracleMemOp mop;
                mop.sm_idx = s;
                mop.cta_seq = cta.seq;
                mop.warp_idx = w.warp_idx;
                mop.slot = tslot;
                mop.gen = tgen;
                mop.rem_resolutions = static_cast<int64_t>(secs.size());
                pending_mops.emplace(mid, mop);
                for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
                  const auto& sc = secs[s_idx];
                  const bool nl = (s_idx == 0) ||
                                  ((sc.first & ~uint64_t{127}) !=
                                   (secs[s_idx - 1].first & ~uint64_t{127}));
                  sm.port_fifo.push_back(
                      OraclePortSector{sc.first, is_w, nl, sc.second, mid, 0, false});
                }
              }
            }
            ++w.pc;
            w.group_idx = 0;
            if (zero_cost(tmpl, sm, cta, w, now) < 0) {
              return false;
            }
          }
        }
      }
    }

    // Phase 6b: SM ports in ascending SM index order.
    const uint64_t now_u = static_cast<uint64_t>(now);
    auto finish_mop_resolution = [&](OracleMemOp& mop, uint64_t mid, int64_t ret_cyc) {
      mop.max_ret = std::max<int64_t>(mop.max_ret, ret_cyc);
      --mop.rem_resolutions;
      if (mop.rem_resolutions == 0) {
        if (mop.is_cp_async) {
          sms[mop.sm_idx].panel_events.push_back(
              OraclePanelEvent{mop.max_ret, 1, mop.cta_seq, mop.panel_slot, mop.panel_gen});
        } else {
          for (OracleCta& cta : sms[mop.sm_idx].ctas) {
            if (cta.seq == mop.cta_seq) {
              cta.warps[static_cast<std::size_t>(mop.warp_idx)].inflight.push_back(
                  OracleToken{mop.max_ret, mop.slot, mop.gen});
              break;
            }
          }
        }
        pending_mops.erase(mid);
      }
    };
    for (std::size_t s = 0; s < sms.size(); ++s) {
      OracleSm& sm = sms[s];
      while (!sm.port_fifo.empty() && now_u >= sm.port_retry_at && sm.port_next_q < cycle_end_q) {
        const OraclePortSector front = sm.port_fifo.front();
        const memory::Answer ans =
            l2.access(now_u, front.addr, front.is_write, front.write_mask);
        if (ans.outcome == memory::Outcome::Retry) {
          ++out.memory.retries;
          sm.port_retry_at = ans.ready;
          break;
        }
        sm.port_next_q = std::max<int64_t>(sm.port_next_q, cycle_start_q) + mp.sm_sector_q16 +
                         (front.new_line ? mp.sm_line_q16 : int64_t{0});
        if (front.is_write) {
          ++out.memory.store_sectors;
        } else {
          ++out.memory.load_sectors;
        }
        if (ans.outcome == memory::Outcome::Hit) {
          ++out.memory.l2_hits;
        } else if (ans.outcome == memory::Outcome::Merge) {
          ++out.memory.l2_merges;
        } else {
          ++out.memory.l2_misses;
        }
        const int64_t rc = static_cast<int64_t>(ans.ready) + mp.return_cycles;
        auto mit = pending_mops.find(front.mop_id);
        if (mit != pending_mops.end()) {
          finish_mop_resolution(mit->second, front.mop_id, rc);
        }
        if (front.fill_id != uint64_t{0}) {
          const int64_t aw = l1_active_ways(sm.smem);
          if (aw > 0) {
            const uint64_t set_mask = static_cast<uint64_t>(plan.l1.sets - 1);
            const std::size_t sidx = static_cast<std::size_t>((front.addr >> 7) & set_mask);
            const uint64_t tag = front.addr & ~uint64_t{127};
            const std::size_t sec_num = static_cast<std::size_t>((front.addr >> 5) & uint64_t{3});
            auto& ways = sm.l1_sets[sidx];
            const std::size_t lim = std::min<std::size_t>(ways.size(), static_cast<std::size_t>(aw));
            for (std::size_t wi = 0; wi < lim; ++wi) {
              if (ways[wi].tag == tag) {
                OracleL1Sec& lsec = ways[wi].sectors[sec_num];
                if (lsec.valid && lsec.fill_id == front.fill_id) {
                  lsec.ready = true;
                  lsec.ready_at = rc;
                }
                break;
              }
            }
          }
          auto wit = sm.l1_waiters.find(front.fill_id);
          if (wit != sm.l1_waiters.end()) {
            const auto ws = std::move(wit->second);
            sm.l1_waiters.erase(wit);
            for (const OracleL1Waiter& wtr : ws) {
              auto wmit = pending_mops.find(wtr.mop_id);
              if (wmit != pending_mops.end()) {
                finish_mop_resolution(wmit->second, wtr.mop_id,
                                      std::max<int64_t>(wtr.hit_floor, rc));
              }
            }
          }
        }
        sm.port_fifo.pop_front();
      }
    }

    // End of cycle return + deadlock detection.
    bool has_future = !pending_mops.empty();
    for (OracleSm& sm : sms) {
      if (sm.ret_blocks > 0) {
        has_future = true;
      }
      sm.blocks -= sm.ret_blocks;
      sm.warps -= sm.ret_warps;
      sm.smem -= sm.ret_smem;
      sm.ret_blocks = 0;
      sm.ret_warps = 0;
      sm.ret_smem = 0;
      for (int64_t part = 0; part < p.partitions; ++part) {
        sm.part_regs[static_cast<std::size_t>(part)] -=
            sm.ret_part_regs[static_cast<std::size_t>(part)];
        sm.ret_part_regs[static_cast<std::size_t>(part)] = 0;
      }
      if (!sm.panel_events.empty() || !sm.port_fifo.empty()) {
        has_future = true;
      }
    }
    if (!has_future && now < earliest_launch) {
      has_future = true;
    }
    if (!has_future) {
      for (const OracleGrid& gr : grids) {
        if (gr.launchable && gr.dispatch_ready > now) {
          has_future = true;
          break;
        }
      }
    }
    if (!has_future) {
      const int64_t regs_per_part = p.regs_per_sm / p.partitions;
      for (std::size_t g = 0; g < grids.size() && !has_future; ++g) {
        const OracleGrid& gr = grids[g];
        const GridSpec& gs = plan.grids[g];
        if (gr.launchable && gr.dispatch_ready <= now && gr.dispatched < gs.ctas) {
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(gs.template_idx)];
          for (const OracleSm& sm : sms) {
            if (sm.blocks + 1 > p.max_blocks_per_sm ||
                sm.warps + tmpl.occupancy.warps_per_cta > p.max_warps_per_sm ||
                sm.smem + tmpl.occupancy.smem_per_cta > p.smem_per_sm) {
              continue;
            }
            std::vector<int64_t> temp = sm.part_regs;
            bool fits = true;
            for (int64_t w = 0; w < tmpl.occupancy.warps_per_cta; ++w) {
              int64_t bp = 0;
              for (int64_t q = 1; q < p.partitions; ++q) {
                if (temp[static_cast<std::size_t>(q)] < temp[static_cast<std::size_t>(bp)]) {
                  bp = q;
                }
              }
              if (temp[static_cast<std::size_t>(bp)] + tmpl.occupancy.reg_per_warp > regs_per_part) {
                fits = false;
                break;
              }
              temp[static_cast<std::size_t>(bp)] += tmpl.occupancy.reg_per_warp;
            }
            if (fits) {
              has_future = true;
              break;
            }
          }
        }
      }
    }
    if (!has_future) {
      for (const OracleSm& sm : sms) {
        for (const auto& lst : sm.sm_res_free) {
          for (int64_t ft : lst) {
            if (ft > now) {
              has_future = true;
              break;
            }
          }
        }
        for (const auto& pl : sm.part_res_free) {
          for (const auto& lst : pl) {
            for (int64_t ft : lst) {
              if (ft > now) {
                has_future = true;
                break;
              }
            }
          }
        }
        for (const OracleCta& cta : sm.ctas) {
          if (cta.eligible_at > now) {
            has_future = true;
          }
          bool ready_to_retire = (cta.pending_async_ops == 0 && cta.pending_panel_events == 0);
          for (const OracleWarp& w : cta.warps) {
            if (!w.finished || w.pending_count > 0) {
              ready_to_retire = false;
            }
            if (!w.inflight.empty() ||
                (w.waiting_barrier && w.barrier_eligible_at < std::numeric_limits<int64_t>::max())) {
              has_future = true;
            }
          }
          if (ready_to_retire) {
            has_future = true;
          }
        }
      }
    }
    if (!has_future) {
      err = "oracle deadlock at cycle " + std::to_string(now) + ": all remaining warps blocked";
      return false;
    }
  }
  err = "oracle cycle limit exceeded";
  return false;
}

}  // namespace v5_detail

inline void run_v5_tests(int& failures) {
  auto check_true = [&](bool cond, const std::string& label) {
    if (!cond) {
      std::cerr << "FAIL [v5]: " << label << '\n';
      ++failures;
    }
  };
  auto check_eq = [&](const auto& actual, const auto& expected, const std::string& label) {
    if (!(actual == expected)) {
      std::cerr << "FAIL [v5]: " << label << " (actual=" << actual << ", expected=" << expected
                << ")\n";
      ++failures;
    }
  };
  auto must_parse_dir = [&](const std::string& text,
                            const std::string& arrays_dir,
                            const std::string& label) -> LoweredPlan {
    std::istringstream iss(text);
    LoweredPlan plan;
    std::string err;
    if (!parse_lowered_stream(iss, arrays_dir, plan, err)) {
      std::cerr << "FAIL [v5]: parse failed for " << label << ": " << err << '\n';
      ++failures;
    }
    return plan;
  };
  auto check_rejects_dir = [&](const std::string& text,
                               const std::string& arrays_dir,
                               const std::string& label) {
    std::istringstream iss(text);
    LoweredPlan plan;
    std::string err;
    if (parse_lowered_stream(iss, arrays_dir, plan, err)) {
      std::cerr << "FAIL [v5]: expected rejection for " << label << ", but parse succeeded\n";
      ++failures;
    }
  };
  auto verify_v5_oracle = [&](const LoweredPlan& plan,
                              const EngineOutput& actual,
                              const std::string& label) {
    EngineOutput oracle_out;
    std::string oerr;
    if (!v5_detail::run_v5_cycle_stepped_oracle(plan, oracle_out, oerr)) {
      std::cerr << "FAIL [v5]: oracle failed for " << label << ": " << oerr << '\n';
      ++failures;
      return;
    }
    check_eq(actual.emit_v3_output, oracle_out.emit_v3_output, label + ": emit_v3_output");
    check_eq(actual.cycles, oracle_out.cycles, label + ": cycles");
    check_eq(actual.peak_resident_ctas, oracle_out.peak_resident_ctas, label + ": peak_res");
    check_eq(actual.grids.size(), oracle_out.grids.size(), label + ": grid_count");
    for (std::size_t g = 0; g < actual.grids.size() && g < oracle_out.grids.size(); ++g) {
      check_eq(actual.grids[g].start, oracle_out.grids[g].start,
               label + ": grid[" + std::to_string(g) + "].start");
      check_eq(actual.grids[g].end, oracle_out.grids[g].end,
               label + ": grid[" + std::to_string(g) + "].end");
    }
    check_eq(actual.templates.size(), oracle_out.templates.size(), label + ": tmpl_count");
    for (std::size_t t = 0; t < actual.templates.size() && t < oracle_out.templates.size(); ++t) {
      const StallTotals& a = actual.templates[t].stalls;
      const StallTotals& b = oracle_out.templates[t].stalls;
      check_eq(a.launch, b.launch, label + ": t" + std::to_string(t) + ".launch");
      check_eq(a.issued, b.issued, label + ": t" + std::to_string(t) + ".issued");
      check_eq(a.dependency, b.dependency, label + ": t" + std::to_string(t) + ".dep");
      check_eq(a.barrier, b.barrier, label + ": t" + std::to_string(t) + ".bar");
      check_eq(a.memory_queue, b.memory_queue, label + ": t" + std::to_string(t) + ".memq");
      check_eq(a.unit_busy, b.unit_busy, label + ": t" + std::to_string(t) + ".ub");
      check_eq(a.issue_slot, b.issue_slot, label + ": t" + std::to_string(t) + ".slot");
    }
    check_eq(actual.ctas_per_sm.size(), oracle_out.ctas_per_sm.size(), label + ": sms");
    for (std::size_t s = 0; s < actual.ctas_per_sm.size() && s < oracle_out.ctas_per_sm.size(); ++s) {
      check_eq(actual.ctas_per_sm[s], oracle_out.ctas_per_sm[s],
               label + ": sm[" + std::to_string(s) + "]");
    }
    const MemoryTotals& ma = actual.memory;
    const MemoryTotals& mb = oracle_out.memory;
    check_eq(ma.l1_hits, mb.l1_hits, label + ": l1_hits");
    check_eq(ma.l1_merges, mb.l1_merges, label + ": l1_merges");
    check_eq(ma.l1_misses, mb.l1_misses, label + ": l1_misses");
    check_eq(ma.useful_bytes, mb.useful_bytes, label + ": useful_bytes");
    check_eq(ma.load_sectors, mb.load_sectors, label + ": load_sectors");
    check_eq(ma.store_sectors, mb.store_sectors, label + ": store_sectors");
    check_eq(ma.l2_hits, mb.l2_hits, label + ": l2_hits");
    check_eq(ma.l2_merges, mb.l2_merges, label + ": l2_merges");
    check_eq(ma.l2_misses, mb.l2_misses, label + ": l2_misses");
    check_eq(ma.retries, mb.retries, label + ": retries");
    check_eq(ma.dram_read_sectors, mb.dram_read_sectors, label + ": dram_read");
    check_eq(ma.dram_write_sectors, mb.dram_write_sectors, label + ": dram_write");
  };

  detail::TempDir tmp;
  const std::string dir_str = tmp.path.string();
  const std::string h_dyn = detail::write_i32_array_file(tmp.path / "dyn.bin", {1, 2});
  const std::string h_oob33 = detail::write_i32_array_file(tmp.path / "oob33.bin", {33});
  const std::string h_neg = detail::write_i32_array_file(tmp.path / "neg.bin", {-1});

  // -------------------------------------------------------------------------
  // 1. Reader validations (v5 l1 / unit resource_id / op 11..14 / d=1 / smem / cross-version)
  // -------------------------------------------------------------------------
  {
    const std::string base_v5 =
        v5_detail::make_base_v5_prefix() +
        "arrays 1\n"
        "array 0 2 " +
        h_dyn +
        " dyn.bin\n"
        "buffers 1\nbuffer 0 512\n"
        "templates 1\ntemplate 64 32 0 0 0 2 4\nrole 1 0 3\nrole 1 3 1\n"
        "op 11 0 1 0 0 0\n"
        "op 12 1 1 -1 0 1 0\nsmem 4 1 0 0 0 4 0\nidx 0 0 0 1 0 0 0\n"
        "op 14 1 1 -1 0 0\nsmem 4 0 4 0 0 4 0\n"
        "op 4 0 0 -1 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan parsed = must_parse_dir(base_v5, dir_str, "valid base v5");
    check_eq(parsed.version, 5, "v5 version == 5");
    check_eq(parsed.resources.size(), std::size_t{1}, "shared resource collapsed to 1 pool");

    auto replace_once = [&](const std::string& src, const std::string& from, const std::string& to) {
      const std::size_t pos = src.find(from);
      check_true(pos != std::string::npos, "replace_once found: " + from);
      std::string res = src;
      res.replace(pos, from.size(), to);
      return res;
    };

    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2\n", ""), dir_str, "v5 missing l1");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2\ninterval 0\n",
                                   "interval 0\nl1 512 2 2 2\n"),
                      dir_str, "v5 misplaced l1");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 -1 2 2 2"), dir_str, "l1 neg smem");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 0 2 2"), dir_str, "l1 sets=0");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 3 2 2"), dir_str, "l1 sets non-pow2");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 2048 2 2"), dir_str, "l1 sets > 1024");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 2 0 2"), dir_str, "l1 ways=0");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 2 33 2"), dir_str, "l1 ways > 32");
    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 512 2 2 0"), dir_str, "l1 hit_cycles=0");

    check_rejects_dir(replace_once(base_v5, "unit 1 1 1 2 0", "unit 1 1 1 2"), dir_str, "v5 4-int unit");
    check_rejects_dir(replace_once(base_v5, "unit 1 1 1 2 0\nunit 1 1 2 4 0",
                                   "unit 1 1 1 2 0\nunit 1 1 2 4 2"),
                      dir_str, "resource_id >= U");
    check_rejects_dir(replace_once(base_v5, "unit 1 1 1 2 0\nunit 1 1 2 4 0",
                                   "unit 1 1 1 2 1\nunit 1 1 2 4 1"),
                      dir_str, "resource_id gap (starts at 1)");
    check_rejects_dir(replace_once(base_v5, "unit 1 1 2 4 0", "unit 0 1 2 4 0"),
                      dir_str, "shared resource scope mismatch");
    check_rejects_dir(replace_once(base_v5, "unit 1 1 2 4 0", "unit 1 2 2 4 0"),
                      dir_str, "shared resource count mismatch");

    check_rejects_dir(replace_once(base_v5, "l1 512 2 2 2", "l1 0 2 2 2"),
                      dir_str, "load d=1 when l1_smem_total_bytes==0");
    check_rejects_dir(replace_once(base_v5, "op 4 0 0 -1 1 0", "op 4 0 0 -1 2 0"),
                      dir_str, "load d=2 rejected");
    check_rejects_dir(replace_once(base_v5, "op 11 0 1 0 0 0", "op 11 0 1 0 1 0"),
                      dir_str, "shuffle d=1 rejected");
    check_rejects_dir(replace_once(base_v5, "op 14 1 1 -1 0 0\nsmem 4 0 4 0 0 4 0",
                                   "op 14 1 1 -1 0 0\nsmem 16 0 4 0 0 4 0"),
                      dir_str, "atomic bytes=16 rejected");
    check_rejects_dir(replace_once(base_v5, "op 14 1 1 -1 0 0\nsmem 4 0 4 0 0 4 0",
                                   "op 14 1 1 -1 0 0\nsmem 2 0 4 0 0 4 0"),
                      dir_str, "atomic bytes=2 rejected");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 4 2 0 4 0"),
                      dir_str, "smem unaligned offset");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 4 0 0 2 0"),
                      dir_str, "smem unaligned lane");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 4 -4 0 4 0"),
                      dir_str, "smem negative static address");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 0 0 0 4 0"),
                      dir_str, "smem static lanes=0");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 33 0 0 4 0"),
                      dir_str, "smem static lanes=33");
    check_rejects_dir(replace_once(base_v5, "smem 4 1 0 0 0 4 0", "smem 4 1 1 0 0 4 0"),
                      dir_str, "smem lanes_is_idx=1 nonzero lanes_val");
    check_rejects_dir(replace_once(base_v5, "smem 4 0 4 0 0 4 0", "smem 4 0 4 0 0 4 1 0"),
                      dir_str, "smem loop depth mismatch");

    // Cross-version checks against v4 & v3.
    const std::string base_v4 =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 1 1 1 1\narrays 0\nbuffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 32 1 0 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_rejects_dir(replace_once(base_v4, "interval 0\n", "l1 0 1 1 1\ninterval 0\n"),
                      dir_str, "v4 rejects l1 record");
    check_rejects_dir(replace_once(base_v4, "unit 1 1 1 1\n", "unit 1 1 1 1 0\n"),
                      dir_str, "v4 rejects 5-int unit");
    check_rejects_dir(replace_once(base_v4, "op 4 0 0 -1 0 0", "op 4 0 0 -1 1 0"),
                      dir_str, "v4 rejects load d=1");
    check_rejects_dir(replace_once(base_v4, "op 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0", "op 11 0 1 -1 0 0"),
                      dir_str, "v4 rejects shuffle");

    // Verify v5 engine-output.v3 compact JSON formatting vs v4 v2 output.
    EngineOutput v5_out;
    std::string err;
    check_true(run_engine(parsed, v5_out, err), err);
    verify_v5_oracle(parsed, v5_out, "base_v5_output");
    const std::string j = format_run_json(v5_out);
    check_true(j.find("\"schema\":\"andante.sm120.engine-output.v3\"") != std::string::npos,
               "v5 JSON emits engine-output.v3 schema: " + j);
    check_true(j.find("\"memory\":{\"l1_hits\":") != std::string::npos,
               "v5 JSON memory starts with l1_hits: " + j);
  }

  // -------------------------------------------------------------------------
  // 2. Shared Resource Pools + Multi-group Shuffle + run_pure_part_2 alias check
  // -------------------------------------------------------------------------
  {
    // Part-scoped shared resource between u_alu (int=2,lat=4) & u_shuf (int=3,lat=5) on 1 partition:
    // c=0 W0 grants u_alu (free=2, t0=4), W1 unit_busy; c=1 W1 unit_busy; c=2 W1 grants u_shuf (t1=7);
    // c=4 W0 finishes (dep=3); c=7 W1 finishes (dep=4); retire c=8.
    const std::string part_shared_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 2\nunit 0 1 2 4 0\nunit 0 1 3 5 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 2 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 0 2 4\nrole 1 0 2\nrole 1 2 2\n"
        "op 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "op 11 1 1 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_part = must_parse_dir(part_shared_txt, dir_str, "shared partition resource");
    EngineOutput o_part;
    std::string err;
    check_true(run_engine(p_part, o_part, err), err);
    check_eq(o_part.cycles, int64_t{8}, "shared partition resource cycles=8");
    check_eq(o_part.templates[0].stalls.issued, int64_t{2}, "shared partition issued=2");
    check_eq(o_part.templates[0].stalls.dependency, int64_t{7}, "shared partition dep=7");
    check_eq(o_part.templates[0].stalls.unit_busy, int64_t{2}, "shared partition unit_busy=2");
    verify_v5_oracle(p_part, o_part, "shared_partition_resource_shuffle");

    // Multi-instance shuffle with issue_per_partition=1, n=2:
    // c=0 W0 grants inst0 (free 2), W1 stalls issue_slot; c=1 W0 grants inst1 (free 3, t=6), W1 stalls unit_busy;
    // c=2 W1 grants inst0 (t=7); W0 finishes c=6 (dep=4); W1 finishes c=7 (dep=4); retire c=8.
    const std::string shuf_multi_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 0 2 2 5 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 0 2 4\nrole 1 0 2\nrole 1 2 2\n"
        "op 11 0 2 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "op 11 0 1 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_sm = must_parse_dir(shuf_multi_txt, dir_str, "shuffle multi-inst");
    EngineOutput o_sm;
    check_true(run_engine(p_sm, o_sm, err), err);
    check_eq(o_sm.cycles, int64_t{8}, "shuffle multi-inst cycles=8");
    check_eq(o_sm.templates[0].stalls.issued, int64_t{3}, "shuffle multi-inst issued=3");
    check_eq(o_sm.templates[0].stalls.unit_busy, int64_t{1}, "shuffle multi-inst ub=1");
    check_eq(o_sm.templates[0].stalls.issue_slot, int64_t{1}, "shuffle multi-inst slot=1");
    verify_v5_oracle(p_sm, o_sm, "shuffle_multigroup_stalls");
  }

  // -------------------------------------------------------------------------
  // 3. 32-bank SMEM bank conflicts, fast O(1) vs slow path equivalence, dynamic errors
  // -------------------------------------------------------------------------
  {
    // 128b shared_load stride=32 (4 phases x 8 lanes x 4 words -> 2 rounds/phase -> 8 rounds total):
    // n=2, interval=2, lat=28 -> eff_int=8, eff_lat=34 -> c=0, c=8, tok=42, retire=43.
    const std::string smem_128b_s32_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 2 28 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 0 1 2\nrole 1 0 2\n"
        "op 12 0 2 0 0 0\nsmem 16 0 32 0 0 32 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_128_32 = must_parse_dir(smem_128b_s32_txt, dir_str, "smem 128b s32 8-round");
    check_true(p_128_32.templates[0].ops[0].smem.can_use_static_rounds,
               "smem 128b static fast path enabled");
    EngineOutput o_128_32;
    std::string err;
    check_true(run_engine(p_128_32, o_128_32, err), err);
    check_eq(o_128_32.cycles, int64_t{43}, "smem 128b s32 cycles=43");
    check_eq(o_128_32.templates[0].stalls.unit_busy, int64_t{7}, "smem 128b s32 unit_busy=7");
    check_eq(o_128_32.templates[0].stalls.dependency, int64_t{33}, "smem 128b s32 dep=33");
    verify_v5_oracle(p_128_32, o_128_32, "smem_128b_s32_8rounds");

    // 128b shared_load stride=64 (4 phases x 8 lanes x 4 words -> 4 rounds/phase -> 16 rounds total):
    // n=2, interval=2, lat=28 -> eff_int=16, eff_lat=42 -> c=0, c=16, tok=58, retire=59.
    const std::string smem_128b_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 2 28 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 0 1 2\nrole 1 0 2\n"
        "op 12 0 2 0 0 0\nsmem 16 0 32 0 0 64 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_128 = must_parse_dir(smem_128b_txt, dir_str, "smem 128b 16-round");
    EngineOutput o_128;
    check_true(run_engine(p_128, o_128, err), err);
    check_eq(o_128.cycles, int64_t{59}, "smem 128b s64 cycles=59");
    check_eq(o_128.templates[0].stalls.unit_busy, int64_t{15}, "smem 128b s64 unit_busy=15");
    check_eq(o_128.templates[0].stalls.dependency, int64_t{41}, "smem 128b s64 dep=41");
    verify_v5_oracle(p_128, o_128, "smem_128b_16rounds");

    // Partial tail warp (threads=48 -> W0 has 32 active lanes (4 rounds), W1 has 16 active lanes (2 rounds))
    // on warp=128 (static fast path must track full vs tail rounds separately!).
    const std::string smem_tail_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 2 28 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 48 32 0 0 0 1 2\nrole 2 0 2\n"
        "op 12 0 1 0 0 0\nsmem 4 0 32 0 128 16 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_tail = must_parse_dir(smem_tail_txt, dir_str, "smem partial tail warp");
    check_true(p_tail.templates[0].ops[0].smem.can_use_static_rounds,
               "smem tail warp fast path enabled");
    EngineOutput o_tail;
    check_true(run_engine(p_tail, o_tail, err), err);
    verify_v5_oracle(p_tail, o_tail, "smem_partial_tail_warp");

    // Slow path (non-128B warp=4) vs fast path (128B warp=128) comparison on non-broadcast vs broadcast,
    // plus Loop(count=2, loop_coeff=4) hitting different banks modulo 32 on iter 0 vs iter 1!
    const std::string smem_slow_loop_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 2 4 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 0 2 5\nrole 1 0 3\nrole 1 3 2\n"
        "op 3 2 2 -1 0 0\n"
        "op 13 0 1 0 0 0\nsmem 4 0 32 0 4 0 1 4\n"  // Store broadcast -> 32 rounds!
        "op 1 0 0 -1 0 1 0\n"
        "op 12 0 1 0 0 0\nsmem 4 0 32 0 4 0 0\n"    // Load broadcast -> dedup -> 1 round!
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_sl = must_parse_dir(smem_slow_loop_txt, dir_str, "smem store vs load broadcast slow path");
    check_true(!p_sl.templates[0].ops[1].smem.can_use_static_rounds,
               "non-128B warp=4 uses slow conflict path");
    EngineOutput o_sl;
    check_true(run_engine(p_sl, o_sl, err), err);
    verify_v5_oracle(p_sl, o_sl, "smem_store_vs_load_broadcast_slow");

    // Runtime dynamic lanes = 33 on shared_load fails cleanly.
    const std::string smem_l33_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 1 1 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 1\narray 0 1 " + h_oob33 +
        " oob33.bin\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 0 1 1\nrole 1 0 1\n"
        "op 12 0 1 -1 0 0\nsmem 4 1 0 0 0 4 0\nidx 0 0 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_l33 = must_parse_dir(smem_l33_txt, dir_str, "smem dyn lanes 33 parse");
    EngineOutput o_l33;
    std::string e_l33;
    check_true(!run_engine(p_l33, o_l33, e_l33), "smem dyn lanes 33 fails at runtime");
    check_true(e_l33.find("outside [0, 32]") != std::string::npos, "smem dyn lanes 33 msg: " + e_l33);

    // Runtime dynamic lanes = -1 fails cleanly.
    const std::string smem_neg_txt =
        v5_detail::make_base_v5_prefix(
            "l1 0 1 1 1\n",
            "units 1\nunit 1 1 1 1 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 1\narray 0 1 " + h_neg +
        " neg.bin\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 0 1 1\nrole 1 0 1\n"
        "op 12 0 1 -1 0 0\nsmem 4 1 0 0 0 4 0\nidx 0 0 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_neg = must_parse_dir(smem_neg_txt, dir_str, "smem dyn lanes -1 parse");
    EngineOutput o_neg;
    std::string e_neg;
    check_true(!run_engine(p_neg, o_neg, e_neg), "smem dyn lanes -1 fails at runtime");
    check_true(e_neg.find("outside [0, 32]") != std::string::npos, "smem dyn lanes -1 msg: " + e_neg);
  }

  // -------------------------------------------------------------------------
  // 4. Per-SM Sectored L1D: hits, queued/finite merges, two-pass protection,
  //    all-pinned bypass, active_ways shrinking (waking ca-frozen part), store invalidation
  // -------------------------------------------------------------------------
  {
    // Case A: L1 hit/merge/miss + hit_floor dominance vs L2 fast hit + store invalidation.
    // l1_sets=2, l1_ways=1 (256B L1 total):
    // - op0: Load d=1 sec 0 (L1 miss -> L2 hit at c=2 -> ready=2; fill ready_at=2). l1_misses=1.
    // - op1: Load d=1 sec 0 (same cycle? no, waits for t0 at c=2 -> c=2 L1 HIT, hit_floor=2+5=7). l1_hits=1.
    // - op2: Store sec 0 (after t1 at c=7 -> invalidates sec 0!).
    // - op3: Load d=1 sec 0 (after t2 -> L1 MISS again!). l1_misses=2.
    const std::string l1_hit_inv_txt =
        v5_detail::make_base_v5_prefix(
            "l1 512 2 1 5\n",
            "units 1\nunit 0 1 1 1 0\n",
            "memory 1000 1 4 4 8 4 16 0 1 1 0 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 1\nbuffer 0 512\n"
        "templates 1\ntemplate 32 32 0 0 0 1 8\nrole 1 0 8\n"
        "op 4 0 0 0 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 4 0 0 1 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 5 0 0 2 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 4 0 0 3 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_l1 = must_parse_dir(l1_hit_inv_txt, dir_str, "L1 hit + store invalidation");
    EngineOutput o_l1;
    std::string err;
    check_true(run_engine(p_l1, o_l1, err), err);
    check_eq(o_l1.memory.l1_hits, int64_t{1}, "l1 hit_inv l1_hits=1");
    check_eq(o_l1.memory.l1_merges, int64_t{0}, "l1 hit_inv l1_merges=0");
    check_eq(o_l1.memory.l1_misses, int64_t{2}, "l1 hit_inv l1_misses=2");
    check_eq(o_l1.memory.load_sectors, int64_t{2}, "l1 hit_inv load_sectors=2");
    check_eq(o_l1.memory.store_sectors, int64_t{1}, "l1 hit_inv store_sectors=1");
    verify_v5_oracle(p_l1, o_l1, "l1_hit_store_invalidation");

    // Case B: Cross-warp in-flight L1 waiter merge + hit_floor dominance + all-ways-pinned bypass (fill_id=0)
    // + .cg load & cp_async bypass L1 completely.
    // 1 SM, 2 partitions, 1-way 1-set L1 (128B, hit_cycles=10), rop_cycles=0, return_cycles=1, dram_lat=3.
    // W0 misses addr 0 (fill_id=1, in-flight at c=0 until L2 ready ~c=4).
    // W1 (p1) merges in-flight on addr 0 at c=0 (waiter, hit_floor = 0+10 = 10 > ret_cycle!).
    // W2 (p0 or another partition): Load d=1 addr 128 at c=1 while way0 has pending fill -> victim=-1 -> bypass fill_id=0!
    const std::string l1_merge_bypass_txt =
        v5_detail::make_base_v5_prefix(
            "l1 128 1 1 10\n",
            "units 1\nunit 0 4 1 1 0\n",
            "memory 1000 1 1 4 4 4 8 0 1 0 1 65536 0 131072 0 32 4 1 256 0 0\n",
            "profile 1000 1 4 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n") +
        "arrays 0\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 128 32 0 0 1 4 10\n"
        "role 1 0 2\nrole 1 2 2\nrole 1 4 3\nrole 1 7 3\n"
        // W0: .ca addr 0
        "op 4 0 0 0 1 0\nmem 4 0 1 0 0 0 0 0 0\nop 1 0 0 -1 0 1 0\n"
        // W1: .ca addr 0 (merges with W0 in same cycle c=0 in p1!)
        "op 4 0 0 0 1 0\nmem 4 0 1 0 0 0 0 0 0\nop 1 0 0 -1 0 1 0\n"
        // W2: delay 1 cycle, then .ca addr 128 (pinned -> bypass!) and .cg addr 256 (bypasses L1!)
        "op 0 0 1 -1 0 0\nop 4 0 0 0 1 0\nmem 4 0 1 128 0 0 0 0 0\nop 1 0 0 -1 0 1 0\n"
        // W3: cp_async addr 512 (bypasses L1)
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 32 0 1 512 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan p_mb = must_parse_dir(l1_merge_bypass_txt, dir_str, "L1 waiter merge + pinned bypass");
    EngineOutput o_mb;
    check_true(run_engine(p_mb, o_mb, err), err);
    check_eq(o_mb.memory.l1_merges, int64_t{1}, "l1 waiter merge counted once");
    check_eq(o_mb.memory.l1_misses, int64_t{2}, "W0 addr 0 + W2 addr 128 = 2 L1 misses");
    verify_v5_oracle(p_mb, o_mb, "l1_merge_and_pinned_bypass");

    // Case C: shrink_to_active_ways waking a ca_frozen partition!
    // SM port capped at 32 sectors. Grid 0 CTA 0: W0 caches addr 0 (L2 hit at c=6), then fills all 32
    // SM port slots at c=6; W1 locks u1 (iv=12) at c=0 and stalls UnitBusy(.ca addr 0 -> 0 misses) at c=1,
    // freezing p1 with frozen_has_ca=true. Grid 1 (smem=512) dispatches at c=8 (cta_dispatch_q16=524288),
    // shrinks L1 ways 2->0, and check_ca_l1_wakes wakes p1 at c=8 to switch cleanly from UnitBusy to MemoryQueue!
    const std::string ca_wake_txt_q16 =
        v5_detail::make_base_v5_prefix(
            "l1 512 2 2 1\n",
            "units 2\nunit 0 1 1 1 0\nunit 0 1 12 12 1\n",
            "memory 1000 1 4 4 8 4 16 0 1 5 1 655360 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 524288 1 0 0 0 0\n") +
        "arrays 0\nbuffers 1\nbuffer 0 4096\n"
        "templates 2\n"
        "template 64 32 0 0 0 2 5\nrole 1 0 3\nrole 1 3 2\n"
        // W0 (p0): c=0 .ca addr 0 (returns at c=6), c=6 push 32 sectors -> SM port full (31/32 after drain)!
        "op 4 0 0 0 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 4 0 0 -1 1 0\nmem 4 0 32 256 0 0 32 0 0\n"
        // W1 (p1): c=0 Issue u1 (free=12); c=1 .ca addr 0..32 -> 0 misses -> UnitBusy(u1=12), frozen_has_ca=true!
        "op 0 1 1 -1 0 0\n"
        "op 4 1 0 -1 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
        // T1: smem=512 (dispatched at c=8 -> shrinks active_ways to 0 -> wakes ca_frozen W1!).
        "template 32 32 512 0 0 1 1\nrole 1 0 1\n"
        "op 5 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "grids 2\ngrid 0 0 1 0\ngrid 1 1 1 0\nend\n";
    const LoweredPlan p_cw = must_parse_dir(ca_wake_txt_q16, dir_str, "ca shrink_to_active_ways wake");
    EngineOutput o_cw;
    check_true(run_engine(p_cw, o_cw, err), err);
    check_true(o_cw.memory.load_sectors >= int64_t{32}, "ca shrink test saturated load_sectors >= 32");
    verify_v5_oracle(p_cw, o_cw, "ca_shrink_wakes_frozen_part");
  }

  // -------------------------------------------------------------------------
  // 5. SmDeferState active WITH SM-scoped units (u_smem, u_shfl, L1 .ca) on same SM
  // -------------------------------------------------------------------------
  {
    // 1 SM, 4 partitions, 4 warps placed across p0, p1, p2, p3:
    // - Role 0 (W0 on p0): pure long partition-scoped compute loop (Loop 25 [Issue(u_part, iv=2)]) -> enters SmDeferState!
    // - Role 1 (W1 on p1): alternating SM-scoped Shuffle + SharedLoad(bank conflict) + pure compute!
    // - Role 2 (W2 on p2): L1 .ca Load + Store + dynamic loop + Barrier with all roles!
    // - Role 3 (W3 on p3): mixed pure compute + full Panel ring (acquire/cp_async/commit/wait/release) + Barrier!
    // Run 3 CTAs under RoundRobin to stress multi-CTA transitions.
    const std::string sm_defer_v5_txt =
        v5_detail::make_base_v5_prefix(
            "l1 512 2 2 2\n",
            "units 4\n"
            "unit 0 1 2 4 0\n"   // u0: partition, count=1, res=0 (pure!)
            "unit 1 1 1 2 1\n"   // u1: SM-scoped Shuffle, res=1
            "unit 1 1 2 8 1\n"   // u2: SM-scoped SharedLoad sharing res=1!
            "unit 1 2 1 1 2\n",  // u3: SM-scoped LDG/STG, res=2
            "memory 1000 1 4 4 8 4 16 0 1 1 2 655360 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 4 32 2048 8 64 65536 255 256 102400 98304 0 128 16 1 0 65536 1 2 1 0 0\n") +
        "arrays 1\narray 0 2 " + h_dyn +
        " dyn.bin\n"
        "buffers 1\nbuffer 0 4096\n"
        "templates 1\ntemplate 128 32 0 0 2 4 22\n"
        "role 1 0 4\nrole 1 4 6\nrole 1 10 5\nrole 1 15 7\n"
        // Role 0 (W0 -> p0): pure loop 25 [Issue u0 iv=2], then barrier(0, 4), then pure compute 10.
        "op 3 25 1 -1 0 0\n"
        "op 0 0 1 -1 0 0\n"
        "op 2 0 4 -1 0 0\n"
        "op 0 0 10 -1 0 0\n"
        // Role 1 (W1 -> p1): Loop 4 [Shuffle(u1), SharedLoad(u2, s4), Issue(u0), Wait(t1)], Barrier(0, 4).
        "op 3 4 4 -1 0 0\n"
        "op 11 1 1 0 0 0\n"
        "op 12 2 1 1 0 1 0\nsmem 4 0 16 0 0 16 1 0\n"
        "op 0 0 2 -1 0 1 1\n"
        "op 1 0 0 -1 0 1 1\n"
        "op 2 0 4 -1 0 0\n"
        // Role 2 (W2 -> p2): .ca Load -> Store invalidate -> dynamic loop -> SharedLoad -> Barrier(0, 4).
        "op 4 3 0 0 1 0\nmem 4 0 4 0 0 0 4 0 0\n"
        "op 5 3 0 1 0 1 0\nmem 4 0 2 0 0 0 4 0 0\n"
        "op 3 0 1 -1 1 0\nidx 0 0 0 1 0 0 0\n"
        "op 12 2 1 -1 0 0\nsmem 4 0 8 0 0 4 1 0\n"
        "op 2 0 4 -1 0 0\n"
        // Role 3 (W3 -> p3): pure compute 15 -> panel acquire / cp_async / commit / wait / release -> Barrier(0, 4).
        "op 0 0 15 -1 0 0\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 3 0 -1 0 0\nmem 64 0 1 256 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 2 0 4 -1 0 0\n"
        "grids 1\ngrid 0 0 3 0\nend\n";
    const LoweredPlan p_def = must_parse_dir(sm_defer_v5_txt, dir_str, "SmDeferState with SM-scoped units");
    EngineOutput o_def;
    std::string err;
    check_true(run_engine(p_def, o_def, err), err);
    verify_v5_oracle(p_def, o_def, "sm_defer_with_sm_scoped_units");

    // Also test partitions == 1 with SM-scoped + partition-scoped interleaving (try_run_sm_pure_window).
    const std::string p1_sm_defer_txt =
        v5_detail::make_base_v5_prefix(
            "l1 512 2 2 2\n",
            "units 2\nunit 0 1 2 4 0\nunit 1 1 1 6 1\n",
            "memory 1000 1 4 4 8 4 16 0 1 0 1 65536 0 65536 0 32 4 1 256 0 0\n",
            "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 1 0 65536 1 0 0 0 0\n") +
        "arrays 0\nbuffers 1\nbuffer 0 512\n"
        "templates 1\ntemplate 64 32 0 0 0 2 7\nrole 1 0 4\nrole 1 4 3\n"
        "op 0 0 12 -1 0 0\n"
        "op 12 1 1 0 0 0\nsmem 4 0 32 0 0 16 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 0 0 6 -1 0 0\n"
        "op 0 0 10 -1 0 0\n"
        "op 4 1 0 0 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 2 0\nend\n";
    const LoweredPlan p_p1 = must_parse_dir(p1_sm_defer_txt, dir_str, "p=1 pure window + SM-scoped");
    EngineOutput o_p1;
    check_true(run_engine(p_p1, o_p1, err), err);
    verify_v5_oracle(p_p1, o_p1, "p1_pure_window_sm_scoped");
  }

  // -------------------------------------------------------------------------
  // 6. Blocker #1 & Important #2 regression tests:
  //    .ca UnitBusy worst-case sector bounds, pure L1 eviction, partial miss,
  //    >64 partitions fallback, and mixed-template recompute_part_pure_until.
  // -------------------------------------------------------------------------
  {
    // 6a: 0-miss .ca UnitBusy (addr 0..64 cached -> 0 initial misses) + Store invalidation inside SM burst.
    // Test both p_ca > p_store (same-cycle check_ca_l1_wakes) and p_ca < p_store (wake_next_cycle_parts).
    for (int order = 0; order < 2; ++order) {
      const std::string role_ca_2sec =
          "op 0 1 34 -1 0 0\n"                    // wait until W_store fills L1 & 32 port sectors
          "op 0 2 1 -1 0 0\n"                     // c=34: lock u2 (iv=20 -> free=54)
          "op 4 2 0 -1 1 0\nmem 4 0 2 0 0 0 32 0 0\n";  // c=35: .ca 2 sectors (0 & 32) -> UnitBusy(54), 0 misses!
      const std::string role_store =
          "op 4 0 0 0 1 0\nmem 4 0 2 0 0 0 32 0 0\n"    // c=0: cache sec 0 & sec 32 (ready c=32)
          "op 1 0 0 -1 0 1 0\n"                          // wait until c=32
          "op 4 0 0 -1 0 0\nmem 4 0 32 256 0 0 32 0 0\n" // c=32: push 32 sectors (31 left after c=32 drain)
          "op 0 1 5 -1 0 0\n"                            // wait until c=38 inside SM burst (after p_ca froze at 35!)
          "op 5 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0\n";    // Store addr 0 at c=38 -> invalidates .ca!
      const std::string r0_ops = (order == 0) ? role_store : role_ca_2sec;
      const std::string r1_ops = (order == 0) ? role_ca_2sec : role_store;
      // Compute role op counts: role_store=5 ops, role_ca_2sec=3 ops.
      const int r0_cnt = (order == 0) ? 5 : 3;
      const int r1_cnt = (order == 0) ? 3 : 5;
      const std::string ca_ub_store_txt =
          v5_detail::make_base_v5_prefix(
              "l1 512 2 2 1\n",
              "units 3\nunit 0 1 1 1 0\nunit 0 1 1 1 1\nunit 0 1 20 20 2\n",
              "memory 1000 1 1 4 8 4 8 0 1 15 15 65536 0 655360 0 32 4 1 256 0 0\n",
              "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 64 32 0 0 0 2 8\n"
          "role 1 0 " + std::to_string(r0_cnt) + "\nrole 1 " + std::to_string(r0_cnt) + " " +
          std::to_string(r1_cnt) + "\n" + r0_ops + r1_ops +
          "grids 1\ngrid 0 0 1 0\nend\n";
      const std::string label =
          (order == 0) ? "ca_ub_0miss_store_inv_p1_gt_p0" : "ca_ub_0miss_store_inv_p0_lt_p1";
      const LoweredPlan p_cus = must_parse_dir(ca_ub_store_txt, dir_str, label);
      EngineOutput o_cus;
      std::string err;
      check_true(run_engine(p_cus, o_cus, err), err);
      check_true(o_cus.memory.load_sectors >= int64_t{34}, label + ": saturated load_sectors >= 34");
      check_true(o_cus.templates[0].stalls.memory_queue > int64_t{0}, label + ": triggers memory_queue");
      verify_v5_oracle(p_cus, o_cus, label);
    }

    // 6b: Pure L1 eviction (no Store!) evicting cached line while .ca UnitBusy partition is frozen!
    // l1_sets=1, l1_ways=1 (128B L1), rop=15, ret=15 (L2 hit ready at c=32; burst_limit=now+31).
    // W0 loads addr 0 .ca (2 sectors) at c=0 (evictable at c=32!), pushes 30 .cg sectors (sm_sector_q16=655360),
    // then W1 locks u2 (iv=30) at c=34, stalls UnitBusy on .ca addr 0 (0 misses -> frozen_has_ca=true) at c=35;
    // then W0 issues .ca addr 128 (evicts addr 0 cleanly without any Store!) + .cg pushing port past 32!
    {
      const std::string pure_evict_txt =
          v5_detail::make_base_v5_prefix(
              "l1 128 1 1 1\n",
              "units 3\nunit 0 1 1 1 0\nunit 0 1 34 34 1\nunit 0 1 30 30 2\n",
              "memory 1000 1 1 4 4 4 8 0 1 15 15 65536 0 655360 0 32 4 1 256 0 0\n",
              "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 64 32 0 0 0 2 9\nrole 1 0 6\nrole 1 6 3\n"
          // W0 (p0):
          "op 4 0 0 0 1 0\nmem 4 0 2 0 0 0 32 0 0\n"     // c=0: cache sec 0 & sec 32 (ready at ~32)
          "op 1 0 0 -1 0 1 0\n"                           // wait until L1 ready (evictable!)
          "op 4 0 0 -1 0 0\nmem 4 0 30 256 0 0 32 0 0\n" // push 30 .cg sectors (port non-empty)
          "op 0 0 4 -1 0 0\n"                             // 4 compute cycles into burst while W1 freezes at 35
          "op 4 0 0 -1 1 0\nmem 4 0 1 128 0 0 0 0 0\n"    // .ca addr 128 -> evicts addr 0 without Store!
          "op 4 0 0 -1 0 0\nmem 4 0 2 256 0 0 32 0 0\n"   // push 2 more sectors -> fills 32/32!
          // W1 (p1): grant u1 grp0 at c=0 (iv=34) & grp1 at c=34, c=35 lock u2 (iv=30), c=36 .ca addr 0..32!
          "op 0 1 2 -1 0 0\n"
          "op 0 2 1 -1 0 0\n"
          "op 4 2 0 -1 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan p_pe = must_parse_dir(pure_evict_txt, dir_str, "ca_ub_pure_eviction");
      EngineOutput o_pe;
      std::string err;
      check_true(run_engine(p_pe, o_pe, err), err);
      check_true(o_pe.memory.load_sectors >= int64_t{33}, "ca_ub_pure_eviction: load_sectors >= 33");
      verify_v5_oracle(p_pe, o_pe, "ca_ub_pure_eviction");
    }

    // 6c: Partial-miss (1 hit + 1 miss) .ca UnitBusy overflowing sm_queue_sectors when W0 pushes 1 sector
    // (30 + 1 == 31 <= 32 at freeze, then W0 pushes 2 -> 32/32 -> 32 + 1 > 32 triggers MemoryQueue).
    {
      const std::string partial_miss_txt =
          v5_detail::make_base_v5_prefix(
              "l1 512 2 2 1\n",
              "units 3\nunit 0 1 1 1 0\nunit 0 1 34 34 1\nunit 0 1 30 30 2\n",
              "memory 1000 1 1 4 4 4 8 0 1 15 15 65536 0 655360 0 32 4 1 256 0 0\n",
              "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 64 32 0 0 0 2 8\nrole 1 0 5\nrole 1 5 3\n"
          // W0 (p0): cache only sec 0, fill 31 sectors (30 left after drain), pause 5 cycles while W1 freezes at 36, then push 2!
          "op 4 0 0 0 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 4 0 0 -1 0 0\nmem 4 0 31 256 0 0 32 0 0\n"
          "op 0 0 5 -1 0 0\n"
          "op 4 0 0 -1 0 0\nmem 4 0 2 1280 0 0 32 0 0\n"
          // W1 (p1): u1 n=2 (c=0 & c=34), c=35 lock u2 (iv=30), c=36 check .ca 2 sectors (sec 0 HIT + sec 32 MISS -> 1 miss!)
          "op 0 1 2 -1 0 0\n"
          "op 0 2 1 -1 0 0\n"
          "op 4 2 0 -1 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan p_pm = must_parse_dir(partial_miss_txt, dir_str, "ca_ub_partial_miss_overflow");
      EngineOutput o_pm;
      std::string err;
      check_true(run_engine(p_pm, o_pm, err), err);
      check_true(o_pm.memory.load_sectors >= int64_t{34}, "ca_ub_partial_miss_overflow: load_sectors >= 34");
      check_true(o_pm.templates[0].stalls.memory_queue > int64_t{0}, "ca_ub_partial_miss_overflow: memory_queue > 0");
      verify_v5_oracle(p_pm, o_pm, "ca_ub_partial_miss_overflow");
    }

    // 6d: partitions = 68 > 64 fallback path in run_sm_burst with .ca UnitBusy + Store + MemQ.
    {
      const std::string p68_ca_txt =
          v5_detail::make_base_v5_prefix(
              "l1 512 2 2 1\n",
              "units 3\nunit 0 1 1 1 0\nunit 0 1 25 25 1\nunit 0 1 25 25 2\n",
              "memory 1000 1 4 4 8 4 16 0 1 10 10 65536 0 655360 0 32 4 1 256 0 0\n",
              "profile 1000 1 68 32 2176 1 68 17408 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n") +
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 2176 8 0 0 0 3 10\nrole 1 0 5\nrole 66 5 2\nrole 1 7 3\n"
          // Role 0 (p0): cache sec 0..32 (ready ~22), wait, fill 32 sectors (31 left after drain), compute, Store addr 0 at c=29.
          "op 4 0 0 0 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 4 0 0 -1 0 0\nmem 4 0 32 256 0 0 32 0 0\n"
          "op 0 0 6 -1 0 0\n"
          "op 5 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
          // Roles 1..66 (p1..p66): lock u0 & idle.
          "op 0 0 4 -1 0 0\nop 11 0 1 -1 0 0\n"
          // Role 67 (p67): u1 n=2 (c=0 & c=25), c=26 lock u2=15, c=27 check .ca 2 sectors -> UnitBusy(u2) then woken by Store at c=29!
          "op 0 1 2 -1 0 0\n"
          "op 0 2 1 -1 0 0\n"
          "op 4 2 0 -1 1 0\nmem 4 0 2 0 0 0 32 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan p_68 = must_parse_dir(p68_ca_txt, dir_str, "p68_ca_ub_store_fallback");
      EngineOutput o_68;
      std::string err;
      check_true(run_engine(p_68, o_68, err), err);
      check_true(o_68.memory.load_sectors >= int64_t{34}, "p68_ca_ub_store_fallback: load_sectors >= 34");
      check_true(o_68.templates[0].stalls.memory_queue > int64_t{0}, "p68_ca_ub_store_fallback: memory_queue > 0");
      verify_v5_oracle(p_68, o_68, "p68_ca_ub_store_fallback");
    }

    // 6e: Mixed-template (!Uniform -> uniform_template_idx == -2) frozen partition on p1
    // with frozen_has_ca and frozen_has_cp while p0 runs in SmDeferState (Important #2).
    {
      const std::string mixed_ca_cp_txt =
          v5_detail::make_base_v5_prefix(
              "l1 512 2 2 1\n",
              "units 2\nunit 0 1 1 1 0\nunit 0 1 12 12 1\n",
              "memory 1000 1 4 4 8 4 16 0 1 8 8 65536 0 655360 0 32 4 1 256 0 0\n",
              "profile 1000 1 2 32 1024 8 32 65536 255 256 32768 32768 0 128 16 0 0 65536 1 0 0 0 0\n") +
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 2\n"
          // T0: W0 on p0 (pure compute 30 -> enters SmDeferState), W1 on p1 (locks u1=12 then .ca addr 0 -> UnitBusy frozen_has_ca!).
          "template 64 32 0 0 0 2 3\nrole 1 0 1\nrole 1 1 2\n"
          "op 0 0 30 -1 0 0\n"
          "op 0 1 1 -1 0 0\n"
          "op 4 1 0 -1 1 0\nmem 4 0 1 0 0 0 0 0 0\n"
          // T1: W0 on p0 (pure compute 20), W1 on p1 (acquires slot 0, commits immediately? No, panel_commit -> delay, or cp_async stalled on u1!).
          // Make W1 in T1 placed on p1: T0 uses p0 (32r), p1 (32r); T1 warp 0 goes to p0 (64r), warp 1 goes to p1 (64r) -> mixed p1!
          "template 64 32 0 0 1 2 5\nrole 1 0 1\nrole 1 1 4\n"
          "op 0 0 20 -1 0 0\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 6 1 0 -1 0 0\nmem 32 0 1 128 0 0 0 0 0\nslot 0 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 0 0 2 -1 0 0\n"
          "grids 2\ngrid 0 0 1 0\ngrid 1 1 1 0\nend\n";
      const LoweredPlan p_mx = must_parse_dir(mixed_ca_cp_txt, dir_str, "mixed_frozen_ca_cp_recompute");
      EngineOutput o_mx;
      std::string err;
      check_true(run_engine(p_mx, o_mx, err), err);
      verify_v5_oracle(p_mx, o_mx, "mixed_frozen_ca_cp_recompute");
    }
  }
}

}  // namespace andante::sm120::tests

#endif  // ANDANTE_SM120_RUNTIME_TESTS_V5_TESTS_HPP
