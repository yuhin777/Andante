#ifndef ANDANTE_SM120_RUNTIME_TESTS_V4_TESTS_HPP
#define ANDANTE_SM120_RUNTIME_TESTS_V4_TESTS_HPP

#include "../engine.hpp"
#include "../lowered.hpp"
#include "../sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace andante::sm120::tests {

namespace detail {

inline std::string make_base_v4_prefix(const std::string& mem_line =
                                           "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n") {
  return "andante.sm120.lowered.v4\n"
         "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
         mem_line +
         "interval 0\n"
         "units 1\n"
         "unit 0 1 1 1\n";
}

struct TempDir {
  std::filesystem::path path;

  TempDir() {
    static uint64_t counter = 0;
    const auto base = std::filesystem::temp_directory_path();
    path = base / ("andante_sm120_v4_tests_" + std::to_string(static_cast<long long>(::getpid())) +
                   "_" + std::to_string(counter++));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

inline std::string write_i32_array_file(const std::filesystem::path& file_path,
                                        const std::vector<int32_t>& vals) {
  std::filesystem::create_directories(file_path.parent_path());
  std::vector<uint8_t> raw;
  raw.reserve(vals.size() * std::size_t{4});
  for (int32_t v : vals) {
    const uint32_t u = static_cast<uint32_t>(v);
    raw.push_back(static_cast<uint8_t>(u & uint32_t{0xff}));
    raw.push_back(static_cast<uint8_t>((u >> 8) & uint32_t{0xff}));
    raw.push_back(static_cast<uint8_t>((u >> 16) & uint32_t{0xff}));
    raw.push_back(static_cast<uint8_t>((u >> 24) & uint32_t{0xff}));
  }
  std::ofstream ofs(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!raw.empty()) {
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }
  ofs.close();
  Sha256 h;
  if (!raw.empty()) {
    h.update(raw.data(), raw.size());
  }
  return h.final_hex();
}

inline std::string write_i64_array_file(const std::filesystem::path& file_path,
                                        const std::vector<int64_t>& vals) {
  std::filesystem::create_directories(file_path.parent_path());
  std::vector<uint8_t> raw;
  raw.reserve(vals.size() * std::size_t{8});
  for (int64_t v : vals) {
    const uint64_t u = static_cast<uint64_t>(v);
    for (int b = 0; b < 8; ++b) {
      raw.push_back(static_cast<uint8_t>((u >> (8 * b)) & uint64_t{0xff}));
    }
  }
  std::ofstream ofs(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!raw.empty()) {
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }
  ofs.close();
  Sha256 h;
  if (!raw.empty()) {
    h.update(raw.data(), raw.size());
  }
  return h.final_hex();
}

// Independent small-step cycle-by-cycle reference supporting v4 primitives (zero event jumping).
inline bool run_v4_cycle_stepped_oracle(const LoweredPlan& plan,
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
    std::vector<OraclePanelEvent> panel_events;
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
  };
  struct OracleMemOp {
    std::size_t sm_idx = 0;
    uint64_t cta_seq = 0;
    int32_t warp_idx = 0;
    int32_t slot = -1;
    uint64_t gen = 0;
    bool is_cp_async = false;
    int32_t panel_slot = 0;
    int64_t rem_sectors = 0;
    int64_t max_ret = 0;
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
    std::vector<std::vector<int64_t>> sm_unit_free;
    std::vector<std::vector<std::vector<int64_t>>> part_unit_free;
    std::deque<OraclePortSector> port_fifo;
    int64_t port_next_q = 0;
    uint64_t port_retry_at = 0;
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

  std::vector<OracleSm> sms(static_cast<std::size_t>(p.sms));
  for (OracleSm& sm : sms) {
    sm.part_regs.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.ret_part_regs.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.has_last.assign(static_cast<std::size_t>(p.partitions), false);
    sm.last_seq.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.last_warp.assign(static_cast<std::size_t>(p.partitions), 0);
    sm.sm_unit_free.resize(plan.units.size());
    sm.part_unit_free.assign(static_cast<std::size_t>(p.partitions),
                             std::vector<std::vector<int64_t>>(plan.units.size()));
    for (std::size_t u = 0; u < plan.units.size(); ++u) {
      if (plan.units[u].scope == UnitScope::Sm) {
        sm.sm_unit_free[u].assign(static_cast<std::size_t>(plan.units[u].count), 0);
      } else {
        for (int64_t part = 0; part < p.partitions; ++part) {
          sm.part_unit_free[static_cast<std::size_t>(part)][u].assign(
              static_cast<std::size_t>(plan.units[u].count), 0);
        }
      }
    }
  }

  auto eval_idx = [&](const IndexSpec& sp,
                      const OracleCta& cta,
                      const OracleWarp& w,
                      int64_t lane,
                      int64_t& val_out) -> bool {
    int64_t idx = sp.offset + sp.cta * (cta.cta_idx / sp.cta_div) +
                  sp.warp * static_cast<int64_t>(w.warp_idx) + sp.lane * lane;
    for (std::size_t k = 0; k < sp.loop_coeffs.size(); ++k) {
      idx += sp.loop_coeffs[k] * w.stack[k].iter;
    }
    const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(sp.array)];
    if (idx < 0 || idx >= arr.numel) {
      err = "oracle index out of bounds";
      return false;
    }
    val_out = (arr.dtype == ArrayDtype::Int32)
                  ? static_cast<int64_t>(arr.i32[static_cast<std::size_t>(idx)])
                  : arr.i64[static_cast<std::size_t>(idx)];
    return true;
  };

  auto eval_slot = [&](const SlotSpec& sp, const OracleCta& cta, const OracleWarp& w) -> int32_t {
    const int64_t lt =
        (sp.loop < 0)
            ? int64_t{0}
            : ((w.stack[static_cast<std::size_t>(sp.loop)].iter + sp.offset) % sp.mod);
    const int64_t s = sp.base + sp.warp * static_cast<int64_t>(w.warp_idx) + lt;
    (void)cta;
    return static_cast<int32_t>(s);
  };

  auto coalesce_oracle = [&](const TemplateSpec& tmpl,
                             const OpSpec& op,
                             const OracleCta& cta,
                             const OracleWarp& w,
                             std::vector<std::pair<uint64_t, uint32_t>>& out_secs,
                             int64_t& out_ub) -> bool {
    out_secs.clear();
    int64_t lanes_v = op.mem.lanes;
    if (op.mem.lanes_is_idx) {
      if (!eval_idx(op.mem.lanes_idx, cta, w, 0, lanes_v)) {
        return false;
      }
      const int64_t max_al =
          (op.kind == OpKind::CpAsync && op.mem.bytes > 16) ? int64_t{1} : int64_t{32};
      if (lanes_v < 0 || lanes_v > max_al) {
        err = "oracle lanes out of bounds";
        return false;
      }
    }
    const int64_t tiw = std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * w.warp_idx));
    const int64_t al = std::min<int64_t>(lanes_v, tiw);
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
      int64_t a = base + op.mem.lane * l;
      if (op.mem.has_gather) {
        int64_t gv = 0;
        if (!eval_idx(op.mem.gather.index, cta, w, l, gv) || gv < 0) {
          err = "oracle gather invalid";
          return false;
        }
        a += (gv / op.mem.gather.div_val) * op.mem.gather.mul_q +
             (gv % op.mem.gather.div_val) * op.mem.gather.mul_r;
      }
      if (a < buf.base || a + op.mem.bytes > buf.base + buf.bytes) {
        err = "oracle oob";
        return false;
      }
      const uint64_t ua = static_cast<uint64_t>(a);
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
              [](const auto& x, const auto& y) { return x.first < y.first; });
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

  auto zero_cost = [&](const TemplateSpec& tmpl, OracleCta& cta, OracleWarp& w, int64_t now) -> int {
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
          for (int32_t slot : tmpl.ops[static_cast<std::size_t>(w.stack.back().op_idx)].body_slots) {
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
          if (!eval_idx(op.idx, cta, w, 0, cnt) || cnt < 0) {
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
        const int32_t s = eval_slot(op.slot, cta, w);
        const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(s)];
        if (ps.gen != w.write_gen[static_cast<std::size_t>(s)] || now < ps.free_at ||
            ps.commit_scheduled) {
          return 1;
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelCommit) {
        const int32_t s = eval_slot(op.slot, cta, w);
        OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(s)];
        if (ps.gen != w.write_gen[static_cast<std::size_t>(s)] || now < ps.free_at) {
          return 1;
        }
        if (ps.commit_scheduled || (ps.producers_arrived > 0 &&
                                    (ps.expected_producers != op.a || ps.expected_readers != op.b))) {
          return -1;
        }
        ps.expected_producers = op.a;
        ps.expected_readers = op.b;
        ++w.write_gen[static_cast<std::size_t>(s)];
        ++ps.producers_arrived;
        if (ps.producers_arrived == op.a) {
          ps.commit_scheduled = true;
          ++cta.pending_panel_events;
          cta.panel_events.push_back(OraclePanelEvent{now + 1, 0, s, ps.gen});
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelWait) {
        const int32_t s = eval_slot(op.slot, cta, w);
        const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(s)];
        if (ps.gen != w.read_gen[static_cast<std::size_t>(s)] || !ps.data_ready) {
          return 1;
        }
        ++w.pc;
      } else if (op.kind == OpKind::PanelRelease) {
        const int32_t s = eval_slot(op.slot, cta, w);
        OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(s)];
        if (ps.gen != w.read_gen[static_cast<std::size_t>(s)] || !ps.committed) {
          return 1;
        }
        if (ps.free_scheduled) {
          return -1;
        }
        ++w.read_gen[static_cast<std::size_t>(s)];
        ++ps.readers_arrived;
        if (ps.readers_arrived == ps.expected_readers) {
          ps.free_scheduled = true;
          ++cta.pending_panel_events;
          cta.panel_events.push_back(OraclePanelEvent{now + 1, 2, s, ps.gen});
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
    // Phase 1: Completions.
    for (OracleSm& sm : sms) {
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
        std::vector<OraclePanelEvent> pe_rem;
        for (const OraclePanelEvent& ev : cta.panel_events) {
          if (ev.cycle == now) {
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
            } else {
              --cta.pending_panel_events;
              if (ps.gen == ev.gen) {
                ps.gen = ev.gen + uint64_t{1};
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
          } else {
            pe_rem.push_back(ev);
          }
        }
        cta.panel_events = std::move(pe_rem);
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
        if (p.arbitration == Arbitration::RoundRobin && sm.has_last[static_cast<std::size_t>(part)] &&
            elig.size() > std::size_t{1}) {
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
          const int res = zero_cost(tmpl, cta, w, now);
          if (res < 0) {
            err = "oracle runtime error";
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
          int32_t cp_slot = 0;
          if (op.kind == OpKind::CpAsync) {
            cp_slot = eval_slot(op.slot, cta, w);
            const OraclePanelSlot& ps = cta.panel_slots[static_cast<std::size_t>(cp_slot)];
            if (ps.gen != w.write_gen[static_cast<std::size_t>(cp_slot)] || now < ps.free_at ||
                ps.commit_scheduled) {
              err = "oracle cp_async panel ownership violation";
              return false;
            }
          }
          const bool is_mem =
              (op.kind == OpKind::Load || op.kind == OpKind::Store || op.kind == OpKind::CpAsync);
          int64_t ub = 0;
          if (is_mem) {
            if (!coalesce_oracle(tmpl, op, cta, w, secs, ub)) {
              return false;
            }
            if (!secs.empty() &&
                static_cast<int64_t>(sm.port_fifo.size() + secs.size()) > mp.sm_queue_sectors) {
              ++st.memory_queue;
              continue;
            }
          }
          const std::size_t uidx = static_cast<std::size_t>(op.a);
          const UnitSpec& unit = plan.units[uidx];
          std::vector<int64_t>& free_vec =
              (unit.scope == UnitScope::Sm)
                  ? sm.sm_unit_free[uidx]
                  : sm.part_unit_free[static_cast<std::size_t>(part)][uidx];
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
          free_vec[static_cast<std::size_t>(inst)] = now + unit.interval;
          sm.has_last[static_cast<std::size_t>(part)] = true;
          sm.last_seq[static_cast<std::size_t>(part)] = cta.seq;
          sm.last_warp[static_cast<std::size_t>(part)] = w.warp_idx;
          ++st.issued;
          if (op.kind == OpKind::Issue) {
            ++w.group_idx;
            if (w.group_idx == op.b) {
              if (op.c >= 0) {
                const int32_t slot = static_cast<int32_t>(op.c);
                ++w.pending_count;
                w.inflight.push_back(
                    OracleToken{now + unit.latency, slot, w.gen[static_cast<std::size_t>(slot)]});
              }
              ++w.pc;
              w.group_idx = 0;
              if (zero_cost(tmpl, cta, w, now) < 0) {
                err = "oracle runtime error";
                return false;
              }
            }
          } else if (op.kind == OpKind::CpAsync) {
            out.memory.useful_bytes += ub;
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
              cta.panel_events.push_back(
                  OraclePanelEvent{now + unit.latency, 1, cp_slot, ps.gen});
            } else {
              const uint64_t mid = next_mop_id++;
              OracleMemOp mop;
              mop.sm_idx = s;
              mop.cta_seq = cta.seq;
              mop.warp_idx = w.warp_idx;
              mop.slot = -1;
              mop.gen = ps.gen;
              mop.is_cp_async = true;
              mop.panel_slot = cp_slot;
              mop.rem_sectors = static_cast<int64_t>(secs.size());
              mop.max_ret = 0;
              pending_mops.emplace(mid, mop);
              for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
                const auto& sc = secs[s_idx];
                const bool nl = (s_idx == 0) || ((sc.first & ~uint64_t{127}) !=
                                                 (secs[s_idx - 1].first & ~uint64_t{127}));
                sm.port_fifo.push_back(OraclePortSector{sc.first, false, nl, sc.second, mid});
              }
            }
            ++w.pc;
            w.group_idx = 0;
            if (zero_cost(tmpl, cta, w, now) < 0) {
              err = "oracle runtime error";
              return false;
            }
          } else {
            out.memory.useful_bytes += ub;
            ++w.pending_count;
            const int32_t tok_slot = static_cast<int32_t>(op.c);
            const uint64_t tok_gen =
                (op.c >= 0) ? w.gen[static_cast<std::size_t>(op.c)] : uint64_t{0};
            if (secs.empty()) {
              w.inflight.push_back(OracleToken{now + unit.latency, tok_slot, tok_gen});
            } else {
              const uint64_t mid = next_mop_id++;
              OracleMemOp mop;
              mop.sm_idx = s;
              mop.cta_seq = cta.seq;
              mop.warp_idx = w.warp_idx;
              mop.slot = tok_slot;
              mop.gen = tok_gen;
              mop.is_cp_async = false;
              mop.panel_slot = 0;
              mop.rem_sectors = static_cast<int64_t>(secs.size());
              mop.max_ret = 0;
              pending_mops.emplace(mid, mop);
              for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
                const auto& sc = secs[s_idx];
                const bool nl = (s_idx == 0) || ((sc.first & ~uint64_t{127}) !=
                                                 (secs[s_idx - 1].first & ~uint64_t{127}));
                sm.port_fifo.push_back(
                    OraclePortSector{sc.first, op.kind == OpKind::Store, nl, sc.second, mid});
              }
            }
            ++w.pc;
            w.group_idx = 0;
            if (zero_cost(tmpl, cta, w, now) < 0) {
              err = "oracle runtime error";
              return false;
            }
          }
        }
      }
    }

    // End of phase 6: SM request ports.
    const uint64_t now_u = static_cast<uint64_t>(now);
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
        auto it = pending_mops.find(front.mop_id);
        it->second.max_ret = std::max<int64_t>(it->second.max_ret, rc);
        --it->second.rem_sectors;
        if (it->second.rem_sectors == 0) {
          const OracleMemOp mop = it->second;
          pending_mops.erase(it);
          for (OracleCta& cta : sms[mop.sm_idx].ctas) {
            if (cta.seq == mop.cta_seq) {
              if (mop.is_cp_async) {
                cta.panel_events.push_back(
                    OraclePanelEvent{mop.max_ret, 1, mop.panel_slot, mop.gen});
              } else {
                cta.warps[static_cast<std::size_t>(mop.warp_idx)].inflight.push_back(
                    OracleToken{mop.max_ret, mop.slot, mop.gen});
              }
              break;
            }
          }
        }
        sm.port_fifo.pop_front();
      }
    }

    // End of cycle resource return.
    for (OracleSm& sm : sms) {
      sm.blocks -= sm.ret_blocks;
      sm.warps -= sm.ret_warps;
      sm.smem -= sm.ret_smem;
      sm.ret_blocks = 0;
      sm.ret_warps = 0;
      sm.ret_smem = 0;
      for (int64_t part = 0; part < p.partitions; ++part) {
        sm.part_regs[static_cast<std::size_t>(part)] -= sm.ret_part_regs[static_cast<std::size_t>(part)];
        sm.ret_part_regs[static_cast<std::size_t>(part)] = 0;
      }
    }
  }
  err = "oracle exceeded cycle cap";
  return false;
}

}  // namespace detail

inline void run_v4_tests(int& failures) {
  auto check_true = [&](bool cond, const std::string& label) {
    if (!cond) {
      std::cerr << "FAIL: " << label << '\n';
      ++failures;
    }
  };
  auto check_eq_i64 = [&](int64_t actual, int64_t expected, const std::string& label) {
    if (actual != expected) {
      std::cerr << "FAIL: " << label << " (actual=" << actual << ", expected=" << expected << ")\n";
      ++failures;
    }
  };
  auto check_eq_str = [&](const std::string& actual, const std::string& expected, const std::string& label) {
    if (actual != expected) {
      std::cerr << "FAIL: " << label << " (actual=" << actual << ", expected=" << expected << ")\n";
      ++failures;
    }
  };
  auto check_rejects_dir = [&](const std::string& text,
                               const std::string& arrays_dir,
                               const std::string& label) {
    std::istringstream iss(text);
    LoweredPlan plan;
    std::string err;
    if (parse_lowered_stream(iss, arrays_dir, plan, err)) {
      std::cerr << "FAIL: expected rejection for " << label << ", but parse succeeded\n";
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
      std::cerr << "FAIL: parse failed for " << label << ": " << err << '\n';
      ++failures;
    }
    return plan;
  };
  auto verify_v4_oracle = [&](const LoweredPlan& plan, const EngineOutput& actual, const std::string& label) {
    EngineOutput exp;
    std::string err;
    check_true(detail::run_v4_cycle_stepped_oracle(plan, exp, err), label + " v4 oracle: " + err);
    check_eq_str(format_run_json(actual), format_run_json(exp), label + " matches v4 oracle");
  };

  detail::TempDir tmp;
  const std::string dir_str = tmp.path.string();
  const std::string sha_i32_03 = detail::write_i32_array_file(tmp.path / "a_03.bin", {0, 3});
  const std::string sha_i32_neg = detail::write_i32_array_file(tmp.path / "a_neg.bin", {-1, 2});
  const std::string sha_i32_zero = detail::write_i32_array_file(tmp.path / "a_zero.bin", {0});
  const std::string sha_i32_empty = detail::write_i32_array_file(tmp.path / "empty.bin", {});
  const std::string sha_i32_10 = detail::write_i32_array_file(tmp.path / "sub/lanes.bin", {1, 0});
  const std::string sha_i32_4 = detail::write_i32_array_file(tmp.path / "gather4.bin", {0, 4});
  const std::string sha_i64_gather =
      detail::write_i64_array_file(tmp.path / "g_i64.bin", {5, 2, 7, 5});
  const std::string sha_i64_neg =
      detail::write_i64_array_file(tmp.path / "g_neg.bin", {-1, 0});
  const std::string sha_i64_extremes = detail::write_i64_array_file(
      tmp.path / "extremes.bin",
      {std::numeric_limits<int64_t>::min(), -1, std::numeric_limits<int64_t>::max()});
  const std::string sha_i32_extremes = detail::write_i32_array_file(
      tmp.path / "i32_extremes.bin",
      {std::numeric_limits<int32_t>::min(), -1, std::numeric_limits<int32_t>::max()});

  // Create symlink file and symlink directory for security tests.
  {
    std::error_code ec;
    std::filesystem::create_directories(tmp.path / "real_sub");
    detail::write_i32_array_file(tmp.path / "real_sub/target.bin", {1, 2});
    std::filesystem::create_symlink(tmp.path / "a_03.bin", tmp.path / "sym_file.bin", ec);
    std::filesystem::create_directory_symlink(tmp.path / "real_sub", tmp.path / "sym_dir", ec);
  }

  // -------------------------------------------------------------------------
  // 1. v3 rejects v4 constructs & v4 parsing/security/bounds rejections.
  // -------------------------------------------------------------------------
  {
    const std::string v3_prefix =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 1 1 1\n";

    // v3 must reject arrays section.
    check_rejects_dir(v3_prefix +
                          "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v3 rejects arrays section");
    // v3 must reject 7-field template (panel_slots).
    check_rejects_dir(v3_prefix +
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v3 rejects panel_slots on template");
    // v3 must reject loop a=0.
    check_rejects_dir(v3_prefix +
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 1 1\n"
                          "role 1 0 1\nop 3 0 0 -1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v3 rejects zero-count loop");
    // v3 must reject op kind 6 (cp_async).
    check_rejects_dir(v3_prefix +
                          "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1\n"
                          "role 1 0 1\nop 6 0 0 -1 0 0\nmem 4 1 0 0 0 0 0\nslot 0 0 -1 0 1\n"
                          "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v3 rejects cp_async");
    // v3 must reject v4 mem format (9+D fields).
    check_rejects_dir(v3_prefix +
                          "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1\n"
                          "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
                          "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v3 rejects v4 mem format");

    const std::string p4 = detail::make_base_v4_prefix();

    // v4 missing arrays section.
    check_rejects_dir(p4 +
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 requires arrays section");
    // v4 missing panel_slots on template.
    check_rejects_dir(p4 +
                          "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 template requires panel_slots");
    // v4 panel_slots > 1024.
    check_rejects_dir(p4 +
                          "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 1025 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 panel_slots > 1024");
    // v4 array leading-zero grammar, uppercase sha256, bad relpaths, symlinks, size, digest.
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 02 " + sha_i32_03 + " a_03.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 leading zero numel rejected");
    {
      std::string upper_sha = sha_i32_03;
      upper_sha[0] = 'A';
      check_rejects_dir(p4 +
                            "arrays 1\narray 0 2 " + upper_sha + " a_03.bin\n"
                            "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                            "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                        dir_str, "v4 uppercase sha256 rejected");
    }
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " /abs.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 leading slash relpath");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " sub\\\\lanes.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 backslash relpath");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " ../a_03.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 dotdot relpath");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " ./a_03.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 dot relpath");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " sub//lanes.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 empty segment relpath");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " sym_file.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 symlink file rejected");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " sym_dir/target.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 symlink dir segment rejected");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_03 + " real_sub\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 directory target rejected");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 3 " + sha_i32_03 + " a_03.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 array size mismatch rejected");
    check_rejects_dir(p4 +
                          "arrays 1\narray 0 2 " + sha_i32_zero + " a_03.bin\n"
                          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
                          "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 array sha256 mismatch rejected");

    // Verify INT32/INT64 little-endian extreme decode min_val/max_val.
    {
      const std::string ext_txt =
          p4 + "arrays 2\n"
               "array 0 3 " + sha_i32_extremes + " i32_extremes.bin\n"
               "array 1 3 " + sha_i64_extremes + " extremes.bin\n"
               "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\n"
               "role 1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan ext_plan = must_parse_dir(ext_txt, dir_str, "i32/i64 extremes");
      check_eq_i64(ext_plan.arrays[0].min_val, std::numeric_limits<int32_t>::min(), "i32 min_val");
      check_eq_i64(ext_plan.arrays[0].max_val, std::numeric_limits<int32_t>::max(), "i32 max_val");
      check_eq_i64(ext_plan.arrays[1].min_val, std::numeric_limits<int64_t>::min(), "i64 min_val");
      check_eq_i64(ext_plan.arrays[1].max_val, std::numeric_limits<int64_t>::max(), "i64 max_val");
    }

    // Dynamic loop idx checks: non-zero a, non-zero lane, int64 dtype, empty array OOB.
    check_rejects_dir(p4 + "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
                           "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 3 1 0 -1 1 0\nidx 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 dyn loop a != 0");
    check_rejects_dir(p4 + "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
                           "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 3 0 0 -1 1 0\nidx 0 0 0 1 0 1 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 dyn loop idx.lane != 0");
    check_rejects_dir(p4 + "arrays 1\narray 1 4 " + sha_i64_gather + " g_i64.bin\n"
                           "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 3 0 0 -1 1 0\nidx 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 dyn loop int64 array rejected");
    check_rejects_dir(p4 + "arrays 1\narray 0 0 " + sha_i32_empty + " empty.bin\n"
                           "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 3 0 0 -1 1 0\nidx 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 reachable dyn loop on empty array rejected");

    // Mem / cp_async / gather / slot rejections.
    check_rejects_dir(p4 + "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 1 1 0 0 0 0 0 0\nidx 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 lanes_is_idx=1 requires lanes_val=0");
    check_rejects_dir(p4 + "arrays 0\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 4 0 0 -1 0 0\nmem 32 0 1 0 0 0 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 load rejects bulk 32 bytes");
    check_rejects_dir(p4 + "arrays 0\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 1\n"
                           "role 1 0 1\nop 6 0 0 -1 0 0\nmem 64 0 2 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 bulk cp_async rejects static lanes=2");
    check_rejects_dir(p4 + "arrays 0\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 1\n"
                           "role 1 0 1\nop 6 0 0 -1 0 0\nmem 48 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 cp_async rejects 48 bytes");
    check_rejects_dir(p4 + "arrays 0\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 1\n"
                           "role 1 0 1\nop 6 0 0 -1 0 0\nmem 64 0 1 16 0 0 0 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 bulk cp_async offset must be multiple of 32");
    check_rejects_dir(p4 + "arrays 1\narray 1 4 " + sha_i64_gather + " g_i64.bin\n"
                           "buffers 1\nbuffer 0 1024\ntemplates 1\ntemplate 32 32 0 0 1 1 1\n"
                           "role 1 0 1\nop 6 0 0 -1 0 0\nmem 64 0 1 0 0 0 0 1 0\n"
                           "gather 4 16 32 0 0 0 1 0 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 bulk cp_async gather mul_q alignment 32");
    // Gather g_max non-monotonic check: div=4, mul_q=0, mul_r=16, V=4 -> f(4)=0, f(3)=48, +4B=52!
    check_rejects_dir(p4 + "arrays 1\narray 0 2 " + sha_i32_4 + " gather4.bin\n"
                           "buffers 1\nbuffer 0 32\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 1 0\n"
                           "gather 4 0 16 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 gather g_max non-monotonic overflow rejected (52 > 32)");
    // Same setup with buffer 64B must PASS (52 <= 64).
    must_parse_dir(p4 + "arrays 1\narray 0 2 " + sha_i32_4 + " gather4.bin\n"
                        "buffers 1\nbuffer 0 64\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                        "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 1 0\n"
                        "gather 4 0 16 0 0 0 1 0 0 0\n"
                        "grids 1\ngrid 0 0 1 0\nend\n",
                   dir_str, "v4 gather g_max exact fit 52 <= 64");
    // Overflow-free Int128 buffer check when V = INT64_MAX and mul_q = 16.
    check_rejects_dir(p4 + "arrays 1\narray 1 3 " + sha_i64_extremes + " extremes.bin\n"
                           "buffers 1\nbuffer 0 1024\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 1 0\n"
                           "gather 1 16 0 0 0 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 gather Int128 overflow-safe rejection");
    // Panel slot rejections.
    check_rejects_dir(p4 + "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                           "role 1 0 1\nop 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 panel_acquire requires panel_slots >= 1");
    check_rejects_dir(p4 + "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 2 1 1\n"
                           "role 1 0 1\nop 7 0 0 -1 0 0\nslot 0 0 -1 1 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 slot loop=-1 requires offset=0");
    check_rejects_dir(p4 + "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 2 1 1\n"
                           "role 1 0 1\nop 7 0 0 -1 0 0\nslot 0 0 0 0 2\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 slot loop >= enclosing depth");
    check_rejects_dir(p4 + "arrays 0\nbuffers 0\ntemplates 1\ntemplate 64 32 0 0 2 1 1\n"
                           "role 2 0 1\nop 7 0 0 -1 0 0\nslot 1 1 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 slot warp range exceeds panel_slots");
    check_rejects_dir(p4 + "arrays 0\nbuffers 0\ntemplates 1\ntemplate 64 32 0 0 2 1 1\n"
                           "role 2 0 1\nop 8 3 1 -1 0 0\nslot 0 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 panel_commit producers > cta_warps");

    // Static reachability: 0-trip loop skips IndexSpec and buffer bounds, NOT alignment/depth/slot.
    must_parse_dir(p4 + "arrays 2\narray 0 0 " + sha_i32_empty + " empty.bin\n"
                        "array 0 1 " + sha_i32_zero + " a_zero.bin\n"
                        "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 4\n"
                        "role 1 0 4\n"
                        "op 3 0 1 -1 0 0\n"
                        "op 4 0 0 -1 0 0\nmem 4 0 1 1024 0 0 0 1 1 0\ngather 4 4 4 0 99 0 1 0 0 1 0\n"
                        "op 3 0 1 -1 1 0\nidx 1 0 0 1 0 0 0\n"
                        "op 5 0 0 -1 0 0\nmem 4 1 0 2048 0 0 0 0 1 0\nidx 0 55 0 1 0 0 1 0\n"
                        "grids 1\ngrid 0 0 1 0\nend\n",
                   dir_str, "v4 unreachable 0-trip static & dynamic loops skip bounds");
    // Unreachable 0-trip loop STILL checks gather depth.
    check_rejects_dir(p4 + "arrays 1\narray 0 0 " + sha_i32_empty + " empty.bin\n"
                           "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 2\n"
                           "role 1 0 2\nop 3 0 1 -1 0 0\n"
                           "op 4 0 0 -1 0 0\nmem 4 0 1 1024 0 0 0 1 1 0\ngather 4 4 4 0 99 0 1 0 0 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 unreachable loop STILL validates gather depth");
    // Unreachable 0-trip loop STILL checks SlotSpec & alignment.
    check_rejects_dir(p4 + "arrays 0\nbuffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 2\n"
                           "role 1 0 2\nop 3 0 1 -1 0 0\n"
                           "op 7 0 0 -1 0 0\nslot 1 0 -1 0 1\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 unreachable loop STILL validates SlotSpec");
    check_rejects_dir(p4 + "arrays 0\nbuffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 1 1 2\n"
                           "role 1 0 2\nop 3 0 1 -1 0 0\n"
                           "op 4 0 0 -1 0 0\nmem 4 0 1 2 0 0 0 0 1 0\n"
                           "grids 1\ngrid 0 0 1 0\nend\n",
                      dir_str, "v4 unreachable loop STILL validates alignment");
    // Reachable mem with dynamic max_lanes == 0 skips gather IndexSpec & buffer bounds.
    must_parse_dir(p4 + "arrays 2\narray 0 1 " + sha_i32_zero + " a_zero.bin\n"
                        "array 1 0 " + sha_i32_empty + " empty.bin\n"
                        "buffers 1\nbuffer 0 256\ntemplates 1\ntemplate 32 32 0 0 0 1 1\n"
                        "role 1 0 1\nop 4 0 0 -1 0 0\nmem 4 1 0 -1024 0 0 0 1 0\n"
                        "idx 0 0 0 1 0 0 0\ngather 4 4 4 1 999 0 1 0 0 0\n"
                        "grids 1\ngrid 0 0 1 0\nend\n",
                   dir_str, "v4 max_lanes==0 skips gather index & buffer bounds");
  }

  // -------------------------------------------------------------------------
  // 2. Engine semantics: dynamic loop, cta_div, negative dynamic loop error.
  // -------------------------------------------------------------------------
  {
    const std::string dyn_loop_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 32768 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 1 1 1\n"
        "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
        "buffers 0\n"
        "templates 1\ntemplate 32 32 0 0 0 1 2\nrole 1 0 2\n"
        "op 3 0 1 -1 1 0\nidx 0 0 1 2 0 0 0\n"
        "op 0 0 1 -1 0 0\n"
        "grids 1\ngrid 0 0 4 0\nend\n";
    // With cta_dispatch_q16=32768 and 4 CTAs: c=0,1 at cycle 0 (0/2=0 -> 0 iters),
    // c=2,3 at cycle 1 (2/2=1, 3/2=1 -> 3 issues each, serialized 1/cycle on partition!).
    const LoweredPlan plan = must_parse_dir(dyn_loop_txt, dir_str, "dyn loop cta_div");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq_i64(out.templates[0].stalls.issued, 6, "dyn loop cta_div issued=6");
    verify_v4_oracle(plan, out, "dyn_loop_cta_div");

    // Negative dynamic loop count runtime failure.
    const std::string neg_loop_txt =
        detail::make_base_v4_prefix() +
        "arrays 1\narray 0 2 " + sha_i32_neg + " a_neg.bin\n"
        "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 2\nrole 1 0 2\n"
        "op 3 0 1 -1 1 0\nidx 0 0 1 1 0 0 0\nop 0 0 1 -1 0 0\n"
        "grids 1\ngrid 0 0 2 0\nend\n";
    const LoweredPlan neg_plan = must_parse_dir(neg_loop_txt, dir_str, "neg dyn loop parse");
    EngineOutput neg_out;
    check_true(!run_engine(neg_plan, neg_out, err), "neg dyn loop fails at runtime");
  }

  // -------------------------------------------------------------------------
  // 3. Dynamic lanes == 0: 0 sectors, does not stall on full SM port queue.
  // -------------------------------------------------------------------------
  {
    const std::string dyn_lanes_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 2 0 0 0 0\n"
        "memory 1000 1 4 4 4 4 8 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 2 1 2\n"
        "arrays 1\narray 0 2 " + sha_i32_10 + " sub/lanes.bin\n"
        "buffers 1\nbuffer 0 4096\n"
        "templates 1\ntemplate 64 32 0 0 0 2 2\nrole 1 0 1\nrole 1 1 1\n"
        "op 4 0 0 -1 0 0\nmem 4 0 32 0 0 0 32 0 0\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 4 0 0\nidx 0 1 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan plan = must_parse_dir(dyn_lanes_txt, dir_str, "dyn lanes == 0");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq_i64(out.memory.useful_bytes, 128, "dyn lanes=0 useful_bytes=128");
    check_eq_i64(out.memory.load_sectors, 32, "dyn lanes=0 load_sectors=32");
    check_eq_i64(out.templates[0].stalls.memory_queue, 0, "dyn lanes=0 skips memory_queue stall");
    check_eq_i64(out.templates[0].stalls.issued, 2, "dyn lanes=0 still issues unit group");
    verify_v4_oracle(plan, out, "dyn_lanes_zero");
  }

  // -------------------------------------------------------------------------
  // 4. Gather int64 + hand-derived cycles + negative gather value runtime error.
  // -------------------------------------------------------------------------
  {
    const std::string gather_txt =
        detail::make_base_v4_prefix() +
        "arrays 1\narray 1 4 " + sha_i64_gather + " g_i64.bin\n"
        "buffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 32 32 0 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 0 3 0 0 0 0 1 0\n"
        "gather 4 64 8 0 0 0 1 0 1 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan plan = must_parse_dir(gather_txt, dir_str, "gather i64");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq_i64(out.cycles, 5, "gather i64 cycles=5");
    check_eq_i64(out.memory.useful_bytes, 12, "gather i64 useful_bytes=12");
    check_eq_i64(out.memory.load_sectors, 2, "gather i64 coalesced 2 sectors");
    check_eq_i64(out.memory.l2_misses, 2, "gather i64 2 misses");
    check_eq_i64(out.memory.dram_read_sectors, 2, "gather i64 dram_reads=2");
    verify_v4_oracle(plan, out, "gather_i64");

    // Negative gather runtime failure.
    const std::string neg_gather_txt =
        detail::make_base_v4_prefix() +
        "arrays 1\narray 1 2 " + sha_i64_neg + " g_neg.bin\n"
        "buffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 32 32 0 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 0 1 0 0 0 0 1 0\n"
        "gather 4 64 8 0 0 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan neg_plan = must_parse_dir(neg_gather_txt, dir_str, "neg gather parse");
    EngineOutput neg_out;
    check_true(!run_engine(neg_plan, neg_out, err), "neg gather value fails at runtime");
  }

  // -------------------------------------------------------------------------
  // 5. Panel lifecycle, bulk cp_async 256B, Phase 1 commutativity, stale gen.
  // -------------------------------------------------------------------------
  {
    // 5a: Single producer + single consumer, bulk cp_async 256B (8 sectors, 8192 q16 = 8/cycle).
    const std::string panel_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 0 0 8192 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 4 1 1\n"
        "arrays 0\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 64 32 0 0 1 2 6\nrole 1 0 3\nrole 1 3 3\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 256 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 0 0 1 -1 0 0\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan plan = must_parse_dir(panel_txt, dir_str, "panel bulk cp_async 256B");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq_i64(out.cycles, 12, "panel 256B cycles=12");
    check_eq_i64(out.templates[0].stalls.issued, 2, "panel 256B issued=2");
    check_eq_i64(out.templates[0].stalls.dependency, 11, "panel 256B dependency=11");
    check_eq_i64(out.memory.useful_bytes, 256, "panel 256B useful_bytes=256");
    check_eq_i64(out.memory.load_sectors, 8, "panel 256B load_sectors=8");
    check_eq_i64(out.memory.l2_misses, 8, "panel 256B l2_misses=8");
    verify_v4_oracle(plan, out, "panel_bulk_256");

    // 5b: Same-cycle Phase 1 commutativity (PanelCommitEvent & CopyComplete both at cycle 1).
    const std::string commute_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 4 1 1\n"
        "arrays 1\narray 0 1 " + sha_i32_zero + " a_zero.bin\n"
        "buffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 64 32 0 0 1 2 6\nrole 1 0 3\nrole 1 3 3\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 64 1 0 0 0 0 0 0 0\nidx 0 0 0 1 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 0 0 1 -1 0 0\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan cplan = must_parse_dir(commute_txt, dir_str, "phase1 commit/copy commute");
    EngineOutput cout;
    check_true(run_engine(cplan, cout, err), err);
    check_eq_i64(cout.cycles, 2, "phase1 commute cycles=2");
    check_eq_i64(cout.templates[0].stalls.dependency, 1, "phase1 commute dependency=1");
    check_eq_i64(cout.memory.load_sectors, 0, "phase1 commute 0 sectors");
    verify_v4_oracle(cplan, cout, "phase1_commute");

    // 5c: Double-buffered ping-pong loop (mod=2, 4 iterations) + multi-producer/multi-reader.
    const std::string pingpong_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 8 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 327680 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 8 1 2\n"
        "arrays 0\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 128 32 0 0 2 2 8\nrole 2 0 4\nrole 2 4 4\n"
        "op 3 4 3 -1 0 0\n"
        "op 7 0 0 -1 0 0\nslot 0 0 0 0 2\n"
        "op 6 0 0 -1 0 0\nmem 32 0 1 0 0 32 0 0 1 128\nslot 0 0 0 0 2\n"
        "op 8 2 2 -1 0 0\nslot 0 0 0 0 2\n"
        "op 3 4 3 -1 0 0\n"
        "op 9 0 0 -1 0 0\nslot 0 0 0 0 2\n"
        "op 0 0 1 -1 0 0\n"
        "op 10 0 0 -1 0 0\nslot 0 0 0 0 2\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan ppplan = must_parse_dir(pingpong_txt, dir_str, "pingpong multi producer/reader");
    EngineOutput ppout;
    check_true(run_engine(ppplan, ppout, err), err);
    check_eq_i64(ppout.memory.load_sectors, 8, "pingpong 2*4=8 load_sectors");
    verify_v4_oracle(ppplan, ppout, "pingpong_multi");

    // 5d: Stale cp_async return across PanelFreeEvent: gen 0 slow copy returns AFTER gen 1 starts.
    const std::string stale_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 1310720 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 2\nunit 0 2 1 1\nunit 1 2 1 10\n"
        "arrays 1\narray 0 2 " + sha_i32_10 + " sub/lanes.bin\n"
        "buffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 64 32 0 0 1 2 10\nrole 1 0 6\nrole 1 6 4\n"
        // Producer: gen 0 slow copy -> commit -> acquire -> gen 1 fast 0-lane copy (lat=10) -> commit
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 32 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 1 0 -1 0 0\nmem 32 1 0 0 0 0 0 0 0\nidx 0 1 0 1 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        // Consumer: immediate release gen 0 (no wait!) -> wait gen 1 -> issue -> release gen 1
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 0 0 1 -1 0 0\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan splan = must_parse_dir(stale_txt, dir_str, "stale cp_async gen");
    EngineOutput sout;
    check_true(run_engine(splan, sout, err), err);
    // Gen 0 copy returns at cycles(drain=23) = 23 (> gen 1 free at 13), so CTA waits until cycle 23!
    check_true(sout.cycles >= 20, "stale cp_async gates CTA retirement until slow gen0 returns");
    check_eq_i64(sout.templates[0].stalls.issued, 3, "stale cp_async issued=3");
    verify_v4_oracle(splan, sout, "stale_cp_async_gen");

    // 5e: cp_async explicit token releases at now + unit.latency (faster than DRAM data return).
    const std::string ctok_txt =
        "andante.sm120.lowered.v4\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
        "memory 1000 1 4 4 8 4 16 0 1 0 0 1310720 0 65536 0 32 4 1 256 0 0\n"
        "interval 0\nunits 1\nunit 0 2 1 2\n"
        "arrays 0\nbuffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 64 32 0 0 1 2 7\nrole 1 0 4\nrole 1 4 3\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 0 0 0\nmem 32 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "op 0 0 1 -1 0 1 0\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 0 0 1 -1 0 0\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    const LoweredPlan ctplan = must_parse_dir(ctok_txt, dir_str, "cp_async explicit cmd token");
    EngineOutput ctout;
    check_true(run_engine(ctplan, ctout, err), err);
    verify_v4_oracle(ctplan, ctout, "cp_async_explicit_token");

    // 5f: Panel runtime error conditions & panel deadlock.
    // cp_async after panel_commit (unowned).
    const std::string unowned_txt =
        detail::make_base_v4_prefix() +
        "arrays 0\nbuffers 1\nbuffer 0 256\n"
        "templates 1\ntemplate 32 32 0 0 1 1 3\nrole 1 0 3\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 32 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    EngineOutput err_out;
    check_true(!run_engine(must_parse_dir(unowned_txt, dir_str, "unowned cp_async"), err_out, err),
               "cp_async after commit fails loudly");

    // Double panel_commit while commit is already scheduled.
    const std::string double_commit_txt =
        detail::make_base_v4_prefix() +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 1 2 2\nrole 1 0 1\nrole 1 1 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_true(!run_engine(must_parse_dir(double_commit_txt, dir_str, "double commit"), err_out, err),
               "double panel_commit fails loudly");

    // Conflicting panel_commit counts across two producers.
    const std::string conflict_commit_txt =
        detail::make_base_v4_prefix() +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 1 2 2\nrole 1 0 1\nrole 1 1 1\n"
        "op 8 2 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 8 2 2 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_true(!run_engine(must_parse_dir(conflict_commit_txt, dir_str, "conflict commit"), err_out, err),
               "conflicting panel_commit counts fails loudly");

    // Missing panel_commit -> deadlock at cycle 0.
    const std::string panel_deadlock_txt =
        detail::make_base_v4_prefix() +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 1 1 1\nrole 1 0 1\n"
        "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_true(!run_engine(must_parse_dir(panel_deadlock_txt, dir_str, "panel deadlock"), err_out, err),
               "panel_wait without commit deadlocks");
    check_true(err.find("deadlock at cycle 0") != std::string::npos,
               "panel_wait deadlock reports cycle 0");

    // Double panel_release on same generation fails loudly.
    const std::string double_release_txt =
        detail::make_base_v4_prefix() +
        "arrays 0\nbuffers 0\n"
        "templates 1\ntemplate 96 32 0 0 1 3 3\nrole 1 0 1\nrole 1 1 1\nrole 1 2 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_true(!run_engine(must_parse_dir(double_release_txt, dir_str, "double release"), err_out, err),
               "double panel_release fails loudly");

    // Runtime dynamic lanes > 1 on bulk cp_async fails loudly.
    const std::string bulk_bad_lanes_txt =
        detail::make_base_v4_prefix() +
        "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
        "buffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 1 1\nrole 1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 1024 1 0 0 0 0 0 0 0\nidx 0 1 0 1 0 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    check_true(!run_engine(must_parse_dir(bulk_bad_lanes_txt, dir_str, "bulk dyn lanes=3"), err_out, err),
               "bulk cp_async with runtime lanes=3 fails loudly");

    // Max 1024B bulk cp_async (32 sectors) + parse_lowered_file default arrays_dir resolution.
    const std::string file_plan_txt =
        detail::make_base_v4_prefix() +
        "arrays 1\narray 0 2 " + sha_i32_10 + " sub/lanes.bin\n"
        "buffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 1 3\nrole 1 0 3\n"
        "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
        "op 6 0 0 -1 0 0\nmem 1024 1 0 0 0 0 0 0 0\nidx 0 0 0 1 0 0 0\nslot 0 0 -1 0 1\n"
        "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    {
      const std::filesystem::path plan_path = tmp.path / "plan.txt";
      std::ofstream pofs(plan_path, std::ios::out | std::ios::binary | std::ios::trunc);
      pofs << file_plan_txt;
      pofs.close();
      LoweredPlan fplan;
      check_true(parse_lowered_file(plan_path.string(), fplan, err),
                 "parse_lowered_file resolves default arrays_dir from plan parent: " + err);
      EngineOutput fout;
      check_true(run_engine(fplan, fout, err), err);
      check_eq_i64(fout.memory.useful_bytes, 1024, "bulk 1024B cp_async useful_bytes=1024");
      check_eq_i64(fout.memory.load_sectors, 32, "bulk 1024B cp_async load_sectors=32");
      verify_v4_oracle(fplan, fout, "bulk_1024_cp_async");
    }

    // 3-arg parse_lowered_stream without arrays_dir: accepts empty arrays, rejects A >= 1.
    {
      const std::string v4_empty_arr =
          detail::make_base_v4_prefix() +
          "arrays 0\nbuffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 1\nrole 1 0 1\n"
          "op 0 0 1 -1 0 0\ngrids 1\ngrid 0 0 1 0\nend\n";
      std::istringstream iss_ok(v4_empty_arr);
      LoweredPlan plan_ok;
      std::string parse_err;
      check_true(parse_lowered_stream(iss_ok, plan_ok, parse_err),
                 "3-arg parse_lowered_stream accepts v4 with arrays 0: " + parse_err);

      const std::string v4_nonempty_arr =
          detail::make_base_v4_prefix() +
          "arrays 1\narray 0 2 " + sha_i32_03 + " a_03.bin\n"
          "buffers 0\ntemplates 1\ntemplate 32 32 0 0 0 1 0\nrole 1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      std::istringstream iss_fail(v4_nonempty_arr);
      LoweredPlan plan_fail;
      check_true(!parse_lowered_stream(iss_fail, plan_fail, parse_err),
                 "3-arg parse_lowered_stream rejects v4 with non-empty arrays");
    }

    // 5g: Mixed frozen partition (!Uniform) PanelEvent::CopyComplete wakeup + mixed-to-uniform compaction.
    {
      const std::string mixed_panel_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 32768 4 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 2 655360 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 0 4 1 1\nunit 0 1 30 30\n"
          "arrays 0\nbuffers 1\nbuffer 0 256\n"
          "templates 2\n"
          "template 64 32 0 0 0 2 3\nrole 1 0 2\nrole 1 2 1\n"
          "op 0 1 1 0 0 0\nop 1 0 0 -1 0 1 0\nop 0 1 1 -1 0 0\n"
          "template 64 32 0 0 1 2 6\nrole 1 0 3\nrole 1 3 3\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 6 0 0 -1 0 0\nmem 64 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 0 0 1 -1 0 0\n"
          "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "grids 2\ngrid 0 0 1 0\ngrid 1 1 1 0\nend\n";
      const LoweredPlan mplan = must_parse_dir(mixed_panel_txt, dir_str, "mixed frozen panel wakeup");
      EngineOutput mout;
      check_true(run_engine(mplan, mout, err), err);
      verify_v4_oracle(mplan, mout, "mixed_frozen_panel_wakeup");
    }

    // 5h: 3-partition counterexample & same-cycle commit->frozen-cp_async ordering (p > p_cur).
    {
      // Case 1: W0 on p0 locks SM unit 0; W1 on p1 stalls UnitBusy on cp_async (role 1 op 2);
      // W2 on p2 commits slot 0 -> fails with "role 1 op 2: cp_async panel slot 0 not owned for writing".
      const std::string counter_3p_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 4 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 1 1 10 10\nunit 0 1 5 5\n"
          "arrays 0\nbuffers 1\nbuffer 0 256\n"
          "templates 1\ntemplate 96 32 0 0 1 3 6\nrole 1 0 1\nrole 1 1 2\nrole 1 3 3\n"
          "op 0 0 1 -1 0 0\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 6 0 0 -1 0 0\nmem 64 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
          "op 0 1 1 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan cp_plan = must_parse_dir(counter_3p_txt, dir_str, "3-partition cp_async counterexample");
      EngineOutput cp_out;
      std::string cp_err;
      check_true(!run_engine(cp_plan, cp_out, cp_err), "3-partition cp_async ownership violation fails");
      check_true(cp_err.find("role 1 op 2: cp_async panel slot 0 not owned for writing") != std::string::npos,
                 "3-partition exact cp_async error: " + cp_err);
      std::string o_err;
      check_true(!detail::run_v4_cycle_stepped_oracle(cp_plan, cp_out, o_err),
                 "oracle 3-partition cp_async fails");
      check_true(o_err.find("oracle cp_async panel ownership violation") != std::string::npos,
                 "oracle 3-partition cp_async error: " + o_err);

      // Case 2: p_commit < p_cp_async in the same cycle while p1 > p0 is frozen on UnitBusy cp_async
      // and p2 hits an error later in that same cycle -> waking p1 > p0 ensures role 1 op 5 fails FIRST.
      const std::string same_cyc_3p_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 4 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 0 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 3\nunit 1 1 10 10\nunit 0 1 5 5\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 1\nbuffer 0 256\n"
          "templates 1\ntemplate 96 32 0 0 2 3 11\nrole 1 0 4\nrole 1 4 2\nrole 1 6 5\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 1 1 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 6 0 0 -1 0 0\nmem 64 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
          "op 0 2 1 -1 0 0\n"
          "op 0 1 1 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 8 1 1 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 1 0 -1 0 1\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan sc_plan = must_parse_dir(same_cyc_3p_txt, dir_str, "3-partition same-cycle commit->wake");
      EngineOutput sc_out;
      std::string sc_err;
      check_true(!run_engine(sc_plan, sc_out, sc_err), "same-cycle commit->wake cp_async fails");
      check_true(sc_err.find("role 1 op 5: cp_async panel slot 0 not owned for writing") != std::string::npos,
                 "same-cycle p1 > p0 woken before p2 error: " + sc_err);
      std::string sc_o_err;
      check_true(!detail::run_v4_cycle_stepped_oracle(sc_plan, sc_out, sc_o_err),
                 "oracle same-cycle commit->wake fails");
      check_true(sc_o_err.find("oracle cp_async panel ownership violation") != std::string::npos,
                 "oracle same-cycle cp_async error: " + sc_o_err);
    }

    // 5i: Empty-partition pending token retirement inside try_run_sm_pure_window (SM-scoped unit active).
    {
      const std::string empty_part_tok_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 2 32 128 2 4 1024 64 128 16384 16384 0 128 2 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 5 5 0 65536 16384 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 1 1 1 2\nunit 0 1 1 2\n"
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 64 1 0 0 0 2 3\nrole 1 0 1\nrole 1 1 2\n"
          "op 5 0 0 -1 0 0\nmem 16 0 2 0 0 64 0 0 0\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 0 20 -1 0 0\n"
          "grids 1\ngrid 0 0 3 0\nend\n";
      const LoweredPlan ep_plan =
          must_parse_dir(empty_part_tok_txt, dir_str, "empty partition min_tok pure window");
      EngineOutput ep_out;
      check_true(run_engine(ep_plan, ep_out, err), err);
      verify_v4_oracle(ep_plan, ep_out, "empty_part_min_tok_pure_window");
    }

    // 5j (Finding #1): Frozen partition containing non-pure UnitBusyIssue warp (unit.count == 2)
    // thawed inside flush_pure_partition when sm.part_wake_at[pu] < t1.
    {
      const std::string unit2_thaw_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 3 65536 0 131072 0 32 4 1 256 0 0\n"
          "interval 0\nunits 5\n"
          "unit 0 2 15 15\nunit 0 1 2 2\nunit 0 1 1 1\nunit 1 1 1 1\nunit 0 1 5 5\n"
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 96 32 0 0 0 3 8\nrole 1 0 3\nrole 1 3 2\nrole 1 5 3\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 4 2 -1 0 0\n"
          "op 0 2 10 -1 0 0\n"
          "op 4 2 0 0 0 0\nmem 4 0 2 0 0 0 32 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 0 1 2 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan u2_plan = must_parse_dir(unit2_thaw_txt, dir_str, "unit.count==2 frozen thaw");
      EngineOutput u2_out;
      check_true(run_engine(u2_plan, u2_out, err), err);
      verify_v4_oracle(u2_plan, u2_out, "unit_count_2_frozen_thaw");
    }

    // 5k (Finding #2): Mid-Phase-6a flush_sm_defer_mask on p > warp.partition with ev.cycle == now TokenEvent.
    // 6-warp placement: W0,W2,W4->p0; W1,W3,W5->p1. p1 defers at t=3 with W1 stalled MemoryQueue CpAsync(slot 1),
    // W3 sleeping on ev.cycle=7 TokenEvent, W5 issuing pure Issue; at t=7 W0 commits slot 0 mid-Phase-6a,
    // flushing p1 and delivering ev.cycle=7!
    {
      const std::string mid_defer_tok_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 1 65536 0 131072 0 32 4 1 256 0 0\n"
          "interval 0\nunits 4\n"
          "unit 0 1 2 2\nunit 0 1 7 7\nunit 0 1 1 6\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 1\nbuffer 0 4096\n"
          "templates 1\ntemplate 192 32 0 0 2 6 16\n"
          "role 1 0 5\nrole 1 5 6\nrole 1 11 1\nrole 1 12 3\nrole 1 15 0\nrole 1 15 1\n"
          // Role 0 (W0 -> p0): unit 1 (iv=7,lat=7) b=2 -> finishes at t=7 -> panel_commit(0) at t=7.
          "op 0 1 2 -1 0 0\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 9 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 10 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          // Role 1 (W1 -> p1): unit 0 (iv=2,lat=2) b=1 at t=0 -> busy t=1 -> CpAsync(slot 1, 6 sectors) at t=2 (memq).
          "op 0 0 1 -1 0 0\n"
          "op 7 0 0 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 6 0 0 -1 0 0\nmem 192 0 1 256 0 0 0 0 0\nslot 1 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 9 0 0 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 10 0 0 -1 0 0\nslot 1 0 -1 0 1\n"
          // Role 2 (W2 -> p0): Load 32 sectors at t=1 (slot busy from W0 at t=0).
          "op 4 3 0 -1 0 0\nmem 4 0 32 0 0 0 32 0 0\n"
          // Role 3 (W3 -> p1): unit 2 (iv=1,lat=6) b=1 c=0 at t=1 -> ev.cycle=7 -> Wait(0) -> Issue(unit 0, b=3).
          "op 0 2 1 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 0 0 3 -1 0 0\n"
          // Role 4 (W4 -> p0): empty.
          // Role 5 (W5 -> p1): pure chain b=10 on unit 3 (iv=1): grants at t=2 (keeps p1 unfrozen so p1 defers at t=3).
          "op 0 3 10 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan md_plan = must_parse_dir(mid_defer_tok_txt, dir_str, "mid-phase6a defer due token");
      EngineOutput md_out;
      check_true(run_engine(md_plan, md_out, err), err);
      verify_v4_oracle(md_plan, md_out, "mid_phase6a_defer_due_token");
    }

    // 5l (Finding #3): run_pure_part_2 inner loops with spilled part.toks (vis_at < lw.tok_at).
    {
      // Subcase A: shared_cp inner continuation (unit 1 shared after W0 transitions unit 0 -> unit 1).
      const std::string rp2_shared_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 1 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 0 1 1 8\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 0\n"
          "templates 1\ntemplate 64 32 0 0 0 2 7\nrole 1 0 6\nrole 1 6 1\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 0 1 0 0 0\n"
          "op 0 1 1 1 0 0\n"
          "op 0 1 12 -1 0 0\n"
          "op 1 0 0 -1 0 1 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 1 20 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan rp2_s_plan = must_parse_dir(rp2_shared_txt, dir_str, "run_pure_part_2 shared_cp spill");
      EngineOutput rp2_s_out;
      check_true(run_engine(rp2_s_plan, rp2_s_out, err), err);
      verify_v4_oracle(rp2_s_plan, rp2_s_out, "run_pure_part_2_shared_cp_spill");

      // Subcase B: diff_cp single-ready & dual-ready continuations (W0 switches unit 0 -> unit 1, W1 on unit 2).
      const std::string rp2_diff_single_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 1 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 3\nunit 0 1 1 8\nunit 0 1 1 1\nunit 0 1 4 4\n"
          "arrays 0\nbuffers 0\n"
          "templates 1\ntemplate 64 32 0 0 0 2 7\nrole 1 0 6\nrole 1 6 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 0 1 0 0 0\n"
          "op 0 1 1 1 0 0\n"
          "op 0 1 12 -1 0 0\n"
          "op 1 0 0 -1 0 1 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 2 6 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan rp2_ds_plan = must_parse_dir(rp2_diff_single_txt, dir_str, "run_pure_part_2 diff_cp single spill");
      EngineOutput rp2_ds_out;
      check_true(run_engine(rp2_ds_plan, rp2_ds_out, err), err);
      verify_v4_oracle(rp2_ds_plan, rp2_ds_out, "run_pure_part_2_diff_single_spill");

      const std::string rp2_diff_dual_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 1 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 3\nunit 0 1 1 8\nunit 0 1 1 1\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 0\n"
          "templates 1\ntemplate 64 32 0 0 0 2 7\nrole 1 0 6\nrole 1 6 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 0 1 0 0 0\n"
          "op 0 1 1 1 0 0\n"
          "op 0 1 12 -1 0 0\n"
          "op 1 0 0 -1 0 1 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 0 2 20 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan rp2_dd_plan = must_parse_dir(rp2_diff_dual_txt, dir_str, "run_pure_part_2 diff_cp dual spill");
      EngineOutput rp2_dd_out;
      check_true(run_engine(rp2_dd_plan, rp2_dd_out, err), err);
      verify_v4_oracle(rp2_dd_plan, rp2_dd_out, "run_pure_part_2_diff_dual_spill");
    }

    // 5m (Finding #4): 64-warp partition use_sleep_mask waking from DepTok, plus partitions > 64.
    {
      const std::string w64_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 1 32 2048 1 64 65536 255 256 102400 98304 0 128 16 0 0 65536 64 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 0 1 1 5\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 0\n"
          "templates 1\ntemplate 2048 8 0 0 0 2 4\nrole 1 0 1\nrole 63 1 3\n"
          "op 0 1 20 -1 0 0\n"
          "op 0 0 1 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 0 1 3 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan w64_plan = must_parse_dir(w64_txt, dir_str, "64-warp partition DepTok wake");
      EngineOutput w64_out;
      check_true(run_engine(w64_plan, w64_out, err), err);
      verify_v4_oracle(w64_plan, w64_out, "warp64_deptok_wake");

      const std::string p68_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 68 32 2176 1 68 17408 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 1 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 1\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 1\nbuffer 0 256\n"
          "templates 1\ntemplate 2176 8 0 0 0 1 3\nrole 68 0 3\n"
          "op 4 0 0 0 0 0\nmem 4 0 1 0 0 0 0 0 0\n"
          "op 1 0 0 -1 0 1 0\n"
          "op 0 0 2 -1 0 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan p68_plan = must_parse_dir(p68_txt, dir_str, "partitions=68 > 64");
      EngineOutput p68_out;
      check_true(run_engine(p68_plan, p68_out, err), err);
      verify_v4_oracle(p68_plan, p68_out, "partitions_gt_64");
    }

    // 5n (Finding #5): UnitBusy CpAsync frozen partition waking on PanelEvent::Commit.
    {
      const std::string ub_cp_wake_txt =
          "andante.sm120.lowered.v4\n"
          "profile 1000 1 4 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 4 4 8 4 16 0 1 0 0 65536 0 65536 0 32 4 1 256 0 0\n"
          "interval 0\nunits 2\nunit 1 1 10 10\nunit 0 1 1 1\n"
          "arrays 0\nbuffers 1\nbuffer 0 256\n"
          "templates 1\ntemplate 96 32 0 0 2 3 8\nrole 1 0 4\nrole 1 4 2\nrole 1 6 2\n"
          "op 0 0 1 -1 0 0\n"
          "op 0 1 3 -1 0 0\n"
          "op 8 1 1 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 8 1 1 -1 0 0\nslot 1 0 -1 0 1\n"
          "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1\n"
          "op 6 0 0 -1 0 0\nmem 64 0 1 0 0 0 0 0 0\nslot 0 0 -1 0 1\n"
          "op 0 1 1 -1 0 0\n"
          "op 8 1 1 -1 0 0\nslot 0 0 -1 0 1\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      const LoweredPlan ub_plan = must_parse_dir(ub_cp_wake_txt, dir_str, "UnitBusy CpAsync frozen Commit wake");
      EngineOutput ub_out;
      std::string ub_err;
      check_true(!run_engine(ub_plan, ub_out, ub_err), "UnitBusy CpAsync woken by Commit fails");
      check_true(ub_err.find("role 1 op 5: cp_async panel slot 0 not owned for writing") != std::string::npos,
                 "UnitBusy CpAsync woken at Commit cycle fails before role 0 double-commit: " + ub_err);
      std::string ub_o_err;
      check_true(!detail::run_v4_cycle_stepped_oracle(ub_plan, ub_out, ub_o_err),
                 "oracle UnitBusy CpAsync fails");
      check_true(ub_o_err.find("oracle cp_async panel ownership violation") != std::string::npos,
                 "oracle UnitBusy CpAsync error: " + ub_o_err);
    }
  }
}

}  // namespace andante::sm120::tests

#endif  // ANDANTE_SM120_RUNTIME_TESTS_V4_TESTS_HPP
