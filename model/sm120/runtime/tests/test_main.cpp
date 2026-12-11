#include "../engine.hpp"
#include "../lowered.hpp"
#include "../memory/l2.hpp"
#include "l2_tests.hpp"
#include "sha256_tests.hpp"
#include "v4_tests.hpp"
#include "v5_tests.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace andante::sm120;

int g_failures = 0;
std::string g_exe_dir;

std::string fixture_path(const std::string& filename) {
  const std::vector<std::string> candidates = {
      "model/sm120/runtime/tests/" + filename,
      "tests/" + filename,
      g_exe_dir.empty() ? filename : (g_exe_dir + "/../tests/" + filename),
  };
  for (const std::string& p : candidates) {
    std::ifstream f(p);
    if (f.good()) {
      return p;
    }
  }
  return candidates.front();
}

void check_true(bool cond, const std::string& label) {
  if (!cond) {
    std::cerr << "FAIL: " << label << '\n';
    ++g_failures;
  }
}

template <typename T>
void check_eq(const T& actual, const T& expected, const std::string& label) {
  if (!(actual == expected)) {
    std::cerr << "FAIL: " << label << " (actual=" << actual << ", expected=" << expected << ")\n";
    ++g_failures;
  }
}

void check_rejects(const std::string& text, const std::string& label) {
  std::istringstream iss(text);
  LoweredPlan plan;
  std::string err;
  if (parse_lowered_stream(iss, plan, err)) {
    std::cerr << "FAIL: expected rejection for " << label << ", but parse succeeded\n";
    ++g_failures;
  }
}

LoweredPlan must_parse(const std::string& text, const std::string& label) {
  std::istringstream iss(text);
  LoweredPlan plan;
  std::string err;
  if (!parse_lowered_stream(iss, plan, err)) {
    std::cerr << "FAIL: parse failed for " << label << ": " << err << '\n';
    ++g_failures;
  }
  return plan;
}

// Independent naive cycle-stepped small-step reference for v3 (no event jumping).
bool run_cycle_stepped_oracle(const LoweredPlan& plan, EngineOutput& out, std::string& err) {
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
    int32_t op_idx;
    int32_t start;
    int32_t end;
    int64_t iter;
    int64_t rem;
  };
  struct OracleToken {
    int64_t vis_at;
    int32_t slot;
    uint64_t gen;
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
    std::vector<OracleWarp> warps;
    std::vector<std::vector<int32_t>> bar_open;
    std::vector<OracleBarrierClosed> bar_closed;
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

  auto coalesce_oracle = [&](const TemplateSpec& tmpl,
                             const OpSpec& op,
                             const OracleCta& cta,
                             const OracleWarp& w,
                             std::vector<std::pair<uint64_t, uint32_t>>& out_secs,
                             int64_t& out_ub) {
    out_secs.clear();
    const int64_t tiw = std::min<int64_t>(32, std::max<int64_t>(0, tmpl.threads - 32 * w.warp_idx));
    const int64_t al = std::min<int64_t>(op.mem.lanes, tiw);
    out_ub = al * op.mem.bytes;
    const BufferSpec& buf = plan.buffers[static_cast<std::size_t>(op.b)];
    int64_t base = buf.base + op.mem.offset + op.mem.cta * cta.cta_idx +
                   op.mem.warp * static_cast<int64_t>(w.warp_idx);
    for (std::size_t k = 0; k < op.mem.loop_coeffs.size(); ++k) {
      base += op.mem.loop_coeffs[k] * w.stack[k].iter;
    }
    for (int64_t l = 0; l < al; ++l) {
      uint64_t ua = static_cast<uint64_t>(base + op.mem.lane * l);
      uint64_t ue = ua + static_cast<uint64_t>(op.mem.bytes) - uint64_t{1};
      for (uint64_t s = ua >> 5; s <= (ue >> 5); ++s) {
        uint32_t lo = (s == (ua >> 5)) ? static_cast<uint32_t>(ua & uint64_t{31}) : 0u;
        uint32_t hi = (s == (ue >> 5)) ? static_cast<uint32_t>(ue & uint64_t{31}) : 31u;
        uint32_t len = hi - lo + 1u;
        uint32_t mask = (len == 32u) ? 0xffffffffu : (((1u << len) - 1u) << lo);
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
        if (op.b == 0) {
          ++w.pc;
        } else {
          for (int32_t slot : op.body_slots) {
            w.vis[static_cast<std::size_t>(slot)] = 0;
            ++w.gen[static_cast<std::size_t>(slot)];
          }
          w.stack.push_back(
              OracleLoop{w.pc, w.pc + 1, w.pc + 1 + static_cast<int32_t>(op.b), 0, op.a - 1});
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
      }
    }

    // Phase 2: Retirement.
    std::size_t done_grids = 0;
    for (OracleSm& sm : sms) {
      std::vector<OracleCta> kept;
      for (OracleCta& cta : sm.ctas) {
        bool all_done = true;
        for (const OracleWarp& w : cta.warps) {
          if (!w.finished || w.pending_count > 0) {
            all_done = false;
            break;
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
          int64_t s = (last_sm + off) % p.sms;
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
            if (w.finished) {
              continue;
            }
            if (w.partition != part) {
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
            elig.size() > 1) {
          uint64_t lseq = sm.last_seq[static_cast<std::size_t>(part)];
          int32_t lw = sm.last_warp[static_cast<std::size_t>(part)];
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
          int res = zero_cost(tmpl, cta, w, now);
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
          bool is_mem = (op.kind == OpKind::Load || op.kind == OpKind::Store);
          int64_t ub = 0;
          if (is_mem) {
            coalesce_oracle(tmpl, op, cta, w, secs, ub);
            if (static_cast<int64_t>(sm.port_fifo.size() + secs.size()) > mp.sm_queue_sectors) {
              ++st.memory_queue;
              continue;
            }
          }
          std::size_t uidx = static_cast<std::size_t>(op.a);
          const UnitSpec& unit = plan.units[uidx];
          std::vector<int64_t>& free_vec =
              (unit.scope == UnitScope::Sm) ? sm.sm_unit_free[uidx]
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
                int32_t slot = static_cast<int32_t>(op.c);
                ++w.pending_count;
                w.inflight.push_back(
                    OracleToken{now + unit.latency, slot, w.gen[static_cast<std::size_t>(slot)]});
              }
              ++w.pc;
              w.group_idx = 0;
              zero_cost(tmpl, cta, w, now);
            }
          } else {
            out.memory.useful_bytes += ub;
            uint64_t mid = next_mop_id++;
            OracleMemOp mop;
            mop.sm_idx = s;
            mop.cta_seq = cta.seq;
            mop.warp_idx = w.warp_idx;
            mop.slot = static_cast<int32_t>(op.c);
            mop.gen = (op.c >= 0) ? w.gen[static_cast<std::size_t>(op.c)] : uint64_t{0};
            mop.rem_sectors = static_cast<int64_t>(secs.size());
            mop.max_ret = 0;
            pending_mops.emplace(mid, mop);
            ++w.pending_count;
            for (std::size_t s_idx = 0; s_idx < secs.size(); ++s_idx) {
              const auto& sc = secs[s_idx];
              const bool nl = (s_idx == 0) || ((sc.first & ~uint64_t{127}) !=
                                               (secs[s_idx - 1].first & ~uint64_t{127}));
              sm.port_fifo.push_back(
                  OraclePortSector{sc.first, op.kind == OpKind::Store, nl, sc.second, mid});
            }
            ++w.pc;
            w.group_idx = 0;
            zero_cost(tmpl, cta, w, now);
          }
        }
      }
    }

    // End of phase 6: SM request ports submit in SM index order.
    const uint64_t now_u = static_cast<uint64_t>(now);
    for (std::size_t s = 0; s < sms.size(); ++s) {
      OracleSm& sm = sms[s];
      while (!sm.port_fifo.empty() && now_u >= sm.port_retry_at && sm.port_next_q < cycle_end_q) {
        OraclePortSector front = sm.port_fifo.front();
        memory::Answer ans =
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
        int64_t rc = static_cast<int64_t>(ans.ready) + mp.return_cycles;
        auto it = pending_mops.find(front.mop_id);
        it->second.max_ret = std::max<int64_t>(it->second.max_ret, rc);
        --it->second.rem_sectors;
        if (it->second.rem_sectors == 0) {
          const OracleMemOp mop = it->second;
          pending_mops.erase(it);
          for (OracleCta& cta : sms[mop.sm_idx].ctas) {
            if (cta.seq == mop.cta_seq) {
              cta.warps[static_cast<std::size_t>(mop.warp_idx)].inflight.push_back(
                  OracleToken{mop.max_ret, mop.slot, mop.gen});
              break;
            }
          }
        }
        sm.port_fifo.pop_front();
      }
    }

    // End of cycle return + deadlock check matching cycle-stepped semantics.
    bool any_retired = false;
    for (OracleSm& sm : sms) {
      if (sm.ret_blocks > 0) {
        any_retired = true;
      }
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

    bool has_future = any_retired || (now < earliest_launch);
    for (const OracleSm& sm : sms) {
      if (!sm.port_fifo.empty()) {
        has_future = true;
        break;
      }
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
        for (const auto& ulist : sm.sm_unit_free) {
          for (int64_t f : ulist) {
            if (f > now) {
              has_future = true;
            }
          }
        }
        for (const auto& plist : sm.part_unit_free) {
          for (const auto& ulist : plist) {
            for (int64_t f : ulist) {
              if (f > now) {
                has_future = true;
              }
            }
          }
        }
        for (const OracleCta& cta : sm.ctas) {
          if (cta.eligible_at > now) {
            has_future = true;
          }
          bool all_done = true;
          bool any_tok = false;
          for (const OracleWarp& w : cta.warps) {
            if (!w.finished) {
              all_done = false;
            }
            if (!w.inflight.empty() || w.pending_count > 0) {
              any_tok = true;
              has_future = true;
            }
            if (w.waiting_barrier && w.barrier_eligible_at > now &&
                w.barrier_eligible_at < std::numeric_limits<int64_t>::max()) {
              has_future = true;
            }
          }
          if (all_done && !any_tok) {
            has_future = true;
          }
          for (const auto& cl : cta.bar_closed) {
            if (!cl.waiters.empty()) {
              has_future = true;
            }
          }
          const TemplateSpec& tmpl = plan.templates[static_cast<std::size_t>(cta.tmpl_idx)];
          for (const OracleWarp& w : cta.warps) {
            if (w.finished || w.waiting_barrier) {
              continue;
            }
            const OpSpec& op = tmpl.ops[static_cast<std::size_t>(w.pc)];
            if (op.kind == OpKind::Issue || op.kind == OpKind::Load || op.kind == OpKind::Store) {
              bool deps_ok = (w.group_idx > 0);
              if (!deps_ok) {
                deps_ok = true;
                for (int32_t d : op.deps) {
                  if (w.vis[static_cast<std::size_t>(d)] == 0) {
                    deps_ok = false;
                    break;
                  }
                }
              }
              if (deps_ok) {
                const UnitSpec& u = plan.units[static_cast<std::size_t>(op.a)];
                const std::vector<int64_t>& fv =
                    (u.scope == UnitScope::Sm)
                        ? sm.sm_unit_free[static_cast<std::size_t>(op.a)]
                        : sm.part_unit_free[static_cast<std::size_t>(w.partition)][static_cast<std::size_t>(op.a)];
                for (int64_t f : fv) {
                  if (f <= now) {
                    has_future = true;
                    break;
                  }
                }
              }
            }
          }
        }
      }
    }
    if (!has_future) {
      err = "deadlock at cycle " + std::to_string(now) + ": oracle deadlock";
      return false;
    }
  }
  err = "oracle exceeded cycle cap";
  return false;
}

void verify_matches_oracle(const LoweredPlan& plan, const EngineOutput& actual, const std::string& label) {
  EngineOutput expected;
  std::string err;
  check_true(run_cycle_stepped_oracle(plan, expected, err), label + " oracle ok: " + err);
  check_eq(format_run_json(actual), format_run_json(expected), label + " matches cycle-stepped oracle");
}

void test_reader_rejections() {
  const std::string valid_hdr = "andante.sm120.lowered.v3\n";
  const std::string valid_prof =
      "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n";
  const std::string valid_mem = "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n";
  const std::string valid_interval = "interval 0\n";
  const std::string valid_units = "units 1\nunit 0 1 1 1\n";
  const std::string valid_bufs = "buffers 0\n";
  const std::string valid_tmpl = "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n";
  const std::string valid_grids = "grids 1\ngrid 0 0 1 0\n";
  const std::string valid_end = "end\n";
  const std::string prefix =
      valid_hdr + valid_prof + valid_mem + valid_interval + valid_units + valid_bufs;

  must_parse(prefix + valid_tmpl + valid_grids + valid_end, "baseline valid v3");

  // 1. Header & whitespace
  check_rejects("", "empty file");
  check_rejects("andante.sm120.lowered.v2\n" +
                    std::string("profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n") +
                    valid_mem + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "v2 header rejected by v3 reader");
  check_rejects(" andante.sm120.lowered.v3\n" + valid_prof + valid_mem + valid_interval +
                    valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "leading space");
  check_rejects(prefix + valid_tmpl + valid_grids + valid_end + "\n", "trailing empty line");
  check_rejects(valid_hdr +
                    "profile 2400  1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "double space");
  check_rejects("andante.sm120.lowered.v3\r\n" + valid_prof + valid_mem + valid_interval +
                    valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "CRLF");
  check_rejects(prefix + valid_tmpl + valid_grids + valid_end + "extra 1\n", "trailing after end");
  check_rejects(prefix + valid_tmpl + valid_grids, "missing end");

  // 2. Missing / misordered records / field counts / int parsing
  check_rejects(valid_hdr + valid_prof + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "missing memory record");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "missing interval record");
  check_rejects(valid_hdr + valid_prof + valid_mem + "interval 2\n" + valid_units + valid_bufs +
                    valid_tmpl + valid_grids + valid_end,
                "interval out of range (2)");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "profile wrong field count (21 instead of 23)");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units + valid_tmpl +
                    valid_grids + valid_end,
                "missing buffers record");
  check_rejects(valid_hdr +
                    "profile 2400x 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "trailing garbage");
  check_rejects(valid_hdr +
                    "profile +2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "plus prefix");
  check_rejects(valid_hdr +
                    "profile 9223372036854775808 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "int64 overflow");
  check_rejects(valid_hdr +
                    "profile 2400 01 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "leading zero positive int (01)");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 00 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "leading zero zero (00)");
  check_rejects(prefix +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 -0 0 0\n" +
                    valid_grids + valid_end,
                "negative zero (-0)");
  check_rejects(prefix +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 -00 0 0\n" +
                    valid_grids + valid_end,
                "negative double zero (-00)");
  check_rejects(prefix +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 -01 0 0\n" +
                    valid_grids + valid_end,
                "negative leading zero (-01)");

  // 3. Profile & memory record bounds
  check_rejects(valid_hdr +
                    "profile 99 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "core_mhz < 100");
  check_rejects(valid_hdr +
                    "profile 2400 1 4 32 1024 8 32 65535 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "regs_per_sm not divisible by partitions");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 -1 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "negative barrier_cycles_per_warp");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 2147483648\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "graph_launch_cycles > 2^31-1");
  check_rejects(valid_hdr + valid_prof +
                    "memory 99 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_mhz < 100");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 3 256 24 192 96 64 0 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_partitions not pow2");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 4 6 24 192 96 64 0 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_sets not pow2");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 32 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_ways > 31");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 1025 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_mshrs > 1024");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 64 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "xor7 requires 128 partitions");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 128 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "xor7 requires 256 sets");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 0 0 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "sm_sector_q16 < 1");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 -1 32 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "sm_line_q16 < 0");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 31 64 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "sm_queue_sectors < 32");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 4 32 64 16 2048 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "memory wrong field count (19 instead of 21)");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 3 16 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "l2_writeback_entries < 4");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 0 2048 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_banks < 1");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 64 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_row_bytes < 128");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 384 0 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_row_bytes not power of two");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 -1 0\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_row_miss_q16 < 0");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 -1\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_row_window < 0");
  check_rejects(valid_hdr + valid_prof +
                    "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 1025\n" +
                    valid_interval + valid_units + valid_bufs + valid_tmpl + valid_grids + valid_end,
                "dram_row_window > 1024");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 0 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + valid_bufs + valid_tmpl +
                    valid_grids + valid_end,
                "cta_dispatch_q16 < 1");

  // 4. Buffer checks (alignment, size >= 1, 2^47, overlap, unsorted ID order OK)
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                    "buffers 1\nbuffer 128 256\n" + valid_tmpl + valid_grids + valid_end,
                "buffer base not 256-byte aligned");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                    "buffers 1\nbuffer 0 0\n" + valid_tmpl + valid_grids + valid_end,
                "buffer bytes == 0");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                    "buffers 1\nbuffer 140737488355072 512\n" + valid_tmpl + valid_grids + valid_end,
                "buffer base + bytes > 2^47");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                    "buffers 2\nbuffer 0 512\nbuffer 256 256\n" + valid_tmpl + valid_grids +
                    valid_end,
                "overlapping buffers");
  must_parse(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                 "buffers 2\nbuffer 1024 256\nbuffer 0 256\n" + valid_tmpl + valid_grids + valid_end,
             "non-overlapping buffers ordered by buffer ID (not base)");
  must_parse(valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                 "buffers 1\nbuffer 140737488355072 256\n" + valid_tmpl + valid_grids + valid_end,
             "buffer reaching exact 2^47");

  // 5. Load/store/mem checks & affine bounds & unused template
  const std::string buf_hdr = valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                              "buffers 1\nbuffer 0 1024\n";
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "load missing mem line");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\nmem 4 1 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "unexpected mem line after issue");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 1 0 0 0\nmem 4 1 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "buffer index out of range");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 3 1 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "mem bytes not in {1,2,4,8,16}");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 33 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "mem lanes > 32");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 1 2 0 0 0 0\n" +
                    valid_grids + valid_end,
                "mem offset not aligned to bytes");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 1 0 0 0 2 0\n" +
                    valid_grids + valid_end,
                "mem lane coeff not aligned to bytes");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 1 140737488355332 0 0 0 0\n" +
                    valid_grids + valid_end,
                "mem offset > 2^47");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 3 2 1 -1 0 0\nop 4 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n" +
                    valid_grids + valid_end,
                "mem depth != loop nesting (0 inside loop)");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 1 0 0 0 0 1 0\n" +
                    valid_grids + valid_end,
                "mem depth != loop nesting (1 outside loop)");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 2 0 0 0 -4 0\n" +
                    "grids 1\ngrid 0 0 1 0\nend\n",
                "negative affine address out of buffer bounds (lanes=2, lane=-4)");
}

void test_reader_rejections_affine_and_core() {
  const std::string valid_hdr = "andante.sm120.lowered.v3\n";
  const std::string valid_prof =
      "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n";
  const std::string valid_mem = "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n";
  const std::string valid_interval = "interval 0\n";
  const std::string valid_units = "units 1\nunit 0 1 1 1\n";
  const std::string buf_hdr = valid_hdr + valid_prof + valid_mem + valid_interval + valid_units +
                              "buffers 1\nbuffer 0 1024\n";
  const std::string valid_grids = "grids 1\ngrid 0 0 1 0\n";
  const std::string valid_end = "end\n";

  // Affine bounds checks over c, w, l, i_k:
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 1 0 512 0 0 0\n" +
                    "grids 1\ngrid 0 0 3 0\nend\n",
                "affine cta overflow (c=2 -> 1024+4 > 1024)");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 0 1\nrole 1 1 1\nop 0 0 1 0 0 0\nop 4 0 0 0 0 0\nmem 4 1 0 0 1024 0 0\n" +
                    valid_grids + valid_end,
                "affine role warp w=1 overflow");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 0 0 0 0\nmem 4 32 0 0 0 36 0\n" +
                    valid_grids + valid_end,
                "affine lane l=31 overflow");
  check_rejects(buf_hdr +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 3 4 1 -1 0 0\nop 4 0 0 0 0 0\nmem 4 1 0 0 0 0 1 344\n" +
                    valid_grids + valid_end,
                "affine loop i_0=3 overflow (3*344=1032 > 1024)");
  check_rejects(buf_hdr +
                    "templates 2\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unused template rejected");

  // Core v1/v2/v3 rejections (contiguity, duplicate deps/after, scoping, 2^31-1, barrier<=1024, no bad_alloc)
  const std::string pfx =
      valid_hdr + valid_prof + valid_mem + valid_interval + valid_units + "buffers 0\n";
  check_rejects(pfx + "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 2 0 2 -1 0 0\n" +
                    valid_grids + valid_end,
                "barrier warps > CTA warps");
  check_rejects(pfx + "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "roles out of order");
  check_rejects(pfx + "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 2 0 0\n" +
                    valid_grids + valid_end,
                "duplicate wait deps");
  check_rejects(pfx + "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    "grids 2\ngrid 0 0 1 0\ngrid 1 0 1 2 0 0\n" + valid_end,
                "duplicate grid.after");
  check_rejects(pfx + "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\nop 3 1 1 -1 0 0\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0\n" +
                    valid_grids + valid_end,
                "slot defined in loop referenced after loop");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 1025 0 0 65536 1 0 0 0 0\n" +
                    valid_mem + valid_interval + valid_units + "buffers 0\n" +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "barriers_per_cta > 1024");
  check_rejects(valid_hdr + valid_prof + valid_mem + valid_interval + "units 2147483647\nend\n",
                "huge units count without bad_alloc");
}

void test_engine_core_behaviors() {
  // Verify all updated v3 core fixtures parse, execute with expected results, and match oracle.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("single_warp_pipelined.txt"), plan, err),
               "parse single_warp_pipelined.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run single_warp_pipelined: " + err);
    check_eq<int64_t>(out.cycles, 21, "single warp cycles");
    check_eq<int64_t>(out.templates[0].stalls.launch, 3, "single warp launch");
    check_eq<int64_t>(out.templates[0].stalls.issued, 4, "single warp issued");
    check_eq<int64_t>(out.templates[0].stalls.unit_busy, 6, "single warp unit_busy");
    verify_matches_oracle(plan, out, "single_warp_pipelined");
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("grid_competition_backfill.txt"), plan, err),
               "parse grid_competition_backfill.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run grid_competition_backfill: " + err);
    check_eq<int64_t>(out.cycles, 18, "comp total cycles");
    check_eq<int64_t>(out.peak_resident_ctas, 2, "comp peak resident ctas");
    verify_matches_oracle(plan, out, "grid_competition_backfill");
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("wave_break_2sm.txt"), plan, err),
               "parse wave_break_2sm.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run wave_break_2sm: " + err);
    check_eq<int64_t>(out.cycles, 11, "wave break cycles");
    verify_matches_oracle(plan, out, "wave_break_2sm");
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("barrier_release_latency.txt"), plan, err),
               "parse barrier_release_latency.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run barrier_release_latency: " + err);
    check_eq<int64_t>(out.cycles, 12, "barrier release cycles");
    verify_matches_oracle(plan, out, "barrier_release_latency");
  }
  {
    LoweredPlan old_plan, rr_plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("arbitration_oldest.txt"), old_plan, err), err);
    check_true(parse_lowered_file(fixture_path("arbitration_round_robin.txt"), rr_plan, err), err);
    EngineOutput old_out, rr_out;
    check_true(run_engine(old_plan, old_out, err), err);
    check_true(run_engine(rr_plan, rr_out, err), err);
    check_eq<int64_t>(old_out.cycles, 13, "oldest cycles");
    check_eq<int64_t>(rr_out.cycles, 11, "round_robin cycles");
    verify_matches_oracle(old_plan, old_out, "arbitration_oldest");
    verify_matches_oracle(rr_plan, rr_out, "arbitration_round_robin");
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("per_partition_regs_occupancy.txt"), plan, err), err);
    check_eq(format_occupancy_json(plan),
             std::string("{\"schema\":\"andante.sm120.occupancy.v1\",\"templates\":["
                         "{\"occupancy\":6,\"limit\":\"regs\"},"
                         "{\"occupancy\":16,\"limit\":\"regs\"}]}"),
             "per-partition regs occupancy (6 and 16)");
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("deadlock_barrier.txt"), plan, err), err);
    EngineOutput out;
    check_true(!run_engine(plan, out, err), "deadlock_barrier fails");
    check_true(err.rfind("deadlock at cycle 0: ", 0) == 0, "deadlock at cycle 0: " + err);

    const std::string throttled_full =
        "andante.sm120.lowered.v3\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 2400 128 256 24 192 96 64 1 16 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 0\nbuffers 0\n"
        "templates 1\ntemplate 64 32 0 0 2 1\nrole 1 0 1\nrole 1 1 0\nop 2 0 2 -1 0 0\n"
        "grids 1\ngrid 0 0 2 0\nend\n";
    LoweredPlan tp = must_parse(throttled_full, "throttled deadlock");
    check_true(!run_engine(tp, out, err), "throttled deadlock fails");
    check_true(err.rfind("deadlock at cycle 0: ", 0) == 0, "throttled deadlock cycle 0: " + err);
    std::string oerr;
    check_true(!run_cycle_stepped_oracle(tp, out, oerr), "oracle throttled deadlock fails");
    check_true(oerr.rfind("deadlock at cycle 0: ", 0) == 0, "oracle deadlock cycle 0: " + oerr);
  }
}

void test_engine_memory_behaviors() {
  // 1. Single load miss then hit latency:
  //    core=1000, l2=1000, rop=10, return=5, dram_lat=100, dram_svc=10.
  //    op0 miss at cycle 0: arrival=11, f=12+100+10=122, release=123, ready=124, return=129.
  //    op1 depends on op0 -> stalls 128 cycles (1..128), grants at 129, hit at t=140, ready=141, return=146.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("memory_load_hit_miss.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 146, "load miss+hit cycles");
    check_eq<int64_t>(out.templates[0].stalls.issued, 2, "load miss+hit issued");
    check_eq<int64_t>(out.templates[0].stalls.dependency, 128, "load miss+hit dep");
    check_eq<int64_t>(out.memory.useful_bytes, 8, "load miss+hit useful_bytes");
    check_eq<int64_t>(out.memory.load_sectors, 2, "load miss+hit load_sectors");
    check_eq<int64_t>(out.memory.l2_misses, 1, "load miss+hit l2_misses");
    check_eq<int64_t>(out.memory.l2_hits, 1, "load miss+hit l2_hits");
    check_eq<int64_t>(out.memory.dram_read_sectors, 1, "load miss+hit dram_read_sectors");
    verify_matches_oracle(plan, out, "memory_load_hit_miss");
  }

  // 2. Coalescing overlapping lanes into 2 sectors + repeated instruction re-requesting them as hits.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("memory_aba_coalesce.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.memory.useful_bytes, 64, "coalesce useful_bytes (4*8 * 2)");
    check_eq<int64_t>(out.memory.load_sectors, 4, "coalesce load_sectors (2 + 2)");
    check_eq<int64_t>(out.memory.l2_misses, 2, "coalesce l2_misses");
    check_eq<int64_t>(out.memory.l2_hits, 2, "coalesce l2_hits");
    check_eq<int64_t>(out.memory.dram_read_sectors, 2, "coalesce dram_read_sectors");
    verify_matches_oracle(plan, out, "memory_aba_coalesce");
  }

  // 3. Rejected request retry timing (lookup queue full AND MSHR exhaustion + event skipping):
  //    (a) Lookup queue = 2, 3 sectors in 1 load: 3rd rejected at cycle 0 with retry_at=1, accepted at 1 -> ready=5.
  {
    const std::string lq_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 2 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 3 0 0 0 32 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan plan = must_parse(lq_text, "lookup queue retry");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 6, "lookup queue retry cycles == 6");
    check_eq<int64_t>(out.memory.retries, 1, "lookup queue retries == 1");
    check_eq<int64_t>(out.memory.load_sectors, 3, "lookup queue load_sectors == 3");
    verify_matches_oracle(plan, out, "lookup_queue_retry");
  }
  //    (b) MSHR = 1, dram_lat=10, 2 sectors in 1 load:
  //        Cycle 0: sec 0 accepted (f=12, release=13, ready=14); sec 1 rejected (retry_at=12).
  //        Engine jumps straight from cycle 0 to cycle 12! Cycle 12: sec 1 accepted (f=24, release=25, ready=26).
  {
    const std::string mshr_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 1 4 8 0 1 0 0 655360 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 2 0 0 0 32 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan plan = must_parse(mshr_text, "mshr retry skip");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 26, "mshr retry cycles == 26");
    check_eq<int64_t>(out.memory.retries, 1, "mshr retries == 1");
    check_eq<int64_t>(out.memory.load_sectors, 2, "mshr load_sectors == 2");
    verify_matches_oracle(plan, out, "mshr_retry_skip");
  }

  // 4. Stale completion (loop iteration reuse with memory tokens):
  //    loop 2 { load(addr = 32*i_0, token=0, slow dram); issue(token=1, L=1); wait[1] }
  //    Iter 0 load returns at cycle 24; iter 1 load returns at cycle 44; slot_gen reset ignores iter 0's
  //    visibility while pending_tokens gates CTA retirement until cycle 44!
  {
    const std::string stale_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 1310720 1310720 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 4\nrole 1 0 4\n"
        "op 3 2 3 -1 0 0\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 1 32\n"
        "op 0 0 1 1 0 0\n"
        "op 1 0 0 -1 0 1 1\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan plan = must_parse(stale_text, "stale memory token in loop");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 64, "stale loop waits for iter 1 at cycle 64");
    check_eq<int64_t>(out.memory.load_sectors, 2, "stale loop 2 loads");
    verify_matches_oracle(plan, out, "stale_mem_loop");
  }

  // 5. Partial final warp masks (threads=40 load -> 5 sectors, 160 useful bytes;
  //    threads=40 store -> full 32B sectors OK; threads=39 store -> partial-sector store succeeds).
  {
    const std::string pwarp_load =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 8 4 16 0 1 0 0 0 0 8192 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 40 32 0 0 1 1\nrole 2 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 32 0 0 128 4 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan pl = must_parse(pwarp_load, "partial warp load");
    EngineOutput po;
    std::string err;
    check_true(run_engine(pl, po, err), err);
    check_eq<int64_t>(po.memory.useful_bytes, 160, "partial warp load useful_bytes (32+8)*4");
    check_eq<int64_t>(po.memory.load_sectors, 5, "partial warp load 4+1 sectors");
    verify_matches_oracle(pl, po, "partial_warp_load");

    const std::string pwarp_store_ok =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 8 4 16 0 1 0 0 0 0 8192 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 40 32 0 0 1 1\nrole 2 0 1\n"
        "op 5 0 0 -1 0 0\nmem 4 32 0 0 128 4 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan pso = must_parse(pwarp_store_ok, "partial warp full-sector store");
    EngineOutput psoo;
    check_true(run_engine(pso, psoo, err), err);
    check_eq<int64_t>(psoo.memory.useful_bytes, 160, "full-sector store useful_bytes");
    check_eq<int64_t>(psoo.memory.store_sectors, 5, "full-sector store 5 sectors");
    verify_matches_oracle(pso, psoo, "partial_warp_full_store");

    // Partial-sector store is now legal: threads=39 (w1 has 7 lanes * 4B = 28B on sector 128).
    const std::string pwarp_partial_store =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 8 4 16 0 1 0 0 0 0 8192 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 39 32 0 0 1 1\nrole 2 0 1\n"
        "op 5 0 0 -1 0 0\nmem 4 32 0 0 128 4 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan psb = must_parse(pwarp_partial_store, "partial-sector store legal");
    EngineOutput psbo;
    check_true(run_engine(psb, psbo, err), "partial-sector store succeeds: " + err);
    check_eq<int64_t>(psbo.memory.useful_bytes, 156, "partial-sector store useful_bytes (32+7)*4");
    check_eq<int64_t>(psbo.memory.store_sectors, 5, "partial-sector store 5 sectors");
    verify_matches_oracle(psb, psbo, "partial_warp_partial_store");
  }

  // 6. Store write-back on eviction + implicit load & store tokens gating retirement.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("memory_writeback_evict.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.memory.store_sectors, 4, "writeback store_sectors");
    check_eq<int64_t>(out.memory.load_sectors, 1, "writeback load_sectors");
    check_eq<int64_t>(out.memory.dram_write_sectors, 4, "writeback dram_write_sectors");
    check_eq<int64_t>(out.memory.dram_read_sectors, 1, "writeback dram_read_sectors");
    verify_matches_oracle(plan, out, "memory_writeback_evict");

    // Implicit token (token=-1) for both load and store gates CTA retirement until return.
    for (int kind : {4, 5}) {
      const std::string implicit_text =
          "andante.sm120.lowered.v3\n"
          "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
          "memory 1000 1 1 4 4 4 8 0 1 0 50 0 0 16384 0 32 64 16 2048 0 0\n"
          "interval 0\n"
          "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
          "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\n"
          "op " + std::to_string(kind) + " 0 0 -1 0 0\nmem 16 2 0 0 0 16 0\n"
          "grids 1\ngrid 0 0 1 0\nend\n";
      LoweredPlan ip = must_parse(implicit_text, "implicit mem token");
      EngineOutput io;
      check_true(run_engine(ip, io, err), err);
      // Cycle 0 accepted at t=1: store ready=cycles(2)=2 -> ret=52; load f=2, release=3, ready=4 -> ret=54.
      const int64_t expected_cycles = (kind == 4) ? 54 : 52;
      check_eq<int64_t>(io.cycles, expected_cycles, "implicit load/store token waits for return");
      verify_matches_oracle(ip, io, kind == 4 ? "implicit_load_token" : "implicit_store_token");
    }
  }

  // 7. Port capacity memory_queue stall + event skipping across retry while memory_queue stalled
  //    + port becoming empty after freeing last sector.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("memory_port_queue_stall.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.templates[0].stalls.memory_queue, 1, "port queue stall == 1");
    verify_matches_oracle(plan, out, "memory_port_queue_stall");

    // Port becomes empty on last accepted sector while W1 was stalled in memory_queue at cycle 0:
    // sm_queue_sectors=32, sm_sector_q16=2048, sm_line_q16=0 -> W0 queues 32, W1 stalls memory_queue at 0,
    // port drains all 32 at end of cycle 0 (port becomes EMPTY!), W1 must still wake up at cycle 1!
    const std::string empty_wake_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 32 4 64 0 1 0 100 0 0 2048 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 2048\n"
        "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 0 1\nrole 1 1 1\n"
        "op 4 0 0 0 0 0\nmem 16 32 0 0 0 32 0\n"
        "op 4 0 0 0 0 0\nmem 4 1 1024 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan ewp = must_parse(empty_wake_text, "memory_queue wakeup when port drains to empty");
    EngineOutput ewo;
    check_true(run_engine(ewp, ewo, err), err);
    check_eq<int64_t>(ewo.templates[0].stalls.memory_queue, 1, "memory_queue wakes at cycle 1");
    verify_matches_oracle(ewp, ewo, "memory_queue_port_drains_empty");

    // memory_queue skipping across port retry_at > now + 1 (MSHR=1, sm_sector_q16=65536, sm_line_q16=0, dram_lat=50):
    // W0 issues 32 sectors at cycle 0 (port has 32); W1 stalls memory_queue at cycle 0.
    // Cycle 0 port accepts sec 0 (f=52, mshr release=53). Cycle 1 port retries sec 1 (retry_at=52)!
    // Across cycles 2..51, W1 stays in memory_queue (50 skipped cycles!), retries at 52, W1 grants at 53?
    // Wait: W1 wants 2 sectors (31 + 2 = 33 > 32), so after sec 1 accepted at 52 (queued=30), W1 grants at 53!
    const std::string mq_retry_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 2 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 1 4 64 0 1 0 0 3276800 0 65536 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 2048\n"
        "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 0 1\nrole 1 1 1\n"
        "op 4 0 0 0 0 0\nmem 16 32 0 0 0 32 0\n"
        "op 4 0 0 0 0 0\nmem 4 2 1024 0 0 32 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan mqrp = must_parse(mq_retry_text, "memory_queue skipping across port retry");
    EngineOutput mqro;
    check_true(run_engine(mqrp, mqro, err), err);
    verify_matches_oracle(mqrp, mqro, "memory_queue_retry_skip");
  }

  // 8. Complex multi-SM, non-equal clocks (2400 vs 2000), xor7 hash, 2^47 base buffer, load+store+loop.
  {
    const std::string complex_mem =
        "andante.sm120.lowered.v3\n"
        "profile 2400 2 2 32 1024 2 16 65536 255 256 102400 98304 0 128 16 2 1 32768 1 1 1 2 5\n"
        "memory 2000 128 256 24 192 96 64 1 16 12 8 1638400 131072 16384 0 32 64 16 2048 0 0\n"
        "interval 1\n"
        "units 1\nunit 0 1 2 4\n"
        "buffers 1\nbuffer 140737488351232 4096\n"
        "templates 1\ntemplate 64 32 0 0 1 6\nrole 2 0 6\n"
        "op 3 2 4 -1 0 0\n"
        "op 4 0 0 0 0 0\nmem 8 16 0 256 128 8 1 512\n"
        "op 5 0 0 1 0 1 0\nmem 16 8 1024 256 128 16 1 512\n"
        "op 1 0 0 -1 0 1 1\n"
        "op 2 0 2 -1 0 0\n"
        "op 4 0 0 -1 0 0\nmem 4 32 0 256 128 4 0\n"
        "grids 1\ngrid 0 0 3 0\nend\n";
    LoweredPlan cp = must_parse(complex_mem, "complex v3 memory xor7 2^47");
    EngineOutput co;
    std::string err;
    check_true(run_engine(cp, co, err), err);
    verify_matches_oracle(cp, co, "complex_v3_memory_xor7");
  }
}

void test_engine_v3_mechanisms() {
  // 1. Barrier per-warp scaling: barrier_release_cycles=2, barrier_cycles_per_warp=3, partitions=32.
  //    All w warps arrive at cycle 0; release in cycle 1 phase 5 at 1 + 2 + 3*w = 3 + 3*w;
  //    finish at 3 + 3*w; retire at 4 + 3*w. Total barrier stalls = w * (3 + 3*w).
  for (int64_t w : {int64_t{1}, int64_t{2}, int64_t{32}}) {
    const std::string text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 32 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 2 0 3 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 0\nbuffers 0\n"
        "templates 1\ntemplate " + std::to_string(w * 32) + " 32 0 0 1 1\nrole " +
        std::to_string(w) + " 0 1\nop 2 0 " + std::to_string(w) + " -1 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan plan = must_parse(text, "barrier per-warp w=" + std::to_string(w));
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 4 + 3 * w, "barrier per-warp cycles w=" + std::to_string(w));
    check_eq<int64_t>(out.templates[0].stalls.barrier,
                      w * (3 + 3 * w),
                      "barrier per-warp stall w=" + std::to_string(w));
    verify_matches_oracle(plan, out, "barrier_per_warp_w" + std::to_string(w));
  }
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("barrier_per_warp.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 100, "barrier_per_warp.txt w=32 cycles=100");
    check_eq<int64_t>(out.templates[0].stalls.barrier, 3168, "barrier_per_warp.txt w=32 stall=3168");
  }

  // 2. Graph launch delay: interval 0 vs interval 1 with graph_launch_cycles=20, grid_launch=3,
  //    cta_launch=2, issue L=4.
  {
    LoweredPlan g1;
    std::string err;
    check_true(parse_lowered_file(fixture_path("graph_launch.txt"), g1, err), err);
    EngineOutput o1;
    check_true(run_engine(g1, o1, err), err);
    check_eq<int64_t>(o1.grids[0].start, 23, "graph_launch=1 start = 20 + 3 = 23");
    check_eq<int64_t>(o1.grids[0].end, 29, "graph_launch=1 end = 23 + 2 + 4 = 29");
    check_eq<int64_t>(o1.cycles, 29, "graph_launch=1 cycles=29");
    verify_matches_oracle(g1, o1, "graph_launch_1");

    const std::string g0_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 3 2 65536 1 0 0 0 20\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 4\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan g0 = must_parse(g0_text, "graph_launch=0");
    EngineOutput o0;
    check_true(run_engine(g0, o0, err), err);
    check_eq<int64_t>(o0.grids[0].start, 3, "graph_launch=0 start = 3");
    check_eq<int64_t>(o0.cycles, 9, "graph_launch=0 cycles = 9");
    verify_matches_oracle(g0, o0, "graph_launch_0");
  }

  // 3. Partial-sector store to unfilled sector -> read miss; two partial stores whose union is 32B -> read hit;
  //    write-back counting of partial dirty sectors.
  {
    // (a) Partial store (16B) to unfilled sector -> read miss (dram_lat=10 -> ready=16).
    const std::string ps_miss =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 655360 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\n"
        "op 5 0 0 0 0 0\nmem 4 4 0 0 0 4 0\n"
        "op 4 0 0 1 0 1 0\nmem 4 1 0 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan p1 = must_parse(ps_miss, "partial store then read miss");
    EngineOutput o1;
    std::string err;
    check_true(run_engine(p1, o1, err), err);
    check_eq<int64_t>(o1.cycles, 16, "partial store then read miss cycles=16");
    check_eq<int64_t>(o1.memory.store_sectors, 1, "partial store store_sectors=1");
    check_eq<int64_t>(o1.memory.load_sectors, 1, "partial store load_sectors=1");
    check_eq<int64_t>(o1.memory.l2_misses, 2, "partial store + read miss = 2 misses");
    check_eq<int64_t>(o1.memory.dram_read_sectors, 1, "partial store -> read fetches 1 dram sector");
    verify_matches_oracle(p1, o1, "partial_store_then_read_miss");

    // (b) Two partial stores whose union covers all 32 bytes -> subsequent read hits!
    LoweredPlan p2;
    check_true(parse_lowered_file(fixture_path("partial_store_union_hit.txt"), p2, err), err);
    EngineOutput o2;
    check_true(run_engine(p2, o2, err), err);
    check_eq<int64_t>(o2.cycles, 6, "partial store union full then hit cycles=6");
    check_eq<int64_t>(o2.memory.store_sectors, 2, "union partial store_sectors=2");
    check_eq<int64_t>(o2.memory.load_sectors, 1, "union partial load_sectors=1");
    check_eq<int64_t>(o2.memory.l2_misses, 2, "union partial l2_misses=2");
    check_eq<int64_t>(o2.memory.l2_hits, 1, "union partial l2_hits=1");
    check_eq<int64_t>(o2.memory.dram_read_sectors, 0, "union partial dram_read_sectors=0");
    verify_matches_oracle(p2, o2, "partial_store_union_hit");

    // (c) Partial dirty write-back: 2 partial stores to sectors 0 and 32 of line 0, evicted by load at 128.
    const std::string pwb_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 1 4 4 8 0 1 0 0 655360 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\n"
        "op 5 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n"
        "op 5 0 0 1 0 1 0\nmem 4 1 32 0 0 0 0\n"
        "op 4 0 0 2 0 1 1\nmem 4 1 128 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan p3 = must_parse(pwb_text, "partial dirty writeback");
    EngineOutput o3;
    check_true(run_engine(p3, o3, err), err);
    check_eq<int64_t>(o3.memory.useful_bytes, 12, "partial writeback useful_bytes=12");
    check_eq<int64_t>(o3.memory.store_sectors, 2, "partial writeback store_sectors=2");
    check_eq<int64_t>(o3.memory.load_sectors, 1, "partial writeback load_sectors=1");
    check_eq<int64_t>(o3.memory.dram_write_sectors, 2, "partial writeback dram_write_sectors=2");
    check_eq<int64_t>(o3.memory.dram_read_sectors, 1, "partial writeback dram_read_sectors=1");
    verify_matches_oracle(p3, o3, "partial_dirty_writeback");
  }

  // 4. Fractional CTA dispatch (cta_dispatch_q16):
  //    (a) 86000 (~1.31 cycles/CTA): 5 CTAs admit at 0, 1, 2, 3, 5 -> last retires at 5 + 10 = 15.
  //    (b) 32768 (2 CTAs/cycle): 5 CTAs admit at 0, 0, 1, 1, 2 -> last retires at 2 + 10 = 12.
  //    (c) 196608 (3 cycles/CTA): 2 CTAs admit at 0, 3 (skips 1..2), last retires at 13.
  {
    LoweredPlan pf;
    std::string err;
    check_true(parse_lowered_file(fixture_path("dispatch_fractional.txt"), pf, err), err);
    EngineOutput of;
    check_true(run_engine(pf, of, err), err);
    check_eq<int64_t>(of.cycles, 15, "dispatch_fractional q16=86000 cycles=15");
    verify_matches_oracle(pf, of, "dispatch_fractional");

    LoweredPlan p2;
    check_true(parse_lowered_file(fixture_path("dispatch_2_per_cycle.txt"), p2, err), err);
    EngineOutput o2;
    check_true(run_engine(p2, o2, err), err);
    check_eq<int64_t>(o2.cycles, 12, "dispatch_2_per_cycle q16=32768 cycles=12");
    verify_matches_oracle(p2, o2, "dispatch_2_per_cycle");

    const std::string skip_q_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 8 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 196608 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 10\nbuffers 0\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n"
        "grids 1\ngrid 0 0 2 0\nend\n";
    LoweredPlan ps = must_parse(skip_q_text, "dispatch q16=196608 skips cycles 1..2");
    EngineOutput os;
    check_true(run_engine(ps, os, err), err);
    check_eq<int64_t>(os.cycles, 13, "dispatch q16=196608 cycles=13");
    verify_matches_oracle(ps, os, "dispatch_skip_q16");
  }

  // 5. Write-back buffer rejection and retry tick:
  //    l2_writeback_entries=4, ways=1, dram_lat=20:
  //    op0 stores 4 sectors of line 0 (t=1..4, ready=5) -> op1 stores 4 sectors of line 128 at c=5
  //    (t=6..9, evicts line 0 with wb_done=6+1+20=27, ready=10) -> op2 loads 256 at c=10 (t=11)
  //    -> busy(4)+d(4)>4 -> retries at tick 27 (cycle 26) -> cycles=50.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("writeback_buffer_retry.txt"), plan, err), err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), err);
    check_eq<int64_t>(out.cycles, 50, "writeback_buffer_retry cycles=50");
    check_eq<int64_t>(out.memory.retries, 1, "writeback_buffer_retry retries=1");
    check_eq<int64_t>(out.memory.dram_write_sectors, 8, "writeback_buffer_retry dram_write_sectors=8");
    check_eq<int64_t>(out.memory.dram_read_sectors, 1, "writeback_buffer_retry dram_read_sectors=1");
    verify_matches_oracle(plan, out, "writeback_buffer_retry");
  }

  // 6. DRAM row hit vs row miss timing & bank interleaving:
  //    (a) Row miss (0 -> 256 on 1 bank, 256B row, miss=+20) = 72 vs row hit (0 -> 128) = 52.
  //    (b) Bank interleaving (0 -> 256 -> 128): 2 banks = 88 vs 1 bank = 108.
  {
    LoweredPlan prm;
    std::string err;
    check_true(parse_lowered_file(fixture_path("dram_row_miss_vs_hit.txt"), prm, err), err);
    EngineOutput orm;
    check_true(run_engine(prm, orm, err), err);
    check_eq<int64_t>(orm.cycles, 72, "dram row miss cycles=72");
    verify_matches_oracle(prm, orm, "dram_row_miss");

    const std::string row_hit_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 655360 131072 16384 0 32 4 1 256 1310720 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n"
        "op 4 0 0 1 0 1 0\nmem 4 1 128 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan prh = must_parse(row_hit_text, "dram row hit");
    EngineOutput orh;
    check_true(run_engine(prh, orh, err), err);
    check_eq<int64_t>(orh.cycles, 52, "dram row hit cycles=52");
    verify_matches_oracle(prh, orh, "dram_row_hit");

    LoweredPlan pbi;
    check_true(parse_lowered_file(fixture_path("dram_bank_interleave.txt"), pbi, err), err);
    EngineOutput obi;
    check_true(run_engine(pbi, obi, err), err);
    check_eq<int64_t>(obi.cycles, 88, "dram 2-bank interleave cycles=88");
    verify_matches_oracle(pbi, obi, "dram_bank_interleave_2");

    const std::string bank1_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 655360 131072 16384 0 32 4 1 256 1310720 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n"
        "op 4 0 0 1 0 1 0\nmem 4 1 256 0 0 0 0\n"
        "op 4 0 0 2 0 1 1\nmem 4 1 128 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan pb1 = must_parse(bank1_text, "dram 1-bank row conflict");
    EngineOutput ob1;
    check_true(run_engine(pb1, ob1, err), err);
    check_eq<int64_t>(ob1.cycles, 108, "dram 1-bank row conflict cycles=108");
    verify_matches_oracle(pb1, ob1, "dram_bank_conflict_1");
  }

  // 7. Fractional SM port (sm_sector_q16 + sm_line_q16) + port event skipping:
  //    sm_sector_q16=32768 (0.5/sec), sm_line_q16=131072 (2.0/line):
  //    - 1-line 4-sector (0,32,64,96): sec0 at c=0 (next_q=163840 -> skips 1, wakes at 2);
  //      sec1 at c=2 (next_q=196608 -> wakes at 3); sec2,3 at c=3 (ready=8) -> cycles=8.
  //    - 4-line 4-sector (0,128,256,384): sec0 at c=0 (next_q=163840 -> wake 2);
  //      sec1 at c=2 (next_q=327680 -> wake 5); sec2 at c=5 (next_q=491520 -> wake 7);
  //      sec3 at c=7 (t=8, f=9, rel=10, ready=11) -> cycles=11.
  {
    LoweredPlan p1l;
    std::string err;
    check_true(parse_lowered_file(fixture_path("sm_port_line_penalty.txt"), p1l, err), err);
    EngineOutput o1l;
    check_true(run_engine(p1l, o1l, err), err);
    check_eq<int64_t>(o1l.cycles, 8, "1-line 4-sector with line penalty cycles=8");
    verify_matches_oracle(p1l, o1l, "sm_port_1line");

    const std::string p4l_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 32768 131072 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 16 4 0 0 0 128 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan p4l = must_parse(p4l_text, "4-line 4-sector line penalty");
    EngineOutput o4l;
    check_true(run_engine(p4l, o4l, err), err);
    check_eq<int64_t>(o4l.cycles, 11, "4-line 4-sector with line penalty cycles=11");
    verify_matches_oracle(p4l, o4l, "sm_port_4line");
  }

  // 8. DRAM FR-FCFS row_window batching (window=2 -> 134 vs window=0 -> 164; plus window expiry).
  {
    LoweredPlan prw2;
    std::string err;
    check_true(parse_lowered_file(fixture_path("dram_row_window.txt"), prw2, err), err);
    EngineOutput orw2;
    check_true(run_engine(prw2, orw2, err), err);
    check_eq<int64_t>(orw2.cycles, 134, "dram_row_window=2 interleaved hits cycles=134");
    verify_matches_oracle(prw2, orw2, "dram_row_window_2");

    const std::string rw0_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 655360 1310720 65536 0 32 4 1 256 1966080 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n"
        "op 4 0 0 1 0 0\nmem 4 1 256 0 0 0 0\n"
        "op 4 0 0 2 0 0\nmem 4 1 128 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan prw0 = must_parse(rw0_text, "dram_row_window=0");
    EngineOutput orw0;
    check_true(run_engine(prw0, orw0, err), err);
    check_eq<int64_t>(orw0.cycles, 164, "dram_row_window=0 misses cycles=164");
    verify_matches_oracle(prw0, orw0, "dram_row_window_0");

    // Window expiry after idle: op3 depends on op2 (ready=134, arrival_q=146 > 132), open row is R1 -> misses (+30)!
    const std::string rw_exp_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 655360 1310720 65536 0 32 4 1 256 1966080 2\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 1024\n"
        "templates 1\ntemplate 32 32 0 0 1 4\nrole 1 0 4\n"
        "op 4 0 0 0 0 0\nmem 4 1 0 0 0 0 0\n"
        "op 4 0 0 1 0 0\nmem 4 1 256 0 0 0 0\n"
        "op 4 0 0 2 0 0\nmem 4 1 128 0 0 0 0\n"
        "op 4 0 0 3 0 1 2\nmem 4 1 64 0 0 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan pexp = must_parse(rw_exp_text, "dram_row_window expiry after idle");
    EngineOutput oexp;
    check_true(run_engine(pexp, oexp, err), err);
    check_eq<int64_t>(oexp.cycles, 198, "dram_row_window expiry after idle cycles=198");
    verify_matches_oracle(pexp, oexp, "dram_row_window_expiry");
  }

  // 9. l2_mshrs = 512 (> 255) in full engine.
  {
    const std::string m512_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 64 16 512 4 512 0 1 0 0 0 0 65536 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 1 1\nbuffers 1\nbuffer 0 65536\n"
        "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\n"
        "op 4 0 0 0 0 0\nmem 4 32 0 0 0 128 0\n"
        "grids 1\ngrid 0 0 10 0\nend\n";
    LoweredPlan pm512 = must_parse(m512_text, "engine l2_mshrs=512");
    EngineOutput om512;
    std::string err;
    check_true(run_engine(pm512, om512, err), err);
    check_eq<int64_t>(om512.memory.load_sectors, 320, "l2_mshrs=512 load_sectors=320");
    verify_matches_oracle(pm512, om512, "engine_mshrs_512");
  }
}

void test_engine_fast_path_edge_cases() {
  // 1. Mixed-to-uniform partition transition after a prior freeze:
  //    - Grid 1 (tmpl 1) launches at c=0, freezes as uniform tmpl 1 during Launch (c=0..1),
  //      packing frozen_packed=Launch(2); wakes at c=2 and issues u1 (int=20, lat=20).
  //    - Grid 0 (tmpl 0) completes at c=2 so Grid 2 (tmpl 0) launches at c=2 -> wait: Grid 0 retires at c=2
  //      so Grid 2 launches at c=2/3 making partition mixed (-2). Grid 2 finishes at c=9 with zero grants
  //      while tmpl 1 stays DepTok(1)+UnitBusy(1), flipping uniform_template_idx from -2 back to 1
  //      and freezing until c=22 (must recompute frozen_packed instead of reusing Launch(2)!).
  {
    const std::string mixed_to_uniform_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 2 32768 4 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 3\nunit 0 4 1 1\nunit 0 1 20 20\nunit 0 1 4 4\n"
        "buffers 0\n"
        "templates 2\n"
        "template 32 32 0 0 1 2\nrole 1 0 2\nop 0 2 1 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "template 64 32 0 0 2 3\nrole 1 0 2\nrole 1 2 1\nop 0 1 1 0 0 0\nop 1 0 0 -1 0 1 0\nop 0 1 1 -1 0 0\n"
        "grids 3\n"
        "grid 0 0 1 0\n"
        "grid 1 1 1 0\n"
        "grid 2 0 1 1 0\n"
        "end\n";
    LoweredPlan p = must_parse(mixed_to_uniform_text, "mixed_to_uniform_freeze");
    EngineOutput out;
    std::string err;
    check_true(run_engine(p, out, err), err);
    verify_matches_oracle(p, out, "mixed_to_uniform_freeze");
  }

  // 2. Sleeping warp wakeups (TokenEvent and Barrier release) inside a mixed (!Uniform) frozen partition:
  //    t0 keeps warp 1 non-sleeping in UnitBusy on u1 (lat=25) so partition stays -2 and frozen
  //    while t1 receives TokenEvent at c=5 and Barrier release at c=8.
  {
    const std::string mixed_wake_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 32768 4 2 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 3\nunit 0 4 1 1\nunit 0 1 25 25\nunit 0 1 5 5\n"
        "buffers 0\n"
        "templates 2\n"
        "template 64 32 0 0 2 3\nrole 1 0 2\nrole 1 2 1\nop 0 1 1 0 0 0\nop 1 0 0 -1 0 1 0\nop 0 1 1 -1 0 0\n"
        "template 96 32 0 0 2 5\nrole 1 0 3\nrole 2 3 2\nop 0 2 1 0 0 0\nop 1 0 0 -1 0 1 0\nop 2 0 3 -1 0 0\nop 2 0 3 -1 0 0\nop 0 0 1 -1 0 0\n"
        "grids 2\n"
        "grid 0 0 1 0\n"
        "grid 1 1 1 0\n"
        "end\n";
    LoweredPlan p = must_parse(mixed_wake_text, "mixed_frozen_token_and_barrier_wake");
    EngineOutput out;
    std::string err;
    check_true(run_engine(p, out, err), err);
    verify_matches_oracle(p, out, "mixed_frozen_token_and_barrier_wake");
  }

  // 3. Deadlock cycle parity when unit.interval > 1 (deadlocks at max unit free_at = 5, not 0/1).
  {
    const std::string dl_unit_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 1 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 1 5 5\n"
        "buffers 0\n"
        "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 0 2\nrole 1 2 0\nop 0 0 1 -1 0 0\nop 2 0 2 -1 0 0\n"
        "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan p = must_parse(dl_unit_text, "deadlock unit interval > 1");
    EngineOutput out;
    std::string err;
    check_true(!run_engine(p, out, err), "deadlock unit interval > 1 fails");
    check_true(err.rfind("deadlock at cycle 5: ", 0) == 0,
               "deadlock unit interval > 1 reports cycle 5: " + err);
    std::string oerr;
    check_true(!run_cycle_stepped_oracle(p, out, oerr), "oracle deadlock unit interval > 1 fails");
    check_true(oerr.rfind("deadlock at cycle 5: ", 0) == 0,
               "oracle deadlock unit interval > 1 reports cycle 5: " + oerr);
  }

  // 4. > 64 / > 255 warps on one partition (sleep_mask disabled, frozen_counts[5] without uint8 truncation)
  //    AND > 64 token slots (vector token visibility & loop reset fallback).
  {
    const std::string warps288_text =
        "andante.sm120.lowered.v3\n"
        "profile 1000 1 1 32 1024 16 320 131072 255 32 102400 98304 0 128 16 0 4 4096 300 0 0 0 0\n"
        "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
        "interval 0\n"
        "units 1\nunit 0 300 1 10\n"
        "buffers 0\n"
        "templates 1\ntemplate 1024 1 0 0 1 2\nrole 32 0 2\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0\n"
        "grids 1\ngrid 0 0 9 0\nend\n";
    LoweredPlan p288 = must_parse(warps288_text, "288 warps on one partition (> 255)");
    EngineOutput o288;
    std::string err;
    check_true(run_engine(p288, o288, err), err);
    check_eq<int64_t>(o288.cycles, 15, "288 warps cycles=15");
    check_eq<int64_t>(o288.templates[0].stalls.launch, 1152, "288 warps launch=288*4");
    check_eq<int64_t>(o288.templates[0].stalls.issued, 288, "288 warps issued=288");
    check_eq<int64_t>(o288.templates[0].stalls.dependency, 2592, "288 warps dependency=288*9");
    verify_matches_oracle(p288, o288, "warps_288_single_partition");

    std::ostringstream tok70;
    tok70 << "andante.sm120.lowered.v3\n"
          << "profile 1000 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 65536 4 0 0 0 0\n"
          << "memory 1000 1 1 4 4 4 8 0 1 0 0 0 0 16384 0 32 64 16 2048 0 0\n"
          << "interval 0\nunits 1\nunit 0 1 1 3\nbuffers 0\n"
          << "templates 1\ntemplate 32 32 0 0 1 73\nrole 1 0 73\n"
          << "op 3 2 72 -1 0 0\n";
    for (int s = 0; s < 70; ++s) {
      tok70 << "op 0 0 1 " << s << " 0 0\n";
    }
    tok70 << "op 1 0 0 -1 0 4 0 64 68 69\n"
          << "op 0 0 1 -1 0 1 69\n"
          << "grids 1\ngrid 0 0 1 0\nend\n";
    LoweredPlan p70 = must_parse(tok70.str(), "70 token slots in loop (> 64)");
    EngineOutput o70;
    check_true(run_engine(p70, o70, err), err);
    verify_matches_oracle(p70, o70, "tokens_70_loop_reset");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 0 && argv[0] != nullptr) {
    const std::string exe(argv[0]);
    const std::size_t slash = exe.find_last_of('/');
    if (slash != std::string::npos) {
      g_exe_dir = exe.substr(0, slash);
    }
  }
  andante::sm120::tests::run_l2_cache_tests(g_failures);
  andante::sm120::tests::run_sha256_tests(g_failures);
  andante::sm120::tests::run_v4_tests(g_failures);
  andante::sm120::tests::run_v5_tests(g_failures);
  test_reader_rejections();
  test_reader_rejections_affine_and_core();
  test_engine_core_behaviors();
  test_engine_memory_behaviors();
  test_engine_v3_mechanisms();
  test_engine_fast_path_edge_cases();
  if (g_failures != 0) {
    std::cerr << g_failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "all sm120 runtime tests passed\n";
  return 0;
}
