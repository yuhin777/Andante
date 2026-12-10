#include "../engine.hpp"
#include "../lowered.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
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

// Independent naive cycle-stepped small-step reference (no event jumping).
bool run_cycle_stepped_oracle(const LoweredPlan& plan, EngineOutput& out, std::string& err) {
  const Profile& p = plan.profile;
  out = EngineOutput{};
  out.grids.resize(plan.grids.size());
  out.templates.resize(plan.templates.size());
  for (size_t t = 0; t < plan.templates.size(); ++t) {
    out.templates[t].occupancy = plan.templates[t].occupancy.occupancy;
    out.templates[t].limit = plan.templates[t].occupancy.limit;
  }
  out.ctas_per_sm.assign(static_cast<size_t>(p.sms), 0);

  struct OracleLoop {
    int32_t op_idx;
    int32_t start;
    int32_t end;
    int64_t rem;
  };
  struct OracleToken {
    int64_t vis_at;
    int32_t slot;
    uint64_t gen;
  };
  struct OracleWarp {
    int32_t warp_idx = 0;
    int32_t partition = 0;
    int32_t pc = 0;
    int32_t role_end = 0;
    int64_t group_idx = 0;
    bool finished = false;
    bool waiting_barrier = false;
    int64_t barrier_eligible_at = std::numeric_limits<int64_t>::max();
    std::vector<uint8_t> vis;
    std::vector<uint64_t> gen;
    std::vector<OracleToken> inflight;
    std::vector<OracleLoop> stack;
  };
  struct OracleCta {
    int32_t grid_idx = 0;
    int32_t tmpl_idx = 0;
    uint64_t seq = 0;
    int64_t eligible_at = 0;
    std::vector<OracleWarp> warps;
    std::vector<std::vector<int32_t>> bar_open;
    std::vector<std::vector<int32_t>> bar_closed;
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
  };

  std::vector<OracleGrid> grids(plan.grids.size());
  for (size_t g = 0; g < plan.grids.size(); ++g) {
    grids[g].preds = plan.grids[g].after;
    for (size_t k = 0; k < g; ++k) {
      if (plan.grids[k].stream == plan.grids[g].stream) {
        bool already = false;
        for (int32_t pr : grids[g].preds) {
          if (pr == static_cast<int32_t>(k)) {
            already = true;
          }
        }
        if (!already) {
          grids[g].preds.push_back(static_cast<int32_t>(k));
        }
      }
    }
  }

  std::vector<OracleSm> sms(static_cast<size_t>(p.sms));
  for (OracleSm& sm : sms) {
    sm.part_regs.assign(static_cast<size_t>(p.partitions), 0);
    sm.ret_part_regs.assign(static_cast<size_t>(p.partitions), 0);
    sm.has_last.assign(static_cast<size_t>(p.partitions), false);
    sm.last_seq.assign(static_cast<size_t>(p.partitions), 0);
    sm.last_warp.assign(static_cast<size_t>(p.partitions), 0);
    sm.sm_unit_free.resize(plan.units.size());
    sm.part_unit_free.assign(static_cast<size_t>(p.partitions),
                             std::vector<std::vector<int64_t>>(plan.units.size()));
    for (size_t u = 0; u < plan.units.size(); ++u) {
      if (plan.units[u].scope == UnitScope::Sm) {
        sm.sm_unit_free[u].assign(static_cast<size_t>(plan.units[u].count), 0);
      } else {
        for (int64_t part = 0; part < p.partitions; ++part) {
          sm.part_unit_free[static_cast<size_t>(part)][u].assign(
              static_cast<size_t>(plan.units[u].count), 0);
        }
      }
    }
  }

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
          for (int32_t slot : tmpl.ops[static_cast<size_t>(w.stack.back().op_idx)].body_slots) {
            w.vis[static_cast<size_t>(slot)] = 0;
            ++w.gen[static_cast<size_t>(slot)];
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
      const OpSpec& op = tmpl.ops[static_cast<size_t>(w.pc)];
      if (op.kind == OpKind::Wait) {
        bool ok = true;
        for (int32_t d : op.deps) {
          if (w.vis[static_cast<size_t>(d)] == 0) {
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
            w.vis[static_cast<size_t>(slot)] = 0;
            ++w.gen[static_cast<size_t>(slot)];
          }
          w.stack.push_back(
              OracleLoop{w.pc, w.pc + 1, w.pc + 1 + static_cast<int32_t>(op.b), op.a - 1});
          w.pc = w.pc + 1;
        }
      } else if (op.kind == OpKind::Barrier) {
        ++w.pc;
        w.waiting_barrier = true;
        w.barrier_eligible_at = std::numeric_limits<int64_t>::max();
        auto& open = cta.bar_open[static_cast<size_t>(op.a)];
        open.push_back(w.warp_idx);
        if (static_cast<int64_t>(open.size()) == op.b) {
          auto& closed = cta.bar_closed[static_cast<size_t>(op.a)];
          closed.insert(closed.end(), open.begin(), open.end());
          open.clear();
        }
        return 2;
      } else {
        return 3;
      }
    }
  };

  int64_t last_sm = p.sms - 1;
  int64_t resident = 0;
  for (int64_t now = 0; now <= 200000; ++now) {
    // Phase 1: Completions.
    for (OracleSm& sm : sms) {
      for (OracleCta& cta : sm.ctas) {
        for (OracleWarp& w : cta.warps) {
          std::vector<OracleToken> rem;
          for (const OracleToken& tok : w.inflight) {
            if (tok.vis_at == now) {
              if (w.gen[static_cast<size_t>(tok.slot)] == tok.gen) {
                w.vis[static_cast<size_t>(tok.slot)] = 1;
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
    size_t done_grids = 0;
    for (OracleSm& sm : sms) {
      std::vector<OracleCta> kept;
      for (OracleCta& cta : sm.ctas) {
        bool all_done = true;
        for (const OracleWarp& w : cta.warps) {
          if (!w.finished || !w.inflight.empty()) {
            all_done = false;
            break;
          }
        }
        if (all_done) {
          --resident;
          const TemplateSpec& tmpl = plan.templates[static_cast<size_t>(cta.tmpl_idx)];
          sm.ret_blocks += 1;
          sm.ret_warps += tmpl.occupancy.warps_per_cta;
          sm.ret_smem += tmpl.occupancy.smem_per_cta;
          for (const OracleWarp& w : cta.warps) {
            sm.ret_part_regs[static_cast<size_t>(w.partition)] += tmpl.occupancy.reg_per_warp;
          }
          OracleGrid& gr = grids[static_cast<size_t>(cta.grid_idx)];
          ++gr.retired;
          if (gr.retired == plan.grids[static_cast<size_t>(cta.grid_idx)].ctas) {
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
      for (size_t g = 0; g < grids.size(); ++g) {
        out.grids[g].start = grids[g].start;
        out.grids[g].end = grids[g].end;
      }
      return true;
    }

    // Phase 3: Grid launch.
    for (size_t g = 0; g < grids.size(); ++g) {
      if (!grids[g].launchable) {
        bool ok = true;
        for (int32_t pr : grids[g].preds) {
          if (!grids[static_cast<size_t>(pr)].completed) {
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

    // Phase 4: CTA dispatch.
    int64_t dispatched = 0;
    for (size_t g = 0; g < grids.size(); ++g) {
      OracleGrid& gr = grids[g];
      if (!gr.launchable || gr.dispatch_ready > now) {
        continue;
      }
      const GridSpec& gs = plan.grids[g];
      const TemplateSpec& tmpl = plan.templates[static_cast<size_t>(gs.template_idx)];
      while (dispatched < p.cta_dispatch_per_cycle && gr.dispatched < gs.ctas) {
        int64_t chosen = -1;
        std::vector<int64_t> best_regs;
        std::vector<int32_t> best_parts;
        const int64_t regs_per_part = p.regs_per_sm / p.partitions;
        for (int64_t off = 1; off <= p.sms; ++off) {
          int64_t s = (last_sm + off) % p.sms;
          const OracleSm& sm = sms[static_cast<size_t>(s)];
          if (sm.blocks + 1 > p.max_blocks_per_sm ||
              sm.warps + tmpl.occupancy.warps_per_cta > p.max_warps_per_sm ||
              sm.smem + tmpl.occupancy.smem_per_cta > p.smem_per_sm) {
            continue;
          }
          std::vector<int64_t> temp = sm.part_regs;
          std::vector<int32_t> wparts(static_cast<size_t>(tmpl.occupancy.warps_per_cta));
          bool fits = true;
          for (int64_t w = 0; w < tmpl.occupancy.warps_per_cta; ++w) {
            int64_t bp = 0;
            for (int64_t q = 1; q < p.partitions; ++q) {
              if (temp[static_cast<size_t>(q)] < temp[static_cast<size_t>(bp)]) {
                bp = q;
              }
            }
            if (temp[static_cast<size_t>(bp)] + tmpl.occupancy.reg_per_warp > regs_per_part) {
              fits = false;
              break;
            }
            temp[static_cast<size_t>(bp)] += tmpl.occupancy.reg_per_warp;
            wparts[static_cast<size_t>(w)] = static_cast<int32_t>(bp);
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
        OracleSm& sm = sms[static_cast<size_t>(chosen)];
        sm.blocks += 1;
        sm.warps += tmpl.occupancy.warps_per_cta;
        sm.part_regs = std::move(best_regs);
        sm.smem += tmpl.occupancy.smem_per_cta;
        OracleCta cta;
        cta.grid_idx = static_cast<int32_t>(g);
        cta.tmpl_idx = gs.template_idx;
        cta.seq = sm.next_seq++;
        cta.eligible_at = now + p.cta_launch_cycles;
        cta.bar_open.resize(static_cast<size_t>(p.barriers_per_cta));
        cta.bar_closed.resize(static_cast<size_t>(p.barriers_per_cta));
        int32_t widx = 0;
        for (const RoleSpec& r : tmpl.roles) {
          for (int64_t k = 0; k < r.warps; ++k) {
            OracleWarp w;
            w.warp_idx = widx;
            w.partition = best_parts[static_cast<size_t>(widx)];
            ++widx;
            w.pc = static_cast<int32_t>(r.first_op);
            w.role_end = static_cast<int32_t>(r.first_op + r.op_count);
            w.vis.assign(static_cast<size_t>(r.token_slots), 0);
            w.gen.assign(static_cast<size_t>(r.token_slots), 0);
            cta.warps.push_back(std::move(w));
          }
        }
        sm.ctas.push_back(std::move(cta));
        last_sm = chosen;
        ++dispatched;
        ++out.ctas_per_sm[static_cast<size_t>(chosen)];
        ++resident;
        if (gr.start < 0) {
          gr.start = now;
        }
        ++gr.dispatched;
      }
      if (dispatched == p.cta_dispatch_per_cycle) {
        break;
      }
    }
    if (resident > out.peak_resident_ctas) {
      out.peak_resident_ctas = resident;
    }

    // Phase 5: Barrier release.
    for (OracleSm& sm : sms) {
      for (OracleCta& cta : sm.ctas) {
        for (size_t b = 0; b < cta.bar_closed.size(); ++b) {
          for (int32_t widx : cta.bar_closed[b]) {
            cta.warps[static_cast<size_t>(widx)].barrier_eligible_at =
                now + p.barrier_release_cycles;
          }
          cta.bar_closed[b].clear();
        }
      }
    }

    // Phase 6: Issue.
    for (size_t s = 0; s < sms.size(); ++s) {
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
              ++out.templates[static_cast<size_t>(cta.tmpl_idx)].stalls.launch;
              continue;
            }
            elig.push_back(Ref{&cta, &w});
          }
        }
        if (p.arbitration == Arbitration::RoundRobin && sm.has_last[static_cast<size_t>(part)] &&
            elig.size() > 1) {
          uint64_t lseq = sm.last_seq[static_cast<size_t>(part)];
          int32_t lw = sm.last_warp[static_cast<size_t>(part)];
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
          const TemplateSpec& tmpl = plan.templates[static_cast<size_t>(cta.tmpl_idx)];
          StallTotals& st = out.templates[static_cast<size_t>(cta.tmpl_idx)].stalls;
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
          const OpSpec& op = tmpl.ops[static_cast<size_t>(w.pc)];
          bool dep = false;
          if (w.group_idx == 0) {
            for (int32_t d : op.deps) {
              if (w.vis[static_cast<size_t>(d)] == 0) {
                dep = true;
                break;
              }
            }
          }
          if (dep) {
            ++st.dependency;
            continue;
          }
          size_t uidx = static_cast<size_t>(op.a);
          const UnitSpec& unit = plan.units[uidx];
          std::vector<int64_t>& free_vec =
              (unit.scope == UnitScope::Sm) ? sm.sm_unit_free[uidx]
                                            : sm.part_unit_free[static_cast<size_t>(part)][uidx];
          int32_t inst = -1;
          for (size_t i = 0; i < free_vec.size(); ++i) {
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
          free_vec[static_cast<size_t>(inst)] = now + unit.interval;
          sm.has_last[static_cast<size_t>(part)] = true;
          sm.last_seq[static_cast<size_t>(part)] = cta.seq;
          sm.last_warp[static_cast<size_t>(part)] = w.warp_idx;
          ++st.issued;
          ++w.group_idx;
          if (w.group_idx == op.b) {
            if (op.c >= 0) {
              int32_t slot = static_cast<int32_t>(op.c);
              w.inflight.push_back(
                  OracleToken{now + unit.latency, slot, w.gen[static_cast<size_t>(slot)]});
            }
            ++w.pc;
            w.group_idx = 0;
            zero_cost(tmpl, cta, w, now);
          }
        }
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
        sm.part_regs[static_cast<size_t>(part)] -= sm.ret_part_regs[static_cast<size_t>(part)];
        sm.ret_part_regs[static_cast<size_t>(part)] = 0;
      }
    }

    bool has_future = any_retired;
    for (const OracleGrid& gr : grids) {
      if (gr.launchable && gr.dispatch_ready > now) {
        has_future = true;
        break;
      }
    }
    if (!has_future) {
      const int64_t regs_per_part = p.regs_per_sm / p.partitions;
      for (size_t g = 0; g < grids.size() && !has_future; ++g) {
        const OracleGrid& gr = grids[g];
        const GridSpec& gs = plan.grids[g];
        if (gr.launchable && gr.dispatch_ready <= now && gr.dispatched < gs.ctas) {
          const TemplateSpec& tmpl = plan.templates[static_cast<size_t>(gs.template_idx)];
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
                if (temp[static_cast<size_t>(q)] < temp[static_cast<size_t>(bp)]) {
                  bp = q;
                }
              }
              if (temp[static_cast<size_t>(bp)] + tmpl.occupancy.reg_per_warp > regs_per_part) {
                fits = false;
                break;
              }
              temp[static_cast<size_t>(bp)] += tmpl.occupancy.reg_per_warp;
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
            if (!w.inflight.empty()) {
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
            if (!cl.empty()) {
              has_future = true;
            }
          }
          const TemplateSpec& tmpl = plan.templates[static_cast<size_t>(cta.tmpl_idx)];
          for (const OracleWarp& w : cta.warps) {
            if (w.finished || w.waiting_barrier) {
              continue;
            }
            const OpSpec& op = tmpl.ops[static_cast<size_t>(w.pc)];
            if (op.kind == OpKind::Issue) {
              bool deps_ok = (w.group_idx > 0);
              if (!deps_ok) {
                deps_ok = true;
                for (int32_t d : op.deps) {
                  if (w.vis[static_cast<size_t>(d)] == 0) {
                    deps_ok = false;
                    break;
                  }
                }
              }
              if (deps_ok) {
                const UnitSpec& u = plan.units[static_cast<size_t>(op.a)];
                const std::vector<int64_t>& fv =
                    (u.scope == UnitScope::Sm)
                        ? sm.sm_unit_free[static_cast<size_t>(op.a)]
                        : sm.part_unit_free[static_cast<size_t>(w.partition)][static_cast<size_t>(op.a)];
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
  // Valid baseline template for single-line mutations.
  const std::string valid_hdr = "andante.sm120.lowered.v1\n";
  const std::string valid_prof =
      "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n";
  const std::string valid_units = "units 1\nunit 0 1 1 1\n";
  const std::string valid_tmpl = "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n";
  const std::string valid_grids = "grids 1\ngrid 0 0 1 0\n";
  const std::string valid_end = "end\n";

  // Sanity check that baseline parses cleanly.
  must_parse(valid_hdr + valid_prof + valid_units + valid_tmpl + valid_grids + valid_end,
             "baseline valid");

  // 1. Header errors / empty / whitespace
  check_rejects("", "empty file");
  check_rejects("bad.header\n" + valid_prof + valid_units + valid_tmpl + valid_grids + valid_end,
                "bad header");
  check_rejects(" andante.sm120.lowered.v1\n" + valid_prof + valid_units + valid_tmpl +
                    valid_grids + valid_end,
                "leading space");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + valid_grids + valid_end + "\n",
                "trailing empty line");
  check_rejects(valid_hdr +
                    "profile 2400  1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "double space");
  check_rejects("andante.sm120.lowered.v1\r\n" + valid_prof + valid_units + valid_tmpl +
                    valid_grids + valid_end,
                "CRLF line ending");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + valid_grids + valid_end +
                    "extra 1\n",
                "trailing record after end");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + valid_grids, "missing end");

  // 2. Grammar tag ordering & field counts
  check_rejects(valid_hdr + valid_units + valid_prof + valid_tmpl + valid_grids + valid_end,
                "misordered profile/units");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "profile wrong field count");

  // 3. Integer parsing: trailing garbage, +, -0, overflow
  check_rejects(valid_hdr +
                    "profile 2400x 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "trailing garbage in int");
  check_rejects(valid_hdr +
                    "profile +2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "plus prefix in int");
  check_rejects(valid_hdr +
                    "profile 9223372036854775808 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "int64 overflow");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 -0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "minus zero");

  // 4. Profile bounds
  check_rejects(valid_hdr +
                    "profile 99 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "core_mhz < 100");
  check_rejects(valid_hdr +
                    "profile 5001 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "core_mhz > 5000");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 16 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "warp_size != 32");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 2\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "arbitration not in {0,1}");
  check_rejects(valid_hdr +
                    "profile 2400 0 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "sms == 0");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 0 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "cta_dispatch_per_cycle == 0");
  check_rejects(valid_hdr +
                    "profile 2400 1 4 32 1024 8 32 65535 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "regs_per_sm not divisible by partitions");

  // 5. Unit bounds
  check_rejects(valid_hdr + valid_prof + "units 1\nunit 2 1 1 1\n" + valid_tmpl + valid_grids + valid_end,
                "unit scope 2");
  check_rejects(valid_hdr + valid_prof + "units 1\nunit 0 0 1 1\n" + valid_tmpl + valid_grids + valid_end,
                "unit count 0");
  check_rejects(valid_hdr + valid_prof + "units 1\nunit 0 1 0 1\n" + valid_tmpl + valid_grids + valid_end,
                "unit interval 0");
  check_rejects(valid_hdr + valid_prof + "units 1\nunit 0 1 4 3\n" + valid_tmpl + valid_grids + valid_end,
                "unit latency < interval");

  // 6. Template launchability & role warps
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 1025 32 0 0 1 1\nrole 33 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "threads > max_threads_per_block");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 256 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "regs > max_regs_per_thread");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 98305 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "smem > smem_per_block_optin");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 2 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units +
                    "templates 1\ntemplate 96 32 0 0 1 1\nrole 3 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unlaunchable warps > max_warps_per_sm");
  check_rejects(valid_hdr +
                    "profile 2400 1 4 32 1024 8 32 16384 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units +
                    "templates 1\ntemplate 160 96 0 0 1 1\nrole 5 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unlaunchable per-partition register capacity (5 warps vs 4*1)");
  check_rejects(valid_hdr +
                    "profile 2400 1 4 32 1024 8 32 4096 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units +
                    "templates 1\ntemplate 32 40 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unlaunchable reg_per_warp > regs_per_partition");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 64 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "role warps sum != ceil(threads/32)");

  // 7. Op indices, deps, loops, barriers
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 4 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unknown op kind");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 1 1 0 0 0\n" +
                    valid_grids + valid_end,
                "unit index >= U");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 1 0 0 -1 0 0\n" +
                    valid_grids + valid_end,
                "wait with 0 deps");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 -1 0 1 0\n" +
                    valid_grids + valid_end,
                "dep slot 0 when role slots == 0");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 1 1\n" +
                    valid_grids + valid_end,
                "dep slot >= role slots");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 3 2 2 -1 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "loop body exceeds role op range");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\nop 3 2 1 -1 0 0\nop 3 2 2 -1 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "nested loop body exceeds outer loop");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 0 1\nrole 1 1 1\nop 2 0 2 -1 0 0\nop 2 0 1 -1 0 0\n" +
                    valid_grids + valid_end,
                "inconsistent barrier warps across roles");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 2 0 2 -1 0 0\n" +
                    valid_grids + valid_end,
                "barrier warps > CTA warps");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 2 16 1 -1 0 0\n" +
                    valid_grids + valid_end,
                "barrier id >= barriers_per_cta");

  // 7b. Role op range contiguity, duplicate deps/after, token scoping, and 2^31-1 / barrier bounds
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 64 32 0 0 2 2\nrole 1 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "roles out of order / non-contiguous first_op");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 0 0 0\nop 0 0 1 1 0 2 0 0\n" +
                    valid_grids + valid_end,
                "duplicate deps in issue");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 2 0 0\n" +
                    valid_grids + valid_end,
                "duplicate deps in wait");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl +
                    "grids 2\ngrid 0 0 1 0\ngrid 1 0 1 2 0 0\n" + valid_end,
                "duplicate grid.after");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 0 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "token slot defined twice in role");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 4\nrole 1 0 4\nop 3 1 1 -1 0 0\nop 0 0 1 0 0 0\nop 3 1 1 -1 0 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "token slot reused across sibling loops");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 1 0\n" +
                    valid_grids + valid_end,
                "self-reference in issue deps");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 1 0 0 -1 0 1 0\nop 0 0 1 0 0 0\n" +
                    valid_grids + valid_end,
                "forward reference to token slot");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 3\nrole 1 0 3\nop 3 1 1 -1 0 0\nop 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0\n" +
                    valid_grids + valid_end,
                "slot defined in loop body referenced after loop");
  check_rejects(valid_hdr + valid_prof + valid_units +
                    "templates 1\ntemplate 32 32 0 0 1 4\nrole 1 0 4\nop 3 1 1 -1 0 0\nop 0 0 1 0 0 0\nop 3 1 1 -1 0 0\nop 1 0 0 -1 0 1 0\n" +
                    valid_grids + valid_end,
                "slot defined in sibling loop referenced in next loop");
  check_rejects(valid_hdr +
                    "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 1025 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "barriers_per_cta > 1024");
  check_rejects(valid_hdr +
                    "profile 2400 2147483648 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n" +
                    valid_units + valid_tmpl + valid_grids + valid_end,
                "sms > 2^31-1");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl +
                    "grids 1\ngrid 0 0 2147483648 0\n" + valid_end,
                "grid ctas > 2^31-1");
  check_rejects(valid_hdr + valid_prof + "units 2147483647\nend\n", "huge units count clean exit without bad_alloc");
  check_rejects(valid_hdr + valid_prof + valid_units + "templates 2147483647\nend\n",
                "huge templates count clean exit without bad_alloc");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + "grids 2147483647\nend\n",
                "huge grids count clean exit without bad_alloc");

  // Sparse valid token slot (<= 2^31-1) must remap compactly without bad_alloc.
  {
    LoweredPlan sparse_plan = must_parse(
        valid_hdr + valid_prof + valid_units +
            "templates 1\ntemplate 32 32 0 0 1 2\nrole 1 0 2\nop 0 0 1 2147483647 0 0\nop 1 0 0 -1 0 1 2147483647\n" +
            valid_grids + valid_end,
        "sparse 31-bit token slot remapping");
    EngineOutput sparse_out;
    std::string sparse_err;
    check_true(run_engine(sparse_plan, sparse_out, sparse_err), "run sparse slot: " + sparse_err);
    check_eq<int64_t>(sparse_out.cycles, 2, "sparse slot cycles == 2");
  }

  // 8. Grid errors
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + "grids 0\n" + valid_end,
                "G == 0");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + "grids 1\ngrid 0 1 1 0\n" +
                    valid_end,
                "grid template >= T");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl + "grids 1\ngrid 0 0 0 0\n" +
                    valid_end,
                "grid ctas == 0");
  check_rejects(valid_hdr + valid_prof + valid_units + valid_tmpl +
                    "grids 2\ngrid 0 0 1 1 1\ngrid 1 0 1 0\n" + valid_end,
                "grid after >= own index");
}

void test_engine_behaviors() {
  // 1. Single warp n=4 issues, I=3, L=7, G_L=2, C_L=3:
  //    grid_ready=2, CTA start=2, eligible=5, grants at 5,8,11,14, visible at 14+7=21 -> cycles=21.
  //    stalls: launch=3, issued=4, unit_busy=(4-1)*(3-1)=6.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("single_warp_pipelined.txt"), plan, err),
               "parse single_warp_pipelined.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run single_warp_pipelined: " + err);
    check_eq<int64_t>(out.cycles, 21, "single warp cycles = G_L + C_L + (n-1)*I + L");
    check_eq<int64_t>(out.grids[0].start, 2, "single warp grid start");
    check_eq<int64_t>(out.grids[0].end, 21, "single warp grid end");
    check_eq<int64_t>(out.templates[0].stalls.launch, 3, "single warp launch");
    check_eq<int64_t>(out.templates[0].stalls.issued, 4, "single warp issued");
    check_eq<int64_t>(out.templates[0].stalls.unit_busy, 6, "single warp unit_busy");
    check_eq<int64_t>(out.templates[0].stalls.dependency, 0, "single warp dep");
    verify_matches_oracle(plan, out, "single_warp_pipelined");
  }

  // 2. Two dependent issues:
  //    op0: unit0 (I=1, L=5) -> token 0; op1: unit1 (I=2, L=4) after [0] -> token 1.
  //    cycle 0: grant op0 -> token0 at 5. cycles 1..4: dependency (4). cycle 5: grant op1 -> token1 at 9.
  //    cycle 9: retires -> cycles=9, issued=2, dependency=4.
  {
    const std::string text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 8 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 2\n"
        "unit 0 1 1 5\n"
        "unit 0 1 2 4\n"
        "templates 1\n"
        "template 32 32 0 0 1 2\n"
        "role 1 0 2\n"
        "op 0 0 1 0 0 0\n"
        "op 0 1 1 1 0 1 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan plan = must_parse(text, "two dependent issues");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), "run two dependent issues: " + err);
    check_eq<int64_t>(out.cycles, 9, "dep issues cycles");
    check_eq<int64_t>(out.templates[0].stalls.issued, 2, "dep issues issued");
    check_eq<int64_t>(out.templates[0].stalls.dependency, 4, "dep issues dependency");
    verify_matches_oracle(plan, out, "two_dependent_issues");
  }

  // 3. Two grids competing for last CTA slot + backfill on 1-SM profile.
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("grid_competition_backfill.txt"), plan, err),
               "parse grid_competition_backfill.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run grid_competition_backfill: " + err);
    check_eq<int64_t>(out.grids[0].start, 0, "comp grid 0 start");
    check_eq<int64_t>(out.grids[0].end, 10, "comp grid 0 end");
    check_eq<int64_t>(out.grids[2].start, 0, "comp grid 2 backfilled start");
    check_eq<int64_t>(out.grids[2].end, 5, "comp grid 2 end (waits 1 issue_slot on part 0)");
    check_eq<int64_t>(out.templates[2].stalls.issue_slot, 1, "comp grid 2 lost 1 issue_slot");
    check_eq<int64_t>(out.grids[1].start, 11, "comp grid 1 waits until cycle after grid 0 retires");
    check_eq<int64_t>(out.grids[1].end, 18, "comp grid 1 end");
    check_eq<int64_t>(out.cycles, 18, "comp total cycles");
    check_eq<int64_t>(out.peak_resident_ctas, 2, "comp peak resident ctas");
    check_eq<int64_t>(out.templates[1].stalls.issued, 4, "comp tmpl 1 issued");
    check_eq<int64_t>(out.templates[1].stalls.issue_slot, 6, "comp tmpl 1 issue_slot (3+2+1)");
    verify_matches_oracle(plan, out, "grid_competition_backfill");
  }

  // 4. 2-SM wave break (3 CTAs, occupancy 1 -> second wave at cycle 6, finishes at 11).
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("wave_break_2sm.txt"), plan, err),
               "parse wave_break_2sm.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run wave_break_2sm: " + err);
    check_eq<int64_t>(out.cycles, 11, "wave break cycles");
    check_eq<int64_t>(out.ctas_per_sm[0], 2, "wave break sm0 ctas");
    check_eq<int64_t>(out.ctas_per_sm[1], 1, "wave break sm1 ctas");
    check_eq<int64_t>(out.peak_resident_ctas, 2, "wave break peak resident");
    verify_matches_oracle(plan, out, "wave_break_2sm");
  }

  // 5. Resource release next-cycle rule (grid 0 ends at 3, grid 1 ready at 3, admitted at 4, ends at 7).
  {
    const std::string text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 3\n"
        "templates 1\n"
        "template 32 32 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 1 0 0 0\n"
        "grids 2\n"
        "grid 0 0 1 0\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan plan = must_parse(text, "resource release next-cycle");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), "run resource release: " + err);
    check_eq<int64_t>(out.grids[0].end, 3, "grid 0 retires at cycle 3");
    check_eq<int64_t>(out.grids[1].start, 4, "grid 1 dispatches on next cycle 4");
    check_eq<int64_t>(out.grids[1].end, 7, "grid 1 ends at cycle 7");
    check_eq<int64_t>(out.cycles, 7, "resource release total cycles");
    verify_matches_oracle(plan, out, "resource_release_next_cycle");
  }

  // 6. Barrier with release latency = 3 (arrivals at 0 and 4 -> Phase 5 at 5 -> eligible at 8 -> ends at 12).
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("barrier_release_latency.txt"), plan, err),
               "parse barrier_release_latency.txt: " + err);
    EngineOutput out;
    check_true(run_engine(plan, out, err), "run barrier_release_latency: " + err);
    check_eq<int64_t>(out.cycles, 12, "barrier release cycles");
    check_eq<int64_t>(out.templates[0].stalls.issued, 2, "barrier release issued");
    check_eq<int64_t>(out.templates[0].stalls.dependency, 3, "barrier release dep");
    check_eq<int64_t>(out.templates[0].stalls.barrier, 12, "barrier release barrier stall");
    verify_matches_oracle(plan, out, "barrier_release_latency");
  }

  // 7. Oldest vs round_robin arbitration difference on one partition.
  {
    LoweredPlan old_plan, rr_plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("arbitration_oldest.txt"), old_plan, err),
               "parse oldest: " + err);
    check_true(parse_lowered_file(fixture_path("arbitration_round_robin.txt"), rr_plan, err),
               "parse rr: " + err);
    EngineOutput old_out, rr_out;
    check_true(run_engine(old_plan, old_out, err), "run oldest: " + err);
    check_true(run_engine(rr_plan, rr_out, err), "run rr: " + err);
    check_eq<int64_t>(old_out.cycles, 13, "oldest cycles");
    check_eq<int64_t>(old_out.templates[0].stalls.issue_slot, 3, "oldest issue_slot");
    check_eq<int64_t>(rr_out.cycles, 11, "round_robin cycles");
    check_eq<int64_t>(rr_out.templates[0].stalls.issue_slot, 2, "round_robin issue_slot");
    verify_matches_oracle(old_plan, old_out, "arbitration_oldest");
    verify_matches_oracle(rr_plan, rr_out, "arbitration_round_robin");
  }

  // 8. Deadlock detection (immediate at cycle 0, delayed after cta_launch_cycles, and undefined token).
  {
    LoweredPlan plan;
    std::string err;
    check_true(parse_lowered_file(fixture_path("deadlock_barrier.txt"), plan, err),
               "parse deadlock_barrier.txt: " + err);
    EngineOutput out;
    check_true(!run_engine(plan, out, err), "deadlock_barrier must fail");
    check_true(err.rfind("deadlock at cycle 0: ", 0) == 0, "deadlock msg at cycle 0: " + err);

    const std::string delayed_deadlock =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 5 1 1 0 0\n"
        "units 0\n"
        "templates 1\n"
        "template 64 32 0 0 2 1\n"
        "role 1 0 1\n"
        "role 1 1 0\n"
        "op 2 0 2 -1 0 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan dplan = must_parse(delayed_deadlock, "delayed deadlock");
    check_true(!run_engine(dplan, out, err), "delayed deadlock must fail");
    check_true(err.rfind("deadlock at cycle 5: ", 0) == 0, "deadlock msg at cycle 5: " + err);

    // Throttled dispatch deadlock parity:
    // sms=1, max_blocks_per_sm=1, cta_dispatch_per_cycle=1, template 64 threads, role0 [barrier(0,2)], role1 [], 1 grid ctas=2.
    // Even though cta_dispatch_per_cycle=1 stopped after CTA 0, SM 0 is full (max_blocks=1) so CTA 1 cannot admit -> deadlock at cycle 0!
    const std::string throttled_full_deadlock =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 0\n"
        "templates 1\n"
        "template 64 32 0 0 2 1\n"
        "role 1 0 1\n"
        "role 1 1 0\n"
        "op 2 0 2 -1 0 0\n"
        "grids 1\n"
        "grid 0 0 2 0\n"
        "end\n";
    LoweredPlan tdplan = must_parse(throttled_full_deadlock, "throttled full deadlock");
    check_true(!run_engine(tdplan, out, err), "throttled full deadlock must fail");
    check_true(err.rfind("deadlock at cycle 0: ", 0) == 0,
               "throttled full deadlock at cycle 0: " + err);
    std::string oerr;
    check_true(!run_cycle_stepped_oracle(tdplan, out, oerr), "oracle throttled full deadlock must fail");
    check_true(oerr.rfind("deadlock at cycle 0: ", 0) == 0,
               "oracle throttled full deadlock at cycle 0: " + oerr);

    // Contrast: when max_blocks_per_sm=2, CTA 1 CAN admit at cycle 1, so deadlock occurs at cycle 1!
    const std::string throttled_can_admit_deadlock =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 2 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 0\n"
        "templates 1\n"
        "template 64 32 0 0 2 1\n"
        "role 1 0 1\n"
        "role 1 1 0\n"
        "op 2 0 2 -1 0 0\n"
        "grids 1\n"
        "grid 0 0 2 0\n"
        "end\n";
    LoweredPlan tcaplan = must_parse(throttled_can_admit_deadlock, "throttled can-admit deadlock");
    check_true(!run_engine(tcaplan, out, err), "throttled can-admit deadlock must fail");
    check_true(err.rfind("deadlock at cycle 1: ", 0) == 0,
               "throttled can-admit deadlock at cycle 1: " + err);
    check_true(!run_cycle_stepped_oracle(tcaplan, out, oerr),
               "oracle throttled can-admit deadlock must fail");
    check_true(oerr.rfind("deadlock at cycle 1: ", 0) == 0,
               "oracle throttled can-admit deadlock at cycle 1: " + oerr);
  }

  // 9. Loop per-iteration token generation reset + loop 1 {issue} == issue + empty program/loop.
  {
    // Iteration 0 fires token 0 (L=10) at cycle 0 (vis at 10) without waiting.
    // Iteration 1 fires token 0 (L=10) at cycle 1 (vis at 11) and waits [0]!
    // Iteration 0's completion at cycle 10 MUST NOT wake Iteration 1's wait [0]; must wait until 11!
    const std::string text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 10\n"
        "templates 1\n"
        "template 32 32 0 0 1 3\n"
        "role 1 0 3\n"
        "op 3 2 2 -1 0 0\n"
        "op 0 0 1 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan plan = must_parse(text, "loop generation reset");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), "run loop gen reset: " + err);
    // Iter 0: cycle 0 grant -> vis at 10; wait[0] stalls cycles 1..9 (9), wakes at 10, zero-cost loops to iter 1 and grants at 10 -> vis at 20!
    // Wait[0] in iter 1 stalls cycles 11..19 (9), wakes at 20 -> finishes at 20 (records nothing at 20) -> retires at cycle 21!
    check_eq<int64_t>(out.cycles, 21, "loop gen sequential iterations");
    verify_matches_oracle(plan, out, "loop_gen_seq");

    // Now test unwaited iteration 0 overlapping iteration 1 via nested/sequential loop:
    // Loop count=2 { issue unit=0 n=1 token=0 (L=10) }, followed by wait[0] outside?
    // Wait: engine.md says a body may only define body-local tokens; outside can't ref body token!
    // Instead: Loop count=2 { issue unit=0 (L=10, token=0); if we only wait in iter 1? }
    // Wait: actually even simpler! Inside loop body:
    // iter 0: issue unit=0 (token=0, L=10) at cycle 0 -> vis at 10.
    //         Then iter 1 starts at cycle 1! Issue unit=0 (token=1? No, same slot 0 -> vis at 11!).
    //         Then wait [0] inside loop? No, if wait[0] is inside loop, iter 0 waits until 10!
    //         What if iter 0 has NO wait, and iter 1 has a slow op BEFORE wait? Wait: all ops in loop body run in EVERY iteration,
    //         so if op 0 is issue(token=0, L=10) and op 1 is issue(token=1, L=2) and op 2 is wait[1] -> iter 0 waits only 2 cycles!
    //         Wait: at cycle 0 iter 0 issues slot 0 (vis at 10) and at cycle 1 issues slot 1 (vis at 3), wait[1] finishes at cycle 3!
    //         Then iter 1 starts at cycle 3! At cycle 3 iter 1 issues slot 0 (vis at 13), cycle 4 issues slot 1 (vis at 6), waits till 6,
    //         Wait: at cycle 10 iter 0's slot 0 completes! If there were a wait[0] after? No, wait[0] would also run in iter 0!
    //         AHA! What if we use TWO warps or a barrier?! Wait: iter 0 has issue(slot=0, L=10) -> finishes at cycle 0;
    //         Wait: if wait[0] is in loop, iter 0 hits wait[0] too. What if iter 0 only delays slot 0 via loop count=2 { issue slot 0 (L=10) } and nothing else?
    //         Then iter 0 issues slot 0 at cycle 0 (vis at 10), iter 1 issues slot 0 at cycle 1 (vis at 11) and finishes warp at cycle 1!
    //         Notice: at cycle 10 Phase 1, iter 0's token completes (pending_tokens goes 2 -> 1); CTA MUST NOT retire at cycle 10!
    //         It must wait for iter 1's token at cycle 11 -> retires at cycle 11!
    const std::string overlap_text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 10\n"
        "templates 1\n"
        "template 32 32 0 0 1 2\n"
        "role 1 0 2\n"
        "op 3 2 1 -1 0 0\n"
        "op 0 0 1 0 0 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan oplan = must_parse(overlap_text, "overlap loop tokens");
    EngineOutput oout;
    check_true(run_engine(oplan, oout, err), "run overlap loop: " + err);
    check_eq<int64_t>(oout.cycles, 11, "overlap loop waits for iter 1 token at 11");
    check_eq<int64_t>(oout.templates[0].stalls.issued, 2, "overlap loop issued 2");
    verify_matches_oracle(oplan, oout, "overlap_loop_tokens");

    // Empty program + empty loop + loop 1 { issue } equivalence.
    const std::string empty_text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 2 1 1 0 0\n"
        "units 0\n"
        "templates 1\n"
        "template 64 32 0 0 2 1\n"
        "role 1 0 0\n"
        "role 1 0 1\n"
        "op 3 5 0 -1 0 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan eplan = must_parse(empty_text, "empty program and empty loop");
    EngineOutput eout;
    check_true(run_engine(eplan, eout, err), "run empty program: " + err);
    check_eq<int64_t>(eout.cycles, 3, "empty program: eligible at 2, finishes at 2, retires at 3");
    check_eq<int64_t>(eout.templates[0].stalls.launch, 4, "empty program launch=2*2=4");
    check_eq<int64_t>(eout.templates[0].stalls.issued, 0, "empty program issued=0");
    verify_matches_oracle(eplan, eout, "empty_prog_empty_loop");
  }

  // 10. Barrier same-cycle multi-generation + SM-scoped unit contention across partitions + occupancy tie-break.
  {
    // 4 warps on 4 partitions, barrier 0 warps=2, barrier_release_cycles=0.
    // Cycle 0: W0,W1 close gen 0; W2,W3 close gen 1!
    // Cycle 1 Phase 5: both gens release at 1+0=1; Cycle 1 Phase 6: all 4 warps finish -> retire at Cycle 2!
    // Plus SM-scoped unit count=1, interval=2, latency=3 with 2 warps on 2 partitions after barrier!
    const std::string text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 4 32 1024 2 32 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 1 1 2 3\n"
        "templates 1\n"
        "template 128 32 0 0 1 2\n"
        "role 4 0 2\n"
        "op 2 0 2 -1 0 0\n"
        "op 0 0 1 0 0 0\n"
        "grids 1\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan plan = must_parse(text, "multi-gen barrier + SM-scoped unit");
    EngineOutput out;
    std::string err;
    check_true(run_engine(plan, out, err), "run multi-gen barrier: " + err);
    verify_matches_oracle(plan, out, "multigen_barrier_sm_unit");
  }

  // 11. Occupancy limit tie-breaking order: blocks, warps, regs, smem + JSON format check.
  {
    const std::string text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 1 32 1024 4 4 4096 255 256 4096 4096 0 1024 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 1\n"
        "templates 4\n"
        "template 32 32 1024 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n"
        "template 64 16 0 0 1 1\nrole 2 0 1\nop 0 0 1 0 0 0\n"
        "template 32 64 0 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n"
        "template 32 16 2048 0 1 1\nrole 1 0 1\nop 0 0 1 0 0 0\n"
        "grids 4\n"
        "grid 0 0 1 0\n"
        "grid 0 1 1 0\n"
        "grid 0 2 1 0\n"
        "grid 0 3 1 0\n"
        "end\n";
    // T0: blocks=4, warps=4, regs=4096/1024=4, smem=4096/1024=4 -> occ=4, limit="blocks"
    // T1: blocks=4, warps=2, regs=4096/2048=2, smem=inf -> occ=2, limit="warps"
    // T2: blocks=4, warps=4, regs=4096/2048=2, smem=inf -> occ=2, limit="regs"
    // T3: blocks=4, warps=4, regs=4096/512=8, smem=4096/2048=2 -> occ=2, limit="smem"
    LoweredPlan plan = must_parse(text, "occupancy tie breaking");
    check_eq(format_occupancy_json(plan),
             std::string("{\"schema\":\"andante.sm120.occupancy.v1\",\"templates\":["
                         "{\"occupancy\":4,\"limit\":\"blocks\"},"
                         "{\"occupancy\":2,\"limit\":\"warps\"},"
                         "{\"occupancy\":2,\"limit\":\"regs\"},"
                         "{\"occupancy\":2,\"limit\":\"smem\"}]}"),
             "occupancy JSON exact formatting");
  }

  // 12. Large-CTA count grid (100000 CTAs across 4 SMs) to confirm bounded streaming instantiation.
  {
    const std::string text_p4 =
        "andante.sm120.lowered.v1\n"
        "profile 2400 4 4 32 1024 4 32 65536 255 256 102400 98304 0 128 16 0 0 16 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 1\n"
        "templates 1\n"
        "template 32 32 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 1 0 0 0\n"
        "grids 1\n"
        "grid 0 0 100000 0\n"
        "end\n";
    LoweredPlan plan4 = must_parse(text_p4, "100k CTA streaming (4 partitions)");
    EngineOutput out4;
    std::string err;
    check_true(run_engine(plan4, out4, err), "run 100k CTA p4: " + err);
    // 4 SMs * 4 occ = 16 CTAs per wave; 100000 / 16 = 6250 full waves.
    // Each wave admits at 2*w, retires at 2*w + 1 -> wave 6249 retires at 12499.
    check_eq<int64_t>(out4.cycles, 12499, "100k CTAs 4-part wave cycles");
    check_eq<int64_t>(out4.peak_resident_ctas, 16, "100k CTAs peak resident == 16");
    check_eq<int64_t>(out4.templates[0].stalls.issued, 100000, "100k CTAs issued == 100000");

    const std::string text_p1 =
        "andante.sm120.lowered.v1\n"
        "profile 2400 4 1 32 1024 4 32 65536 255 256 102400 98304 0 128 16 0 0 16 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 1\n"
        "templates 1\n"
        "template 32 32 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 1 0 0 0\n"
        "grids 1\n"
        "grid 0 0 100000 0\n"
        "end\n";
    LoweredPlan plan1 = must_parse(text_p1, "100k CTA streaming (1 partition)");
    EngineOutput out1;
    check_true(run_engine(plan1, out1, err), "run 100k CTA p1: " + err);
    // 1 partition per SM -> 1 CTA issues per SM per cycle; 25000th CTA on each SM issues at 24999, retires at 25000.
    check_eq<int64_t>(out1.cycles, 25000, "100k CTAs 1-part pipeline cycles");
  }

  // 13. Differential stress tests against naive cycle-stepped oracle:
  //     (a) Same-cycle retire (SM0) + dispatch (SM1) -> peak_resident_ctas excludes retired CTA;
  //     (b) issue_per_partition=2 with round_robin, multiple unit instances, nested loops,
  //         non-zero grid_launch_cycles, cta_launch_cycles, barrier_release_cycles=0 & >0,
  //         cta_dispatch_per_cycle throttling, and wait-after-issue.
  {
    const std::string retire_vs_dispatch =
        "andante.sm120.lowered.v1\n"
        "profile 2400 2 1 32 1024 1 32 65536 255 256 102400 98304 0 128 16 0 0 4 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 5\n"
        "templates 1\n"
        "template 32 32 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 1 0 0 0\n"
        "grids 2\n"
        "grid 0 0 1 0\n"
        "grid 0 0 1 0\n"
        "end\n";
    LoweredPlan p = must_parse(retire_vs_dispatch, "same-cycle retire + dispatch");
    EngineOutput o;
    std::string err;
    check_true(run_engine(p, o, err), "run same-cycle retire+dispatch: " + err);
    check_eq<int64_t>(o.grids[0].end, 5, "grid 0 ends at 5");
    check_eq<int64_t>(o.grids[1].start, 5, "grid 1 dispatches to SM 1 at cycle 5");
    check_eq<int64_t>(o.peak_resident_ctas, 1, "retired CTA excluded from peak_resident_ctas");
    verify_matches_oracle(p, o, "same_cycle_retire_dispatch");
  }
  {
    const std::string complex_rr =
        "andante.sm120.lowered.v1\n"
        "profile 2400 2 2 32 1024 3 16 65536 255 256 102400 98304 0 128 16 3 2 2 2 0 1\n"
        "units 3\n"
        "unit 0 2 2 5\n"
        "unit 1 1 3 6\n"
        "unit 0 1 1 2\n"
        "templates 2\n"
        "template 128 32 1024 0 2 11\n"
        "role 2 0 5\n"
        "role 2 5 6\n"
        "op 3 2 4 -1 0 0\n"
        "op 0 0 2 0 0 0\n"
        "op 0 1 1 1 0 1 0\n"
        "op 2 0 4 -1 0 0\n"
        "op 1 0 0 -1 0 1 1\n"
        "op 3 2 5 -1 0 0\n"
        "op 0 2 1 0 0 0\n"
        "op 1 0 0 -1 0 1 0\n"
        "op 2 0 4 -1 0 0\n"
        "op 0 0 1 1 0 0\n"
        "op 1 0 0 -1 0 1 1\n"
        "template 64 16 0 0 1 4\n"
        "role 2 0 4\n"
        "op 3 2 3 -1 0 0\n"
        "op 3 2 2 -1 0 0\n"
        "op 0 2 2 0 0 0\n"
        "op 0 1 1 -1 0 1 0\n"
        "grids 4\n"
        "grid 0 0 5 0\n"
        "grid 1 1 3 0\n"
        "grid 0 1 2 0\n"
        "grid 2 0 2 2 0 1\n"
        "end\n";
    LoweredPlan p = must_parse(complex_rr, "complex round_robin + loops + barriers + multi-grid");
    EngineOutput o;
    std::string err;
    check_true(run_engine(p, o, err), "run complex_rr: " + err);
    verify_matches_oracle(p, o, "complex_rr");
  }

  // 14. Per-partition register occupancy cases from RTX 5090 sweep + placement & rollback.
  {
    // RTX 5090 geometry: 4 partitions, 65536 regs_per_sm (16384/part), 256 reg_alloc_unit.
    // (a) regs_per_thread=96, threads=96 (3 warps): reg_per_warp=3072 -> floor(16384/3072)=5
    //     -> floor(4 * 5 / 3) = 6 CTAs (SM-wide would be floor(65536/9216) = 7).
    // (b) regs_per_thread=112, threads=32 (1 warp): reg_per_warp=3584 -> floor(16384/3584)=4
    //     -> floor(4 * 4 / 1) = 16 CTAs (SM-wide would be floor(65536/3584) = 18).
    const std::string occ_text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 4 32 1024 32 48 65536 255 256 102400 98304 0 128 16 0 0 1 1 0 0\n"
        "units 1\n"
        "unit 0 1 1 1\n"
        "templates 2\n"
        "template 96 96 0 0 1 1\n"
        "role 3 0 1\n"
        "op 0 0 1 0 0 0\n"
        "template 32 112 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 1 0 0 0\n"
        "grids 2\n"
        "grid 0 0 1 0\n"
        "grid 0 1 1 0\n"
        "end\n";
    LoweredPlan plan = must_parse(occ_text, "rtx5090 per-partition regs occupancy");
    check_eq(format_occupancy_json(plan),
             std::string("{\"schema\":\"andante.sm120.occupancy.v1\",\"templates\":["
                         "{\"occupancy\":6,\"limit\":\"regs\"},"
                         "{\"occupancy\":16,\"limit\":\"regs\"}]}"),
             "per-partition regs occupancy (6 and 16 vs SM-wide 7 and 18)");
  }
  {
    // Asymmetric warp placement, tentative rollback, backfill, and partition scheduling:
    // partitions=2, regs_per_sm=8192 (4096/part), reg_alloc_unit=256, max_blocks_per_sm=4,
    // cta_dispatch_per_cycle=4.
    // T0: 3 warps, regs=32 (reg_per_warp=1024), 1 issue (unit 0, L=6).
    // T1: 2 warps, regs=96 (reg_per_warp=3072), 1 issue (unit 0, L=2).
    // T2: 1 warp,  regs=96 (reg_per_warp=3072), 1 issue (unit 0, L=3).
    // Cycle 0 dispatch:
    // - Grid 0 (T0, 1 CTA): places W0->p0, W1->p1, W2->p0 -> part0 used=2048 (free 2048), part1 used=1024 (free 3072).
    //   On p0: W0 issues at 0 (vis 6), W2 loses issue_slot at 0 and issues at 1 (vis 7).
    //   On p1: W1 issues at 0 (vis 6).
    // - Grid 1 (stream 1, T1, 1 CTA): W0 tentatively fits p1 (free 3072), W1 needs 3072 on p0 (free 2048) -> FAILS!
    //   Tentative allocation rolls back cleanly (part1 stays 1024 used!).
    // - Grid 2 (stream 2, T2, 1 CTA): W0 fits p1 (free 3072)! Admits at cycle 0 (`part1 used=4096`),
    //   loses 1 issue_slot to Grid 0 W1 at cycle 0, issues at cycle 1 (vis 4), retires at 4!
    //   End of cycle 4 returns Grid 2's 3072 regs on p1; at cycle 5 p0 STILL only has 2048 free so Grid 1 waits!
    //   Grid 0 retires at cycle 7 (resources return end of cycle 7) -> Grid 1 admits at cycle 8 (`start=8`),
    //   W0->p0, W1->p1, both issue at cycle 8 -> retire at cycle 10!
    const std::string place_text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 2 32 1024 4 32 8192 255 256 102400 98304 0 128 16 0 0 4 1 0 0\n"
        "units 3\n"
        "unit 0 1 1 6\n"
        "unit 0 1 1 2\n"
        "unit 0 1 1 3\n"
        "templates 3\n"
        "template 96 32 0 0 1 1\n"
        "role 3 0 1\n"
        "op 0 0 1 0 0 0\n"
        "template 64 96 0 0 1 1\n"
        "role 2 0 1\n"
        "op 0 1 1 0 0 0\n"
        "template 32 96 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 2 1 0 0 0\n"
        "grids 3\n"
        "grid 0 0 1 0\n"
        "grid 1 1 1 0\n"
        "grid 2 2 1 0\n"
        "end\n";
    LoweredPlan p = must_parse(place_text, "asymmetric warp placement + rollback");
    EngineOutput o;
    std::string err;
    check_true(run_engine(p, o, err), "run asymmetric placement: " + err);
    check_eq<int64_t>(o.grids[0].start, 0, "asym grid 0 start");
    check_eq<int64_t>(o.grids[0].end, 7, "asym grid 0 end");
    check_eq<int64_t>(o.grids[2].start, 0, "asym grid 2 backfilled start");
    check_eq<int64_t>(o.grids[2].end, 4, "asym grid 2 end");
    check_eq<int64_t>(o.grids[1].start, 8, "asym grid 1 waits until cycle after grid 0 retires");
    check_eq<int64_t>(o.grids[1].end, 10, "asym grid 1 end");
    check_eq<int64_t>(o.cycles, 10, "asym total cycles");
    verify_matches_oracle(p, o, "asymmetric_placement_rollback");
  }
  {
    // Scheduling follows register partition (most-free-regs), NOT (seq + w) mod partitions:
    // partitions=2, regs_per_sm=8192 (4096/part), max_blocks=4, issue_per_partition=1.
    // Grid 0 (1 warp, regs=64 -> 2048 on p0, L=10 on unit 0).
    // Grid 1 (stream 1, 1 warp, regs=32 -> 1024 on p1, L=3 on unit 1): ends at cycle 3 (resources return end of 3).
    // Grid 2 (after=[1], grid_launch_cycles=1 -> ready at 4! 1 warp, regs=32 -> 1024):
    //   At cycle 4, seq=2! Modulo rule would put seq=2 on p0 (contending with Grid 0 -> issue_slot=1, wait until 5?),
    //   Wait: Grid 0 issued at 0, finished at 0, so p0 has NO active warp at 4! Instead make Grid 0 have n=10 (I=1, L=1)
    //   so Grid 0 occupies p0 at cycles 0..9!
    //   Then at cycle 4, Grid 2 (seq=2) gets placed on p1 (4096 free > 2048 free on p0), so it runs on p1 with
    //   ZERO issue_slot stalls! (Modulo rule would put seq=2 on p0 -> Grid 2 would lose 6 issue_slots to Grid 0!).
    const std::string sched_text =
        "andante.sm120.lowered.v1\n"
        "profile 2400 1 2 32 1024 4 32 8192 255 256 102400 98304 0 128 16 0 0 4 1 0 0\n"
        "units 2\n"
        "unit 0 1 1 1\n"
        "unit 0 1 1 3\n"
        "templates 2\n"
        "template 32 64 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 0 10 0 0 0\n"
        "template 32 32 0 0 1 1\n"
        "role 1 0 1\n"
        "op 0 1 1 0 0 0\n"
        "grids 3\n"
        "grid 0 0 1 0\n"
        "grid 1 1 1 0\n"
        "grid 2 1 1 1 1\n"
        "end\n";
    // Grid 0: seq=0 -> p0 (2048 used, 2048 free; issues cycles 0..9, ends 10).
    // Grid 1: seq=1 -> p1 (1024 used, 3072 free; issues cycle 0, retires cycle 3 Phase 2; p1 regs return end of 3).
    // Grid 2: after=[1], G_L=0 -> launchable & dispatchable at cycle 3 Phase 3/4!
    //   At cycle 3 Phase 4, p1 still has 3072 free > 2048 free on p0, so Grid 2 places on p1!
    //   (Modulo rule would put seq=2 on p0, contending with Grid 0 until cycle 10 -> issue_slot=7, end=13.)
    //   On p1, Grid 2 issues immediately at cycle 3 (0 issue_slot stalls) and ends at 6!
    LoweredPlan p = must_parse(sched_text, "partition scheduling via register placement");
    EngineOutput o;
    std::string err;
    check_true(run_engine(p, o, err), "run reg-partition sched: " + err);
    check_eq<int64_t>(o.grids[2].start, 3, "grid 2 starts at 3");
    check_eq<int64_t>(o.grids[2].end, 6, "grid 2 runs on p1 without p0 contention, ends at 6");
    check_eq<int64_t>(o.templates[1].stalls.issue_slot, 0, "grid 2 has 0 issue_slot stalls");
    verify_matches_oracle(p, o, "reg_partition_scheduling");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 0 && argv[0] != nullptr) {
    const std::string exe(argv[0]);
    const size_t slash = exe.find_last_of('/');
    if (slash != std::string::npos) {
      g_exe_dir = exe.substr(0, slash);
    }
  }
  test_reader_rejections();
  test_engine_behaviors();
  if (g_failures != 0) {
    std::cerr << g_failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "all sm120 runtime tests passed\n";
  return 0;
}
