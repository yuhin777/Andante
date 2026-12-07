// Compiled into the pinned simulator as src/gpgpu-sim/andante.cc.
#include "andante/runtime.h"
#include "andante/scan.h"
#include "andante/wave.h"

#include "shader.h"
#include "../../libcuda/gpgpu_context.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/ptx_sim.h"
#include "gpu-sim.h"
#include "mem_fetch.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>

namespace andante {
namespace {

// A malformed launch cannot safely resume native execution or recycle tags.
[[noreturn]] void fatal(const char *message) {
  std::fprintf(stderr, "Andante: %s\n", message);
  std::abort();
}

struct Site {
  unsigned line;
  std::string predicate, dst, src;
};

struct Program {
  std::string entry;
  Site sites[2];
  unsigned rows, slots, panels;
  Schedule grid;
  bool bound = false, peer_feedback = false;
};
Program program;

struct Control {
  const ptx_instruction *inst = nullptr;
  uint64_t input = 0;
  bool reported = false;
};

struct Resident {
  shader_core_ctx *core = nullptr;
  simt_core_cluster *cluster = nullptr;
  const memory_config *memory = nullptr;
  std::array<shd_warp_t *, 12> warps{};
  std::array<Control, 12> controls{};
  Scan scan;
  Descriptor snapshot{};
  bool reading = false, reserve_injection = false;
  bool running = false, published = false;
  unsigned reported = 0, reports_sent = 0;
  bool sent_final = false;
  mem_fetch *reply = nullptr;

  void resolve(unsigned warp, Status status) {
    auto &c = controls[warp];
    ptx_reg_t value;
    value.u32 = status == Status::success ? 0 : 1;
    for (unsigned lane = 0; lane < (c.inst->andante_submit() ? 1u : 32u); ++lane)
      core->get_thread_info()[32 * warp + lane]->set_reg(c.inst->dst().get_symbol(), value);
    c = {};
  }
};

// The baseline allocator is monotonic and the functional memory is sparse.
// Validate live CUDA allocations explicitly so a bad DMA cannot read as zero.
std::map<uint64_t, uint64_t> allocations;

bool mapped(const Request &r) {
  auto it = allocations.upper_bound(r.address);
  if (it == allocations.begin()) return false;
  --it;
  return r.size <= it->second && r.address - it->first <= it->second - r.size;
}

struct Grid {
  kernel_info_t *kernel;
  Wave wave;
  std::vector<Resident> ctas;
  std::vector<Resident *> by_sid;
  std::unordered_map<mem_fetch *, Request> pending;
  unsigned resident_count = 0;
  uint64_t origin = 0;
  bool opened = false, complete = false, progress = false, finished = false;

  Grid(kernel_info_t *k, unsigned sms, unsigned regs)
      : kernel(k),
        wave(program.grid, program.rows, program.slots, program.panels, regs),
        ctas(program.grid.front().size()), by_sid(sms) {}

  void inject(Resident &c, uint64_t now) {
    const auto *r = c.scan.request();
    if (!r) return;
    unsigned ctrl = r->store ? WRITE_PACKET_SIZE : READ_PACKET_SIZE;
    // Ordinary requests get the first attempt. If they fill the port, let
    // this held fragment take the next available opportunity on that SM.
    c.reserve_injection = false;
    if (c.cluster->icnt_injection_buffer_full(32 + ctrl, r->store)) {
      c.reserve_injection = true;
      return;
    }
    mem_access_byte_mask_t bytes;
    mem_access_sector_mask_t sectors;
    for (unsigned i = 0; i < r->size; ++i) bytes.set((r->address & 127) + i);
    sectors.set((r->address >> 5) & 3);
    auto *gpu = c.cluster->get_gpu();
    mem_access_t access(r->store ? GLOBAL_ACC_W : GLOBAL_ACC_R,
                        r->address & ~uint64_t(31), 32, r->store,
                        active_mask_t{}, bytes, sectors, gpu->gpgpu_ctx);
    // The supported profile has one core per simulator cluster.
    unsigned sid = c.core->get_sid();
    auto *mf = new mem_fetch(access, nullptr, kernel->get_streamID(), ctrl,
                             unsigned(-1), sid, sid, c.memory, now);
    pending.emplace(mf, *r);
    c.cluster->icnt_inject_request_packet(mf);
    c.scan.accepted();
    progress = true;
  }

  void handoff(Resident &c) {
    if (!c.reply) return;
    auto it = pending.find(c.reply);
    const Request &r = it->second;
    auto *memory = c.cluster->get_gpu()->get_global_memory();
    uint8_t data[32];
    if (!r.store) memory->read(r.address, r.size, data);
    if (!c.scan.reply(r.token, r.store ? nullptr : data)) return;
    if (r.store) memory->write(r.address, r.size, r.data, nullptr, nullptr);
    pending.erase(it);
    delete c.reply;
    c.reply = nullptr;
    progress = true;
  }

  void collect(unsigned j) {
    auto &c = ctas[j];
    for (unsigned w = 0; w < 12; ++w) {
      auto &op = c.controls[w];
      // Drain older operations and the one marker pipeline slot. A valid
      // submit reserves one CTA line after the descriptor-writing barrier.
      if (!op.inst || op.reported || c.warps[w]->num_issued_inst_in_pipeline() ||
          !c.warps[w]->stores_done()) continue;
      if (op.inst->andante_submit()) {
        if (!c.reading && op.input == wave.scratch() && !wave.failed()) {
          // The CTA is between descriptor barriers. Spend one 128-byte
          // shared-port cycle and present the snapshot on the next edge.
          c.core->get_thread_info()[256]->m_shared_mem->read(
              op.input, sizeof c.snapshot, &c.snapshot);
          c.reading = true;
          continue;
        }
        c.reading = false;
        wave.submit(j, op.input, c.snapshot);
      } else {
        wave.arrive(j, w, op.input);
      }
      op.reported = true;
    }
  }

  // Read all peer counters before ticking any reader. Each progress
  // report reaches the other reader one edge after the staging event.
  void report_progress() {
    for (unsigned j = 0; j < ctas.size(); ++j) {
      auto &c = ctas[j];
      if (!c.running || c.sent_final) continue;
      const auto &d = wave.descriptor(j);
      unsigned count = c.scan.staged();
      if (d.peer != no_peer && (c.scan.final() || count >= c.reported + 16)) {
        c.sent_final = c.scan.final();
        c.reported = count;
        ++c.reports_sent;
        ctas[d.peer].scan.peer(count, c.sent_final);
      }
    }
  }

  void step(uint64_t now) {
    if (complete || !resident_count) return;
    if (resident_count != ctas.size()) fatal("Grid was not placed simultaneously");
    if (!opened) {
      origin = now;
      opened = true;
    }
    if (program.peer_feedback && !wave.failed()) report_progress();
    for (unsigned j = 0; j < ctas.size(); ++j) {
      auto &c = ctas[j];
      collect(j);
      if (!c.running) continue;
      c.scan.tick(now);
      handoff(c);
      if (c.scan.failed() || (c.scan.request() && !mapped(*c.scan.request())))
        wave.fail();
      if (!wave.failed() && !c.published && c.scan.done() && c.scan.peer_final()) {
        wave.published(j);
        c.published = true;
      }
    }
    // Resolve every candidate together. No rejected or faulting edge can
    // start a scan, issue a new fragment or release a dependent consumer.
    wave.tick();
    for (unsigned j = 0; j < ctas.size(); ++j) {
      auto &c = ctas[j];
      auto &submit = c.controls[8];
      if (submit.inst && submit.inst->andante_submit() && submit.reported &&
          wave.submission(j) != Status::pending) {
        if (wave.submission(j) == Status::success) {
          c.scan.start(wave.descriptor(j), j, origin, now, program.peer_feedback);
          c.running = true;
        }
        c.resolve(8, wave.submission(j));
      }
      if (!c.running) continue;
      if (wave.failed()) {
        c.reserve_injection = false;
        if (!c.scan.failed()) c.scan.abort();
      } else {
        inject(c, now);
      }
    }
    if (wave.sync() == Status::pending || !pending.empty()) return;
    for (unsigned j = 0; j < ctas.size(); ++j) {
      auto &c = ctas[j];
      if (c.running && !c.scan.drained()) fatal("Early wave release");
      for (unsigned w = 0; w < 12; ++w) c.resolve(w, wave.sync());
      if (c.running) {
        const auto &s = c.scan.stats();
        std::printf("Andante scan wave=%llu ordinal=%u aborted=%d groups=%u "
                    "admitted=%u misses=%u first_checks=%u first_misses=%u "
                    "key_bytes=%llu grants=%u store_bytes=%llu peer_reports=%u\n",
                    (unsigned long long)wave.generation(), j, wave.failed(), s.groups,
                    s.admitted, s.misses, s.first_checks, s.first_misses,
                    (unsigned long long)s.key_bytes, s.grants, (unsigned long long)s.store_bytes,
                    c.reports_sent);
      }
      c.running = c.published = c.sent_final = false;
      c.reported = c.reports_sent = 0;
    }
    std::printf("Andante wave=%llu reports=%zu failed=%d cycle=%llu\n",
                (unsigned long long)wave.generation(), ctas.size(), wave.failed(),
                (unsigned long long)now);
    complete = !wave.advance();
    origin = now + 1;
    progress = true;
  }
};

std::unique_ptr<Grid> grid;
}  // namespace

void configure(const std::string &verified) {
  if (!program.entry.empty()) fatal("Duplicate marked module");
  std::istringstream in(verified);
  if (!(in >> program.entry >> program.rows >> program.slots >> program.panels >>
        program.peer_feedback))
    fatal("Invalid Andante dispatch settings");
  for (auto &s : program.sites) in >> s.line >> s.predicate >> s.dst >> s.src;
  std::string kind;
  in >> kind;
  if (kind == "b32") {
    program.grid = b32_schedule(program.rows);
  } else {
    unsigned waves, n;
    if (kind != "grid" || !(in >> waves >> n) || !waves || !n || n > 170)
      fatal("Invalid launch schedule");
    program.grid.resize(waves, std::vector<Assignment>(n));
    for (auto &wave : program.grid)
      for (auto &a : wave)
        if (!(in >> a.pair >> a.peer >> a.role)) fatal("Incomplete schedule");
  }
}

bool bind(const std::string &entry, const std::list<ptx_instruction *> &code) {
  if (entry != program.entry) return false;
  unsigned seen = 0;
  for (auto *op : code) {
    if (op->is_label()) continue;
    for (unsigned i = 0; i < 2; ++i) {
      const auto &site = program.sites[i];
      if (op->source_line() != site.line) continue;
      std::string pred = op->has_pred()
          ? std::string(op->get_pred_neg() ? "@!" : "@") + op->get_pred().name() : "-";
      if ((seen & (1 << i)) || op->get_opcode() != (i ? CVT_OP : MOV_OP) ||
          op->get_num_operands() != 2 || !op->dst().is_reg() || !op->src1().is_reg() ||
          op->dst().name() != site.dst || op->src1().name() != site.src ||
          pred != site.predicate) fatal("Decoded control disagrees with manifest");
      op->andante_control = i + 1;
      seen |= 1 << i;
    }
  }
  if (seen != 3 || program.bound) fatal("Missing or ambiguous decoded controls");
  program.bound = true;
  return true;
}

void allocation(uint64_t base, uint64_t size) {
  if (!std::getenv("ANDANTE_MANIFEST")) return;
  if (size) allocations[base] = size;
  else allocations.erase(base);
}

void launch(kernel_info_t *kernel, const shader_core_config &cfg, bool exclusive) {
  if (grid) fatal("Concurrent launch during persistent execution");
  if (std::getenv("ANDANTE_MANIFEST") && !program.bound)
    fatal("No marked entry bound to the Andante manifest");
  if (kernel->name() != program.entry) return;
  auto *info = kernel->entry()->get_kernel_info();
  dim3 blocks = kernel->get_grid_dim(), threads = kernel->get_cta_dim();
  if (!exclusive || !program.bound || !info || info->regs <= 0 ||
      blocks.x != program.grid.front().size() || blocks.y != 1 || blocks.z != 1 ||
      threads.x != 384 || threads.y != 1 || threads.z != 1 ||
      cfg.warp_size != 32 || cfg.n_simt_cores_per_cluster != 1 ||
      cfg.num_shader() < blocks.x || cfg.n_thread_per_shader < 384 ||
      !cfg.max_cta_per_core ||
      std::min(cfg.gpgpu_registers_per_block, cfg.gpgpu_shader_registers) <
          384u * ((info->regs + 7) & ~7))
    fatal("Unsupported persistent launch or residency");
  grid.reset(new Grid(kernel, cfg.num_shader(), info->regs));
  unsigned bytes = grid->wave.allocation();
  if (info->smem || kernel->get_dynamic_smem() != bytes ||
      cfg.gpgpu_shmem_size < bytes || cfg.gpgpu_shmem_per_block_optin < bytes)
    fatal("Incorrect persistent shared allocation");
}

void resident(unsigned j, shader_core_ctx *core, simt_core_cluster *cluster,
              const memory_config *memory, const std::vector<shd_warp_t *> &warps) {
  if (!grid) return;
  auto &c = grid->ctas.at(j);
  auto &slot = grid->by_sid.at(core->get_sid());
  if (slot || c.core) fatal("Duplicate persistent CTA placement");
  slot = &c;
  c.core = core;
  c.cluster = cluster;
  c.memory = memory;
  std::copy_n(warps.begin(), 12, c.warps.begin());
  ++grid->resident_count;
}

void issue(unsigned sid, unsigned warp, const ptx_instruction *inst, uint32_t mask) {
  if (!grid || grid->complete || warp >= 12) fatal("Control outside a live grid");
  auto &c = *grid->by_sid.at(sid);
  auto &op = c.controls[warp];
  if (op.inst) fatal("Duplicate parked instruction");
  if (inst->andante_submit() && !mask) return;  // Fully predicated off.
  if (inst->andante_submit() ? (warp != 8 || mask != 1) : mask != UINT32_MAX)
    fatal("Invalid control issuer or active mask");
  auto **threads = c.core->get_thread_info() + 32 * warp;
  const auto *source = inst->src1().get_symbol();
  op.inst = inst;
  if (inst->andante_submit()) {
    op.input = threads[0]->get_reg(source).u32;
  } else {
    op.input = threads[0]->get_reg(source).u64;
    for (unsigned i = 1; i < 32; ++i)
      if (threads[i]->get_reg(source).u64 != op.input) fatal("Divergent sync generation");
  }
}

bool waiting(unsigned sid, unsigned warp) {
  if (!grid || warp >= 12) return false;
  const auto *c = grid->by_sid[sid];
  return c && c->controls[warp].inst;
}

bool reserved(unsigned sid) {
  return grid && grid->by_sid[sid] && grid->by_sid[sid]->reserve_injection;
}

void cycle(uint64_t now) {
  // A core can finish in the parallel core loop. Other cores may still be
  // reading their warp and port state until the implicit join.
  if (grid && grid->finished) grid.reset();
  if (grid) grid->step(now);
}

bool response(mem_fetch *mf, bool &accepted) {
  if (!grid || !grid->pending.count(mf)) return false;
  auto &slot = grid->by_sid[mf->get_sid()]->reply;
  accepted = !slot;
  if (accepted) slot = mf;
  return true;
}

bool made_progress() {
  if (!grid || !grid->progress) return false;
  grid->progress = false;
  return true;
}

void finish(kernel_info_t *kernel) {
  if (!grid || grid->kernel != kernel) return;
  if (!grid->complete || !grid->pending.empty()) fatal("Premature persistent kernel exit");
  grid->finished = true;
}
}  // namespace andante
