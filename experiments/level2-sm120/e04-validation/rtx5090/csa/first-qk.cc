// Observe the first actual K64 arithmetic pipeline start in the H64 two-slot resident entry.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>

#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/ptx_sim.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/shader.h"
#include "kernel_info.h"

namespace {
constexpr char entry[] =
    "_ZN10flashinfer17sm120_dsa_indexer12score_kernelILi64ELNS0_4ModeE3ELb1ELi2EEEv"
    "NS0_11ScoreParamsE14CUtensorMap_stS4_S4_S4_S4_";
constexpr char opcode[] =
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0";
using Cycle = unsigned long long;
std::atomic<Cycle> earliest{std::numeric_limits<Cycle>::max()};
std::mutex report_lock;
}

void tensor_core::cycle() {
  using Step = void (*)(tensor_core *);
  static const auto step = reinterpret_cast<Step>(dlsym(RTLD_NEXT, "_ZN11tensor_core5cycleEv"));
  if (!step) std::abort();
  auto *inst = m_dispatch_reg;
  if (inst->empty() || inst->op != TENSOR_CORE_OP || !inst->active_count()) {
    step(this);
    return;
  }
  const Cycle cycle = m_core->get_gpu()->gpu_tot_sim_cycle + m_core->get_gpu()->gpu_sim_cycle;
  if (cycle > earliest.load(std::memory_order_relaxed)) {
    step(this);
    return;
  }
  const unsigned warp = inst->warp_id();
  const auto active = inst->get_active_mask().to_ulong();
  const unsigned lane = __builtin_ctzl(active);
  auto *thread = m_core->get_thread_info()[warp * m_core->get_warp_size() + lane];
  if (!thread) std::abort();
  auto *kernel = &thread->get_kernel();
  if (kernel->name() != entry) {
    step(this);
    return;
  }
  const unsigned pc = inst->pc;
  const auto *ptx = kernel->entry()->get_dyn_inst(pc);
  if (!ptx || ptx->get_opcode() != TENSOR_MMA_OP || ptx->get_mma_shape() != flash_gpgpu_sim::MMA_M16N8K64 ||
      !std::strstr(ptx->get_source(), opcode)) {
    step(this);
    return;
  }
  const unsigned uid = inst->get_uid();
  const unsigned stage = inst->latency - inst->initiation_interval;
  const unsigned cta = thread->get_flat_ctaid();
  const unsigned cta_warp = m_core->get_cta_warp_id(warp);
  step(this);
  // A full result port, a busy start stage or dispatch delay leaves the instruction pending.
  const auto *started = m_pipeline_reg[stage];
  if (started->empty() || started->get_uid() != uid) return;
  std::lock_guard<std::mutex> guard(report_lock);
  if (cycle <= earliest.load(std::memory_order_relaxed)) {
    earliest.store(cycle, std::memory_order_relaxed);
    std::fprintf(stderr, "FIRST_QK cycle=%llu kernel=%u sm=%u cta=%u warp_in_cta=%u "
                 "lane_mask=0x%lx pc=0x%x instruction_uid=%u opcode=%s\n",
                 cycle, kernel->get_uid(), m_core->get_sid(), cta, cta_warp, active, pc, uid, opcode);
  }
}
