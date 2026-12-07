// Observe the existing FlashGPU-Sim shader store acknowledgments for one single-write output.
#include <algorithm>
#include <atomic>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <vector>

#include "../libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_ir.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/mem_fetch.h"
#include "gpgpu-sim/shader.h"

namespace {
std::mutex lock;
std::uint64_t base, received, last;
std::atomic<std::uint64_t> bytes{0};
std::vector<bool> seen;
}

// Register after input initialization has drained, before the first output store.
extern "C" void observe_output_arm(const void *ptr, std::uint64_t size) {
  std::lock_guard<std::mutex> guard(lock);
  if (bytes || !ptr || !size) std::abort();
  base = reinterpret_cast<std::uintptr_t>(ptr);
  if (size > std::numeric_limits<std::uint64_t>::max() - base) std::abort();
  seen.assign(size, false);
  bytes.store(size, std::memory_order_release);
}

extern "C" void observe_output_status(std::uint64_t *count, std::uint64_t *last_cycle) {
  std::lock_guard<std::mutex> guard(lock);
  *count = received;
  *last_cycle = received == bytes && bytes ? last : 0;
}

void shader_core_ctx::store_ack(mem_fetch *mf) {
  using StoreAck = void (*)(shader_core_ctx *, mem_fetch *);
  static const auto real = reinterpret_cast<StoreAck>(
      dlsym(RTLD_NEXT, "_ZN15shader_core_ctx9store_ackEP9mem_fetch"));
  if (!real) std::abort();
  // Publication orders initialization before any parallel shader observes this range.
  const auto size = bytes.load(std::memory_order_acquire);
  const std::uint64_t addr = mf->get_addr();
  const std::uint64_t line = addr & ~std::uint64_t(127);
  if (size && mf->get_is_write() && line + 127 >= base && line < base + size) {
    auto mask = mf->get_access_byte_mask();
    const auto sectors = mf->get_access_sector_mask();
    if (mask.none()) std::abort();
    // The release coalescer marks one scalar word per vector lane. st_impl
    // writes every component. Recover only the bytes of the issuing lanes
    // covered by this ACK, and reject vectors crossing a sector boundary.
    const auto& inst = mf->get_inst();
    const auto* ptx = get_gpu()->gpgpu_ctx->pc_to_instruction(inst.pc);
    if (!ptx || ptx->get_opcode() != ST_OP) std::abort();
    if (ptx->get_vector()) {
      const auto lanes = mf->get_access_warp_mask();
      const unsigned width = inst.data_size * ptx->src1().get_vect_nelem();
      if (width != 8 && width != 16) std::abort();
      for (unsigned lane = 0; lane < lanes.size(); ++lane) {
        if (!lanes.test(lane)) continue;
        const std::uint64_t start = inst.get_addr(lane);
        const unsigned i = start & 127;
        if (start - i != line || start % width || !sectors.test(i / 32) ||
            !mask.test(i)) std::abort();
        for (unsigned j = 0; j < width; ++j) mask.set(i + j);
      }
    }
    const std::uint64_t cycle = get_gpu()->gpu_tot_sim_cycle + get_gpu()->gpu_sim_cycle;
    std::lock_guard<std::mutex> guard(lock);
    for (unsigned i = 0; i < mask.size(); ++i) {
      if (!mask.test(i) || (sectors.any() && !sectors.test(i / 32))) continue;
      const auto offset = line + i - base;
      if (offset >= size) continue;
      if (seen[offset]) {
        std::fprintf(stderr, "Output byte %llu acknowledged twice\n", (unsigned long long)offset);
        std::abort();
      }
      seen[offset] = true;
      ++received;
      last = std::max(last, cycle);
    }
  }
  real(this, mf);
}
