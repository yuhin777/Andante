#include "gpu-sim.h"
#include "scan.h"

#include <cinttypes>
#include <string>

namespace andante {

void Scan::bind(const char *mode, gpgpu_sim &gpu, kernel_info_t &kernel,
                simt_core_cluster **clusters) {
  const std::string name(mode);
  const bool smoke = name == "smoke";
  isolated = name == "D" || name == "DP" || name == "DH32";
  const bool stress = name == "H32" || name == "H32-phase" || name == "DH32";
  const bool separate = name == "P" || name == "P-phase" || name == "DP";
  const unsigned frame = stress ? 320 : 576;
  const unsigned groups = smoke ? 6 : 184320 / frame;
  phase = name.find("-phase") == std::string::npos ? 0 : frame / 2;
  const char *attention =
      "_Z33sparse_mla_prefill_mg_dual_kernelIL9ModelType1EL13QkComputeMode1E"
      "Li64ELi0ELi0ELi2EEvPK13__nv_bfloat16PKhPKiS6_S8_PS2_PfPKf17PrefillColdParams";
  if ((!isolated && !smoke && !stress && !separate && name != "J" &&
       name != "J-phase") || !sites.empty() || kernel.get_uid() != 1 ||
      kernel.name() != attention || kernel.threads_per_cta() != 384 ||
      kernel.get_dynamic_smem() != 97936 ||
      kernel.num_blocks() != (isolated || smoke ? 2 : 170)) {
    fprintf(stderr, "Invalid ANDANTE_SCAN case or attention launch: %s\n", mode);
    std::abort();
  }

  // Reserve a cold range after the launcher's last allocation. Never call
  // memcpy here, since the publication preset warms L2 on host copies.
  const unsigned stride = groups * 1088;
  base = reinterpret_cast<uintptr_t>(gpu.gpu_malloc(128 * 576 * 1088));
  limit = base + (separate ? 128 : 1) * stride;
  if (base % 128) std::abort();
  sites.reserve(128);
  for (unsigned i = 0; i < 128; ++i) {
    const unsigned sm = i * 170 / 128;
    sites.push_back({sm, i * frame / 128, base + (separate ? i * stride : 0),
                     Dma(sm, groups, frame), {}});
    clusters[sm]->producer = &sites.back();
  }
  // D releases on the first eligible CTA edge, with the CTA held back.
  if (isolated)
    release = gpu.gpu_sim_cycle + gpu.gpu_tot_sim_cycle +
              kernel.m_kernel_TB_latency + 1;
  printf("andante_bind mode=%s base=%" PRIu64 " limit=%" PRIu64
         " frame=%u groups=%u phase=%u\n", mode, base, limit, frame, groups, phase);
}

void Scan::first_issue(uint64_t cycle) {
  if (!release) release = cycle + phase;
}

void Scan::tick(uint64_t cycle, simt_core_cluster **clusters) {
  if (!release) return;
  bool drained = true;
  for (auto &p : sites) {
    if (cycle >= release + p.skew && !p.dma.done()) {
      clusters[p.sm]->issue_sector();
      p.dma.tick();
    }
    // Even the phase delay and skew clocks must expire native grants.
    p.port.native = false;
    drained &= p.dma.done();
  }
  if (!drained) return;
  finish = cycle + 1;
  for (const auto &p : sites) {
    const auto &s = p.dma.stats();
    if (s.issued != s.returned || p.port.reserved) std::abort();
    printf("andante_sm sm=%u skew=%u issued=%" PRIu64 " returned=%" PRIu64
           " completed=%" PRIu64 " peak=%" PRIu64 " initial=%" PRIu64
           " recurring=%" PRIu64 " gaps=%" PRIu64 " last_gap=%" PRIu64
           " retries=%" PRIu64 " conflicts=%" PRIu64 " full=%" PRIu64 " elapsed=%" PRIu64
           " last_reply=%" PRIu64 "\n",
           p.sm, p.skew, s.issued, s.returned, s.completed, s.peak_credits,
           s.initial_wait, s.recurring_wait, s.gaps, s.last_gap_group,
           s.retries, p.port.conflicts, p.port.full, s.elapsed, s.last_reply);
    clusters[p.sm]->producer = nullptr;
  }
  printf("andante_done release=%" PRIu64 " finish=%" PRIu64
         " l2_accesses=%" PRIu64 " dram_reads=%" PRIu64 "\n",
         release, finish, l2_accesses, dram_reads);
  fflush(stdout);
}

bool Scan::progress(uint64_t cycle, unsigned retired) {
  uint64_t issued = 0, returned = 0, completed = 0;
  for (const auto &p : sites) {
    issued += p.dma.stats().issued;
    returned += p.dma.stats().returned;
    completed += p.dma.stats().completed;
  }
  printf("andante_progress cycle=%" PRIu64 " issued=%" PRIu64 " returned=%" PRIu64
         " outstanding=%" PRIu64 " groups=%" PRIu64 " retired=%u\n",
         cycle, issued, returned, issued - returned, completed, retired);
  fflush(stdout);
  const uint64_t now = issued + returned + completed;
  const bool advanced = now != last_progress;
  last_progress = now;
  return advanced;
}

void Scan::dram_read(uint64_t address, bool tagged) {
  const bool key = base <= address && address < limit;
  if (key != tagged) std::abort();
  if (key) ++dram_reads;
}

}  // namespace andante
