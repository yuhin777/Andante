#include "gpu-sim.h"
#include "scan.h"

#include <cinttypes>
#include <cstring>
#include <fstream>
#include <string>

namespace andante {

bool metrics_enabled() {
  const char *value = std::getenv("ANDANTE_METRICS");
  if (!value || !std::strcmp(value, "0")) return false;
  if (std::strcmp(value, "1")) std::abort();
  return true;
}

void Scan::bind(const char *path, gpgpu_sim &gpu, kernel_info_t &kernel,
                simt_core_cluster **clusters) {
  // E4 supplies the launch plan. The label is for evidence only.
  std::ifstream plan(path);
  std::string label;
  unsigned blocks, frame, groups, owners, offset;
  if (!(plan >> label >> blocks >> isolated >> frame >> groups >> phase >>
        owners >> offset) || (blocks != 2 && blocks != 170) ||
      (frame != 576 && frame != 320) || !groups || groups > 576 ||
      (isolated && phase) || !owners || owners > 128 || 128 % owners ||
      offset > 1048576 || offset % 32) {
    fprintf(stderr, "Invalid Andante scan plan: %s\n", path);
    std::abort();
  }
  const char *attention =
      "_Z33sparse_mla_prefill_mg_dual_kernelIL9ModelType1EL13QkComputeMode1E"
      "Li64ELi0ELi0ELi2EEvPK13__nv_bfloat16PKhPKiS6_S8_PS2_PfPKf17PrefillColdParams";
  if (enabled() || kernel.get_uid() != 1 ||
      kernel.name() != attention || kernel.threads_per_cta() != 384 ||
      kernel.get_dynamic_smem() != 97936 || kernel.num_blocks() != blocks) {
    fprintf(stderr, "Unexpected attention launch for %s\n", label.c_str());
    std::abort();
  }

  // Reserve a cold range after the launcher's last allocation. Never call
  // memcpy here, since the publication preset warms L2 on host copies.
  const unsigned stride = groups * 1088;
  unsigned counts[128]{};
  const auto allocation = reinterpret_cast<uintptr_t>(
      gpu.gpu_malloc(128 * 576 * 1088 + 1048576));
  base = allocation + offset;
  limit = base + owners * stride;
  if (!allocation || allocation % 128) std::abort();
  if (metrics_enabled()) {
    trace = std::fopen("sectors.bin", "wb");
    if (!trace) std::abort();
  }
  sites.reserve(128);
  for (unsigned i = 0; i < 128; ++i) {
    const unsigned sm = i * 170 / 128;
    unsigned skew, owner, rotation;
    if (!(plan >> skew >> owner >> rotation) || skew > 8 * frame ||
        owner >= owners || rotation >= 34) std::abort();
    ++counts[owner];
    sites.push_back({sm, skew, rotation, base + owner * stride,
                     Dma(sm, groups, frame), {}});
    clusters[sm]->producer = &sites.back();
  }
  for (unsigned i = 0; i < owners; ++i)
    if (counts[i] != 128 / owners) std::abort();
  std::string extra;
  if (plan >> extra) std::abort();
  // D releases on the first eligible CTA edge, with the CTA held back.
  if (isolated)
    release = gpu.gpu_sim_cycle + gpu.gpu_tot_sim_cycle +
              kernel.m_kernel_TB_latency + 1;
  printf("andante_bind mode=%s base=%" PRIu64 " limit=%" PRIu64
         " frame=%u groups=%u phase=%u held=%u\n", label.c_str(), base, limit,
         frame, groups, phase, unsigned(isolated));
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
  if (trace && std::fclose(trace)) std::abort();
  trace = nullptr;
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

void Scan::record(const mem_fetch &mf, uint64_t edge) {
  if (!trace) return;
  if (mf.key_request_wait == ~0u || mf.key_reply_wait == ~0u ||
      !mf.key_access || edge > UINT32_MAX || mf.get_addr() < base ||
      mf.get_addr() >= limit) std::abort();
  const auto &raw = mf.get_tlx_addr();
  // One row per committed sector. Keep in sync with study.py.
  const uint32_t row[] = {
      mf.get_sid(), mf.andante_sector - 1, unsigned((mf.get_addr() - base) / 32),
      raw.chip, raw.bk, raw.sub_partition, mf.get_timestamp(), unsigned(edge),
      mf.key_request_wait, mf.key_predecessor, mf.key_reply_wait, mf.key_access};
  if (std::fwrite(row, sizeof(row), 1, trace) != 1) std::abort();
}

void Scan::dram_read(uint64_t address, bool tagged) {
  const bool key = base <= address && address < limit;
  if (key != tagged) std::abort();
  if (key) ++dram_reads;
}

}  // namespace andante
