#ifndef ANDANTE_SCAN_H
#define ANDANTE_SCAN_H

#include <cstdio>
#include <vector>
#include "dma.h"

class gpgpu_sim;
class kernel_info_t;
class simt_core_cluster;
class mem_fetch;

namespace andante {

bool metrics_enabled();

// A native burst owns the current injection opportunity. A losing DMA
// request owns the next available one, even across a full input queue.
struct Port {
  bool reserved = false;
  bool native = false;
  uint64_t conflicts = 0, full = 0;

  bool grant(bool capacity) {
    if (native) {
      if (reserved) std::abort();
      ++conflicts;
    } else if (!capacity) {
      ++full;
    } else {
      reserved = false;
      return true;
    }
    reserved = true;
    return false;
  }
};

struct Producer {
  unsigned sm, skew, rotation;
  uint64_t base;
  Dma dma;
  Port port;

  uint64_t address(unsigned index) const {
    const unsigned sector = index / 34 * 34 + (index + rotation) % 34;
    return base + uint64_t(sector) * 32;
  }
};

// One launch per process. All timestamps use first-free core edges.
class Scan {
 public:
  void bind(const char *path, gpgpu_sim &gpu, kernel_info_t &kernel,
            simt_core_cluster **clusters);
  void first_issue(uint64_t cycle);
  bool enabled() const { return !sites.empty(); }
  bool pending() const { return !sites.empty() && !finish; }
  bool gate() const { return isolated && pending(); }
  void tick(uint64_t cycle, simt_core_cluster **clusters);
  bool progress(uint64_t cycle, unsigned retired);
  void dram_read(uint64_t address, bool tagged);
  void record(const mem_fetch &mf, uint64_t edge);

  uint64_t l2_accesses = 0;

 private:
  std::vector<Producer> sites;
  std::FILE *trace = nullptr;
  bool isolated = false;
  unsigned phase = 0;
  uint64_t release = 0, finish = 0, last_progress = 0;
  uint64_t base = 0, limit = 0, dram_reads = 0;
};

}  // namespace andante
#endif
