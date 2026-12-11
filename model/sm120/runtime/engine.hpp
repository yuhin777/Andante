#ifndef ANDANTE_SM120_RUNTIME_ENGINE_HPP
#define ANDANTE_SM120_RUNTIME_ENGINE_HPP

#include "lowered.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace andante::sm120 {

struct StallTotals {
  int64_t launch = 0;
  int64_t issued = 0;
  int64_t dependency = 0;
  int64_t barrier = 0;
  int64_t memory_queue = 0;
  int64_t unit_busy = 0;
  int64_t issue_slot = 0;
};

struct GridTiming {
  int64_t start = 0;
  int64_t end = 0;
};

struct TemplateOutput {
  int64_t occupancy = 0;
  const char* limit = "blocks";
  StallTotals stalls;
};

struct MemoryTotals {
  int64_t l1_hits = 0;
  int64_t l1_merges = 0;
  int64_t l1_misses = 0;
  int64_t useful_bytes = 0;
  int64_t load_sectors = 0;
  int64_t store_sectors = 0;
  int64_t l2_hits = 0;
  int64_t l2_merges = 0;
  int64_t l2_misses = 0;
  int64_t retries = 0;
  int64_t dram_read_sectors = 0;
  int64_t dram_write_sectors = 0;
};

struct EngineOutput {
  int64_t cycles = 0;
  std::vector<GridTiming> grids;
  std::vector<TemplateOutput> templates;
  std::vector<int64_t> ctas_per_sm;
  int64_t peak_resident_ctas = 0;
  MemoryTotals memory;
  bool emit_v3_output = false;
};

// Executes the deterministic event-driven simulation on a validated LoweredPlan.
// On deadlock or runtime bounds/panel violation, returns false and populates err.
bool run_engine(const LoweredPlan& plan, EngineOutput& out, std::string& err);

// Formats EngineOutput as compact single-line JSON matching engine.md v2/v3 key order.
std::string format_run_json(const EngineOutput& out);

// Formats occupancy-only JSON matching `sm120-engine occupancy`.
std::string format_occupancy_json(const LoweredPlan& plan);

}  // namespace andante::sm120

#endif  // ANDANTE_SM120_RUNTIME_ENGINE_HPP
