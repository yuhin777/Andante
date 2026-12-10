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

struct EngineOutput {
  int64_t cycles = 0;
  std::vector<GridTiming> grids;
  std::vector<TemplateOutput> templates;
  std::vector<int64_t> ctas_per_sm;
  int64_t peak_resident_ctas = 0;
};

// Executes the deterministic event-driven simulation on a validated LoweredPlan.
// On deadlock, returns false and sets err to "deadlock at cycle <c>: <reasons>".
bool run_engine(const LoweredPlan& plan, EngineOutput& out, std::string& err);

// Formats EngineOutput as compact single-line JSON matching engine.md key order.
std::string format_run_json(const EngineOutput& out);

// Formats occupancy-only JSON matching `sm120-engine occupancy`.
std::string format_occupancy_json(const LoweredPlan& plan);

}  // namespace andante::sm120

#endif  // ANDANTE_SM120_RUNTIME_ENGINE_HPP
