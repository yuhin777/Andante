#ifndef ANDANTE_SM120_RUNTIME_LOWERED_HPP
#define ANDANTE_SM120_RUNTIME_LOWERED_HPP

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace andante::sm120 {

enum class Arbitration : int {
  Oldest = 0,
  RoundRobin = 1,
};

enum class UnitScope : int {
  Partition = 0,
  Sm = 1,
};

enum class OpKind : int {
  Issue = 0,
  Wait = 1,
  Barrier = 2,
  Loop = 3,
};

struct Profile {
  int64_t core_mhz = 0;
  int64_t sms = 0;
  int64_t partitions = 0;
  int64_t warp_size = 0;
  int64_t max_threads_per_block = 0;
  int64_t max_blocks_per_sm = 0;
  int64_t max_warps_per_sm = 0;
  int64_t regs_per_sm = 0;
  int64_t max_regs_per_thread = 0;
  int64_t reg_alloc_unit = 0;
  int64_t smem_per_sm = 0;
  int64_t smem_per_block_optin = 0;
  int64_t smem_reserved_per_block = 0;
  int64_t smem_alloc_unit = 0;
  int64_t barriers_per_cta = 0;
  int64_t grid_launch_cycles = 0;
  int64_t cta_launch_cycles = 0;
  int64_t cta_dispatch_per_cycle = 0;
  int64_t issue_per_partition = 0;
  int64_t barrier_release_cycles = 0;
  Arbitration arbitration = Arbitration::Oldest;
};

struct UnitSpec {
  UnitScope scope = UnitScope::Partition;
  int64_t count = 0;
  int64_t interval = 0;
  int64_t latency = 0;
};

struct OpSpec {
  OpKind kind = OpKind::Issue;
  int64_t a = 0;
  int64_t b = 0;
  int64_t c = -1;
  int64_t d = 0;
  std::vector<int32_t> deps;
  // Precomputed for Loop ops: distinct token slots defined inside this loop body.
  std::vector<int32_t> body_slots;
};

struct RoleSpec {
  int64_t warps = 0;
  int64_t first_op = 0;
  int64_t op_count = 0;
  int32_t token_slots = 0;
};

struct OccupancyInfo {
  int64_t occupancy = 0;
  const char* limit = "blocks";
  int64_t warps_per_cta = 0;
  int64_t reg_per_warp = 0;
  int64_t smem_per_cta = 0;
};

struct TemplateSpec {
  int64_t threads = 0;
  int64_t regs_per_thread = 0;
  int64_t static_smem = 0;
  int64_t dynamic_smem = 0;
  std::vector<RoleSpec> roles;
  std::vector<OpSpec> ops;
  OccupancyInfo occupancy;
};

struct GridSpec {
  int64_t stream = 0;
  int32_t template_idx = 0;
  int64_t ctas = 0;
  std::vector<int32_t> after;
};

struct LoweredPlan {
  Profile profile;
  std::vector<UnitSpec> units;
  std::vector<TemplateSpec> templates;
  std::vector<GridSpec> grids;
};

// Computes CTA resource usage and occupancy for a validated template/profile.
// Returns false and populates err if unlaunchable or arithmetic overflows.
bool compute_occupancy(const Profile& profile,
                       int64_t threads,
                       int64_t regs_per_thread,
                       int64_t static_smem,
                       int64_t dynamic_smem,
                       OccupancyInfo& out,
                       std::string& err);

// Strictly parses and validates a lowered plan from stream or file.
// On failure, returns false and sets a one-line diagnostic in err.
bool parse_lowered_stream(std::istream& in, LoweredPlan& out, std::string& err);
bool parse_lowered_file(const std::string& path, LoweredPlan& out, std::string& err);

}  // namespace andante::sm120

#endif  // ANDANTE_SM120_RUNTIME_LOWERED_HPP
