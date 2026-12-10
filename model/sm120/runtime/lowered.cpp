#include "lowered.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace andante::sm120 {
namespace {

constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
constexpr int64_t kMax2Pow47 = (int64_t{1} << 47);
constexpr int64_t kMaxBarriersPerCta = 1024;
constexpr std::size_t kReserveCap = 1024;

bool checked_add(int64_t a, int64_t b, int64_t& out) {
  if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
    return false;
  }
  if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool checked_mul(int64_t a, int64_t b, int64_t& out) {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > 0) {
    if (b > 0) {
      if (a > std::numeric_limits<int64_t>::max() / b) {
        return false;
      }
    } else {
      if (b < std::numeric_limits<int64_t>::min() / a) {
        return false;
      }
    }
  } else {
    if (b > 0) {
      if (a < std::numeric_limits<int64_t>::min() / b) {
        return false;
      }
    } else {
      if (a < std::numeric_limits<int64_t>::max() / b) {
        return false;
      }
    }
  }
  out = a * b;
  return true;
}

bool checked_ceil_div(int64_t a, int64_t b, int64_t& out) {
  if (a < 0 || b <= 0) {
    return false;
  }
  if (a == 0) {
    out = 0;
    return true;
  }
  out = (a - 1) / b + 1;
  return true;
}

struct Int128 {
  int64_t hi = 0;
  uint64_t lo = 0;

  static Int128 from_i64(int64_t x) {
    return Int128{(x < 0) ? -1 : 0, static_cast<uint64_t>(x)};
  }

  static Int128 negate(Int128 a) {
    const uint64_t nlo = ~a.lo + uint64_t{1};
    const int64_t nhi = ~a.hi + ((nlo == uint64_t{0}) ? 1 : 0);
    return Int128{nhi, nlo};
  }

  static Int128 add(Int128 a, Int128 b) {
    const uint64_t slo = a.lo + b.lo;
    const int64_t carry = (slo < a.lo) ? 1 : 0;
    return Int128{a.hi + b.hi + carry, slo};
  }

  static Int128 mul_i64(int64_t a, int64_t b) {
    if (a == 0 || b == 0) {
      return Int128{0, 0};
    }
    const bool neg = (a < 0) != (b < 0);
    const uint64_t ua = static_cast<uint64_t>(a < 0 ? -a : a);
    const uint64_t ub = static_cast<uint64_t>(b < 0 ? -b : b);
    const uint64_t a0 = ua & uint64_t{0xffffffff};
    const uint64_t a1 = ua >> 32;
    const uint64_t b0 = ub & uint64_t{0xffffffff};
    const uint64_t b1 = ub >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & uint64_t{0xffffffff}) + (p10 & uint64_t{0xffffffff});
    const uint64_t rlo = (p00 & uint64_t{0xffffffff}) | (mid << 32);
    const uint64_t rhi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    Int128 res{static_cast<int64_t>(rhi), rlo};
    return neg ? negate(res) : res;
  }

  static bool lt(Int128 a, Int128 b) {
    if (a.hi != b.hi) {
      return a.hi < b.hi;
    }
    return a.lo < b.lo;
  }

  static bool gt(Int128 a, Int128 b) { return lt(b, a); }
};

bool parse_strict_i64(const std::string& token, int64_t& out) {
  if (token.empty()) {
    return false;
  }
  if (token == "0") {
    out = 0;
    return true;
  }
  std::size_t pos = 0;
  bool negative = false;
  if (token[0] == '-') {
    negative = true;
    pos = 1;
    if (pos == token.size()) {
      return false;
    }
  }
  if (token[pos] < '1' || token[pos] > '9') {
    return false;
  }
  uint64_t acc = 0;
  const uint64_t limit = negative
                             ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + uint64_t{1})
                             : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  for (; pos < token.size(); ++pos) {
    const char ch = token[pos];
    if (ch < '0' || ch > '9') {
      return false;
    }
    const uint64_t digit = static_cast<uint64_t>(ch - '0');
    if (acc > (limit - digit) / uint64_t{10}) {
      return false;
    }
    acc = acc * uint64_t{10} + digit;
  }
  if (negative) {
    if (acc == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + uint64_t{1}) {
      out = std::numeric_limits<int64_t>::min();
    } else {
      out = -static_cast<int64_t>(acc);
    }
  } else {
    out = static_cast<int64_t>(acc);
  }
  return true;
}

bool split_strict_spaces(const std::string& line,
                         int64_t line_no,
                         std::vector<std::string>& tokens,
                         std::string& err) {
  tokens.clear();
  if (line.empty()) {
    err = "line " + std::to_string(line_no) + ": empty line";
    return false;
  }
  for (std::size_t i = 0; i < line.size(); ++i) {
    const unsigned char uc = static_cast<unsigned char>(line[i]);
    if (uc < 0x20 || uc > 0x7e) {
      err = "line " + std::to_string(line_no) + ": non-ASCII or control character";
      return false;
    }
  }
  if (line.front() == ' ' || line.back() == ' ') {
    err = "line " + std::to_string(line_no) + ": leading or trailing space";
    return false;
  }
  std::size_t start = 0;
  while (start < line.size()) {
    const std::size_t space = line.find(' ', start);
    if (space == std::string::npos) {
      tokens.push_back(line.substr(start));
      break;
    }
    if (space == start) {
      err = "line " + std::to_string(line_no) + ": repeated space separator";
      return false;
    }
    tokens.push_back(line.substr(start, space - start));
    start = space + 1;
  }
  return true;
}

struct LineCursor {
  std::istream& in;
  int64_t line_no = 0;

  bool next(std::vector<std::string>& tokens, std::string& err) {
    std::string line;
    if (!std::getline(in, line)) {
      err = "unexpected EOF at line " + std::to_string(line_no + 1);
      return false;
    }
    ++line_no;
    return split_strict_spaces(line, line_no, tokens, err);
  }

  bool expect_eof(std::string& err) {
    std::string line;
    if (std::getline(in, line)) {
      err = "line " + std::to_string(line_no + 1) + ": unexpected trailing record after end";
      return false;
    }
    if (in.bad()) {
      err = "stream read error after end";
      return false;
    }
    return true;
  }
};

bool expect_tag_and_count(const std::vector<std::string>& tokens,
                          int64_t line_no,
                          const char* expected_tag,
                          std::size_t expected_fields,
                          std::string& err) {
  if (tokens.empty() || tokens[0] != expected_tag) {
    const std::string got = tokens.empty() ? "<empty>" : tokens[0];
    err = "line " + std::to_string(line_no) + ": expected tag '" + expected_tag +
          "', got '" + got + "'";
    return false;
  }
  if (tokens.size() != 1 + expected_fields) {
    err = "line " + std::to_string(line_no) + ": '" + expected_tag + "' expected " +
          std::to_string(expected_fields) + " fields, got " +
          std::to_string(tokens.size() - 1);
    return false;
  }
  return true;
}

bool parse_field_range(const std::vector<std::string>& tokens,
                       std::size_t idx,
                       int64_t line_no,
                       const char* name,
                       int64_t min_val,
                       int64_t max_val,
                       int64_t& out,
                       std::string& err) {
  if (!parse_strict_i64(tokens[idx], out)) {
    err = "line " + std::to_string(line_no) + ": invalid integer for " + name + " '" +
          tokens[idx] + "'";
    return false;
  }
  if (out < min_val || out > max_val) {
    err = "line " + std::to_string(line_no) + ": " + name + " out of range (" +
          std::to_string(out) + ")";
    return false;
  }
  return true;
}

struct MemAffineCheck {
  std::size_t tmpl_idx = 0;
  std::size_t role_idx = 0;
  std::size_t op_idx = 0;
  int64_t w_min = 0;
  int64_t w_max = 0;
  std::vector<int64_t> loop_counts;
};

bool validate_and_remap_role_ops(std::vector<OpSpec>& ops,
                                   std::size_t tmpl_idx,
                                   std::size_t role_idx,
                                   std::size_t start,
                                   std::size_t end,
                                   std::size_t role_first,
                                   int64_t w_min,
                                   int64_t w_max,
                                   const std::unordered_set<int32_t>& visible_raw,
                                   std::unordered_map<int32_t, int32_t>& slot_remap,
                                   std::vector<int64_t>& loop_counts,
                                   std::vector<int32_t>& out_body_dense_slots,
                                   std::vector<MemAffineCheck>& out_mem_checks,
                                   std::string& err) {
  std::unordered_set<int32_t> defined_here_raw;
  out_body_dense_slots.clear();

  for (std::size_t i = start; i < end;) {
    OpSpec& op = ops[i];
    if (op.kind == OpKind::Issue || op.kind == OpKind::Load || op.kind == OpKind::Store) {
      for (std::size_t k = 0; k < op.deps.size(); ++k) {
        const int32_t raw_dep = op.deps[k];
        if (visible_raw.find(raw_dep) == visible_raw.end() &&
            defined_here_raw.find(raw_dep) == defined_here_raw.end()) {
          err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                ") references undefined or out-of-scope token slot " + std::to_string(raw_dep);
          return false;
        }
        op.deps[k] = slot_remap.at(raw_dep);
      }
      if (op.kind == OpKind::Load || op.kind == OpKind::Store) {
        if (op.mem.loop_coeffs.size() != loop_counts.size()) {
          err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                "): mem depth (" + std::to_string(op.mem.loop_coeffs.size()) +
                ") != loop nesting depth (" + std::to_string(loop_counts.size()) + ")";
          return false;
        }
        out_mem_checks.push_back(
            MemAffineCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_counts});
      }
      if (op.c >= 0) {
        const int32_t raw_c = static_cast<int32_t>(op.c);
        if (slot_remap.find(raw_c) != slot_remap.end()) {
          err = "token slot " + std::to_string(raw_c) + " defined multiple times in role";
          return false;
        }
        const int32_t dense = static_cast<int32_t>(slot_remap.size());
        slot_remap.emplace(raw_c, dense);
        defined_here_raw.insert(raw_c);
        out_body_dense_slots.push_back(dense);
        op.c = dense;
      }
      ++i;
    } else if (op.kind == OpKind::Wait) {
      for (std::size_t k = 0; k < op.deps.size(); ++k) {
        const int32_t raw_dep = op.deps[k];
        if (visible_raw.find(raw_dep) == visible_raw.end() &&
            defined_here_raw.find(raw_dep) == defined_here_raw.end()) {
          err = "wait op " + std::to_string(i) + " (role offset " +
                std::to_string(i - role_first) +
                ") references undefined or out-of-scope token slot " + std::to_string(raw_dep);
          return false;
        }
        op.deps[k] = slot_remap.at(raw_dep);
      }
      ++i;
    } else if (op.kind == OpKind::Barrier) {
      ++i;
    } else if (op.kind == OpKind::Loop) {
      const uint64_t body_len = static_cast<uint64_t>(op.b);
      if (body_len > static_cast<uint64_t>(end - (i + 1))) {
        err = "loop at template op " + std::to_string(i) + " (role offset " +
              std::to_string(i - role_first) + ") body count " + std::to_string(op.b) +
              " exceeds enclosing range";
        return false;
      }
      const std::size_t body_start = i + 1;
      const std::size_t body_end = body_start + static_cast<std::size_t>(body_len);
      std::unordered_set<int32_t> inner_visible = visible_raw;
      inner_visible.insert(defined_here_raw.begin(), defined_here_raw.end());
      loop_counts.push_back(op.a);
      std::vector<int32_t> inner_slots;
      const bool ok = validate_and_remap_role_ops(ops,
                                                  tmpl_idx,
                                                  role_idx,
                                                  body_start,
                                                  body_end,
                                                  role_first,
                                                  w_min,
                                                  w_max,
                                                  inner_visible,
                                                  slot_remap,
                                                  loop_counts,
                                                  inner_slots,
                                                  out_mem_checks,
                                                  err);
      loop_counts.pop_back();
      if (!ok) {
        return false;
      }
      std::sort(inner_slots.begin(), inner_slots.end());
      op.body_slots = std::move(inner_slots);
      i = body_end;
    }
  }
  return true;
}

bool check_affine_bounds(const LoweredPlan& plan,
                         const MemAffineCheck& chk,
                         int64_t max_ctas,
                         std::string& err) {
  const OpSpec& op = plan.templates[chk.tmpl_idx].ops[chk.op_idx];
  const BufferSpec& buf = plan.buffers[static_cast<std::size_t>(op.b)];
  const MemAccessSpec& m = op.mem;

  const int64_t max_c = max_ctas - 1;
  const int64_t max_l = m.lanes - 1;

  Int128 a_min = Int128::add(Int128::from_i64(buf.base), Int128::from_i64(m.offset));
  Int128 a_max = a_min;

  auto add_term = [&](int64_t coeff, int64_t lo_val, int64_t hi_val) {
    const Int128 t_lo = Int128::mul_i64(coeff, lo_val);
    const Int128 t_hi = Int128::mul_i64(coeff, hi_val);
    if (coeff >= 0) {
      a_min = Int128::add(a_min, t_lo);
      a_max = Int128::add(a_max, t_hi);
    } else {
      a_min = Int128::add(a_min, t_hi);
      a_max = Int128::add(a_max, t_lo);
    }
  };

  add_term(m.cta, 0, max_c);
  add_term(m.warp, chk.w_min, chk.w_max);
  add_term(m.lane, 0, max_l);
  for (std::size_t k = 0; k < m.loop_coeffs.size(); ++k) {
    add_term(m.loop_coeffs[k], 0, chk.loop_counts[k] - 1);
  }

  const Int128 buf_start = Int128::from_i64(buf.base);
  const Int128 buf_end = Int128::from_i64(buf.base + buf.bytes);
  const Int128 access_end = Int128::add(a_max, Int128::from_i64(m.bytes));

  if (Int128::lt(a_min, buf_start) || Int128::gt(access_end, buf_end)) {
    err = "template " + std::to_string(chk.tmpl_idx) + " role " + std::to_string(chk.role_idx) +
          " op " + std::to_string(chk.op_idx) + ": memory access out of buffer " +
          std::to_string(op.b) + " bounds";
    return false;
  }
  return true;
}

}  // namespace

bool compute_occupancy(const Profile& profile,
                       int64_t threads,
                       int64_t regs_per_thread,
                       int64_t static_smem,
                       int64_t dynamic_smem,
                       OccupancyInfo& out,
                       std::string& err) {
  if (threads < 1 || threads > profile.max_threads_per_block) {
    err = "threads " + std::to_string(threads) + " outside [1, " +
          std::to_string(profile.max_threads_per_block) + "]";
    return false;
  }
  if (regs_per_thread < 1 || regs_per_thread > profile.max_regs_per_thread) {
    err = "regs_per_thread " + std::to_string(regs_per_thread) + " outside [1, " +
          std::to_string(profile.max_regs_per_thread) + "]";
    return false;
  }
  if (static_smem < 0 || dynamic_smem < 0) {
    err = "negative shared memory size";
    return false;
  }
  int64_t total_req_smem = 0;
  if (!checked_add(static_smem, dynamic_smem, total_req_smem) ||
      total_req_smem > profile.smem_per_block_optin) {
    err = "shared memory exceeds smem_per_block_optin";
    return false;
  }

  int64_t warps = 0;
  if (!checked_ceil_div(threads, profile.warp_size, warps)) {
    err = "warp count overflow";
    return false;
  }
  if (warps > profile.max_warps_per_sm) {
    err = "template warps (" + std::to_string(warps) + ") exceeds max_warps_per_sm (" +
          std::to_string(profile.max_warps_per_sm) + ")";
    return false;
  }

  if (profile.partitions < 1 || profile.regs_per_sm % profile.partitions != 0) {
    err = "regs_per_sm must be divisible by partitions";
    return false;
  }
  const int64_t regs_per_partition = profile.regs_per_sm / profile.partitions;

  int64_t raw_regs_per_warp = 0;
  int64_t reg_units_per_warp = 0;
  int64_t reg_per_warp = 0;
  if (!checked_mul(regs_per_thread, profile.warp_size, raw_regs_per_warp) ||
      !checked_ceil_div(raw_regs_per_warp, profile.reg_alloc_unit, reg_units_per_warp) ||
      !checked_mul(reg_units_per_warp, profile.reg_alloc_unit, reg_per_warp)) {
    err = "register allocation overflow";
    return false;
  }
  if (reg_per_warp > regs_per_partition) {
    err = "reg_per_warp (" + std::to_string(reg_per_warp) + ") exceeds regs_per_partition (" +
          std::to_string(regs_per_partition) + ")";
    return false;
  }
  const int64_t warps_per_partition_regs = regs_per_partition / reg_per_warp;
  int64_t total_warps_regs = 0;
  if (!checked_mul(profile.partitions, warps_per_partition_regs, total_warps_regs)) {
    err = "register capacity overflow";
    return false;
  }
  if (warps > total_warps_regs) {
    err = "template warps (" + std::to_string(warps) +
          ") exceeds per-partition register warp capacity (" + std::to_string(total_warps_regs) +
          ")";
    return false;
  }

  int64_t smem_raw = 0;
  int64_t smem_units = 0;
  int64_t smem_per_cta = 0;
  if (!checked_add(total_req_smem, profile.smem_reserved_per_block, smem_raw) ||
      !checked_ceil_div(smem_raw, profile.smem_alloc_unit, smem_units) ||
      !checked_mul(smem_units, profile.smem_alloc_unit, smem_per_cta)) {
    err = "shared memory allocation overflow";
    return false;
  }
  if (smem_per_cta > profile.smem_per_sm) {
    err = "template shared memory (" + std::to_string(smem_per_cta) + ") exceeds smem_per_sm (" +
          std::to_string(profile.smem_per_sm) + ")";
    return false;
  }

  const int64_t by_blocks = profile.max_blocks_per_sm;
  const int64_t by_warps = profile.max_warps_per_sm / warps;
  const int64_t by_regs = total_warps_regs / warps;
  const int64_t by_smem = (smem_per_cta == 0)
                              ? std::numeric_limits<int64_t>::max()
                              : (profile.smem_per_sm / smem_per_cta);

  int64_t occ = by_blocks;
  const char* limit = "blocks";
  if (by_warps < occ) {
    occ = by_warps;
    limit = "warps";
  }
  if (by_regs < occ) {
    occ = by_regs;
    limit = "regs";
  }
  if (by_smem < occ) {
    occ = by_smem;
    limit = "smem";
  }
  if (occ < 1) {
    err = "unlaunchable template (occupancy 0)";
    return false;
  }

  out.occupancy = occ;
  out.limit = limit;
  out.warps_per_cta = warps;
  out.reg_per_warp = reg_per_warp;
  out.smem_per_cta = smem_per_cta;
  return true;
}

bool parse_lowered_stream(std::istream& in, LoweredPlan& out, std::string& err) {
  out = LoweredPlan{};
  LineCursor cursor{in, 0};
  std::vector<std::string> tokens;

  // 1. Header
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (tokens.size() != 1 || tokens[0] != "andante.sm120.lowered.v3") {
    err = "line " + std::to_string(cursor.line_no) + ": invalid header";
    return false;
  }

  // 2. Profile (23 fields)
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "profile", 23, err)) {
    return false;
  }
  Profile& p = out.profile;
  int64_t arb_val = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "core_mhz", 100, 5000, p.core_mhz, err) ||
      !parse_field_range(tokens, 2, cursor.line_no, "sms", 1, kMaxI32, p.sms, err) ||
      !parse_field_range(tokens, 3, cursor.line_no, "partitions", 1, kMaxI32, p.partitions, err) ||
      !parse_field_range(tokens, 4, cursor.line_no, "warp_size", 32, 32, p.warp_size, err) ||
      !parse_field_range(tokens, 5, cursor.line_no, "max_threads_per_block", 1, kMaxI32, p.max_threads_per_block, err) ||
      !parse_field_range(tokens, 6, cursor.line_no, "max_blocks_per_sm", 1, kMaxI32, p.max_blocks_per_sm, err) ||
      !parse_field_range(tokens, 7, cursor.line_no, "max_warps_per_sm", 1, kMaxI32, p.max_warps_per_sm, err) ||
      !parse_field_range(tokens, 8, cursor.line_no, "regs_per_sm", 1, kMaxI32, p.regs_per_sm, err) ||
      !parse_field_range(tokens, 9, cursor.line_no, "max_regs_per_thread", 1, kMaxI32, p.max_regs_per_thread, err) ||
      !parse_field_range(tokens, 10, cursor.line_no, "reg_alloc_unit", 1, kMaxI32, p.reg_alloc_unit, err) ||
      !parse_field_range(tokens, 11, cursor.line_no, "smem_per_sm", 0, kMaxI32, p.smem_per_sm, err) ||
      !parse_field_range(tokens, 12, cursor.line_no, "smem_per_block_optin", 0, kMaxI32, p.smem_per_block_optin, err) ||
      !parse_field_range(tokens, 13, cursor.line_no, "smem_reserved_per_block", 0, kMaxI32, p.smem_reserved_per_block, err) ||
      !parse_field_range(tokens, 14, cursor.line_no, "smem_alloc_unit", 1, kMaxI32, p.smem_alloc_unit, err) ||
      !parse_field_range(tokens, 15, cursor.line_no, "barriers_per_cta", 0, kMaxBarriersPerCta, p.barriers_per_cta, err) ||
      !parse_field_range(tokens, 16, cursor.line_no, "grid_launch_cycles", 0, kMaxI32, p.grid_launch_cycles, err) ||
      !parse_field_range(tokens, 17, cursor.line_no, "cta_launch_cycles", 0, kMaxI32, p.cta_launch_cycles, err) ||
      !parse_field_range(tokens, 18, cursor.line_no, "cta_dispatch_q16", 1, kMaxI32, p.cta_dispatch_q16, err) ||
      !parse_field_range(tokens, 19, cursor.line_no, "issue_per_partition", 1, kMaxI32, p.issue_per_partition, err) ||
      !parse_field_range(tokens, 20, cursor.line_no, "barrier_release_cycles", 0, kMaxI32, p.barrier_release_cycles, err) ||
      !parse_field_range(tokens, 21, cursor.line_no, "arbitration", 0, 1, arb_val, err) ||
      !parse_field_range(tokens, 22, cursor.line_no, "barrier_cycles_per_warp", 0, kMaxI32, p.barrier_cycles_per_warp, err) ||
      !parse_field_range(tokens, 23, cursor.line_no, "graph_launch_cycles", 0, kMaxI32, p.graph_launch_cycles, err)) {
    return false;
  }
  p.arbitration = (arb_val == 0) ? Arbitration::Oldest : Arbitration::RoundRobin;
  if (p.regs_per_sm % p.partitions != 0) {
    err = "line " + std::to_string(cursor.line_no) + ": regs_per_sm (" +
          std::to_string(p.regs_per_sm) + ") is not divisible by partitions (" +
          std::to_string(p.partitions) + ")";
    return false;
  }

  // 3. Memory (21 fields)
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "memory", 21, err)) {
    return false;
  }
  MemoryProfile& m = out.memory;
  int64_t l2_hash_val = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "l2_mhz", 100, 5000, m.l2_mhz, err) ||
      !parse_field_range(tokens, 2, cursor.line_no, "l2_partitions", 1, kMaxI32, m.l2_partitions, err) ||
      !parse_field_range(tokens, 3, cursor.line_no, "l2_sets", 1, kMaxI32, m.l2_sets, err) ||
      !parse_field_range(tokens, 4, cursor.line_no, "l2_ways", 1, 31, m.l2_ways, err) ||
      !parse_field_range(tokens, 5, cursor.line_no, "l2_mshrs", 1, 1024, m.l2_mshrs, err) ||
      !parse_field_range(tokens, 6, cursor.line_no, "l2_merge_limit", 1, kMaxI32, m.l2_merge_limit, err) ||
      !parse_field_range(tokens, 7, cursor.line_no, "l2_lookup_queue", 1, kMaxI32, m.l2_lookup_queue, err) ||
      !parse_field_range(tokens, 8, cursor.line_no, "l2_hash", 0, 1, l2_hash_val, err) ||
      !parse_field_range(tokens, 9, cursor.line_no, "dram_channels", 1, kMaxI32, m.dram_channels, err) ||
      !parse_field_range(tokens, 10, cursor.line_no, "rop_cycles", 0, kMaxI32, m.rop_cycles, err) ||
      !parse_field_range(tokens, 11, cursor.line_no, "return_cycles", 0, kMaxI32, m.return_cycles, err) ||
      !parse_field_range(tokens, 12, cursor.line_no, "dram_latency_q16", 0, kMaxI32, m.dram_latency_q16, err) ||
      !parse_field_range(tokens, 13, cursor.line_no, "dram_service_q16", 0, kMaxI32, m.dram_service_q16, err) ||
      !parse_field_range(tokens, 14, cursor.line_no, "sm_sector_q16", 1, kMaxI32, m.sm_sector_q16, err) ||
      !parse_field_range(tokens, 15, cursor.line_no, "sm_line_q16", 0, kMaxI32, m.sm_line_q16, err) ||
      !parse_field_range(tokens, 16, cursor.line_no, "sm_queue_sectors", 32, kMaxI32, m.sm_queue_sectors, err) ||
      !parse_field_range(tokens, 17, cursor.line_no, "l2_writeback_entries", 4, kMaxI32, m.l2_writeback_entries, err) ||
      !parse_field_range(tokens, 18, cursor.line_no, "dram_banks", 1, kMaxI32, m.dram_banks, err) ||
      !parse_field_range(tokens, 19, cursor.line_no, "dram_row_bytes", 128, kMaxI32, m.dram_row_bytes, err) ||
      !parse_field_range(tokens, 20, cursor.line_no, "dram_row_miss_q16", 0, kMaxI32, m.dram_row_miss_q16, err) ||
      !parse_field_range(tokens, 21, cursor.line_no, "dram_row_window", 0, 1024, m.dram_row_window, err)) {
    return false;
  }
  m.l2_hash = (l2_hash_val == 0) ? memory::L2Hash::Linear : memory::L2Hash::Xor7;
  memory::L2Config l2_cfg;
  l2_cfg.core_mhz = static_cast<uint64_t>(p.core_mhz);
  l2_cfg.l2_mhz = static_cast<uint64_t>(m.l2_mhz);
  l2_cfg.partitions = static_cast<uint64_t>(m.l2_partitions);
  l2_cfg.sets = static_cast<uint64_t>(m.l2_sets);
  l2_cfg.ways = static_cast<uint64_t>(m.l2_ways);
  l2_cfg.mshrs = static_cast<uint64_t>(m.l2_mshrs);
  l2_cfg.merge_limit = static_cast<uint64_t>(m.l2_merge_limit);
  l2_cfg.lookup_queue = static_cast<uint64_t>(m.l2_lookup_queue);
  l2_cfg.hash = m.l2_hash;
  l2_cfg.dram_channels = static_cast<uint64_t>(m.dram_channels);
  l2_cfg.rop_cycles = static_cast<uint64_t>(m.rop_cycles);
  l2_cfg.dram_latency_q16 = static_cast<uint64_t>(m.dram_latency_q16);
  l2_cfg.dram_service_q16 = static_cast<uint64_t>(m.dram_service_q16);
  l2_cfg.writeback_entries = static_cast<uint64_t>(m.l2_writeback_entries);
  l2_cfg.dram_banks = static_cast<uint64_t>(m.dram_banks);
  l2_cfg.dram_row_bytes = static_cast<uint64_t>(m.dram_row_bytes);
  l2_cfg.dram_row_miss_q16 = static_cast<uint64_t>(m.dram_row_miss_q16);
  l2_cfg.dram_row_window = static_cast<uint64_t>(m.dram_row_window);
  std::string l2_err;
  if (!memory::L2Cache::validate_config(l2_cfg, l2_err)) {
    err = "line " + std::to_string(cursor.line_no) + ": " + l2_err;
    return false;
  }

  // 3b. Interval (1 field: graph_launch 0|1)
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "interval", 1, err)) {
    return false;
  }
  int64_t graph_launch_val = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "graph_launch", 0, 1, graph_launch_val, err)) {
    return false;
  }
  out.graph_launch = (graph_launch_val != 0);

  // 4. Units
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "units", 1, err)) {
    return false;
  }
  int64_t num_units = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "U", 0, kMaxI32, num_units, err)) {
    return false;
  }
  out.units.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_units), kReserveCap));
  for (int64_t u = 0; u < num_units; ++u) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "unit", 4, err)) {
      return false;
    }
    int64_t scope_val = 0;
    UnitSpec unit;
    if (!parse_field_range(tokens, 1, cursor.line_no, "scope", 0, 1, scope_val, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "count", 1, kMaxI32, unit.count, err) ||
        !parse_field_range(tokens, 3, cursor.line_no, "interval", 1, kMaxI32, unit.interval, err) ||
        !parse_field_range(tokens, 4, cursor.line_no, "latency", unit.interval, kMaxI32, unit.latency, err)) {
      return false;
    }
    unit.scope = (scope_val == 0) ? UnitScope::Partition : UnitScope::Sm;
    out.units.push_back(unit);
  }

  // 5. Buffers
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "buffers", 1, err)) {
    return false;
  }
  int64_t num_buffers = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "B", 0, kMaxI32, num_buffers, err)) {
    return false;
  }
  out.buffers.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_buffers), kReserveCap));
  for (int64_t b = 0; b < num_buffers; ++b) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "buffer", 2, err)) {
      return false;
    }
    BufferSpec buf;
    if (!parse_field_range(tokens, 1, cursor.line_no, "base", 0, kMax2Pow47, buf.base, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "bytes", 1, kMax2Pow47, buf.bytes, err)) {
      return false;
    }
    if (buf.base % 256 != 0) {
      err = "line " + std::to_string(cursor.line_no) + ": buffer base (" +
            std::to_string(buf.base) + ") is not 256-byte aligned";
      return false;
    }
    if (buf.base + buf.bytes > kMax2Pow47) {
      err = "line " + std::to_string(cursor.line_no) + ": buffer base + bytes exceeds 2^47";
      return false;
    }
    out.buffers.push_back(buf);
  }
  if (out.buffers.size() > 1) {
    std::vector<std::pair<int64_t, int64_t>> intervals;
    intervals.reserve(out.buffers.size());
    for (const BufferSpec& b : out.buffers) {
      intervals.emplace_back(b.base, b.base + b.bytes);
    }
    std::sort(intervals.begin(), intervals.end());
    for (std::size_t i = 0; i + 1 < intervals.size(); ++i) {
      if (intervals[i].second > intervals[i + 1].first) {
        err = "overlapping buffers in buffer table";
        return false;
      }
    }
  }

  // 6. Templates
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "templates", 1, err)) {
    return false;
  }
  int64_t num_templates = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "T", 1, kMaxI32, num_templates, err)) {
    return false;
  }
  out.templates.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_templates), kReserveCap));
  std::vector<MemAffineCheck> mem_checks;

  for (int64_t t = 0; t < num_templates; ++t) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "template", 6, err)) {
      return false;
    }
    TemplateSpec tmpl;
    int64_t num_roles = 0;
    int64_t num_ops = 0;
    if (!parse_field_range(tokens, 1, cursor.line_no, "threads", 1, p.max_threads_per_block, tmpl.threads, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "regs_per_thread", 1, p.max_regs_per_thread, tmpl.regs_per_thread, err) ||
        !parse_field_range(tokens, 3, cursor.line_no, "static_smem", 0, kMaxI32, tmpl.static_smem, err) ||
        !parse_field_range(tokens, 4, cursor.line_no, "dynamic_smem", 0, kMaxI32, tmpl.dynamic_smem, err) ||
        !parse_field_range(tokens, 5, cursor.line_no, "roles", 1, kMaxI32, num_roles, err) ||
        !parse_field_range(tokens, 6, cursor.line_no, "ops", 0, kMaxI32, num_ops, err)) {
      return false;
    }
    std::string occ_err;
    if (!compute_occupancy(p,
                           tmpl.threads,
                           tmpl.regs_per_thread,
                           tmpl.static_smem,
                           tmpl.dynamic_smem,
                           tmpl.occupancy,
                           occ_err)) {
      err = "template " + std::to_string(t) + ": " + occ_err;
      return false;
    }

    tmpl.roles.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_roles), kReserveCap));
    int64_t warp_sum = 0;
    int64_t expected_first_op = 0;
    std::vector<std::pair<int64_t, int64_t>> role_warp_ranges;
    role_warp_ranges.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_roles), kReserveCap));

    for (int64_t r = 0; r < num_roles; ++r) {
      if (!cursor.next(tokens, err)) {
        return false;
      }
      if (!expect_tag_and_count(tokens, cursor.line_no, "role", 3, err)) {
        return false;
      }
      RoleSpec role;
      if (!parse_field_range(tokens, 1, cursor.line_no, "warps", 1, tmpl.occupancy.warps_per_cta, role.warps, err) ||
          !parse_field_range(tokens, 2, cursor.line_no, "first_op", 0, num_ops, role.first_op, err) ||
          !parse_field_range(tokens, 3, cursor.line_no, "op_count", 0, num_ops - role.first_op, role.op_count, err)) {
        return false;
      }
      if (role.first_op != expected_first_op) {
        err = "template " + std::to_string(t) + " role " + std::to_string(r) + ": first_op (" +
              std::to_string(role.first_op) + ") must equal " + std::to_string(expected_first_op);
        return false;
      }
      expected_first_op += role.op_count;
      const int64_t w_start = warp_sum;
      if (!checked_add(warp_sum, role.warps, warp_sum) || warp_sum > tmpl.occupancy.warps_per_cta) {
        err = "template " + std::to_string(t) + ": role warps sum exceeds ceil(threads / warp_size)";
        return false;
      }
      role_warp_ranges.emplace_back(w_start, warp_sum - 1);
      tmpl.roles.push_back(role);
    }
    if (warp_sum != tmpl.occupancy.warps_per_cta) {
      err = "template " + std::to_string(t) + ": role warps sum (" +
            std::to_string(warp_sum) + ") != cta warps (" +
            std::to_string(tmpl.occupancy.warps_per_cta) + ")";
      return false;
    }
    if (expected_first_op != num_ops) {
      err = "template " + std::to_string(t) + ": role op counts sum to " +
            std::to_string(expected_first_op) + ", expected " + std::to_string(num_ops);
      return false;
    }

    tmpl.ops.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_ops), kReserveCap));
    std::vector<int64_t> barrier_warps(static_cast<std::size_t>(p.barriers_per_cta), -1);
    for (int64_t i = 0; i < num_ops; ++i) {
      if (!cursor.next(tokens, err)) {
        return false;
      }
      if (tokens.empty() || tokens[0] != "op") {
        const std::string got = tokens.empty() ? "<empty>" : tokens[0];
        err = "line " + std::to_string(cursor.line_no) + ": expected tag 'op', got '" + got + "'";
        return false;
      }
      if (tokens.size() < 7) {
        err = "line " + std::to_string(cursor.line_no) + ": 'op' expected at least 6 fields";
        return false;
      }
      int64_t kind_val = 0;
      OpSpec op;
      int64_t deps_k = 0;
      if (!parse_field_range(tokens, 1, cursor.line_no, "kind", 0, 5, kind_val, err) ||
          !parse_field_range(tokens, 2, cursor.line_no, "a", 0, kMaxI32, op.a, err) ||
          !parse_field_range(tokens, 3, cursor.line_no, "b", 0, kMaxI32, op.b, err) ||
          !parse_field_range(tokens, 4, cursor.line_no, "c", -1, kMaxI32, op.c, err) ||
          !parse_field_range(tokens, 5, cursor.line_no, "d", 0, kMaxI32, op.d, err) ||
          !parse_field_range(tokens, 6, cursor.line_no, "deps", 0, kMaxI32, deps_k, err)) {
        return false;
      }
      if (static_cast<uint64_t>(deps_k) != tokens.size() - 7) {
        err = "line " + std::to_string(cursor.line_no) + ": 'op' expected " +
              std::to_string(6 + deps_k) + " fields, got " + std::to_string(tokens.size() - 1);
        return false;
      }
      op.kind = static_cast<OpKind>(kind_val);
      switch (op.kind) {
        case OpKind::Issue:
          if (op.a < 0 || op.a >= num_units) {
            err = "line " + std::to_string(cursor.line_no) + ": unit index out of range";
            return false;
          }
          if (op.b < 1) {
            err = "line " + std::to_string(cursor.line_no) + ": issue n must be >= 1";
            return false;
          }
          if (op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": issue field d must be 0";
            return false;
          }
          break;
        case OpKind::Wait:
          if (op.a != 0 || op.b != 0 || op.c != -1 || op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": wait fixed fields must be 0 0 -1 0";
            return false;
          }
          if (deps_k < 1) {
            err = "line " + std::to_string(cursor.line_no) + ": wait deps must be non-empty";
            return false;
          }
          break;
        case OpKind::Barrier: {
          if (op.a < 0 || op.a >= p.barriers_per_cta) {
            err = "line " + std::to_string(cursor.line_no) + ": barrier id out of range";
            return false;
          }
          if (op.b < 1 || op.b > tmpl.occupancy.warps_per_cta) {
            err = "line " + std::to_string(cursor.line_no) + ": barrier warps " +
                  std::to_string(op.b) + " outside [1, " +
                  std::to_string(tmpl.occupancy.warps_per_cta) + "]";
            return false;
          }
          if (op.c != -1 || op.d != 0 || deps_k != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": barrier trailing fields must be -1 0 0";
            return false;
          }
          const std::size_t bid = static_cast<std::size_t>(op.a);
          if (barrier_warps[bid] == -1) {
            barrier_warps[bid] = op.b;
          } else if (barrier_warps[bid] != op.b) {
            err = "template " + std::to_string(t) + ": inconsistent warps count for barrier " +
                  std::to_string(op.a);
            return false;
          }
          break;
        }
        case OpKind::Loop:
          if (op.a < 1) {
            err = "line " + std::to_string(cursor.line_no) + ": loop count must be >= 1";
            return false;
          }
          if (op.c != -1 || op.d != 0 || deps_k != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": loop trailing fields must be -1 0 0";
            return false;
          }
          break;
        case OpKind::Load:
        case OpKind::Store:
          if (op.a < 0 || op.a >= num_units) {
            err = "line " + std::to_string(cursor.line_no) + ": unit index out of range";
            return false;
          }
          if (op.b < 0 || op.b >= num_buffers) {
            err = "line " + std::to_string(cursor.line_no) + ": buffer index out of range";
            return false;
          }
          if (op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": mem op field d must be 0";
            return false;
          }
          break;
      }

      op.deps.reserve(static_cast<std::size_t>(deps_k));
      std::unordered_set<int32_t> seen_deps;
      for (int64_t k = 0; k < deps_k; ++k) {
        int64_t dep = 0;
        if (!parse_field_range(tokens,
                               static_cast<std::size_t>(7 + k),
                               cursor.line_no,
                               "dep",
                               0,
                               kMaxI32,
                               dep,
                               err)) {
          return false;
        }
        const int32_t dep_i32 = static_cast<int32_t>(dep);
        if (!seen_deps.insert(dep_i32).second) {
          err = "line " + std::to_string(cursor.line_no) + ": duplicate dependency token slot " +
                std::to_string(dep);
          return false;
        }
        op.deps.push_back(dep_i32);
      }

      if (op.kind == OpKind::Load || op.kind == OpKind::Store) {
        if (!cursor.next(tokens, err)) {
          return false;
        }
        if (tokens.empty() || tokens[0] != "mem") {
          const std::string got = tokens.empty() ? "<empty>" : tokens[0];
          err = "line " + std::to_string(cursor.line_no) + ": expected tag 'mem', got '" + got +
                "'";
          return false;
        }
        if (tokens.size() < 8) {
          err = "line " + std::to_string(cursor.line_no) + ": 'mem' expected at least 7 fields";
          return false;
        }
        int64_t depth = 0;
        if (!parse_field_range(tokens, 1, cursor.line_no, "bytes", 1, 16, op.mem.bytes, err) ||
            !parse_field_range(tokens, 2, cursor.line_no, "lanes", 1, 32, op.mem.lanes, err) ||
            !parse_field_range(tokens, 3, cursor.line_no, "offset", -kMax2Pow47, kMax2Pow47, op.mem.offset, err) ||
            !parse_field_range(tokens, 4, cursor.line_no, "cta", -kMax2Pow47, kMax2Pow47, op.mem.cta, err) ||
            !parse_field_range(tokens, 5, cursor.line_no, "warp", -kMax2Pow47, kMax2Pow47, op.mem.warp, err) ||
            !parse_field_range(tokens, 6, cursor.line_no, "lane", -kMax2Pow47, kMax2Pow47, op.mem.lane, err) ||
            !parse_field_range(tokens, 7, cursor.line_no, "depth", 0, kMaxI32, depth, err)) {
          return false;
        }
        if (op.mem.bytes != 1 && op.mem.bytes != 2 && op.mem.bytes != 4 &&
            op.mem.bytes != 8 && op.mem.bytes != 16) {
          err = "line " + std::to_string(cursor.line_no) + ": mem bytes must be in {1,2,4,8,16}";
          return false;
        }
        if (static_cast<uint64_t>(depth) != tokens.size() - 8) {
          err = "line " + std::to_string(cursor.line_no) + ": 'mem' expected " +
                std::to_string(7 + depth) + " fields, got " + std::to_string(tokens.size() - 1);
          return false;
        }
        if (op.mem.offset % op.mem.bytes != 0 || op.mem.cta % op.mem.bytes != 0 ||
            op.mem.warp % op.mem.bytes != 0 || op.mem.lane % op.mem.bytes != 0) {
          err = "line " + std::to_string(cursor.line_no) +
                ": mem offset and coefficients must be multiples of bytes (" +
                std::to_string(op.mem.bytes) + ")";
          return false;
        }
        op.mem.loop_coeffs.reserve(static_cast<std::size_t>(depth));
        for (int64_t d = 0; d < depth; ++d) {
          int64_t coeff = 0;
          if (!parse_field_range(tokens,
                                 static_cast<std::size_t>(8 + d),
                                 cursor.line_no,
                                 "loop_coeff",
                                 -kMax2Pow47,
                                 kMax2Pow47,
                                 coeff,
                                 err)) {
            return false;
          }
          if (coeff % op.mem.bytes != 0) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": mem loop coefficient must be a multiple of bytes (" +
                  std::to_string(op.mem.bytes) + ")";
            return false;
          }
          op.mem.loop_coeffs.push_back(coeff);
        }
      }

      tmpl.ops.push_back(std::move(op));
    }

    // Per-role token scoping, single-definition check, slot remapping, loop range & mem depth check.
    for (std::size_t r = 0; r < tmpl.roles.size(); ++r) {
      RoleSpec& role = tmpl.roles[r];
      const std::size_t r_start = static_cast<std::size_t>(role.first_op);
      const std::size_t r_end = r_start + static_cast<std::size_t>(role.op_count);
      std::unordered_set<int32_t> visible_raw;
      std::unordered_map<int32_t, int32_t> slot_remap;
      std::vector<int64_t> loop_counts;
      std::vector<int32_t> top_slots;
      if (!validate_and_remap_role_ops(tmpl.ops,
                                       static_cast<std::size_t>(t),
                                       r,
                                       r_start,
                                       r_end,
                                       r_start,
                                       role_warp_ranges[r].first,
                                       role_warp_ranges[r].second,
                                       visible_raw,
                                       slot_remap,
                                       loop_counts,
                                       top_slots,
                                       mem_checks,
                                       err)) {
        err = "template " + std::to_string(t) + " role " + std::to_string(r) + ": " + err;
        return false;
      }
      role.token_slots = static_cast<int32_t>(slot_remap.size());
    }

    out.templates.push_back(std::move(tmpl));
  }

  // 7. Grids
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "grids", 1, err)) {
    return false;
  }
  int64_t num_grids = 0;
  if (!parse_field_range(tokens, 1, cursor.line_no, "G", 1, kMaxI32, num_grids, err)) {
    return false;
  }
  out.grids.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_grids), kReserveCap));
  std::vector<int64_t> max_ctas_per_tmpl(out.templates.size(), 0);

  for (int64_t g = 0; g < num_grids; ++g) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (tokens.empty() || tokens[0] != "grid") {
      const std::string got = tokens.empty() ? "<empty>" : tokens[0];
      err = "line " + std::to_string(cursor.line_no) + ": expected tag 'grid', got '" + got + "'";
      return false;
    }
    if (tokens.size() < 5) {
      err = "line " + std::to_string(cursor.line_no) + ": 'grid' expected at least 4 fields";
      return false;
    }
    GridSpec grid;
    int64_t tmpl_idx = 0;
    int64_t after_k = 0;
    if (!parse_field_range(tokens, 1, cursor.line_no, "stream", 0, kMaxI32, grid.stream, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "template", 0, num_templates - 1, tmpl_idx, err) ||
        !parse_field_range(tokens, 3, cursor.line_no, "ctas", 1, kMaxI32, grid.ctas, err) ||
        !parse_field_range(tokens, 4, cursor.line_no, "after", 0, kMaxI32, after_k, err)) {
      return false;
    }
    if (static_cast<uint64_t>(after_k) != tokens.size() - 5) {
      err = "line " + std::to_string(cursor.line_no) + ": 'grid' expected " +
            std::to_string(4 + after_k) + " fields, got " + std::to_string(tokens.size() - 1);
      return false;
    }
    grid.template_idx = static_cast<int32_t>(tmpl_idx);
    if (grid.ctas > max_ctas_per_tmpl[static_cast<std::size_t>(tmpl_idx)]) {
      max_ctas_per_tmpl[static_cast<std::size_t>(tmpl_idx)] = grid.ctas;
    }
    grid.after.reserve(static_cast<std::size_t>(after_k));
    std::unordered_set<int32_t> seen_after;
    for (int64_t k = 0; k < after_k; ++k) {
      int64_t pred = 0;
      if (!parse_field_range(tokens,
                             static_cast<std::size_t>(5 + k),
                             cursor.line_no,
                             "after_grid",
                             0,
                             g - 1,
                             pred,
                             err)) {
        return false;
      }
      const int32_t pred_i32 = static_cast<int32_t>(pred);
      if (!seen_after.insert(pred_i32).second) {
        err = "line " + std::to_string(cursor.line_no) + ": duplicate after grid index " +
              std::to_string(pred);
        return false;
      }
      grid.after.push_back(pred_i32);
    }
    out.grids.push_back(std::move(grid));
  }

  // 8. End
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "end", 0, err)) {
    return false;
  }
  if (!cursor.expect_eof(err)) {
    return false;
  }

  // 9. Post-grid checks: unused templates and memory affine bounds.
  for (std::size_t t = 0; t < out.templates.size(); ++t) {
    if (max_ctas_per_tmpl[t] == 0) {
      err = "template " + std::to_string(t) + " is not used by any grid";
      return false;
    }
  }
  for (const MemAffineCheck& chk : mem_checks) {
    if (!check_affine_bounds(out, chk, max_ctas_per_tmpl[chk.tmpl_idx], err)) {
      return false;
    }
  }
  return true;
}

bool parse_lowered_file(const std::string& path, LoweredPlan& out, std::string& err) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    err = "cannot open lowered file '" + path + "'";
    return false;
  }
  return parse_lowered_stream(ifs, out, err);
}

}  // namespace andante::sm120
