#include "lowered.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace andante::sm120 {
namespace {

constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
constexpr int64_t kMax2Pow47 = (int64_t{1} << 47);
constexpr int64_t kSafeI64AbsLimit = (int64_t{1} << 60);
constexpr int64_t kMaxBarriersPerCta = 1024;
constexpr int64_t kMaxPanelSlots = 1024;
constexpr int64_t kMaxSlotMod = 1024;
constexpr int64_t kMaxL1Sets = 1024;
constexpr int64_t kMaxL1Ways = 32;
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
    const uint64_t ua =
        (a < 0) ? (~static_cast<uint64_t>(a) + uint64_t{1}) : static_cast<uint64_t>(a);
    const uint64_t ub =
        (b < 0) ? (~static_cast<uint64_t>(b) + uint64_t{1}) : static_cast<uint64_t>(b);
    const uint64_t a0 = ua & uint64_t{0xffffffff};
    const uint64_t a1 = ua >> 32;
    const uint64_t b0 = ub & uint64_t{0xffffffff};
    const uint64_t b1 = ub >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid =
        (p00 >> 32) + (p01 & uint64_t{0xffffffff}) + (p10 & uint64_t{0xffffffff});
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

bool is_lower_sha256_hex(const std::string& s) {
  if (s.size() != std::size_t{64}) {
    return false;
  }
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char ch = s[i];
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
      return false;
    }
  }
  return true;
}

bool split_valid_relpath(const std::string& relpath,
                         int64_t line_no,
                         std::vector<std::string>& segments,
                         std::string& err) {
  segments.clear();
  if (relpath.empty()) {
    err = "line " + std::to_string(line_no) + ": empty array relpath";
    return false;
  }
  if (relpath.front() == '/') {
    err = "line " + std::to_string(line_no) + ": array relpath must not start with '/'";
    return false;
  }
  for (std::size_t i = 0; i < relpath.size(); ++i) {
    const unsigned char uc = static_cast<unsigned char>(relpath[i]);
    if (uc < 0x21 || uc > 0x7e || relpath[i] == '\\') {
      err = "line " + std::to_string(line_no) + ": invalid character in array relpath '" +
            relpath + "'";
      return false;
    }
  }
  std::size_t start = 0;
  while (true) {
    const std::size_t slash = relpath.find('/', start);
    const std::string seg =
        (slash == std::string::npos) ? relpath.substr(start) : relpath.substr(start, slash - start);
    if (seg.empty() || seg == "." || seg == "..") {
      err = "line " + std::to_string(line_no) + ": invalid path segment in array relpath '" +
            relpath + "'";
      return false;
    }
    segments.push_back(seg);
    if (slash == std::string::npos) {
      break;
    }
    start = slash + 1;
  }
  return true;
}

bool load_binary_array(const std::string& arrays_dir,
                       int64_t line_no,
                       ArraySpec& arr,
                       std::string& err) {
  std::vector<std::string> segments;
  if (!split_valid_relpath(arr.relpath, line_no, segments, err)) {
    return false;
  }
  if (arrays_dir.empty()) {
    err = "line " + std::to_string(line_no) + ": empty arrays directory";
    return false;
  }

  std::filesystem::path cur(arrays_dir);
  for (std::size_t si = 0; si < segments.size(); ++si) {
    cur /= segments[si];
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::symlink_status(cur, ec);
    if (ec || !std::filesystem::exists(st)) {
      err = "line " + std::to_string(line_no) + ": array file '" + arr.relpath +
            "' not found under '" + arrays_dir + "'";
      return false;
    }
    if (std::filesystem::is_symlink(st)) {
      err = "line " + std::to_string(line_no) + ": array relpath '" + arr.relpath +
            "' contains symlink";
      return false;
    }
    if (si + 1 < segments.size()) {
      if (!std::filesystem::is_directory(st)) {
        err = "line " + std::to_string(line_no) + ": non-directory segment in array relpath '" +
              arr.relpath + "'";
        return false;
      }
    } else {
      if (!std::filesystem::is_regular_file(st)) {
        err = "line " + std::to_string(line_no) + ": array relpath '" + arr.relpath +
              "' is not a regular file";
        return false;
      }
    }
  }

  const uint64_t itemsize = (arr.dtype == ArrayDtype::Int32) ? uint64_t{4} : uint64_t{8};
  const uint64_t expected_bytes = static_cast<uint64_t>(arr.numel) * itemsize;

  std::error_code size_ec;
  const std::uintmax_t disk_size = std::filesystem::file_size(cur, size_ec);
  if (size_ec || disk_size != static_cast<std::uintmax_t>(expected_bytes)) {
    err = "line " + std::to_string(line_no) + ": array file '" + arr.relpath +
          "' size mismatch (expected " + std::to_string(expected_bytes) + " bytes)";
    return false;
  }

  std::ifstream ifs(cur, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    err = "line " + std::to_string(line_no) + ": cannot open array file '" + arr.relpath + "'";
    return false;
  }

  Sha256 hasher;
  if (arr.dtype == ArrayDtype::Int32) {
    arr.i32.reserve(static_cast<std::size_t>(arr.numel));
  } else {
    arr.i64.reserve(static_cast<std::size_t>(arr.numel));
  }

  constexpr std::size_t kChunkBytes = std::size_t{65536};
  std::vector<uint8_t> buf(kChunkBytes);
  std::array<uint8_t, 8> elem_buf{};
  std::size_t elem_fill = 0;
  uint64_t total_read = 0;
  constexpr uint64_t kU64I64Max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
  bool first_elem = true;

  auto record_val = [&](int64_t v) {
    if (first_elem) {
      arr.min_val = v;
      arr.max_val = v;
      first_elem = false;
    } else {
      if (v < arr.min_val) {
        arr.min_val = v;
      }
      if (v > arr.max_val) {
        arr.max_val = v;
      }
    }
  };

  while (ifs) {
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got_ss = ifs.gcount();
    if (got_ss <= 0) {
      break;
    }
    const std::size_t got = static_cast<std::size_t>(got_ss);
    if (static_cast<uint64_t>(got) > expected_bytes - total_read) {
      err = "line " + std::to_string(line_no) + ": array file '" + arr.relpath +
            "' exceeds expected byte size";
      return false;
    }
    total_read += static_cast<uint64_t>(got);
    hasher.update(buf.data(), got);

    for (std::size_t i = 0; i < got; ++i) {
      elem_buf[elem_fill++] = buf[i];
      if (elem_fill == static_cast<std::size_t>(itemsize)) {
        if (arr.dtype == ArrayDtype::Int32) {
          const uint32_t u = static_cast<uint32_t>(elem_buf[0]) |
                             (static_cast<uint32_t>(elem_buf[1]) << 8) |
                             (static_cast<uint32_t>(elem_buf[2]) << 16) |
                             (static_cast<uint32_t>(elem_buf[3]) << 24);
          const int32_t v =
              (u <= uint32_t{0x7fffffffu})
                  ? static_cast<int32_t>(u)
                  : (-1 - static_cast<int32_t>(uint32_t{0xffffffffu} - u));
          arr.i32.push_back(v);
          record_val(static_cast<int64_t>(v));
        } else {
          const uint64_t u = static_cast<uint64_t>(elem_buf[0]) |
                             (static_cast<uint64_t>(elem_buf[1]) << 8) |
                             (static_cast<uint64_t>(elem_buf[2]) << 16) |
                             (static_cast<uint64_t>(elem_buf[3]) << 24) |
                             (static_cast<uint64_t>(elem_buf[4]) << 32) |
                             (static_cast<uint64_t>(elem_buf[5]) << 40) |
                             (static_cast<uint64_t>(elem_buf[6]) << 48) |
                             (static_cast<uint64_t>(elem_buf[7]) << 56);
          const int64_t v =
              (u <= kU64I64Max)
                  ? static_cast<int64_t>(u)
                  : (-1 - static_cast<int64_t>(kU64Max - u));
          arr.i64.push_back(v);
          record_val(v);
        }
        elem_fill = 0;
      }
    }
  }

  if (ifs.bad() || total_read != expected_bytes || elem_fill != 0) {
    err = "line " + std::to_string(line_no) + ": read error or truncated array file '" +
          arr.relpath + "'";
    return false;
  }

  const std::string actual_hex = hasher.final_hex();
  if (actual_hex != arr.sha256) {
    err = "line " + std::to_string(line_no) + ": sha256 mismatch for array file '" +
          arr.relpath + "'";
    return false;
  }
  return true;
}

bool parse_index_fields(const std::vector<std::string>& tokens,
                        std::size_t start_idx,
                        int64_t line_no,
                        const char* rec_name,
                        int64_t num_arrays,
                        IndexSpec& out,
                        std::string& err) {
  if (tokens.size() < start_idx + 7) {
    err = "line " + std::to_string(line_no) + ": '" + rec_name + "' truncated";
    return false;
  }
  int64_t depth = 0;
  if (!parse_field_range(tokens, start_idx + 0, line_no, "array", 0, num_arrays - 1, out.array, err) ||
      !parse_field_range(tokens, start_idx + 1, line_no, "offset", -kMax2Pow47, kMax2Pow47, out.offset, err) ||
      !parse_field_range(tokens, start_idx + 2, line_no, "cta", -kMax2Pow47, kMax2Pow47, out.cta, err) ||
      !parse_field_range(tokens, start_idx + 3, line_no, "cta_div", 1, kMaxI32, out.cta_div, err) ||
      !parse_field_range(tokens, start_idx + 4, line_no, "warp", -kMax2Pow47, kMax2Pow47, out.warp, err) ||
      !parse_field_range(tokens, start_idx + 5, line_no, "lane", -kMax2Pow47, kMax2Pow47, out.lane, err) ||
      !parse_field_range(tokens, start_idx + 6, line_no, "depth", 0, kMaxI32, depth, err)) {
    return false;
  }
  const std::size_t expected_total = start_idx + 7 + static_cast<std::size_t>(depth);
  if (tokens.size() != expected_total) {
    err = "line " + std::to_string(line_no) + ": '" + rec_name + "' expected " +
          std::to_string(expected_total - 1) + " fields, got " +
          std::to_string(tokens.size() - 1);
    return false;
  }
  out.loop_coeffs.clear();
  out.loop_coeffs.reserve(static_cast<std::size_t>(depth));
  const uint64_t udiv = static_cast<uint64_t>(out.cta_div);
  out.cta_div_is_pow2 = (udiv & (udiv - uint64_t{1})) == uint64_t{0};
  out.cta_div_shift = 0;
  if (out.cta_div_is_pow2) {
    uint64_t tmp = udiv;
    while ((tmp & uint64_t{1}) == uint64_t{0}) {
      tmp >>= 1;
      ++out.cta_div_shift;
    }
  }
  out.safe_i64 = false;
  for (int64_t k = 0; k < depth; ++k) {
    int64_t coeff = 0;
    if (!parse_field_range(tokens,
                           start_idx + 7 + static_cast<std::size_t>(k),
                           line_no,
                           "loop_coeff",
                           -kMax2Pow47,
                           kMax2Pow47,
                           coeff,
                           err)) {
      return false;
    }
    out.loop_coeffs.push_back(coeff);
  }
  return true;
}

bool parse_idx_record(LineCursor& cursor,
                      std::vector<std::string>& tokens,
                      int64_t num_arrays,
                      IndexSpec& out,
                      std::string& err) {
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (tokens.empty() || tokens[0] != "idx") {
    const std::string got = tokens.empty() ? "<empty>" : tokens[0];
    err = "line " + std::to_string(cursor.line_no) + ": expected tag 'idx', got '" + got + "'";
    return false;
  }
  return parse_index_fields(tokens, 1, cursor.line_no, "idx", num_arrays, out, err);
}

bool parse_slot_record(LineCursor& cursor,
                       std::vector<std::string>& tokens,
                       SlotSpec& out,
                       std::string& err) {
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (!expect_tag_and_count(tokens, cursor.line_no, "slot", 5, err)) {
    return false;
  }
  if (!parse_field_range(tokens, 1, cursor.line_no, "base", -kMaxI32, kMaxI32, out.base, err) ||
      !parse_field_range(tokens, 2, cursor.line_no, "warp", -kMaxI32, kMaxI32, out.warp, err) ||
      !parse_field_range(tokens, 3, cursor.line_no, "loop", -1, kMaxI32, out.loop, err)) {
    return false;
  }
  if (out.loop == -1) {
    if (!parse_field_range(tokens, 4, cursor.line_no, "offset", 0, 0, out.offset, err) ||
        !parse_field_range(tokens, 5, cursor.line_no, "mod", 1, 1, out.mod, err)) {
      return false;
    }
  } else {
    if (!parse_field_range(tokens, 4, cursor.line_no, "offset", 0, kMaxI32, out.offset, err) ||
        !parse_field_range(tokens, 5, cursor.line_no, "mod", 1, kMaxSlotMod, out.mod, err)) {
      return false;
    }
  }
  return true;
}

struct EnclosingLoopInfo {
  bool is_dynamic = false;
  int64_t static_count = 0;
  int64_t dyn_array_idx = -1;
};

struct IndexBoundsCheck {
  std::size_t tmpl_idx = 0;
  std::size_t role_idx = 0;
  std::size_t op_idx = 0;
  int64_t w_min = 0;
  int64_t w_max = 0;
  std::vector<EnclosingLoopInfo> loop_stack;
  IndexSpec idx;
};

struct MemBoundsCheck {
  std::size_t tmpl_idx = 0;
  std::size_t role_idx = 0;
  std::size_t op_idx = 0;
  int64_t w_min = 0;
  int64_t w_max = 0;
  std::vector<EnclosingLoopInfo> loop_stack;
};

struct SmemBoundsCheck {
  std::size_t tmpl_idx = 0;
  std::size_t role_idx = 0;
  std::size_t op_idx = 0;
  int64_t w_min = 0;
  int64_t w_max = 0;
  std::vector<EnclosingLoopInfo> loop_stack;
};

bool check_slot_spec(const SlotSpec& slot,
                     int64_t panel_slots,
                     std::size_t tmpl_idx,
                     std::size_t role_idx,
                     std::size_t op_idx,
                     std::size_t loop_depth,
                     int64_t w_min,
                     int64_t w_max,
                     std::string& err) {
  if (panel_slots < 1) {
    err = "template " + std::to_string(tmpl_idx) + " role " + std::to_string(role_idx) +
          " op " + std::to_string(op_idx) + ": panel operation requires panel_slots >= 1";
    return false;
  }
  if (slot.loop >= 0 && static_cast<uint64_t>(slot.loop) >= static_cast<uint64_t>(loop_depth)) {
    err = "template " + std::to_string(tmpl_idx) + " role " + std::to_string(role_idx) +
          " op " + std::to_string(op_idx) + ": slot loop index (" + std::to_string(slot.loop) +
          ") >= enclosing loop depth (" + std::to_string(loop_depth) + ")";
    return false;
  }
  const Int128 base128 = Int128::from_i64(slot.base);
  const Int128 t0 = Int128::mul_i64(slot.warp, w_min);
  const Int128 t1 = Int128::mul_i64(slot.warp, w_max);
  const Int128 w_lo = Int128::lt(t0, t1) ? t0 : t1;
  const Int128 w_hi = Int128::gt(t0, t1) ? t0 : t1;
  const Int128 s_min = Int128::add(base128, w_lo);
  Int128 s_max = Int128::add(base128, w_hi);
  if (slot.loop >= 0) {
    s_max = Int128::add(s_max, Int128::from_i64(slot.mod - 1));
  }
  if (Int128::lt(s_min, Int128::from_i64(0)) ||
      !Int128::lt(s_max, Int128::from_i64(panel_slots))) {
    err = "template " + std::to_string(tmpl_idx) + " role " + std::to_string(role_idx) +
          " op " + std::to_string(op_idx) + ": panel slot out of [0, " +
          std::to_string(panel_slots) + ")";
    return false;
  }
  return true;
}

bool validate_and_remap_role_ops(std::vector<OpSpec>& ops,
                                   int64_t panel_slots,
                                   std::size_t tmpl_idx,
                                   std::size_t role_idx,
                                   std::size_t start,
                                   std::size_t end,
                                   std::size_t role_first,
                                   int64_t w_min,
                                   int64_t w_max,
                                   const std::unordered_set<int32_t>& visible_raw,
                                   std::unordered_map<int32_t, int32_t>& slot_remap,
                                   std::vector<EnclosingLoopInfo>& loop_stack,
                                   std::vector<int32_t>& out_body_dense_slots,
                                   std::vector<IndexBoundsCheck>& out_idx_checks,
                                   std::vector<MemBoundsCheck>& out_mem_checks,
                                   std::vector<SmemBoundsCheck>& out_smem_checks,
                                   std::string& err) {
  std::unordered_set<int32_t> defined_here_raw;
  out_body_dense_slots.clear();

  for (std::size_t i = start; i < end;) {
    OpSpec& op = ops[i];
    if (op.kind == OpKind::Issue || op.kind == OpKind::Shuffle || op.kind == OpKind::Load ||
        op.kind == OpKind::Store || op.kind == OpKind::CpAsync || op.kind == OpKind::SharedLoad ||
        op.kind == OpKind::SharedStore || op.kind == OpKind::Atomic) {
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
      if (op.kind == OpKind::Load || op.kind == OpKind::Store || op.kind == OpKind::CpAsync) {
        if (op.mem.loop_coeffs.size() != loop_stack.size()) {
          err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                "): mem depth (" + std::to_string(op.mem.loop_coeffs.size()) +
                ") != loop nesting depth (" + std::to_string(loop_stack.size()) + ")";
          return false;
        }
        if (op.mem.lanes_is_idx) {
          if (op.mem.lanes_idx.loop_coeffs.size() != loop_stack.size()) {
            err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                  "): lanes idx depth (" + std::to_string(op.mem.lanes_idx.loop_coeffs.size()) +
                  ") != loop nesting depth (" + std::to_string(loop_stack.size()) + ")";
            return false;
          }
          out_idx_checks.push_back(
              IndexBoundsCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_stack, op.mem.lanes_idx});
        }
        if (op.mem.has_gather) {
          if (op.mem.gather.index.loop_coeffs.size() != loop_stack.size()) {
            err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                  "): gather idx depth (" +
                  std::to_string(op.mem.gather.index.loop_coeffs.size()) +
                  ") != loop nesting depth (" + std::to_string(loop_stack.size()) + ")";
            return false;
          }
        }
        if (op.kind == OpKind::CpAsync) {
          if (!check_slot_spec(op.slot,
                               panel_slots,
                               tmpl_idx,
                               role_idx,
                               i,
                               loop_stack.size(),
                               w_min,
                               w_max,
                               err)) {
            return false;
          }
        }
        out_mem_checks.push_back(
            MemBoundsCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_stack});
      } else if (op.kind == OpKind::SharedLoad || op.kind == OpKind::SharedStore ||
                 op.kind == OpKind::Atomic) {
        if (op.smem.loop_coeffs.size() != loop_stack.size()) {
          err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                "): smem depth (" + std::to_string(op.smem.loop_coeffs.size()) +
                ") != loop nesting depth (" + std::to_string(loop_stack.size()) + ")";
          return false;
        }
        if (op.smem.lanes_is_idx) {
          if (op.smem.lanes_idx.loop_coeffs.size() != loop_stack.size()) {
            err = "op " + std::to_string(i) + " (role offset " + std::to_string(i - role_first) +
                  "): smem lanes idx depth (" +
                  std::to_string(op.smem.lanes_idx.loop_coeffs.size()) +
                  ") != loop nesting depth (" + std::to_string(loop_stack.size()) + ")";
            return false;
          }
          out_idx_checks.push_back(
              IndexBoundsCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_stack, op.smem.lanes_idx});
        }
        out_smem_checks.push_back(
            SmemBoundsCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_stack});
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
    } else if (op.kind == OpKind::PanelAcquire || op.kind == OpKind::PanelCommit ||
               op.kind == OpKind::PanelWait || op.kind == OpKind::PanelRelease) {
      if (!check_slot_spec(op.slot,
                           panel_slots,
                           tmpl_idx,
                           role_idx,
                           i,
                           loop_stack.size(),
                           w_min,
                           w_max,
                           err)) {
        return false;
      }
      ++i;
    } else if (op.kind == OpKind::Loop) {
      const uint64_t body_len = static_cast<uint64_t>(op.b);
      if (body_len > static_cast<uint64_t>(end - (i + 1))) {
        err = "loop at template op " + std::to_string(i) + " (role offset " +
              std::to_string(i - role_first) + ") body count " + std::to_string(op.b) +
              " exceeds enclosing range";
        return false;
      }
      if (op.d == 1) {
        if (op.idx.loop_coeffs.size() != loop_stack.size()) {
          err = "loop at template op " + std::to_string(i) + " (role offset " +
                std::to_string(i - role_first) + "): loop idx depth (" +
                std::to_string(op.idx.loop_coeffs.size()) + ") != enclosing depth (" +
                std::to_string(loop_stack.size()) + ")";
          return false;
        }
        out_idx_checks.push_back(
            IndexBoundsCheck{tmpl_idx, role_idx, i, w_min, w_max, loop_stack, op.idx});
      }
      const std::size_t body_start = i + 1;
      const std::size_t body_end = body_start + static_cast<std::size_t>(body_len);
      std::unordered_set<int32_t> inner_visible = visible_raw;
      inner_visible.insert(defined_here_raw.begin(), defined_here_raw.end());
      loop_stack.push_back(
          EnclosingLoopInfo{op.d == 1, op.a, (op.d == 1) ? op.idx.array : int64_t{-1}});
      std::vector<int32_t> inner_slots;
      const bool ok = validate_and_remap_role_ops(ops,
                                                  panel_slots,
                                                  tmpl_idx,
                                                  role_idx,
                                                  body_start,
                                                  body_end,
                                                  role_first,
                                                  w_min,
                                                  w_max,
                                                  inner_visible,
                                                  slot_remap,
                                                  loop_stack,
                                                  inner_slots,
                                                  out_idx_checks,
                                                  out_mem_checks,
                                                  out_smem_checks,
                                                  err);
      loop_stack.pop_back();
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

bool compute_reachable_loop_counts(const LoweredPlan& plan,
                                   const std::vector<EnclosingLoopInfo>& stack,
                                   std::vector<int64_t>& counts_out) {
  counts_out.clear();
  counts_out.reserve(stack.size());
  for (const EnclosingLoopInfo& f : stack) {
    int64_t mc = f.static_count;
    if (f.is_dynamic) {
      const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(f.dyn_array_idx)];
      mc = (arr.numel == 0) ? int64_t{0} : std::max<int64_t>(int64_t{0}, arr.max_val);
    }
    if (mc <= 0) {
      return false;
    }
    counts_out.push_back(mc);
  }
  return true;
}

bool check_index_spec_bounds(const LoweredPlan& plan,
                             IndexSpec& spec,
                             std::size_t tmpl_idx,
                             std::size_t role_idx,
                             std::size_t op_idx,
                             int64_t w_min,
                             int64_t w_max,
                             int64_t max_ctas,
                             int64_t max_lanes,
                             const std::vector<int64_t>& loop_counts,
                             std::string& err) {
  const ArraySpec& arr = plan.arrays[static_cast<std::size_t>(spec.array)];
  const int64_t max_c_div = (max_ctas - 1) / spec.cta_div;
  const int64_t max_l = (spec.lane == 0) ? int64_t{0} : (max_lanes - 1);

  Int128 idx_min = Int128::from_i64(spec.offset);
  Int128 idx_max = idx_min;
  auto abs_i64 = [](int64_t x) -> int64_t { return (x < 0) ? -x : x; };
  Int128 abs_sum = Int128::from_i64(abs_i64(spec.offset));

  auto add_term = [&](int64_t coeff, int64_t lo_val, int64_t hi_val) {
    const Int128 t_lo = Int128::mul_i64(coeff, lo_val);
    const Int128 t_hi = Int128::mul_i64(coeff, hi_val);
    if (coeff >= 0) {
      idx_min = Int128::add(idx_min, t_lo);
      idx_max = Int128::add(idx_max, t_hi);
    } else {
      idx_min = Int128::add(idx_min, t_hi);
      idx_max = Int128::add(idx_max, t_lo);
    }
    const int64_t max_mag = std::max<int64_t>(abs_i64(lo_val), abs_i64(hi_val));
    abs_sum = Int128::add(abs_sum, Int128::mul_i64(abs_i64(coeff), max_mag));
  };

  add_term(spec.cta, 0, max_c_div);
  add_term(spec.warp, w_min, w_max);
  add_term(spec.lane, 0, max_l);
  for (std::size_t k = 0; k < spec.loop_coeffs.size(); ++k) {
    add_term(spec.loop_coeffs[k], 0, loop_counts[k] - 1);
  }

  if (Int128::lt(idx_min, Int128::from_i64(0)) ||
      !Int128::lt(idx_max, Int128::from_i64(arr.numel))) {
    err = "template " + std::to_string(tmpl_idx) + " role " + std::to_string(role_idx) +
          " op " + std::to_string(op_idx) + ": index spec out of array " +
          std::to_string(spec.array) + " bounds [0, " + std::to_string(arr.numel) + ")";
    return false;
  }
  spec.safe_i64 = !Int128::gt(abs_sum, Int128::from_i64(kSafeI64AbsLimit));
  return true;
}

bool check_affine_bounds(LoweredPlan& plan,
                         const MemBoundsCheck& chk,
                         int64_t max_ctas,
                         std::string& err) {
  std::vector<int64_t> loop_counts;
  if (!compute_reachable_loop_counts(plan, chk.loop_stack, loop_counts)) {
    return true;
  }

  OpSpec& op = plan.templates[chk.tmpl_idx].ops[chk.op_idx];
  MemAccessSpec& m = op.mem;
  const int64_t max_allowed =
      (op.kind == OpKind::CpAsync && m.bytes > 16) ? int64_t{1} : int64_t{32};
  int64_t max_lanes = m.lanes;
  if (m.lanes_is_idx) {
    const ArraySpec& la = plan.arrays[static_cast<std::size_t>(m.lanes_idx.array)];
    const int64_t raw_max = (la.numel == 0) ? int64_t{0} : std::max<int64_t>(int64_t{0}, la.max_val);
    max_lanes = std::min<int64_t>(max_allowed, raw_max);
  }
  if (max_lanes <= 0) {
    return true;
  }

  Int128 g_max{0, 0};
  if (m.has_gather) {
    if (!check_index_spec_bounds(plan,
                                 m.gather.index,
                                 chk.tmpl_idx,
                                 chk.role_idx,
                                 chk.op_idx,
                                 chk.w_min,
                                 chk.w_max,
                                 max_ctas,
                                 max_lanes,
                                 loop_counts,
                                 err)) {
      return false;
    }
    const ArraySpec& ga = plan.arrays[static_cast<std::size_t>(m.gather.index.array)];
    if (ga.numel > 0 && ga.max_val >= 0) {
      const int64_t v_max = ga.max_val;
      const int64_t div_v = m.gather.div_val;
      const int64_t mul_q = m.gather.mul_q;
      const int64_t mul_r = m.gather.mul_r;
      auto eval_f = [&](int64_t v) -> Int128 {
        return Int128::add(Int128::mul_i64(v / div_v, mul_q),
                           Int128::mul_i64(v % div_v, mul_r));
      };
      g_max = eval_f(v_max);
      if (v_max >= div_v) {
        const int64_t v_prev = (v_max / div_v) * div_v - 1;
        const Int128 cand2 = eval_f(v_prev);
        if (Int128::gt(cand2, g_max)) {
          g_max = cand2;
        }
      }
    }
  }

  const BufferSpec& buf = plan.buffers[static_cast<std::size_t>(op.b)];
  const int64_t max_c = max_ctas - 1;
  const int64_t max_l = max_lanes - 1;

  Int128 a_min = Int128::add(Int128::from_i64(buf.base), Int128::from_i64(m.offset));
  Int128 a_max = a_min;
  auto abs_i64 = [](int64_t x) -> int64_t { return (x < 0) ? -x : x; };
  Int128 abs_sum = Int128::add(Int128::from_i64(buf.base), Int128::from_i64(abs_i64(m.offset)));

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
    const int64_t max_mag = std::max<int64_t>(abs_i64(lo_val), abs_i64(hi_val));
    abs_sum = Int128::add(abs_sum, Int128::mul_i64(abs_i64(coeff), max_mag));
  };

  add_term(m.cta, 0, max_c);
  add_term(m.warp, chk.w_min, chk.w_max);
  add_term(m.lane, 0, max_l);
  for (std::size_t k = 0; k < m.loop_coeffs.size(); ++k) {
    add_term(m.loop_coeffs[k], 0, loop_counts[k] - 1);
  }
  a_max = Int128::add(a_max, g_max);
  abs_sum = Int128::add(abs_sum, g_max);
  abs_sum = Int128::add(abs_sum, Int128::from_i64(m.bytes));

  const Int128 buf_start = Int128::from_i64(buf.base);
  const Int128 buf_end = Int128::from_i64(buf.base + buf.bytes);
  const Int128 access_end = Int128::add(a_max, Int128::from_i64(m.bytes));

  if (Int128::lt(a_min, buf_start) || Int128::gt(access_end, buf_end)) {
    err = "template " + std::to_string(chk.tmpl_idx) + " role " + std::to_string(chk.role_idx) +
          " op " + std::to_string(chk.op_idx) + ": memory access out of buffer " +
          std::to_string(op.b) + " bounds";
    return false;
  }
  m.safe_i64 = !Int128::gt(abs_sum, Int128::from_i64(kSafeI64AbsLimit));
  return true;
}

bool check_smem_bounds(LoweredPlan& plan,
                       const SmemBoundsCheck& chk,
                       std::string& err) {
  std::vector<int64_t> loop_counts;
  if (!compute_reachable_loop_counts(plan, chk.loop_stack, loop_counts)) {
    return true;
  }

  OpSpec& op = plan.templates[chk.tmpl_idx].ops[chk.op_idx];
  SmemAccessSpec& s = op.smem;
  int64_t max_lanes = s.lanes;
  if (s.lanes_is_idx) {
    const ArraySpec& la = plan.arrays[static_cast<std::size_t>(s.lanes_idx.array)];
    const int64_t raw_max = (la.numel == 0) ? int64_t{0} : std::max<int64_t>(int64_t{0}, la.max_val);
    max_lanes = std::min<int64_t>(int64_t{32}, raw_max);
  }
  if (max_lanes <= 0) {
    return true;
  }

  const int64_t max_l = max_lanes - 1;
  Int128 a_min = Int128::from_i64(s.offset);
  Int128 base_min = a_min;
  auto abs_i64 = [](int64_t x) -> int64_t { return (x < 0) ? -x : x; };
  Int128 abs_sum = Int128::from_i64(abs_i64(s.offset));

  auto add_term = [&](int64_t coeff, int64_t lo_val, int64_t hi_val, bool include_base) {
    const Int128 t_lo = Int128::mul_i64(coeff, lo_val);
    const Int128 t_hi = Int128::mul_i64(coeff, hi_val);
    const Int128 min_contrib = (coeff >= 0) ? t_lo : t_hi;
    a_min = Int128::add(a_min, min_contrib);
    if (include_base) {
      base_min = Int128::add(base_min, min_contrib);
    }
    const int64_t max_mag = std::max<int64_t>(abs_i64(lo_val), abs_i64(hi_val));
    abs_sum = Int128::add(abs_sum, Int128::mul_i64(abs_i64(coeff), max_mag));
  };

  add_term(s.warp, chk.w_min, chk.w_max, true);
  add_term(s.lane, 0, max_l, false);
  for (std::size_t k = 0; k < s.loop_coeffs.size(); ++k) {
    add_term(s.loop_coeffs[k], 0, loop_counts[k] - 1, true);
  }
  abs_sum = Int128::add(abs_sum, Int128::from_i64(s.bytes));

  if (Int128::lt(a_min, Int128::from_i64(0))) {
    err = "template " + std::to_string(chk.tmpl_idx) + " role " + std::to_string(chk.role_idx) +
          " op " + std::to_string(chk.op_idx) + ": shared memory access reaches negative address";
    return false;
  }
  s.static_addr_nonneg = true;
  s.safe_i64 = !Int128::gt(abs_sum, Int128::from_i64(kSafeI64AbsLimit));
  if (s.safe_i64 && !s.lanes_is_idx && (s.warp % int64_t{128} == 0)) {
    bool all_loop_128 = true;
    for (int64_t c : s.loop_coeffs) {
      if (c % int64_t{128} != 0) {
        all_loop_128 = false;
        break;
      }
    }
    if (all_loop_128) {
      s.can_use_static_rounds = true;
      s.static_base_sample = static_cast<int64_t>(base_min.lo);
    }
  }
  return true;
}

}  // namespace

std::string default_arrays_dir(const std::string& lowered_path) {
  const std::filesystem::path p(lowered_path);
  const std::string parent = p.parent_path().string();
  return parent.empty() ? std::string(".") : parent;
}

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

bool parse_lowered_stream(std::istream& in,
                          const std::string& arrays_dir,
                          LoweredPlan& out,
                          std::string& err) {
  out = LoweredPlan{};
  LineCursor cursor{in, 0};
  std::vector<std::string> tokens;

  // 1. Header
  if (!cursor.next(tokens, err)) {
    return false;
  }
  if (tokens.size() != 1) {
    err = "line " + std::to_string(cursor.line_no) + ": invalid header";
    return false;
  }
  if (tokens[0] == "andante.sm120.lowered.v3") {
    out.version = 3;
  } else if (tokens[0] == "andante.sm120.lowered.v4") {
    out.version = 4;
  } else if (tokens[0] == "andante.sm120.lowered.v5") {
    out.version = 5;
  } else {
    err = "line " + std::to_string(cursor.line_no) + ": invalid header";
    return false;
  }
  const bool is_v4 = (out.version >= 4);
  const bool is_v5 = (out.version >= 5);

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

  // 3a. L1D record (v5 only)
  if (is_v5) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "l1", 4, err)) {
      return false;
    }
    if (!parse_field_range(tokens, 1, cursor.line_no, "l1_smem_total_bytes", 0, kMaxI32, out.l1.smem_total_bytes, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "l1_sets", 1, kMaxL1Sets, out.l1.sets, err) ||
        !parse_field_range(tokens, 3, cursor.line_no, "l1_ways", 1, kMaxL1Ways, out.l1.ways, err) ||
        !parse_field_range(tokens, 4, cursor.line_no, "l1_hit_cycles", 1, kMaxI32, out.l1.hit_cycles, err)) {
      return false;
    }
    if ((static_cast<uint64_t>(out.l1.sets) & (static_cast<uint64_t>(out.l1.sets) - uint64_t{1})) !=
        uint64_t{0}) {
      err = "line " + std::to_string(cursor.line_no) + ": l1_sets (" +
            std::to_string(out.l1.sets) + ") must be a power of two";
      return false;
    }
  } else {
    out.l1 = L1DProfile{};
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
  std::vector<uint8_t> seen_res;
  std::vector<ResourceSpec> res_specs;
  if (num_units > 0) {
    seen_res.assign(std::min<std::size_t>(static_cast<std::size_t>(num_units), kReserveCap), 0);
    res_specs.resize(seen_res.size());
  }
  int64_t distinct_resources = 0;
  int64_t max_rid = -1;
  for (int64_t u = 0; u < num_units; ++u) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "unit", is_v5 ? 5 : 4, err)) {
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
    if (is_v5) {
      if (!parse_field_range(tokens, 5, cursor.line_no, "resource_id", 0, num_units - 1, unit.resource_id, err)) {
        return false;
      }
    } else {
      unit.resource_id = u;
    }
    unit.scope = (scope_val == 0) ? UnitScope::Partition : UnitScope::Sm;
    const std::size_t rid = static_cast<std::size_t>(unit.resource_id);
    if (rid >= seen_res.size()) {
      seen_res.resize(rid + std::size_t{1}, 0);
      res_specs.resize(rid + std::size_t{1});
    }
    if (seen_res[rid] == 0) {
      seen_res[rid] = 1;
      res_specs[rid] = ResourceSpec{unit.scope, unit.count};
      ++distinct_resources;
      if (unit.resource_id > max_rid) {
        max_rid = unit.resource_id;
      }
    } else if (res_specs[rid].scope != unit.scope || res_specs[rid].count != unit.count) {
      err = "line " + std::to_string(cursor.line_no) + ": unit shares resource_id " +
            std::to_string(unit.resource_id) + " with mismatched scope or count";
      return false;
    }
    out.units.push_back(unit);
  }
  if (num_units > 0) {
    if (distinct_resources != max_rid + 1) {
      err = "unit resource_ids must form a contiguous range 0.." +
            std::to_string(distinct_resources - 1);
      return false;
    }
    out.resources.assign(res_specs.begin(), res_specs.begin() + distinct_resources);
  }

  // 4b. Arrays (v4 only)
  int64_t num_arrays = 0;
  if (is_v4) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "arrays", 1, err)) {
      return false;
    }
    if (!parse_field_range(tokens, 1, cursor.line_no, "A", 0, kMaxI32, num_arrays, err)) {
      return false;
    }
    out.arrays.reserve(std::min<std::size_t>(static_cast<std::size_t>(num_arrays), kReserveCap));
    for (int64_t a = 0; a < num_arrays; ++a) {
      if (!cursor.next(tokens, err)) {
        return false;
      }
      if (!expect_tag_and_count(tokens, cursor.line_no, "array", 4, err)) {
        return false;
      }
      ArraySpec arr;
      int64_t dtype_val = 0;
      if (!parse_field_range(tokens, 1, cursor.line_no, "dtype", 0, 1, dtype_val, err) ||
          !parse_field_range(tokens, 2, cursor.line_no, "numel", 0, kMaxI32, arr.numel, err)) {
        return false;
      }
      arr.dtype = (dtype_val == 0) ? ArrayDtype::Int32 : ArrayDtype::Int64;
      arr.sha256 = tokens[3];
      arr.relpath = tokens[4];
      if (!is_lower_sha256_hex(arr.sha256)) {
        err = "line " + std::to_string(cursor.line_no) + ": invalid sha256 digest '" +
              arr.sha256 + "'";
        return false;
      }
      if (!load_binary_array(arrays_dir, cursor.line_no, arr, err)) {
        return false;
      }
      out.arrays.push_back(std::move(arr));
    }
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
  std::vector<IndexBoundsCheck> idx_checks;
  std::vector<MemBoundsCheck> mem_checks;
  std::vector<SmemBoundsCheck> smem_checks;

  for (int64_t t = 0; t < num_templates; ++t) {
    if (!cursor.next(tokens, err)) {
      return false;
    }
    if (!expect_tag_and_count(tokens, cursor.line_no, "template", is_v4 ? 7 : 6, err)) {
      return false;
    }
    TemplateSpec tmpl;
    int64_t num_roles = 0;
    int64_t num_ops = 0;
    if (!parse_field_range(tokens, 1, cursor.line_no, "threads", 1, p.max_threads_per_block, tmpl.threads, err) ||
        !parse_field_range(tokens, 2, cursor.line_no, "regs_per_thread", 1, p.max_regs_per_thread, tmpl.regs_per_thread, err) ||
        !parse_field_range(tokens, 3, cursor.line_no, "static_smem", 0, kMaxI32, tmpl.static_smem, err) ||
        !parse_field_range(tokens, 4, cursor.line_no, "dynamic_smem", 0, kMaxI32, tmpl.dynamic_smem, err)) {
      return false;
    }
    std::size_t role_tok = 5;
    if (is_v4) {
      if (!parse_field_range(tokens, 5, cursor.line_no, "panel_slots", 0, kMaxPanelSlots, tmpl.panel_slots, err)) {
        return false;
      }
      role_tok = 6;
    }
    if (!parse_field_range(tokens, role_tok, cursor.line_no, "roles", 1, kMaxI32, num_roles, err) ||
        !parse_field_range(tokens, role_tok + 1, cursor.line_no, "ops", 0, kMaxI32, num_ops, err)) {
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
    const int64_t max_kind = is_v5 ? 14 : (is_v4 ? 10 : 5);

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
      if (!parse_field_range(tokens, 1, cursor.line_no, "kind", 0, max_kind, kind_val, err) ||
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
        case OpKind::Shuffle:
          if (op.a < 0 || op.a >= num_units) {
            err = "line " + std::to_string(cursor.line_no) + ": unit index out of range";
            return false;
          }
          if (op.b < 1) {
            err = "line " + std::to_string(cursor.line_no) + ": issue/shuffle n must be >= 1";
            return false;
          }
          if (op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": issue/shuffle field d must be 0";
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
          if (!is_v4) {
            if (op.a < 1) {
              err = "line " + std::to_string(cursor.line_no) + ": loop count must be >= 1 in v3";
              return false;
            }
            if (op.c != -1 || op.d != 0 || deps_k != 0) {
              err = "line " + std::to_string(cursor.line_no) + ": loop trailing fields must be -1 0 0";
              return false;
            }
          } else {
            if (op.c != -1 || op.d < 0 || op.d > 1 || deps_k != 0) {
              err = "line " + std::to_string(cursor.line_no) + ": invalid v4 loop control fields";
              return false;
            }
            if (op.d == 0) {
              if (op.a < 0) {
                err = "line " + std::to_string(cursor.line_no) + ": static loop count must be >= 0";
                return false;
              }
            } else {
              if (op.a != 0) {
                err = "line " + std::to_string(cursor.line_no) + ": dynamic loop field a must be 0";
                return false;
              }
            }
          }
          break;
        case OpKind::Load:
        case OpKind::Store:
        case OpKind::CpAsync:
          if (op.a < 0 || op.a >= num_units) {
            err = "line " + std::to_string(cursor.line_no) + ": unit index out of range";
            return false;
          }
          if (op.b < 0 || op.b >= num_buffers) {
            err = "line " + std::to_string(cursor.line_no) + ": buffer index out of range";
            return false;
          }
          if (op.kind == OpKind::Load && is_v5) {
            if (op.d < 0 || op.d > 1) {
              err = "line " + std::to_string(cursor.line_no) + ": load cache flag d must be 0 or 1";
              return false;
            }
            if (op.d == 1 && out.l1.smem_total_bytes == 0) {
              err = "line " + std::to_string(cursor.line_no) +
                    ": load(cache='ca', d=1) requires l1_smem_total_bytes > 0";
              return false;
            }
          } else if (op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": mem op field d must be 0";
            return false;
          }
          break;
        case OpKind::SharedLoad:
        case OpKind::SharedStore:
        case OpKind::Atomic:
          if (op.a < 0 || op.a >= num_units) {
            err = "line " + std::to_string(cursor.line_no) + ": unit index out of range";
            return false;
          }
          if (op.b < 1) {
            err = "line " + std::to_string(cursor.line_no) + ": smem op n must be >= 1";
            return false;
          }
          if (op.d != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": smem op field d must be 0";
            return false;
          }
          break;
        case OpKind::PanelAcquire:
        case OpKind::PanelWait:
        case OpKind::PanelRelease:
          if (op.a != 0 || op.b != 0 || op.c != -1 || op.d != 0 || deps_k != 0) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": panel op fixed fields must be 0 0 -1 0 0";
            return false;
          }
          break;
        case OpKind::PanelCommit:
          if (op.a < 1 || op.a > tmpl.occupancy.warps_per_cta || op.b < 1 ||
              op.b > tmpl.occupancy.warps_per_cta || op.c != -1 || op.d != 0 || deps_k != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": invalid panel_commit fields";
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

      // Parse auxiliary records immediately following `op`.
      if (op.kind == OpKind::Loop && op.d == 1) {
        if (!parse_idx_record(cursor, tokens, num_arrays, op.idx, err)) {
          return false;
        }
        if (op.idx.lane != 0) {
          err = "line " + std::to_string(cursor.line_no) + ": loop idx lane must be 0";
          return false;
        }
        if (out.arrays[static_cast<std::size_t>(op.idx.array)].dtype != ArrayDtype::Int32) {
          err = "line " + std::to_string(cursor.line_no) + ": loop idx array must be int32";
          return false;
        }
      } else if (op.kind == OpKind::Load || op.kind == OpKind::Store || op.kind == OpKind::CpAsync) {
        if (!cursor.next(tokens, err)) {
          return false;
        }
        if (tokens.empty() || tokens[0] != "mem") {
          const std::string got = tokens.empty() ? "<empty>" : tokens[0];
          err = "line " + std::to_string(cursor.line_no) + ": expected tag 'mem', got '" + got +
                "'";
          return false;
        }
        int64_t depth = 0;
        int64_t align = 0;
        int64_t max_lanes_allowed = 32;
        std::size_t coeff_start = 0;
        if (!is_v4) {
          if (tokens.size() < 8) {
            err = "line " + std::to_string(cursor.line_no) + ": 'mem' expected at least 7 fields";
            return false;
          }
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
          align = op.mem.bytes;
          coeff_start = 8;
        } else {
          if (tokens.size() < 10) {
            err = "line " + std::to_string(cursor.line_no) + ": 'mem' expected at least 9 fields";
            return false;
          }
          int64_t lanes_is_idx_val = 0;
          int64_t has_gather_val = 0;
          if (!parse_field_range(tokens, 1, cursor.line_no, "bytes", 1, 1024, op.mem.bytes, err) ||
              !parse_field_range(tokens, 2, cursor.line_no, "lanes_is_idx", 0, 1, lanes_is_idx_val, err)) {
            return false;
          }
          const bool per_lane_bytes = (op.mem.bytes == 1 || op.mem.bytes == 2 ||
                                       op.mem.bytes == 4 || op.mem.bytes == 8 ||
                                       op.mem.bytes == 16);
          const bool bulk_bytes = (op.kind == OpKind::CpAsync && op.mem.bytes >= 32 &&
                                   op.mem.bytes <= 1024 && (op.mem.bytes % 32 == 0));
          if (!per_lane_bytes && !bulk_bytes) {
            err = "line " + std::to_string(cursor.line_no) + ": invalid mem bytes (" +
                  std::to_string(op.mem.bytes) + ")";
            return false;
          }
          align = per_lane_bytes ? op.mem.bytes : int64_t{32};
          max_lanes_allowed = per_lane_bytes ? int64_t{32} : int64_t{1};
          op.mem.lanes_is_idx = (lanes_is_idx_val != 0);
          if (op.mem.lanes_is_idx) {
            if (!parse_field_range(tokens, 3, cursor.line_no, "lanes_val", 0, 0, op.mem.lanes, err)) {
              return false;
            }
          } else {
            if (!parse_field_range(tokens, 3, cursor.line_no, "lanes_val", 1, max_lanes_allowed, op.mem.lanes, err)) {
              return false;
            }
          }
          if (!parse_field_range(tokens, 4, cursor.line_no, "offset", -kMax2Pow47, kMax2Pow47, op.mem.offset, err) ||
              !parse_field_range(tokens, 5, cursor.line_no, "cta", -kMax2Pow47, kMax2Pow47, op.mem.cta, err) ||
              !parse_field_range(tokens, 6, cursor.line_no, "warp", -kMax2Pow47, kMax2Pow47, op.mem.warp, err) ||
              !parse_field_range(tokens, 7, cursor.line_no, "lane", -kMax2Pow47, kMax2Pow47, op.mem.lane, err) ||
              !parse_field_range(tokens, 8, cursor.line_no, "has_gather", 0, 1, has_gather_val, err) ||
              !parse_field_range(tokens, 9, cursor.line_no, "depth", 0, kMaxI32, depth, err)) {
            return false;
          }
          op.mem.has_gather = (has_gather_val != 0);
          coeff_start = 10;
        }
        if (static_cast<uint64_t>(depth) != tokens.size() - coeff_start) {
          err = "line " + std::to_string(cursor.line_no) + ": 'mem' expected " +
                std::to_string((coeff_start - 1) + static_cast<std::size_t>(depth)) +
                " fields, got " + std::to_string(tokens.size() - 1);
          return false;
        }
        if (op.mem.offset % align != 0 || op.mem.cta % align != 0 ||
            op.mem.warp % align != 0 || op.mem.lane % align != 0) {
          err = "line " + std::to_string(cursor.line_no) +
                ": mem offset and coefficients must be multiples of alignment (" +
                std::to_string(align) + ")";
          return false;
        }
        op.mem.loop_coeffs.reserve(static_cast<std::size_t>(depth));
        for (int64_t d = 0; d < depth; ++d) {
          int64_t coeff = 0;
          if (!parse_field_range(tokens,
                                 coeff_start + static_cast<std::size_t>(d),
                                 cursor.line_no,
                                 "loop_coeff",
                                 -kMax2Pow47,
                                 kMax2Pow47,
                                 coeff,
                                 err)) {
            return false;
          }
          if (coeff % align != 0) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": mem loop coefficient must be a multiple of alignment (" +
                  std::to_string(align) + ")";
            return false;
          }
          op.mem.loop_coeffs.push_back(coeff);
        }

        if (op.mem.lanes_is_idx) {
          if (!parse_idx_record(cursor, tokens, num_arrays, op.mem.lanes_idx, err)) {
            return false;
          }
          if (op.mem.lanes_idx.lane != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": lanes idx lane must be 0";
            return false;
          }
          if (out.arrays[static_cast<std::size_t>(op.mem.lanes_idx.array)].dtype !=
              ArrayDtype::Int32) {
            err = "line " + std::to_string(cursor.line_no) + ": lanes idx array must be int32";
            return false;
          }
        }
        if (op.mem.has_gather) {
          if (!cursor.next(tokens, err)) {
            return false;
          }
          if (tokens.empty() || tokens[0] != "gather") {
            const std::string got = tokens.empty() ? "<empty>" : tokens[0];
            err = "line " + std::to_string(cursor.line_no) + ": expected tag 'gather', got '" +
                  got + "'";
            return false;
          }
          if (tokens.size() < 11) {
            err = "line " + std::to_string(cursor.line_no) + ": 'gather' truncated";
            return false;
          }
          if (!parse_field_range(tokens, 1, cursor.line_no, "div_val", 1, kMax2Pow47, op.mem.gather.div_val, err) ||
              !parse_field_range(tokens, 2, cursor.line_no, "mul_q", 0, kMax2Pow47, op.mem.gather.mul_q, err) ||
              !parse_field_range(tokens, 3, cursor.line_no, "mul_r", 0, kMax2Pow47, op.mem.gather.mul_r, err)) {
            return false;
          }
          {
            const uint64_t gdiv = static_cast<uint64_t>(op.mem.gather.div_val);
            op.mem.gather.div_is_pow2 = (gdiv & (gdiv - uint64_t{1})) == uint64_t{0};
            op.mem.gather.div_shift = 0;
            if (op.mem.gather.div_is_pow2) {
              uint64_t tmp = gdiv;
              while ((tmp & uint64_t{1}) == uint64_t{0}) {
                tmp >>= 1;
                ++op.mem.gather.div_shift;
              }
            }
          }
          if (op.mem.gather.mul_q % align != 0 || op.mem.gather.mul_r % align != 0) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": gather mul_q and mul_r must be multiples of alignment (" +
                  std::to_string(align) + ")";
            return false;
          }
          if (!parse_index_fields(tokens,
                                  4,
                                  cursor.line_no,
                                  "gather",
                                  num_arrays,
                                  op.mem.gather.index,
                                  err)) {
            return false;
          }
        }
        if (op.kind == OpKind::CpAsync) {
          if (!parse_slot_record(cursor, tokens, op.slot, err)) {
            return false;
          }
        }
      } else if (op.kind == OpKind::SharedLoad || op.kind == OpKind::SharedStore ||
                 op.kind == OpKind::Atomic) {
        if (!cursor.next(tokens, err)) {
          return false;
        }
        if (tokens.empty() || tokens[0] != "smem") {
          const std::string got = tokens.empty() ? "<empty>" : tokens[0];
          err = "line " + std::to_string(cursor.line_no) + ": expected tag 'smem', got '" + got +
                "'";
          return false;
        }
        if (tokens.size() < 8) {
          err = "line " + std::to_string(cursor.line_no) + ": 'smem' expected at least 7 fields";
          return false;
        }
        int64_t lanes_is_idx_val = 0;
        int64_t depth = 0;
        if (!parse_field_range(tokens, 1, cursor.line_no, "bytes", 1, 16, op.smem.bytes, err) ||
            !parse_field_range(tokens, 2, cursor.line_no, "lanes_is_idx", 0, 1, lanes_is_idx_val, err)) {
          return false;
        }
        const bool valid_bytes =
            (op.kind == OpKind::Atomic)
                ? (op.smem.bytes == 4 || op.smem.bytes == 8)
                : (op.smem.bytes == 1 || op.smem.bytes == 2 || op.smem.bytes == 4 ||
                   op.smem.bytes == 8 || op.smem.bytes == 16);
        if (!valid_bytes) {
          err = "line " + std::to_string(cursor.line_no) + ": invalid smem bytes (" +
                std::to_string(op.smem.bytes) + ")";
          return false;
        }
        op.smem.lanes_is_idx = (lanes_is_idx_val != 0);
        if (op.smem.lanes_is_idx) {
          if (!parse_field_range(tokens, 3, cursor.line_no, "lanes_val", 0, 0, op.smem.lanes, err)) {
            return false;
          }
        } else {
          if (!parse_field_range(tokens, 3, cursor.line_no, "lanes_val", 1, 32, op.smem.lanes, err)) {
            return false;
          }
        }
        if (!parse_field_range(tokens, 4, cursor.line_no, "offset", -kMax2Pow47, kMax2Pow47, op.smem.offset, err) ||
            !parse_field_range(tokens, 5, cursor.line_no, "warp", -kMax2Pow47, kMax2Pow47, op.smem.warp, err) ||
            !parse_field_range(tokens, 6, cursor.line_no, "lane", -kMax2Pow47, kMax2Pow47, op.smem.lane, err) ||
            !parse_field_range(tokens, 7, cursor.line_no, "depth", 0, kMaxI32, depth, err)) {
          return false;
        }
        if (static_cast<uint64_t>(depth) != tokens.size() - 8) {
          err = "line " + std::to_string(cursor.line_no) + ": 'smem' expected " +
                std::to_string(7 + static_cast<std::size_t>(depth)) + " fields, got " +
                std::to_string(tokens.size() - 1);
          return false;
        }
        if (op.smem.offset % op.smem.bytes != 0 || op.smem.warp % op.smem.bytes != 0 ||
            op.smem.lane % op.smem.bytes != 0) {
          err = "line " + std::to_string(cursor.line_no) +
                ": smem offset and coefficients must be multiples of bytes (" +
                std::to_string(op.smem.bytes) + ")";
          return false;
        }
        op.smem.loop_coeffs.reserve(static_cast<std::size_t>(depth));
        for (int64_t d = 0; d < depth; ++d) {
          int64_t coeff = 0;
          if (!parse_field_range(tokens,
                                 std::size_t{8} + static_cast<std::size_t>(d),
                                 cursor.line_no,
                                 "loop_coeff",
                                 -kMax2Pow47,
                                 kMax2Pow47,
                                 coeff,
                                 err)) {
            return false;
          }
          if (coeff % op.smem.bytes != 0) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": smem loop coefficient must be a multiple of bytes (" +
                  std::to_string(op.smem.bytes) + ")";
            return false;
          }
          op.smem.loop_coeffs.push_back(coeff);
        }
        if (op.smem.lanes_is_idx) {
          if (!parse_idx_record(cursor, tokens, num_arrays, op.smem.lanes_idx, err)) {
            return false;
          }
          if (op.smem.lanes_idx.lane != 0) {
            err = "line " + std::to_string(cursor.line_no) + ": smem lanes idx lane must be 0";
            return false;
          }
          if (out.arrays[static_cast<std::size_t>(op.smem.lanes_idx.array)].dtype !=
              ArrayDtype::Int32) {
            err = "line " + std::to_string(cursor.line_no) +
                  ": smem lanes idx array must be int32";
            return false;
          }
        }
      } else if (op.kind == OpKind::PanelAcquire || op.kind == OpKind::PanelCommit ||
                 op.kind == OpKind::PanelWait || op.kind == OpKind::PanelRelease) {
        if (!parse_slot_record(cursor, tokens, op.slot, err)) {
          return false;
        }
      }

      tmpl.ops.push_back(std::move(op));
    }

    // Per-role token scoping, single-definition check, slot remapping, loop range, depth & slot check.
    for (std::size_t r = 0; r < tmpl.roles.size(); ++r) {
      RoleSpec& role = tmpl.roles[r];
      const std::size_t r_start = static_cast<std::size_t>(role.first_op);
      const std::size_t r_end = r_start + static_cast<std::size_t>(role.op_count);
      std::unordered_set<int32_t> visible_raw;
      std::unordered_map<int32_t, int32_t> slot_remap;
      std::vector<EnclosingLoopInfo> loop_stack;
      std::vector<int32_t> top_slots;
      if (!validate_and_remap_role_ops(tmpl.ops,
                                       tmpl.panel_slots,
                                       static_cast<std::size_t>(t),
                                       r,
                                       r_start,
                                       r_end,
                                       r_start,
                                       role_warp_ranges[r].first,
                                       role_warp_ranges[r].second,
                                       visible_raw,
                                       slot_remap,
                                       loop_stack,
                                       top_slots,
                                       idx_checks,
                                       mem_checks,
                                       smem_checks,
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

  // 9. Post-grid checks: unused templates, index bounds, and memory affine/gather bounds.
  for (std::size_t t = 0; t < out.templates.size(); ++t) {
    if (max_ctas_per_tmpl[t] == 0) {
      err = "template " + std::to_string(t) + " is not used by any grid";
      return false;
    }
  }
  std::vector<int64_t> loop_counts;
  for (const IndexBoundsCheck& chk : idx_checks) {
    if (!compute_reachable_loop_counts(out, chk.loop_stack, loop_counts)) {
      continue;
    }
    OpSpec& target_op = out.templates[chk.tmpl_idx].ops[chk.op_idx];
    IndexSpec& target_idx =
        (target_op.kind == OpKind::Loop)
            ? target_op.idx
            : ((target_op.kind == OpKind::SharedLoad || target_op.kind == OpKind::SharedStore ||
                target_op.kind == OpKind::Atomic)
                   ? target_op.smem.lanes_idx
                   : target_op.mem.lanes_idx);
    if (!check_index_spec_bounds(out,
                                 target_idx,
                                 chk.tmpl_idx,
                                 chk.role_idx,
                                 chk.op_idx,
                                 chk.w_min,
                                 chk.w_max,
                                 max_ctas_per_tmpl[chk.tmpl_idx],
                                 1,
                                 loop_counts,
                                 err)) {
      return false;
    }
  }
  for (const MemBoundsCheck& chk : mem_checks) {
    if (!check_affine_bounds(out, chk, max_ctas_per_tmpl[chk.tmpl_idx], err)) {
      return false;
    }
  }
  for (const SmemBoundsCheck& chk : smem_checks) {
    if (!check_smem_bounds(out, chk, err)) {
      return false;
    }
  }
  return true;
}

bool parse_lowered_stream(std::istream& in, LoweredPlan& out, std::string& err) {
  return parse_lowered_stream(in, "", out, err);
}

bool parse_lowered_file(const std::string& path,
                        const std::string& arrays_dir,
                        LoweredPlan& out,
                        std::string& err) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    err = "cannot open lowered file '" + path + "'";
    return false;
  }
  return parse_lowered_stream(ifs, arrays_dir, out, err);
}

bool parse_lowered_file(const std::string& path, LoweredPlan& out, std::string& err) {
  return parse_lowered_file(path, default_arrays_dir(path), out, err);
}

}  // namespace andante::sm120
