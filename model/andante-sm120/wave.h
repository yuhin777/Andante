#pragma once

#include "types.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace andante {

// One row per generation, including a final all-omitted consumer drain.
// Role 0 uses no_peer, roles 1/2 name each other, role 3 omits a scan
// (pair/peer ignored). Even a permanently idle ordinal arrives every wave.
struct Assignment {
  unsigned pair, peer, role;
};
using Schedule = std::vector<std::vector<Assignment>>;

inline Schedule b32_schedule(unsigned rows) {
  if (rows < 4 || rows > 8) throw std::invalid_argument("Invalid B32 tile size");
  const unsigned pairs = 32 * ((1024 + 2 * rows - 1) / (2 * rows));
  Schedule grid((pairs + 84) / 85 + 1,
                std::vector<Assignment>(170, {0, no_peer, 3}));
  for (unsigned i = 0; i < pairs; ++i) {
    auto &wave = grid[i / 85];
    const unsigned j = 2 * (i % 85);
    if (2 * rows * (i / 32) + rows < 1024) {
      wave[j] = {i, j + 1, 1};
      wave[j + 1] = {i, j, 2};
    } else {
      wave[j] = {i, no_peer, 0};
    }
  }
  return grid;
}

class Wave {
 public:
  Wave(const Schedule &grid, unsigned rows, unsigned slots, unsigned panels,
       unsigned regs_per_thread)
      : grid_(grid), rows_(rows), slots_(slots) {
    if (grid.empty() || grid.front().empty() || grid.front().size() > 170 ||
        rows < 4 || rows > 8 || slots < 4 || slots > 6 ||
        (slots - 2) * 64 * rows < 1024 || panels < 1 || panels > 2)
      throw std::invalid_argument("Unsupported persistent launch shape");

    // Each of the twelve warps allocates registers in units of 256.
    const uint64_t regs = 32ull * regs_per_thread;
    scratch_ = (36480 + 30728 * panels + 127) & ~127u;
    allocation_ = (scratch_ + sizeof(Descriptor) + 255) & ~255u;
    if (12 * ((regs + 255) / 256) * 256 > 65536 || allocation_ > 101376)
      throw std::invalid_argument("Persistent CTA cannot reside");

    ctas_.resize(grid.front().size());
    for (const auto &wave : grid) {
      if (wave.size() != ctas_.size())
        throw std::invalid_argument("Changing participant count");
      std::set<unsigned> ids;
      for (unsigned j = 0; j < wave.size(); ++j) {
        const auto &a = wave[j];
        if (a.role == 3) continue;
        if (a.role > 2 || (a.role != 2 && !ids.insert(a.pair).second))
          throw std::invalid_argument("Invalid role or duplicate pair ID");
        if (a.role == 0) {
          if (a.peer != no_peer)
            throw std::invalid_argument("Singleton has a peer");
        } else if (a.peer >= wave.size() || (a.role == 1) != (j < a.peer) ||
                   wave[a.peer].peer != j || wave[a.peer].role != 3 - a.role ||
                   wave[a.peer].pair != a.pair) {
          throw std::invalid_argument("Invalid pair assignment");
        }
      }
    }
    for (const auto &a : grid.back())
      if (a.role != 3) throw std::invalid_argument("Missing consumer drain");
    open();
  }

  uint64_t generation() const { return index_ + 1; }
  unsigned scratch() const { return scratch_; }
  unsigned allocation() const { return allocation_; }
  bool scheduled(unsigned j) const { return grid_[index_].at(j).role != 3; }
  bool consumer(unsigned j) const { return ctas_.at(j).consume; }
  Status submission(unsigned j) const { return ctas_.at(j).status; }
  Status sync() const { return sync_; }
  bool failed() const { return failed_; }

  const Descriptor &descriptor(unsigned j) const {
    if (submission(j) != Status::success)
      throw std::logic_error("Scan not admitted");
    return ctas_[j].desc;
  }

  // The caller checks the offset before reading shared memory. On a bad
  // offset it can signal rejection with an empty snapshot.
  void submit(unsigned j, unsigned shared_offset, const Descriptor &d) {
    if (j >= ctas_.size() || !scheduled(j) || ctas_[j].seen)
      throw std::invalid_argument("Unexpected or duplicate submit");
    auto &c = ctas_[j];
    c.seen = true;
    if (shared_offset != scratch_) {
      fail();
    } else {
      c.desc = d;
    }
    changed_ = true;
  }

  // Report arrival after the warp's older memory operations have drained.
  void arrive(unsigned j, unsigned warp, uint64_t gen) {
    if (j >= ctas_.size() || gen != generation() || warp >= 12 ||
        (ctas_[j].arrivals & (1u << warp)) ||
        (warp == 8 && scheduled(j) && !ctas_[j].seen))
      throw std::invalid_argument("Malformed wave participation");
    ctas_[j].arrivals |= 1u << warp;
    if (ctas_[j].arrivals == 0xfff) ++arrived_;
  }

  // The scan has fenced its stores and satisfied any enabled peer-final wait.
  void published(unsigned j) {
    if (submission(j) != Status::success || ctas_[j].published)
      throw std::logic_error("Unexpected publication");
    ctas_[j].published = true;
    --unpublished_;
  }

  void fail() {
    failed_ = true;
    changed_ = true;
  }

  // Collect all events at e before ticking. The caller exposes status from
  // e+1 and additionally waits for aborted DMA and control traffic to drain.
  void tick() {
    if (changed_) {
      resolve();
      changed_ = false;
    }
    if (arrived_ == ctas_.size() && (failed_ || !unpublished_))
      sync_ = failed_ ? Status::failure : Status::success;
  }

  bool advance() {
    if (sync_ != Status::success || index_ + 1 == grid_.size()) return false;
    ++index_;
    open();
    return true;
  }

 private:
  struct CTA {
    Descriptor desc{};
    Status status = Status::pending;
    unsigned arrivals = 0;
    bool seen = false, published = false, consume = false;
  };

  // Disjoint closed intervals. Coalesce overlapping reads within an epoch
  // so repeated Key scans need only one range per shared cache.
  struct Range {
    uint64_t last, epoch;
    bool write;
  };
  using Ranges = std::map<uint64_t, Range>;
  static bool reserve(Ranges &ranges, uint64_t first, uint64_t bytes,
                      uint64_t epoch, bool write) {
    if (bytes == 0) return true;
    if (bytes - 1 > UINT64_MAX - first) return false;
    uint64_t last = first + (bytes - 1);
    auto it = ranges.lower_bound(first);
    if (it != ranges.begin() && std::prev(it)->second.last >= first) --it;
    while (it != ranges.end() && it->first <= last) {
      if (write || it->second.write || it->second.epoch != epoch) return false;
      first = std::min(first, it->first);
      last = std::max(last, it->second.last);
      it = ranges.erase(it);
    }
    ranges.emplace_hint(it, first, Range{last, epoch, write});
    return true;
  }

  bool validate(unsigned j) {
    const auto &a = grid_[index_][j];
    const auto &d = ctas_[j].desc;
    const uint64_t n = d.valid_rows;
    if (d.generation != generation() || d.pair != a.pair ||
        d.peer != a.peer || d.role != a.role || d.reserved ||
        (d.delay && (d.role != 2 || d.delay != 32)) ||
        d.rows != rows_ || d.slots != slots_ || n > rows_ ||
        d.key % 128 || (n && n - 1 > UINT64_MAX - d.position))
      return false;
    if (!n) return true;

    // The last legal query can be at UINT64_MAX. Divide before adding.
    const uint64_t prefix = d.position / 4 + (d.position % 4 + n) / 4;
    const uint64_t visible = std::min<uint64_t>(d.compressed, prefix);
    const uint64_t key_groups = (uint64_t(d.compressed) + 15) / 16;
    if (visible > 8192 * 16 ||
        !reserve(positions_[{d.request, d.layer, d.epoch}], d.position, n, 0, true) ||
        !reserve(memory_, d.key, key_groups * 1088, d.epoch, false) ||
        !reserve(memory_, d.q, n * 4096, d.epoch, false) ||
        !reserve(memory_, d.scales, n * 256, d.epoch, false) ||
        !reserve(memory_, d.weights, n * 256, d.epoch, false))
      return false;
    for (uint64_t r = 0; r < n; ++r) {
      if ((r && d.stride > (UINT64_MAX - d.output) / r) ||
          !reserve(memory_, d.output + r * d.stride, 2048, 0, true))
        return false;
    }
    return true;
  }

  static bool adjacent(const Descriptor &a, const Descriptor &b) {
    return a.request == b.request && a.layer == b.layer && a.epoch == b.epoch &&
           a.key == b.key && a.compressed == b.compressed &&
           b.position >= a.position && b.position - a.position == a.valid_rows;
  }

  void resolve() {
    // Route by the schedule even if a descriptor claims to be a singleton.
    // No status changes until all ready candidates pass. A rejected wave
    // is terminal, so tentative reservations never require rollback.
    std::vector<unsigned> ready;
    for (unsigned j = 0; j < ctas_.size() && !failed_; ++j) {
      const auto &c = ctas_[j];
      const auto &a = grid_[index_][j];
      if (!c.seen || c.status != Status::pending || a.role == 2) continue;
      if (a.role == 1 && !ctas_[a.peer].seen) continue;
      if (!validate(j) ||
          (a.role == 1 && (!validate(a.peer) ||
                           !adjacent(c.desc, ctas_[a.peer].desc)))) {
        fail();
        break;
      }
      ready.push_back(j);
      if (a.role == 1) ready.push_back(a.peer);
    }
    if (failed_) {
      for (auto &c : ctas_)
        if (c.seen && c.status == Status::pending) c.status = Status::failure;
      return;
    }
    for (unsigned j : ready) {
      ctas_[j].status = Status::success;
      ctas_[j].consume = index_ && grid_[index_ - 1][j].role != 3;
    }
  }

  void open() {
    arrived_ = unpublished_ = 0;
    sync_ = Status::pending;
    for (unsigned j = 0; j < ctas_.size(); ++j) {
      ctas_[j] = CTA{};
      if (scheduled(j)) ++unpublished_;
      else ctas_[j].consume = index_ && grid_[index_ - 1][j].role != 3;
    }
  }

  Schedule grid_;
  unsigned rows_, slots_, scratch_, allocation_;
  std::vector<CTA> ctas_;
  std::size_t index_ = 0;
  unsigned arrived_ = 0, unpublished_ = 0;
  Status sync_ = Status::pending;
  bool failed_ = false, changed_ = false;
  Ranges memory_;
  std::map<std::tuple<uint64_t, uint64_t, uint64_t>, Ranges> positions_;
};

}  // namespace andante
