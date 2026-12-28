#pragma once

// Abstract set mapping. All streams select the same sets; sample before
// eviction, not after deduplication. Address units at this interface are bytes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace andante::v11 {
using u64 = uint64_t;
using u32 = uint32_t;
constexpr u64 MiB = 1024 * 1024;
inline void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}
struct Config {
  u32 mib = 96, ways = 16, stride = 128, seed = 13;
  u32 merge = 32, mshrs = 16384;
  double latency = 852;
};

struct Stats {
  u64 reads = 0, writes = 0, fills = 0, hits = 0, joined = 0, retries = 0;
  u64 evicted = 0, dirty = 0;
  double miss() const { return reads ? double(fills) / reads : 0; }
};

inline u32 mix(u32 x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}

// Stripe translation permutes all sets once per cache-way-sized region.
// Rotate sampled positions across stripes to avoid aliasing fixed records.
struct Layout {
  Config c;
  u32 sets;
  explicit Layout(Config cfg) : c(cfg) {
    check(c.mib && c.mib <= 1024 && c.ways && c.ways <= 64 && c.stride &&
          c.merge && c.mshrs >= c.stride && c.latency > 0 && c.latency <= 1e6, "cache parameters");
    sets = c.mib * MiB / (128 * c.ways);
    check(sets % c.stride == 0 && u64(sets)*128*c.ways == c.mib*MiB, "nonintegral sets");
  }
  // Disjoint request arenas preserve the sample phase. Translate the selected
  // set as well, so a replicated template does not imply identical conflicts.
  u32 rotation(u64 stripe) const {
    u64 span = (24ull<<30)/(128*sets);
    return (mix(static_cast<u32>(stripe%span) ^ c.seed) + 5632*(stripe/span)) % sets;
  }
  u32 bucket(u64 line) const {
    u32 set = (line % sets + rotation(line / sets)) % sets;
    check(set % c.stride == 0, "unsampled set");
    return set / c.stride;
  }
  // Emit only touched sectors in selected sets, including partial end lines.
  template <class Emit>
  void span(u64 addr, u64 size, Emit emit) const {
    if (!size) return;
    u64 end = addr + size, last = (end - 1) / 128;
    for (u64 start = addr / 128; start <= last;) {
      u64 stripe = start / sets;
      u64 stop = std::min(last+1, (stripe+1)*sets);
      u32 phase = (start + rotation(stripe)) % c.stride;
      for (u64 line = start + (phase ? c.stride - phase : 0); line < stop; line += c.stride) {
        int lo = line == addr/128 ? (addr%128)/32 : 0;
        int hi = line == last ? ((end-1)%128)/32 : 3;
        emit(line, ((2u << hi)-1) & (15u << lo));
      }
      start = stop;
    }
  }
};

struct Line {
  u64 tag = UINT64_MAX, stamp = 0;
  u32 mask = 0, dirty = 0;
  std::array<double,4> due{};
  std::array<u32,4> waiters{};
  double reusable() const { return *std::max_element(due.begin(), due.end()); }
};

// Whole-sector writes allocate without fetching, with dirty victim accounting.
// The pending queue is pooled across the sampled banks. A full table retries
// at the first free time; a full merge list waits for that sector to arrive.
// Delay counters are diagnostics. Do not add queue time to solo floors.
struct Cache {
  Layout map;
  std::vector<Line> lines;
  std::queue<double> pending;
  double now = 0, input_time = 0, queue_delay = 0;
  u64 sequence = 0, blocked = 0;
  explicit Cache(Config cfg) : map(cfg), lines(map.sets/cfg.stride*cfg.ways) {}
  void advance(double time) {
    now = std::max(now, time);
    while (!pending.empty() && pending.front() <= now) pending.pop();
  }
  void access(double time, u64 address_line, u32 mask, bool store, Stats &s) {
    check(time >= input_time && mask && mask <= 15, "access order/mask");
    input_time = time;
    const auto &cfg = map.c;
    int n = __builtin_popcount(mask);
    (store ? s.writes : s.reads) += n;
    advance(time);
    Line *first = lines.data() + map.bucket(address_line)*cfg.ways;
    Line *entry = nullptr, *victim = nullptr;
    double earliest = INFINITY;
    for (auto p=first; p!=first+cfg.ways; ++p) {
      if (p->tag == address_line) { entry=p; break; }
      if (p->tag == UINT64_MAX) { victim=p; break; }
      double due = p->reusable();
      earliest = std::min(earliest,due);
      if (due<=now && (!victim || p->stamp<victim->stamp)) victim=p;
    }
    if (!entry) {
      if (!victim) {
        ++blocked;
        queue_delay += earliest-now;
        advance(earliest);
        for (auto p=first;p!=first+cfg.ways;++p)
          if (p->reusable()<=now && (!victim || p->stamp<victim->stamp)) victim=p;
      }
      check(victim,"no victim");
      s.evicted += __builtin_popcount(victim->mask);
      s.dirty += __builtin_popcount(victim->dirty);
      *victim = Line{};
      victim->tag = address_line;
      victim->stamp = ++sequence;
      entry = victim;
    } else entry->stamp = ++sequence;
    auto &v = *entry;
    for (int i=0;i<4;++i) {
      u32 bit = 1u<<i;
      if (!(bit & mask)) continue;
      if (store) {
        v.mask |= bit;
        v.dirty |= bit;
        v.due[i] = 0;
      } else if ((v.mask & bit) && v.due[i]<=now) ++s.hits;
      else if (v.mask & bit) {
        // A retry after fill sees a resident sector. No second DRAM read.
        if (v.waiters[i] >= cfg.merge) ++s.retries;
        else { ++v.waiters[i]; ++s.joined; }
      } else {
        if (pending.size() >= cfg.mshrs/cfg.stride) {
          ++blocked;
          queue_delay += pending.front()-now;
          advance(pending.front());
        }
        ++s.fills;
        v.mask |= bit;
        v.due[i] = now + cfg.latency;
        v.waiters[i] = 1;
        pending.push(now+cfg.latency);
      }
    }
  }
};
} // namespace andante::v11
