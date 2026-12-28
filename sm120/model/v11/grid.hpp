#pragma once

#include "ports.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace andante::v11::pf {

struct Tile {
  double body, publication, ingress_bytes;
};

// Work completes in virtual service time. Writer retirement and request
// joins run on the wall clock, independent of the service policy.
struct Event {
  double due;
  int slot;
  int count;  // -2 ends a clear wait, -1 ends Q, zero ends K, positive ends a native grid.
  double clear_due = 0;  // Wall-clock bound on a Q event carried by the virtual scan clock.
  bool operator>(const Event& other) const {
    return std::tie(due, slot, count) >
           std::tie(other.due, other.slot, other.count);
  }
};

// Two clock conversions can place an exact collision on adjacent FP values.
// Keep strict heap order. Resolve a batch at the current edge by slot number.
using Queue = std::priority_queue<Event, std::vector<Event>, std::greater<Event>>;
inline void collect(Queue& queue, double now, std::vector<Event>& events) {
  events.clear();
  const double tolerance = std::max(1.0, now) * 8 * std::numeric_limits<double>::epsilon();
  while (!queue.empty() && queue.top().due <= now + tolerance) {
    events.push_back(queue.top());
    queue.pop();
  }
  if (events.size() > 1) {
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
      return a.slot < b.slot;
    });
  }
}

inline void require(bool ok) {
  if (!ok) throw std::runtime_error("invalid prefill record or schedule invariant");
}

// One virtual clock per independently progressing class of work. Relative
// durations enter at push. Keep absolute deadlines and snap to exact edges.
struct ServiceClock {
  Queue tasks;
  double now = 0;

  bool empty() const { return tasks.empty(); }
  void push(Event e) {
    e.due += now;
    tasks.push(e);
  }
  void retire(std::vector<Event>& events) { collect(tasks, now, events); }
  double remaining(double scale) const {
    return empty() ? INFINITY : (tasks.top().due - now) * scale;
  }
  void advance(double dt, double scale) {
    const double next = empty() ? INFINITY : tasks.top().due;
    now = remaining(scale) <= dt ? next : std::min(next, now + dt / scale);
  }
};

struct Load {
  double reads, gathers, l2, dram;
  int active, sms;
  double spill = 0, consumer_spill = 0;
};

struct Step {
  double dt, scale;
};

// Writers take priority on both links only during the eight export windows.
// All remaining traffic uses source-count grants and the Ports limit.
struct GridService {
  ServiceClock scan, main;
  Queue writers, launches;
  double launch = 0, preload = 0, query = 0, clear = 0;
  // Pending tiles are launching or waiting only for local heap clear.
  int pending = 0, loading = 0;
  double key_cycles(const Tile& t) const {
    return t.body - launch - std::max(preload, clear);
  }
  double key_rate(const Tile& t) const {
    return (t.ingress_bytes - query) / key_cycles(t);
  }
  std::vector<Event> scratch;
  double now = 0, id_bytes = 0, ack = 0;
  int writing = 0;
  static constexpr int windows = 8;
  double row_gap = 0;
  double scan_scale = 1, main_scale = 1;
  double scan_l2 = 0, scan_dram = 0, main_l2 = 0, main_dram = 0, stores = 0;
  double peak_l2 = 0, peak_dram = 0, l2_busy = 0, dram_busy = 0;
  double scan_alone = 0, scan_joint = 0, main_alone = 0, main_joint = 0;

  void configure(std::istream& in, double l2, double dram, int sms) {
    require(bool(in >> id_bytes >> ack >> launch >> preload >> query));
    require(ack >= 1 && ack <= 1e8 && 2 * sms < std::min(l2, dram));
    require(launch >= 1 && preload >= 1 && (query == 8 * 32 * 72 || query == 8 * 64 * 72));
    const double k = id_bytes / (4 * windows);
    require(k == 512 || k == 2048);
    clear = 2 * k;
    // The first row spends 9K+130 clocks sorting. Later rows also have
    // one handoff edge after the preceding row's final transfer.
    row_gap = 9 * k + 131;
  }
  void setup(const std::vector<Tile>& tiles) const {
    const double sorting = windows * row_gap - 1;
    for (const auto& t : tiles)
      require(t.publication >= ack + id_bytes / 2 + sorting && key_cycles(t) > 0 &&
              t.ingress_bytes > query);
  }
  bool empty() const {
    return scan.empty() && main.empty() && writers.empty() && launches.empty() && !pending && !loading;
  }
  void begin(int slot) {
    launches.push({now + launch, slot, -1});
    ++pending;
  }
  void begin_keys(const Tile& t, const Event& e, double& reads) {
    if (e.count == -1) {
      require(loading > 0);
      --loading;
      // Only Q consumes bandwidth. If it finishes first, park this tile
      // until clear completes on the wall clock, even if other scans slow.
      if (now < e.clear_due) {
        launches.push({e.clear_due, e.slot, -2});
        ++pending;
        return;
      }
    } else {
      require(e.count == -2);
    }
    scan.push({key_cycles(t), e.slot, 0});
    reads += key_rate(t);
  }
  void publish(const Event& e, double duration) {
    // One 32-bit ID every two edges. The last row ends at the beginning
    // of the visibility wait. No bandwidth is held during intervening sorts.
    const double width = id_bytes / (2 * windows);
    const double first = now + (duration - (ack + id_bytes / 2 + (windows - 1) * row_gap));
    for (int row = 0; row < windows; ++row) {
      const double start = first + row * (width + row_gap);
      writers.push({start, e.slot, 1});
      writers.push({start + width, e.slot, -1});
    }
  }
  void retire(std::vector<Event>& events) {
    collect(writers, now, scratch);
    for (const auto& e : scratch) writing += e.count;
    require(writing >= 0);
    scan.retire(events);
    collect(launches, now, scratch);
    for (const auto& e : scratch) {
      --pending;
      if (e.count == -2) {
        events.push_back(e);
      } else {
        ++loading;
        scan.push({preload, e.slot, -1, now + clear});
      }
    }
    main.retire(scratch);
    events.insert(events.end(), scratch.begin(), scratch.end());
  }

  using Grant = std::pair<double, double>;
  static Grant grants(double x, double y, double a, double b,
                      int scan_sources, int main_sources) {
    auto fill = [](double r, double d, double u, double v) {
      return std::min({1., r ? (1 - u) / r : 1., d ? (1 - v) / d : 1.});
    };
    const double i = std::max(x, y), m = std::max(a, b);
    if (!i || !m || (x + a <= 1 && y + b <= 1))
      return {fill(x, y, 0, 0), fill(a, b, 0, 0)};
    // Raise each aggregate L2 rate in proportion to its source count.
    // x and a are L2 rates normalized by the same remaining link capacity.
    const bool sources = scan_sources && main_sources;
    const double di = sources ? x / scan_sources : i;
    const double dm = sources ? a / main_sources : m;
    const double cap = 1 / std::max(x / di + a / dm, y / di + b / dm);
    if (di <= cap) {
      const double f = fill(x, y, 0, 0);
      return {f, std::max(0., fill(a, b, x * f, y * f))};
    }
    if (dm <= cap) {
      const double f = fill(a, b, 0, 0);
      return {std::max(0., fill(x, y, a * f, b * f)), f};
    }
    return {cap / di, cap / dm};
  }

  Step step(const Load& load, double to_ack, double main_budget) {
    require(writing + load.active <= load.sms);
    const double w = 2. * writing;
    require(pending >= 0 && loading >= 0 && pending + loading <= load.active);
    const double q = loading ? loading * query / preload : 0;
    const double k = std::max(0., load.reads);
    const double x = k + q, y = k * load.spill + q;
    const double a = std::max(0., load.gathers), b = a * load.consumer_spill;
    const double solo = 1 / std::max({1., x / (load.l2 - w), y / (load.dram - w)});
    const double alone = 1 / std::max({1., a / load.l2, b / load.dram});
    const double ix = x / (load.l2 - w), iy = y / (load.dram - w);
    const double ax = a / (load.l2 - w), ay = b / (load.dram - w);
    const auto hard = grants(ix, iy, ax, ay, load.active - pending, load.sms);
    const auto [f, g] = ports(hard, ix, iy, ax, ay);
    require(f <= hard.first && g <= hard.second);
    require(f >= 0 && g >= 0 && f <= 1 && g <= 1);
    scan_scale = f ? 1 / f : INFINITY;
    main_scale = g ? 1 / g : INFINITY;
    const double next = writers.empty() ? INFINITY : writers.top().due;
    const double issued = launches.empty() ? INFINITY : launches.top().due;
    const double dt = std::min({to_ack, next - now, issued - now,
                               scan.remaining(scan_scale), main.remaining(main_scale),
                               main_budget * main_scale});
    require(std::isfinite(dt) && dt >= 0);
    const double l = (w + x * f + a * g) / load.l2;
    const double d = (w + y * f + b * g) / load.dram;
    require(l <= 1 + 1e-10 && d <= 1 + 1e-10);
    peak_l2 = std::max(peak_l2, l);
    peak_dram = std::max(peak_dram, d);
    if (l >= 1 - 1e-10) l2_busy += dt;
    if (d >= 1 - 1e-10) dram_busy += dt;
    scan_l2 += dt * x * f;
    scan_dram += dt * y * f;
    main_l2 += dt * a * g;
    main_dram += dt * b * g;
    stores += dt * w;
    // Compare the actual progress in this interval with the time needed
    // for that much work at the solo rate (including reserved ID writes).
    scan_alone += dt * f * (1 / solo - 1);
    scan_joint += dt * (1 - f / solo);
    main_alone += dt * g * (1 / alone - 1);
    main_joint += dt * (1 - g / alone);
    scan.advance(dt, scan_scale);
    main.advance(dt, main_scale);
    return {dt, std::max(scan_scale, main_scale)};
  }

  void report(std::ostream& out) const {
    require(!writing && empty());
    out << ",\"scan_l2\":" << scan_l2 << ",\"scan_dram\":" << scan_dram
        << ",\"main_l2\":" << main_l2 << ",\"main_dram\":" << main_dram
        << ",\"stores\":" << stores << ",\"peak_l2\":" << peak_l2
        << ",\"peak_dram\":" << peak_dram << ",\"l2_busy\":" << l2_busy
        << ",\"dram_busy\":" << dram_busy << ",\"scan_alone\":" << scan_alone
        << ",\"scan_joint\":" << scan_joint
        << ",\"main_alone\":" << main_alone << ",\"main_joint\":" << main_joint;
  }
};

}  // namespace andante::v11::pf
