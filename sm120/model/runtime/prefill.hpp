#pragma once

// Conditional throughput study. Native service includes memory. Enforce
// the bandwidth floor on aggregate payload, without adding a second delay.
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
#include <type_traits>
#include <utility>
#include <vector>

namespace andante::sm120::prefill {

struct Tile {
  // Version 4 charges only final drain and data visibility in publication.
  double body, publication, ingress_bytes, consumer_bytes;
};

// Work completes in virtual service time. Writer retirement and request
// joins run on the wall clock, independent of the service policy.
struct Event {
  double due;
  int slot;  // -1 reserves the full native device for one request's preparation.
  int generation;  // Request index for preparation, slot generation otherwise.
  int count;  // -2 ends a clear wait, -1 ends Q, zero ends K, positive counts retire native CTAs.
  double clear_due = 0;  // Wall-clock bound on a Q event carried by the virtual scan clock.
  bool operator>(const Event& other) const {
    return std::tie(due, slot, generation, count) >
           std::tie(other.due, other.slot, other.generation, other.count);
  }
};

struct Slot {
  int request = -1, tile = -1, generation = 0, issued = 0, left = 0;
  bool published = false;
  int producer = -1;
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
  double reads, gathers, prep, l2, dram, spill, consumer_spill;
  int active, computing, sms;
  bool preparing, measured;

  double pressure(double scan, double attention) const {
    return std::max({1.0, (scan + attention + prep) / l2,
                     (spill * scan + consumer_spill * attention + prep) / dram});
  }
};

struct Step {
  double dt, scale;
};

struct CommonService : ServiceClock {
  void setup(const std::vector<Tile>&, int) {}
  Step step(const Load& load, double to_ack) {
    const double scale = load.pressure(load.reads, load.gathers);
    const double dt = std::min(remaining(scale), to_ack);
    advance(dt, scale);
    return {dt, scale};
  }
};

#include "grid.hpp"

// Finite batches record the first legal edge of each handoff. Completion
// includes every native reader. The ID event covers only producer stores.
struct Timeline {
  double prepare = 0, prepared = 0, scan = 0;
  double visible = 0, joined = 0, consume = 0, complete = 0;
};

inline bool grid_version(int version) { return version >= 7 && version <= 10; }

// An experiment may supply another service policy. Admission, dependencies,
// wall-clock events, the measurement window and the v4 record stay common.
template <class Service>
void run(std::istream& in, std::ostream& out, Service& work, int version) {
  int sms, batch, ntiles, rows, parts, overlap, warm, epochs;
  int pack, producers, join_cycles;
  double consumer, ingress_cap, external_cap, spill, consumer_spill, preparation, prepare_bytes;
  require(bool(in >> sms >> batch >> ntiles >> rows >> parts >> overlap
                  >> warm >> epochs >> consumer >> ingress_cap >> external_cap >> spill
                  >> consumer_spill >> pack >> preparation >> prepare_bytes >> producers
                  >> join_cycles));
  constexpr bool grid = std::is_base_of_v<GridService, Service>;
  require(grid_version(version) == grid);
  if (version == 10) require(rows == 8 && ntiles == 128);
  const bool finite = version == 6 || grid;
  require((version == 4 || (finite && warm == 0)) && sms >= 1 && sms <= 256 && batch >= 1 && batch <= 64 &&
          ntiles >= 1 && ntiles <= 256 && (rows == 4 || rows == 8) &&
          parts >= 1 && parts <= 8 && (overlap == 0 || overlap == 1) &&
          warm >= 0 && warm <= 16 && epochs >= 1 && epochs <= 64 &&
          (warm != 0 || epochs == 1) && consumer >= 1 && consumer <= 1e9 &&
          ingress_cap >= 1 && ingress_cap <= 1e6 && external_cap >= 1 &&
          external_cap <= 1e6 && spill >= 0 && spill <= 1 &&
          consumer_spill >= 0 && consumer_spill <= 1 &&
          preparation >= 0 && preparation <= 1e9 && prepare_bytes >= 0 &&
          prepare_bytes <= 1e11 && (preparation >= 1 || (!preparation && !prepare_bytes)) &&
          pack == ntiles && producers == sms && join_cycles > 0);
  if constexpr (grid) {
    require(!preparation);
    work.configure(in, ingress_cap, external_cap, sms, version);
  }
  std::vector<Timeline> trace(batch);
  std::vector<Tile> tiles(ntiles);
  for (auto& t : tiles) {
    require(bool(in >> t.body >> t.publication >> t.ingress_bytes >> t.consumer_bytes));
    require(t.body >= 1 && t.body <= 1e9 && t.publication >= 1 &&
            t.publication <= 1e9 && t.ingress_bytes >= 0 && t.ingress_bytes <= 1e10 &&
            t.consumer_bytes >= 0 && t.consumer_bytes <= 1e10);
  }
  in >> std::ws;
  require(in.eof());

  work.setup(tiles, batch);
  // V7's one accounting token per tile is not a resident CTA. All tokens
  // of a single measured grid run and finish together, including its tail.
  const int ctas = grid ? 1 : rows * parts;
  const int native_limit = grid ? ntiles : sms;
  const int64_t population = int64_t{batch} * ntiles * rows;
  // Each tile writes a private slice of its request's native ID array.
  // The request cursor cannot wrap until its final consumer has retired.
  std::vector<Slot> slots(batch * ntiles);
  std::vector<int> cursor(batch), retired(batch), received(batch);
  std::deque<int> requests, idle, ready;
  std::vector<bool> scanning(producers);
  std::deque<int> unprepared;
  auto replenish = [&](int r) {
    (preparation > 0 ? unprepared : requests).push_back(r);
  };
  bool preparing = false;
  for (int i = 0; i < batch; ++i) replenish(i);
  for (int i = 0; i < producers; ++i) idle.push_back(i);
  Queue publish, pending_joins;
  std::vector<Event> events;
  int live = 0, high = 0, active = 0, computing = 0;
  int eligible = 0, peak_scans = 0;
  int64_t done = 0, start_rows = 0, admissions = 0, reused = 0, joins = 0;
  double tw = 0, tap = 0, reads = 0, gathers = 0;
  double concurrent = 0, pressure = 0, scan_cycles = 0;
  double prep_pressure = 0, consumer_pressure = 0, scan_pressure = 0;
  double first_ready = -1, first_consume = -1, last_ready = -1;

  for (;;) {
    // Complete all returns before allocating anything. Event times denote
    // the first legal reuse edge, one edge after acknowledgement or last use.
    if constexpr (grid) work.now = tw;
    work.retire(events);
    for (const auto& e : events) {
      if (e.slot == -1) {
        require(preparing && !computing && (!finite || !live));
        preparing = false;
        trace[e.generation].prepared = tw;
        requests.push_back(e.generation);
        continue;
      }
      auto& s = slots[e.slot];
      require(s.request >= 0 && s.generation == e.generation);
      const auto& t = tiles[s.tile];
      if constexpr (grid) {
        if (e.count < 0) {
          require(!s.published && scanning[s.producer]);
          work.begin_keys(t, e, reads);
          continue;
        }
      }
      if (e.count == 0) {
        require(!s.published && scanning[s.producer]);
        if constexpr (grid) reads -= work.key_rate(t);
        else reads -= t.ingress_bytes / t.body;
        if (--active == 0) reads = 0;
        if constexpr (grid) work.publish(e, t.publication);
        publish.push({tw + t.publication, e.slot, s.generation, 0});
      } else {
        require(s.published && s.left >= e.count);
        computing -= e.count;
        gathers -= t.consumer_bytes * e.count / (ctas * consumer);
        if (computing == 0) gathers = 0;
        s.left -= e.count;
        if (!s.left) {
          const int r = s.request;
          require(s.issued == ctas);
          s.request = -1;
          --live;
          if (++retired[r] == ntiles) {
            require(cursor[r] == ntiles);
            trace[r].complete = tw;
            done += ntiles * rows;
            if (warm > 0) {
              cursor[r] = retired[r] = 0;
              replenish(r);
            }
          }
        }
      }
    }
    // Launch, Q loading and waiting for heap clear have no K offer.
    // Remove accumulated floating residue as soon as the last K reader exits.
    if constexpr (grid) {
      if (active == work.pending + work.loading) reads = 0;
    }
    collect(publish, tw, events);
    for (const auto& e : events) {
      auto& s = slots[e.slot];
      require(s.generation == e.generation && !s.published && scanning[s.producer]);
      s.published = true;
      // An SM can take another request once its own writes have retired.
      // Only the final writer starts the request-wide completion event.
      scanning[s.producer] = false;
      idle.push_back(s.producer);
      if (++received[s.request] == ntiles) {
        trace[s.request].visible = tw;
        pending_joins.push({tw + join_cycles, s.request * ntiles, s.generation, 0});
      }
    }
    collect(pending_joins, tw, events);
    for (const auto& e : events) {
      const int request = e.slot / ntiles;
      require(received[request] == ntiles);
      for (int i = e.slot; i < e.slot + ntiles; ++i) {
        require(slots[i].published && slots[i].request == request &&
                slots[i].generation == e.generation);
        ready.push_back(i);
      }
      trace[request].joined = tw;
      received[request] = 0;
      ++joins;
      if (first_ready < 0) first_ready = tw;
      last_ready = tw;
    }
    if (warm && tap == 0 && done >= warm * population) {
      tap = tw;
      start_rows = done;
      concurrent = pressure = scan_cycles = 0;
      prep_pressure = consumer_pressure = scan_pressure = 0;
      peak_scans = 0;
    }
    if (done >= start_rows + epochs * population && (warm == 0 || tap > 0)) {
      if (!warm) require(!live && work.empty() && publish.empty() && pending_joins.empty() &&
                         requests.empty() && unprepared.empty() && !preparing &&
                         ready.empty() && joins == batch);
      break;
    }

    // V6 drains the entire preparation queue before the first index.
    // V4 retains the original ordering for archived throughput studies.
    const bool drain = !unprepared.empty() && !eligible && (overlap || live == 0);
    if (drain && !preparing && !computing) {
      const int request = unprepared.front();
      unprepared.pop_front();
      preparing = true;
      trace[request].prepare = tw;
      work.push({preparation, -1, request, 0});
    }
    // The serial control fills a single request over as many producer
    // waves as needed. Overlap can refill from the next prepared request.
    const bool prepared = !finite || (!preparing && unprepared.empty());
    if (prepared && (overlap || (!preparing && !computing && !eligible && ready.empty()))) {
      while (!idle.empty() && !requests.empty() && (overlap || live < ntiles)) {
        const int sm = idle.front(), r = requests.front();
        idle.pop_front();
        require(!scanning[sm] && cursor[r] < ntiles);
        const int id = r * ntiles + cursor[r];
        auto& s = slots[id];
        require(s.request < 0);
        if (s.generation) ++reused;
        if (cursor[r] == 0) trace[r].scan = tw;
        s = {r, cursor[r]++, s.generation + 1, 0, ctas, false, sm};
        if (cursor[r] == ntiles) requests.pop_front();
        scanning[sm] = true;
        const auto& t = tiles[s.tile];
        if constexpr (grid) {
          work.begin(t, id, s.generation, reads);
        } else {
          work.push({t.body, id, s.generation, 0});
          reads += t.ingress_bytes / t.body;
        }
        ++active;
        ++admissions;
        high = std::max(high, ++live);
      }
    }
    if (!preparing && !drain && (overlap || (active == 0 && publish.empty() && pending_joins.empty()))) {
      // Admit one whole request at a time. The last partial CTA wave
      // still owns the native device after its final tile has issued.
      if (!computing && !eligible && !ready.empty()) {
        trace[slots[ready.front()].request].consume = tw;
        eligible = ntiles;
      }
      require(static_cast<int>(ready.size()) >= eligible);
      while (eligible && computing < native_limit) {
        const int id = ready.front();
        auto& s = slots[id];
        require(s.published && s.issued < ctas);
        const int count = std::min(native_limit - computing, ctas - s.issued);
        computing += count;
        s.issued += count;
        gathers += tiles[s.tile].consumer_bytes * count / (ctas * consumer);
        work.push({consumer, id, s.generation, count});
        if (s.issued == ctas) {
          ready.pop_front();
          --eligible;
        }
        if (first_consume < 0) first_consume = tw;
      }
    }

    require(!work.empty() || !publish.empty() || !pending_joins.empty());
    require(live <= static_cast<int>(slots.size()) && active <= producers && computing <= native_limit);
    // Private output slices leave no producer blocked on slot availability.
    require(active + static_cast<int>(publish.size() + idle.size()) == producers);
    // A stress case can exceed the observed solo rate even in isolation.
    // Charge that excess once and retain every byte of the requested payload.
    const double prep_rate = preparing ? prepare_bytes / preparation : 0;
    const double next_ack = std::min(publish.empty() ? INFINITY : publish.top().due,
                                     pending_joins.empty() ? INFINITY : pending_joins.top().due);
    const double to_ack = next_ack - tw;
    const auto [dt, scale] = work.step({reads, gathers, prep_rate, ingress_cap, external_cap,
        spill, consumer_spill, active, computing, sms, preparing, !warm || tap > 0}, to_ack);
    require(dt >= 0 && std::isfinite(dt));
    if (active && (computing || preparing)) concurrent += dt;
    if (dt > 0) {
      // Only scans with a positive residency in the measured window count.
      peak_scans = std::max(peak_scans, active);
      scan_cycles += active * dt;
    }
    pressure += dt - dt / scale;
    if (preparing) prep_pressure += dt - dt / scale;
    if constexpr (grid) {
      if (computing) consumer_pressure += dt - dt / work.main_scale;
      if (active) scan_pressure += dt - dt / work.scan_scale;
    } else {
      if (computing) consumer_pressure += dt - dt / scale;
      if (active) scan_pressure += dt - dt / scale;
    }
    tw = to_ack <= dt ? next_ack : std::min(next_ack, tw + dt);
  }

  require(tw > tap && done > start_rows && first_consume >= first_ready);
  out << std::setprecision(16)
      << "{\"cycles\":" << tw - tap << ",\"completed_rows\":" << done - start_rows
      << ",\"start_cycle\":" << tap << ",\"end_cycle\":" << tw
      << ",\"first_ready\":" << first_ready << ",\"last_ready\":" << last_ready
      << ",\"first_consume\":" << first_consume << ",\"peak_slots\":" << high
      << ",\"peak_scans\":" << peak_scans << ",\"scan_cycles\":" << scan_cycles
      << ",\"joins\":" << joins << ",\"admissions\":" << admissions << ",\"reused\":" << reused
      << ",\"concurrent_cycles\":" << concurrent << ",\"pressure_cycles\":" << pressure
      << ",\"slot_blocked_sm_cycles\":0";
  if constexpr (grid) work.report(out);
  if (finite) {
    out << ",\"prep_pressure\":" << prep_pressure
        << ",\"consumer_pressure\":" << consumer_pressure
        << ",\"scan_pressure\":" << scan_pressure;

    out << ",\"timeline\":[";
    for (int i = 0; i < batch; ++i) {
      const auto& r = trace[i];
      require(r.prepare <= r.prepared && r.prepared <= trace.back().prepared &&
              trace.back().prepared <= r.scan && (overlap || i == 0 || trace[i - 1].complete <= r.scan) &&
              r.scan < r.visible && r.visible < r.joined && r.joined <= r.consume &&
              r.consume < r.complete && r.complete <= tw);
      if (i) out << ',';
      out << "{\"prepare\":" << r.prepare
          << ",\"prepared\":" << r.prepared << ",\"scan\":" << r.scan
          << ",\"visible\":" << r.visible << ",\"joined\":" << r.joined
          << ",\"consume\":" << r.consume << ",\"complete\":" << r.complete << '}';
    }
    out << ']';
  }
  out << "}\n";
}

inline int read_version(std::istream& in) {
  int version;
  require(bool(in >> version));
  return version;
}

template <class Service>
void run(std::istream& in, std::ostream& out, Service& work) {
  run(in, out, work, read_version(in));
}

inline void run(std::istream& in, std::ostream& out) {
  const int version = read_version(in);
  if (grid_version(version)) {
    GridService work;
    run(in, out, work, version);
  } else {
    CommonService work;
    run(in, out, work, version);
  }
}

}  // namespace andante::sm120::prefill
