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
#include <vector>

namespace andante::sm120::prefill {

struct Tile {
  // Version 4 charges only final drain and data visibility in publication.
  double body, publication, ingress_bytes, consumer_bytes;
};

// tc and tw are the virtual service clock and elapsed wall clock. Scan and
// consumer work share tc. Writer retirement and request joins run on tw.
struct Event {
  double due;
  int slot;  // -1 reserves the full native device for one request's preparation.
  int generation;  // Request index for preparation, slot generation otherwise.
  int count;  // Zero marks a scan completion. Positive counts retire native CTAs.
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

inline void run(std::istream& in, std::ostream& out) {
  int version, sms, batch, ntiles, rows, parts, overlap, warm, epochs;
  double consumer, ingress_cap, external_cap, spill;
  require(bool(in >> version >> sms >> batch >> ntiles >> rows >> parts >> overlap
                  >> warm >> epochs >> consumer >> ingress_cap >> external_cap >> spill));
  require((version >= 1 && version <= 4) && sms >= 1 && sms <= 256 && batch >= 1 && batch <= 64 &&
          ntiles >= 1 && ntiles <= 256 && (rows == 4 || rows == 8) &&
          parts >= 1 && parts <= 8 && (overlap == 0 || overlap == 1) &&
          warm >= 0 && warm <= 16 && epochs >= 1 && epochs <= 64 &&
          (warm != 0 || epochs == 1) && consumer >= 1 && consumer <= 1e9 &&
          ingress_cap >= 1 && ingress_cap <= 1e6 && external_cap >= 1 &&
          external_cap <= 1e6 && spill >= 0 && spill <= 1);
  // Version 1 is the original all-consumer-bytes-external stress test.
  // Version 2 controls the independent DRAM fraction of consumer L2 offers.
  double consumer_spill = 1;
  int pack = 1;
  // Version 3 admits one contiguous pack at a time and waits for its own
  // publications. Any complete pack can run ahead of a delayed one.
  const bool local = version >= 3;
  const bool join_request = version == 4;
  if (version >= 2) {
    require(bool(in >> consumer_spill >> pack));
    require(consumer_spill >= 0 && consumer_spill <= 1 && pack > 0 &&
            (local || pack <= sms) && ntiles % pack == 0);
  }
  int producers = sms;
  double preparation = 0, prepare_bytes = 0;
  if (local) {
    require(bool(in >> preparation >> prepare_bytes >> producers));
    require(producers > 0 && producers <= sms);
    require(preparation >= 0 && preparation <= 1e9 && prepare_bytes >= 0 &&
            prepare_bytes <= 1e11 && (preparation >= 1 || (!preparation && !prepare_bytes)));
  }
  int join_cycles = 0;
  if (join_request) {
    require(pack == ntiles && producers == sms);
    require(bool(in >> join_cycles) && join_cycles > 0);
  }
  std::vector<Tile> tiles(ntiles);
  for (auto& t : tiles) {
    require(bool(in >> t.body >> t.publication >> t.ingress_bytes >> t.consumer_bytes));
    require(t.body >= 1 && t.body <= 1e9 && t.publication >= 1 &&
            t.publication <= 1e9 && t.ingress_bytes >= 0 && t.ingress_bytes <= 1e10 &&
            t.consumer_bytes >= 0 && t.consumer_bytes <= 1e10);
  }
  in >> std::ws;
  require(in.eof());

  const int ctas = rows * parts;
  // A direct output slice per tile lets a serialized group span several
  // waves of producers. Earlier versions require the cohort to fit at once.
  const int cohort = local ? pack : sms / pack * pack;
  const int64_t population = int64_t{batch} * ntiles * rows;
  // Versions 3 and 4 write directly to the request's contiguous native ID array.
  // The request cursor cannot wrap until its final consumer has retired.
  std::vector<Slot> slots(local ? batch * ntiles : 2 * sms);
  std::vector<int> cursor(batch), retired(batch);
  std::vector<int> received(local ? batch * ntiles / pack : 0);
  std::deque<int> requests, idle, ready;
  std::vector<bool> scanning(producers), queued(producers, true);
  std::deque<int> unprepared;
  auto replenish = [&](int r) {
    (preparation > 0 ? unprepared : requests).push_back(r);
  };
  bool preparing = false;
  for (int i = 0; i < batch; ++i) replenish(i);
  for (int i = 0; i < producers; ++i) idle.push_back(i);
  Queue work, publish, pending_joins;
  std::vector<Event> events;
  int live = 0, high = 0, active = 0, computing = 0;
  int eligible = 0, peak_scans = 0;
  int64_t done = 0, start_rows = 0, admissions = 0, reused = 0, joins = 0;
  double tc = 0, tw = 0, tap = 0, reads = 0, gathers = 0;
  double concurrent = 0, pressure = 0, blocked = 0, scan_cycles = 0;
  double first_ready = -1, first_consume = -1, last_ready = -1;
  auto offer = [&](int sm) {
    if (!scanning[sm] && !queued[sm] &&
        (local || slots[2*sm].request < 0 || slots[2*sm+1].request < 0)) {
      idle.push_back(sm);
      queued[sm] = true;
    }
  };
  auto mark_ready = [&]() {
    if (first_ready < 0) first_ready = tw;
    last_ready = tw;
  };
  auto release_group = [&](int group) {
    require(received[group] == pack);
    const int first = group * pack;
    for (int i = first; i < first + pack; ++i) {
      require(slots[i].published && slots[i].request == first / ntiles &&
              slots[i].generation == slots[first].generation);
      ready.push_back(i);
    }
    received[group] = 0;
  };

  for (;;) {
    // Complete all returns before allocating anything. Event times denote
    // the first legal reuse edge, one edge after acknowledgement or last use.
    collect(work, tc, events);
    for (const auto& e : events) {
      if (e.slot == -1) {
        require(preparing && !computing);
        preparing = false;
        requests.push_back(e.generation);
        continue;
      }
      auto& s = slots[e.slot];
      require(s.request >= 0 && s.generation == e.generation);
      const auto& t = tiles[s.tile];
      if (e.count == 0) {
        require(!s.published && scanning[s.producer]);
        reads -= t.ingress_bytes / t.body;
        if (--active == 0) reads = 0;
        publish.push({tw + t.publication, e.slot, s.generation, 0});
      } else {
        require(s.published && s.left >= e.count);
        computing -= e.count;
        gathers -= t.consumer_bytes * e.count / (ctas * consumer);
        if (computing == 0) gathers = 0;
        // Every part of a row must finish before that row counts.
        const int before = (ctas - s.left) / parts;
        s.left -= e.count;
        // Request-local schedules measure whole retirements at the E5 boundary.
        if (!local) done += (ctas - s.left) / parts - before;
        if (!s.left) {
          const int r = s.request;
          require(s.issued == ctas);
          s.request = -1;
          --live;
          if (!local) offer(s.producer);
          if (++retired[r] == ntiles) {
            require(cursor[r] == ntiles);
            if (local) done += ntiles * rows;
            if (warm > 0) {
              cursor[r] = retired[r] = 0;
              replenish(r);
            }
          }
        }
      }
    }
    collect(publish, tw, events);
    for (const auto& e : events) {
      auto& s = slots[e.slot];
      require(s.generation == e.generation && !s.published && scanning[s.producer]);
      s.published = true;
      if (!local) {
        ready.push_back(e.slot);
      } else {
        const int group = e.slot / pack;
        if (++received[group] == pack) {
          // The final writer starts one join. The producer can already take
          // another request. Generation checks are simulator bookkeeping.
          if (join_request)
            pending_joins.push({tw + join_cycles, group * pack, s.generation, 0});
          else
            release_group(group);
        }
      }
      scanning[s.producer] = false;
      offer(s.producer);
      if (!join_request) mark_ready();
    }
    collect(pending_joins, tw, events);
    for (const auto& e : events) {
      require(slots[e.slot].generation == e.generation);
      release_group(e.slot / pack);
      ++joins;
      mark_ready();
    }
    if (warm && tap == 0 && done >= warm * population) {
      tap = tw;
      start_rows = done;
      concurrent = pressure = blocked = scan_cycles = 0;
      peak_scans = 0;
    }
    if (done >= start_rows + epochs * population && (warm == 0 || tap > 0)) {
      if (!warm) require(!live && work.empty() && publish.empty() && pending_joins.empty() &&
                         requests.empty() && unprepared.empty() && !preparing &&
                         ready.empty() && (!join_request || joins == batch));
      break;
    }

    // Preparation takes priority at native grid boundaries. Finish the
    // current grid and its outstanding CTAs before dispatching another.
    const bool drain = !unprepared.empty() && !eligible && (overlap || live == 0);
    if (drain && !preparing && !computing) {
      const int request = unprepared.front();
      unprepared.pop_front();
      preparing = true;
      work.push({tc + preparation, -1, request, 0});
    }
    // P2 serializes scan and attention cohorts. P3 permits independent
    // scans while the native device runs preparation or attention.
    const bool filling = local && live < cohort && !computing && !eligible && ready.empty();
    if (overlap || (!preparing && (live == 0 || filling))) {
      while (!idle.empty() && !requests.empty() && (overlap || live < cohort)) {
        const int sm = idle.front(), r = requests.front();
        idle.pop_front();
        requests.pop_front();
        queued[sm] = false;
        const int id = local ? r * ntiles + cursor[r] : 2*sm + (slots[2*sm].request >= 0);
        auto& s = slots[id];
        require(!scanning[sm] && s.request < 0 && cursor[r] < ntiles);
        if (s.generation) ++reused;
        s = {r, cursor[r]++, s.generation + 1, 0, ctas, false, sm};
        if (cursor[r] < ntiles) {
          // A partial group has priority, even if only one producer is free.
          if (local && cursor[r] % pack) requests.push_front(r);
          else requests.push_back(r);
        }
        scanning[sm] = true;
        const auto& t = tiles[s.tile];
        work.push({tc + t.body, id, s.generation, 0});
        reads += t.ingress_bytes / t.body;
        ++active;
        ++admissions;
        high = std::max(high, ++live);
      }
    }
    if (!preparing && !drain && (overlap || (active == 0 && publish.empty() && pending_joins.empty()))) {
      // A native grid can require a minimum number of ready rows. P2 has
      // its own whole-cohort gate. Account for a partly issued first tile.
      const int waiting = static_cast<int>(ready.size()) - eligible;
      require(waiting >= 0);
      require(overlap || waiting % pack == 0);
      if (local) {
        // One native grid at a time. Other requests can still be indexing.
        if (!computing && !eligible && waiting >= pack) eligible = pack;
      } else {
        eligible += waiting / pack * pack;
      }
      while (eligible && computing < sms) {
        const int id = ready.front();
        auto& s = slots[id];
        require(s.published && s.issued < ctas);
        const int count = std::min(sms - computing, ctas - s.issued);
        computing += count;
        s.issued += count;
        gathers += tiles[s.tile].consumer_bytes * count / (ctas * consumer);
        work.push({tc + consumer, id, s.generation, count});
        if (s.issued == ctas) {
          ready.pop_front();
          --eligible;
        }
        if (first_consume < 0) first_consume = tw;
      }
    }

    require(!work.empty() || !publish.empty() || !pending_joins.empty());
    require(live <= static_cast<int>(slots.size()) && active <= producers && computing <= sms);
    // A stress case can exceed the observed solo rate even in isolation.
    // Charge that excess once and retain every byte of the requested payload.
    const double prep_rate = preparing ? prepare_bytes / preparation : 0;
    const double scale = std::max({1.0, (reads + gathers + prep_rate) / ingress_cap,
        (spill * reads + consumer_spill * gathers + prep_rate) / external_cap});
    const double next_work = work.empty() ? INFINITY : work.top().due;
    const double next_ack = std::min(publish.empty() ? INFINITY : publish.top().due,
                                     pending_joins.empty() ? INFINITY : pending_joins.top().due);
    const double to_work = (next_work - tc) * scale;
    const double to_ack = next_ack - tw;
    const double dt = std::min(to_work, to_ack);
    require(dt >= 0 && std::isfinite(dt));
    if (active && (computing || preparing)) concurrent += dt;
    if (local && dt > 0) {
      // Only scans with a positive residency in the measured window count.
      peak_scans = std::max(peak_scans, active);
      scan_cycles += active * dt;
    }
    if (overlap && !requests.empty())
      blocked += dt * (producers - active - static_cast<int>(publish.size() + idle.size()));
    pressure += dt - dt / scale;
    tc = to_work <= to_ack ? next_work : std::min(next_work, tc + dt / scale);
    tw = to_ack <= to_work ? next_ack : std::min(next_ack, tw + dt);
  }

  require(tw > tap && done > start_rows && first_consume >= first_ready);
  out << std::setprecision(16)
      << "{\"cycles\":" << tw - tap << ",\"completed_rows\":" << done - start_rows
      << ",\"start_cycle\":" << tap << ",\"end_cycle\":" << tw
      << ",\"first_ready\":" << first_ready << ",\"last_ready\":" << last_ready
      << ",\"first_consume\":" << first_consume << ",\"peak_slots\":" << high;
  if (local) {
    out << ",\"peak_scans\":" << peak_scans << ",\"scan_cycles\":" << scan_cycles;
  }
  if (join_request) out << ",\"joins\":" << joins;
  out << ",\"admissions\":" << admissions << ",\"reused\":" << reused
      << ",\"concurrent_cycles\":" << concurrent << ",\"pressure_cycles\":" << pressure
      << ",\"slot_blocked_sm_cycles\":" << blocked << "}\n";
}

}  // namespace andante::sm120::prefill
