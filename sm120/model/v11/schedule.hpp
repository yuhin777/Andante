#pragma once

#include "feedback.hpp"
#include <deque>

namespace andante::v11::pf {

// One entry per prepared request. The grid waits for every ID write and
// owns the native device through completion of its last partial wave.
struct Timeline {
  double scan = 0, visible = 0, joined = 0, consume = 0, complete = 0;
};

inline void run(std::istream& in, std::ostream& out, Coupled& work) {
  constexpr int sms = 170;
  int batch, overlap, join_cycles;
  double consumer, l2, dram;
  require(bool(in >> batch >> overlap >> consumer >> l2 >> dram >> join_cycles));
  require(batch >= 1 && batch <= 16 && (overlap == 0 || overlap == 1) && join_cycles > 0 &&
          consumer >= 1 && consumer <= 1e9 && l2 >= 1 && l2 <= 1e6 && dram >= 1 && dram <= 1e6);
  work.configure(in, l2, dram, sms);
  std::vector<Tile> records(tiles);
  for (auto& t : records) {
    require(bool(in >> t.body >> t.publication >> t.ingress_bytes));
    require(t.body >= 1 && t.body <= 1e9 && t.publication >= 1 && t.publication <= 1e9);
  }
  in >> std::ws;
  require(in.eof());
  work.setup(records, batch);

  // Keep the original sum over equal tile shares for reproducible floating
  // point offers. One event represents the whole nonpreemptive Main grid.
  double main_rate = 0;
  for (int i = 0; i < tiles; ++i) main_rate += (work.main_bytes / tiles) / consumer;

  std::vector<Timeline> trace(batch);
  std::vector<int> received(batch);
  std::deque<int> ready;
  Queue publish, pending_joins;
  std::vector<Event> events;
  int live = 0, high = 0, active = 0, peak_scans = 0;
  int completed = 0, admissions = 0, joins = 0;
  double reads = 0, concurrent = 0, pressure = 0, scan_cycles = 0;
  double consumer_pressure = 0, scan_pressure = 0;
  double first_ready = -1, first_consume = -1, last_ready = -1;
  double& now = work.now;

  for (;;) {
    // Retire first. A completed scan starts publication, but its SM
    // cannot accept another tile until all of that writer's stores retire.
    work.retire(events);
    for (const auto& e : events) {
      const auto& t = records[e.slot % tiles];
      if (e.count < 0) {
        work.begin_keys(t, e, reads);
      } else if (e.count == 0) {
        reads -= work.key_rate(t);
        --active;
        work.publish(e, t.publication);
        publish.push({now + t.publication, e.slot, 0});
      } else {
        const int r = e.slot / tiles;
        require(r == work.current && trace[r].complete == 0);
        trace[r].complete = now;
        ++completed;
        live -= tiles;
      }
    }
    // Eliminate floating residue once the last K reader exits.
    if (active == work.pending + work.loading) reads = 0;
    collect(publish, now, events);
    for (const auto& e : events) {
      const int r = e.slot / tiles;
      require(++received[r] <= tiles);
      if (received[r] == tiles) {
        trace[r].visible = now;
        pending_joins.push({now + join_cycles, r * tiles, 0});
      }
    }
    collect(pending_joins, now, events);
    for (const auto& e : events) {
      const int r = e.slot / tiles;
      ready.push_back(r);
      trace[r].joined = now;
      ++joins;
      if (first_ready < 0) first_ready = now;
      last_ready = now;
    }
    if (completed == batch) {
      require(!live && !active && work.empty() && publish.empty() && pending_joins.empty() &&
              ready.empty() && joins == batch && admissions == batch * tiles);
      break;
    }

    // Every SM has identical service and each request owns 128 private ID
    // slices. Serial admits only the next unfinished request. Async can
    // use all free SMs, including those released by earlier writers.
    const int limit = (overlap ? batch : completed + 1) * tiles;
    while (admissions < limit && active + int(publish.size()) < sms) {
      if (admissions % tiles == 0) trace[admissions / tiles].scan = now;
      work.begin(admissions++);
      ++active;
      high = std::max(high, ++live);
    }
    if (work.main.empty() && !ready.empty()) {
      const int r = ready.front();
      ready.pop_front();
      trace[r].consume = now;
      work.consume(r, consumer);
      if (first_consume < 0) first_consume = now;
    }

    require(!work.empty() || !publish.empty() || !pending_joins.empty());
    require(live >= 0 && active >= 0 && active + int(publish.size()) <= sms);
    const bool computing = !work.main.empty();
    const double next_ack = std::min(publish.empty() ? INFINITY : publish.top().due,
                                     pending_joins.empty() ? INFINITY : pending_joins.top().due);
    const double to_ack = next_ack - now;
    const auto [dt, scale] = work.step({reads, computing ? main_rate : 0., l2, dram, active, sms}, to_ack);
    if (active && computing) concurrent += dt;
    if (dt > 0) {
      peak_scans = std::max(peak_scans, active);
      scan_cycles += active * dt;
    }
    pressure += dt - dt / scale;
    if (computing) consumer_pressure += dt - dt / work.main_scale;
    if (active) scan_pressure += dt - dt / work.scan_scale;
    now = to_ack <= dt ? next_ack : std::min(next_ack, now + dt);
  }

  // The archived Ports schema includes zero preparation time, no slot
  // blocking and no reuse. Retain those fields for exact offline checks.
  require(now > 0 && first_consume >= first_ready);
  out << std::setprecision(16)
      << "{\"cycles\":" << now << ",\"completed_rows\":" << completed * 1024
      << ",\"start_cycle\":0,\"end_cycle\":" << now
      << ",\"first_ready\":" << first_ready << ",\"last_ready\":" << last_ready
      << ",\"first_consume\":" << first_consume << ",\"peak_slots\":" << high
      << ",\"peak_scans\":" << peak_scans << ",\"scan_cycles\":" << scan_cycles
      << ",\"joins\":" << joins << ",\"admissions\":" << admissions << ",\"reused\":0"
      << ",\"concurrent_cycles\":" << concurrent << ",\"pressure_cycles\":" << pressure
      << ",\"slot_blocked_sm_cycles\":0";
  work.report(out);
  out << ",\"prep_pressure\":0,\"consumer_pressure\":" << consumer_pressure
      << ",\"scan_pressure\":" << scan_pressure << ",\"timeline\":[";
  for (int i = 0; i < batch; ++i) {
    const auto& r = trace[i];
    require((overlap || i == 0 || trace[i - 1].complete <= r.scan) &&
            r.scan < r.visible && r.visible < r.joined && r.joined <= r.consume &&
            r.consume < r.complete && r.complete <= now);
    if (i) out << ',';
    out << "{\"prepare\":0,\"prepared\":0,\"scan\":" << r.scan
        << ",\"visible\":" << r.visible << ",\"joined\":" << r.joined
        << ",\"consume\":" << r.consume << ",\"complete\":" << r.complete << '}';
  }
  out << "]}\n";
}
}  // namespace andante::v11::pf
