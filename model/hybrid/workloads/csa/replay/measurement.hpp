#pragma once

#include "stream.hpp"

#include <future>

// The cycle model is authoritative for the scan. Only the incremental change
// in consumer memory service is applied to the native duration. Each cache
// persists across waves. Neither arm observes the other arm's cache state.
namespace measurement {

inline U consumer_open(U origin, U admission, bool scheduled) {
  return origin + (scheduled ? admission : 0);
}

inline U corrected_end(U start, U done, U nominal, U control_active) {
  if (control_active < nominal || done < start + nominal ||
      done - start <= control_active - nominal)
    throw runtime_error("Invalid control correction");
  return done - (control_active - nominal);
}

struct ControlWave {
  array<U,SM> active{};
  U origin = 0, end = 0;
};

inline ControlWave run_control(const Batch& data, Cache& cache, AttStats& stats,
                               unsigned w, unsigned count, unsigned scans,
                               U origin, U admission) {
  ControlWave result;
  result.origin = result.end = origin;
  auto consumers = make_unique<Consumer[]>(SM);
  auto events = make_unique<Wheel>();
  for (unsigned j = 0; j < count; ++j) {
    U start = consumer_open(origin, admission, j < scans);
    consumers[j].init(data, w-1, j, start, stats);
    events->schedule(j, start);
  }
  unsigned pending = count;
  for (U now = origin; pending; ++now) {
    if (now - origin > 100000000) throw runtime_error("Control deadlock");
    events->process(now, [&](unsigned j) -> U {
      Consumer& c = consumers[j];
      U next = c.step(data, cache, now, stats);
      if (!next) {
        result.active[j] = c.done - c.start_cycle;
        result.end = max(result.end, c.done);
        --pending;
      }
      return next;
    });
  }
  return result;
}

// A staging opportunity needs its original first-attempt label even when a
// prior failure occurred outside this CTA's active attention interval.
struct Opportunity {
  U edge;
  bool miss, first;
};

struct Service {
  U checks = 0, misses = 0, first_checks = 0, first_misses = 0;
  void account(const Opportunity& p) {
    ++checks;
    misses += p.miss;
    first_checks += p.first;
    first_misses += p.first && p.miss;
  }
  void filter(const vector<Opportunity>& events, U start, U end) {
    for (const auto& a : events)
      if (start <= a.edge && a.edge < end) account(a);
  }
  void add(const Service& s) {
    checks += s.checks;
    misses += s.misses;
    first_checks += s.first_checks;
    first_misses += s.first_misses;
  }
  void emit(ostream& out) const {
    out << ",\"attention_checks\":" << checks << ",\"attention_misses\":" << misses
        << ",\"attention_first_checks\":" << first_checks
        << ",\"attention_first_misses\":" << first_misses;
  }
};

struct Queues {
  U cycles=0, fifo=0, pending=0, fifo_full=0, pending_full=0, blocked=0;
  void account(U span, unsigned depth, unsigned outstanding) {
    assert(depth<=8 && outstanding<=204);
    cycles+=span;
    fifo+=span*depth;
    pending+=span*outstanding;
    if (depth==8) fifo_full+=span;
    if (outstanding==204) pending_full+=span;
  }
  void add(const Queues& x) {
    cycles+=x.cycles;
    fifo+=x.fifo;
    pending+=x.pending;
    fifo_full+=x.fifo_full;
    pending_full+=x.pending_full;
    blocked+=x.blocked;
  }
  void emit(ostream& out) const {
    out << ",\"fifo_entry_cycles\":" << fifo << ",\"pending_entry_cycles\":" << pending
        << ",\"fifo_full_sm_cycles\":" << fifo_full
        << ",\"pending_full_sm_cycles\":" << pending_full
        << ",\"blocked_replies\":" << blocked;
  }
};

struct WaveMetrics {
  Queues queue;
  U scan_sm_cycles = 0, consumer_sm_cycles = 0, overlap_sm_cycles = 0;
  U attention_sm_cycles = 0, attention_overlap_sm_cycles = 0;
  U selector_tail = 0, export_tail = 0;
  Service service;

  void add(const WaveMetrics& v) {
    scan_sm_cycles += v.scan_sm_cycles;
    consumer_sm_cycles += v.consumer_sm_cycles;
    overlap_sm_cycles += v.overlap_sm_cycles;
    attention_sm_cycles += v.attention_sm_cycles;
    attention_overlap_sm_cycles += v.attention_overlap_sm_cycles;
    selector_tail += v.selector_tail;
    export_tail += v.export_tail;
    service.add(v.service);
    queue.add(v.queue);
  }
  void emit(ostream& out) const {
    out << ",\"scan_sm_cycles\":" << scan_sm_cycles
        << ",\"consumer_sm_cycles\":" << consumer_sm_cycles
        << ",\"overlap_sm_cycles\":" << overlap_sm_cycles
        << ",\"attention_sm_cycles\":" << attention_sm_cycles
        << ",\"attention_overlap_sm_cycles\":" << attention_overlap_sm_cycles
        << ",\"critical_scan_selector_tail\":" << selector_tail
        << ",\"critical_scan_export_tail\":" << export_tail;
    service.emit(out);
    queue.emit(out);
  }
};

inline U overlap(U left, U right, U start, U end) {
  U lo = max(left, start), hi = min(right, end);
  return hi > lo ? hi-lo : 0;
}

} // namespace measurement
