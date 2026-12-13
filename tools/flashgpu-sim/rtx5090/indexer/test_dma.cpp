#include "scan.h"

#include <cassert>
#include <deque>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#ifdef NDEBUG
#error These tests require assertions
#endif

using andante::Dma;
using andante::Tag;

static void arbitration() {
  andante::Port port;
  Dma dma(3, 1, 320);
  Tag first, held;
  assert(dma.offer(first));
  port.native = true;
  assert(!port.grant(true) && port.reserved && port.conflicts == 1);
  dma.tick();
  port.native = false;
  for (int i = 0; i < 3; ++i) {
    assert(dma.offer(held) && !port.grant(false) && port.reserved);
    dma.tick();
  }
  assert(port.full == 3 && dma.stats().retries == 4);
  assert(dma.offer(held) && port.grant(true) && !port.reserved);
  assert(held.sm == first.sm && held.group == first.group && held.sector == first.sector);
  dma.accept(held);
  dma.tick();
  assert(dma.stats().issued == 1 && dma.offer(held) && held.sector == 1);
}

static void held_and_reordered() {
  Dma dma(7, 1, 320);
  const auto &s = dma.stats();
  Tag req;
  for (unsigned edge = 0; edge < 2; ++edge) {
    assert(dma.offer(req) && req.sm == 7 && !req.group && !req.sector);
    assert(!dma.reply(req));  // A held offer owns no transaction yet.
    dma.tick();
  }
  assert(!s.issued && !s.returned && s.retries == 2);
  for (unsigned i = 0; i < 34; ++i) {
    assert(dma.offer(req) && req.sm == 7 && !req.group && req.sector == i);
    dma.accept(req);
    assert(!dma.offer(req));
    dma.tick();
  }
  for (unsigned i = 33; i > 0; --i) {
    assert(!dma.reply({6, 0, i}) && !dma.reply({7, 4, i}));
    assert(!dma.reply({7, 0, i + 1}));  // Out of range or duplicate.
    assert(dma.reply({7, 0, i}));
    assert(!dma.reply({7, 0, 0}));  // One write per edge.
    dma.tick();
  }
  // Keep sector zero back longer than a full frame.
  for (unsigned i = 0; i < 321; ++i) dma.tick();
  assert(!dma.done() && s.returned == 33 && s.initial_wait == s.elapsed);
  assert(dma.reply({7, 0, 0}));
  dma.tick();
  assert(s.initial_wait == s.elapsed && s.last_reply == s.elapsed);
  for (unsigned i = 0; i < 320; ++i) {
    assert(!dma.done() && !dma.offer(req));
    dma.tick();
  }
  assert(dma.done() && !dma.reply({7, 0, 0}));
  assert(s.returned == 34 && s.elapsed == s.last_reply + 320);
  assert(!s.gaps && !s.recurring_wait && s.peak_credits == 34);
}

// Completing future slots cannot release the head or admit a fifth group.
static void full_ring() {
  constexpr unsigned frame = 320;
  Dma dma(0, 5, frame);
  Tag req;
  for (unsigned i = 0; i < 136; ++i) {
    assert(dma.offer(req));
    dma.accept(req);
    dma.tick();
  }
  assert(dma.stats().peak_credits == 136);
  for (unsigned i = 136; i-- > 0;) {
    assert(!dma.offer(req));
    assert(dma.reply({0, i / 34, i % 34}));
    dma.tick();
  }
  assert(dma.stats().initial_wait == dma.stats().elapsed);
  for (unsigned i = 0; i < frame; ++i) {
    assert(!dma.offer(req));
    dma.tick();
  }
  assert(dma.offer(req) && req.group == 4 && !req.sector);
  assert(!dma.reply({0, 0, 0}));
}

// The fixed delay belongs only to this test port. Print the first free
// edge after each group so Python can compare the entire timing trace.
static void fixed_latency(unsigned frame, unsigned latency) {
  constexpr unsigned groups = 17;
  Dma dma(3, groups, frame);
  const auto &s = dma.stats();
  std::deque<std::pair<uint64_t, Tag>> pending;
  std::vector<uint64_t> ends{0};
  while (!dma.done()) {
    assert(s.elapsed < groups * (latency + 34 + frame));
    if (s.issued > 136) assert(!dma.reply({3, 0, 0}));  // Stale after reuse.
    if (!pending.empty() && pending.front().first == s.elapsed) {
      assert(dma.reply(pending.front().second));
      pending.pop_front();
    }
    Tag req;
    if (dma.offer(req)) {
      assert(req.sm == 3 && req.group == s.issued / 34 && req.sector == s.issued % 34);
      if (req.group >= 4 && !req.sector)
        assert(s.elapsed == ends.at(req.group - 3));
      dma.accept(req);
      pending.emplace_back(s.elapsed + latency, req);
    }
    assert(pending.size() <= 136 && pending.size() == s.issued - s.returned);
    dma.tick();
    if (s.completed == ends.size()) ends.push_back(s.elapsed);
  }
  assert(s.issued == groups * 34 && s.returned == s.issued && pending.empty());
  assert(s.initial_wait == latency + 34 && !s.retries);
  assert(s.elapsed == s.initial_wait + s.recurring_wait + groups * frame);
  assert(s.peak_credits == (latency < 136 ? latency : 136));
  if (latency + 34 <= 3 * frame) {
    assert(!s.gaps && !s.recurring_wait);
  } else {
    assert(s.gaps == 4 && s.recurring_wait == 4 * (latency + 34 - 3 * frame));
  }
  for (uint64_t edge : ends) std::cout << edge << '\n';
}

int main(int argc, char **argv) {
  assert(argc == 3);
  arbitration();
  held_and_reordered();
  full_ring();
  fixed_latency(std::stoul(argv[1]), std::stoul(argv[2]));
}
