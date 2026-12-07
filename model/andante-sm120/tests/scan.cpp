#include "../scan.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using andante::Descriptor;
using andante::Request;
using andante::Scan;

#define CHECK(expr)                                                        \
  do {                                                                     \
    if (!(expr)) {                                                         \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);      \
      std::abort();                                                        \
    }                                                                      \
  } while (false)

Descriptor tile(unsigned rows, unsigned slots, unsigned count) {
  Descriptor d{};
  d.generation = 1;
  d.key = 0x100000;
  d.q = 0x10000;
  d.scales = 0x20000;
  d.weights = 0x30000;
  d.output = 0x40000;
  d.stride = 2048;
  d.position = 524287;
  d.peer = andante::no_peer;
  d.valid_rows = d.rows = rows;
  d.slots = slots;
  d.compressed = count;
  return d;
}

// Only ID zero has a positive score. This checks that reordered loads,
// split FP32 weights and ring reuse preserve data as well as traffic counts.
struct Rig {
  Scan scan;
  Descriptor d;
  uint64_t cycle = 100;
  std::deque<Request> flight;
  std::vector<uint8_t> output;
  bool duplicate = false;
  uint64_t stale = 0;
  unsigned retried = 0;
  Request delayed{};
  uint64_t release = 0, delay_address = 0;

  explicit Rig(Descriptor desc, unsigned ordinal = 0, bool peer_feedback = false)
      : d(desc), output(d.rows * d.stride, 0x55) {
    if (peer_feedback) scan.start(d, ordinal, 73, cycle, true);
    else scan.start(d, ordinal, 73, cycle);
  }

  uint8_t byte(uint64_t a) const {
    if (a >= d.key) {
      CHECK((a - d.key) / 1088 < scan.stats().groups);
      if ((a - d.key) % 1088 >= 1024) return 127;
      return a == d.key ? 2 : 0;
    }
    if (a >= d.weights) {
      CHECK(a - d.weights < 256 * d.valid_rows);
      unsigned i = (a - d.weights) % 256;
      return i == 2 ? 0x80 : i == 3 ? 0x3f : 0;
    }
    if (a >= d.scales) {
      CHECK(a - d.scales < 256 * d.valid_rows);
      return 127;
    }
    CHECK(a >= d.q && a - d.q < 4096 * d.valid_rows);
    return (a - d.q) % 4096 == 0 ? 2 : 0;
  }

  void step(bool stall = false, bool poison = false) {
    scan.tick(++cycle);
    CHECK(cycle < 5000000);
    if (delayed.token && cycle == release) {
      flight.push_front(delayed);
      delayed = {};
    }
    if (stale) {
      unsigned pending = scan.pending();
      CHECK(scan.reply(stale, nullptr, true));
      CHECK(!scan.failed() && scan.pending() == pending);
      duplicate = true;
      stale = 0;
    } else if (!flight.empty()) {
      const Request &r = flight.front();
      uint8_t data[32];
      std::memset(data, 255, sizeof data);  // Invalid outside the byte mask.
      if (!r.store)
        for (unsigned i = 0; i < r.size; ++i) data[i] = byte(r.address + i);
      if (poison && r.address == d.key + 1024) data[0] = 255;
      if (scan.reply(r.token, r.store ? nullptr : data)) {
        // Offer the same token on the next edge, before the first pop.
        if (r.address >= d.key && !duplicate) stale = r.token;
        flight.pop_front();
      } else {
        ++retried;
      }
    }
    const Request *r = scan.request();
    if (r && !stall) {
      CHECK(r->size && r->size <= 32 - r->address % 32);
      if (r->store) {
        uint64_t offset = r->address - d.output;
        CHECK(offset / d.stride < d.valid_rows && offset % d.stride + r->size <= 2048);
        std::memcpy(output.data() + offset, r->data, r->size);
      }
      if (r->address == delay_address) delayed = *r;
      else flight.push_back(*r);
      scan.accepted();
    }
    CHECK(scan.pending() == flight.size() + bool(delayed.token));
    CHECK(scan.stats().issued - scan.staged() <= d.slots);
  }

  void finish() {
    while (!scan.done()) {
      CHECK(!scan.failed());
      step();
    }
    CHECK(scan.drained() && scan.final());
    const auto &s = scan.stats();
    CHECK(s.first_checks == s.groups && s.admitted == s.groups);
    CHECK(s.checks == s.groups + s.misses);
    CHECK(s.grants == 16 * d.rows * s.groups && s.results == s.grants);
    CHECK(s.setup_writes == 152 * d.valid_rows && s.setup_bytes == 4608 * d.valid_rows);
    CHECK(s.stage_reads == 9 * s.groups && s.key_requests == s.key_writes);
    CHECK(s.store_bytes == 2048 * d.valid_rows);
    unsigned ranks = 0, reads = 0, finals = 0, visible = 0;
    for (unsigned row = 0; row < d.rows; ++row) {
      const uint8_t *out = output.data() + row * d.stride;
      if (row < d.valid_rows) {
        visible = std::min<uint64_t>(d.compressed, (d.position + row + 1) / 4);
        unsigned n = std::min(512u, visible);
        ranks += (visible + 15) / 16;
        reads += (n + 15) / 16;
        finals += visible > 0;
        for (unsigned i = 0; i < 512; ++i) {
          uint32_t expected = i >= n ? UINT32_MAX : i == 0 ? 0 : visible - n + i;
          for (unsigned b = 0; b < 4; ++b)
            CHECK(out[4 * i + b] == uint8_t(expected >> (8 * b)));
        }
      }
      for (unsigned i = row < d.valid_rows ? 2048 : 0; i < d.stride; ++i)
        CHECK(out[i] == 0x55);
    }
    CHECK(s.key_bytes == 68 * visible && s.key_requests == 2 * visible + (visible + 7) / 8);
    CHECK(s.ranks == ranks && s.winner_reads == reads && s.final_merges == finals);
  }
};

void modes(unsigned visible) {
  unsigned tested = 0;
  for (unsigned rows = 4; rows <= 8; ++rows) {
    for (unsigned slots = 4; slots <= 6; ++slots) {
      if ((slots - 2) * 64 * rows < 1024) continue;
      ++tested;
      Rig r(tile(rows, slots, visible), 169);
      r.finish();
      const auto &s = r.scan.stats();
      unsigned f = 64 * rows;
      CHECK((s.first_issue - 73) % f == (3 * 169) % f);
      CHECK(s.misses == 0 && s.first_misses == 0);
      CHECK(s.last_admission == s.first_admission + (s.groups - 1) * f);
      CHECK(s.first_grant == s.first_admission + f);
      CHECK(s.last_grant == s.last_admission + 2 * f + 8);
      CHECK(s.last_result == s.last_grant + 25);
      CHECK(s.last_rank == s.last_admission + 2 * f + 80);
      unsigned jobs = 0;
      for (unsigned row = 0; row < rows; ++row) {
        unsigned first = andante::Scores::first_block(rows, row);
        jobs += (visible - first + 511) / 512;
      }
      CHECK(s.regular_merges == jobs);
      CHECK(s.selector_done >= s.last_rank + rows * 1664);
      CHECK(s.peak_fifo == 8 && r.retried > 0 && r.duplicate);
    }
  }
  CHECK(tested == 9);
}

void partial() {
  auto d = tile(7, 5, 128);
  d.position = 65;
  d.valid_rows = 5;
  d.q += 1;
  d.scales += 3;
  d.weights += 31;
  d.output += 17;
  d.stride += 3;
  Rig r(d);
  r.finish();
  CHECK(r.scan.stats().setup_requests == 288 * d.valid_rows);
  CHECK(r.scan.stats().store_requests == 80 * d.valid_rows);
  CHECK(r.scan.stats().ranks == 8);

  d.valid_rows = 0;
  Rig empty(d);
  empty.finish();
  CHECK(empty.scan.stats().setup_requests == 0);
  d.valid_rows = 3;
  d.position = 0;
  Rig invisible(d);
  invisible.finish();
  CHECK(invisible.scan.stats().groups == 0);
}

void admission() {
  auto d = tile(4, 6, 128);
  d.valid_rows = 1;
  Rig r(d);
  r.step(true);
  const Request frozen = *r.scan.request();
  for (unsigned n = 0; n < 100; ++n) {
    r.step(true);
    CHECK(r.scan.request()->address == frozen.address);
    CHECK(r.scan.request()->token == frozen.token && r.scan.pending() == 0);
  }
  // Keep the oldest sector outside the FIFO until younger groups make
  // progress. A sibling-dependent FIFO would deadlock this test.
  r.delay_address = d.key;
  while (r.scan.stats().key_writes < 40) r.step();
  CHECK(r.scan.staged() == 0 && r.delayed.token);
  r.release = r.cycle + 1;
  r.step();
  while (!r.scan.stats().admitted) r.step();
  const auto &s = r.scan.stats();
  uint64_t check = s.first_admission + d.slots * 64 * d.rows;
  r.delay_address = d.key + 1088 * d.slots + 1056;
  r.release = check - 1;
  while (r.cycle < check - 1) r.step();
  CHECK(!r.delayed.token && s.key_writes == 34 * s.groups - 1);
  r.step();
  CHECK(s.misses == 1 && s.first_misses == 1);
  CHECK(s.key_writes == 34 * s.groups);
  r.finish();
  CHECK(s.misses == 1 && s.first_misses == 1);
}

void progress() {
  auto d = tile(4, 6, 199 * 16);
  d.valid_rows = 1;
  Rig single(d, 0, true);
  CHECK(single.scan.peer_final());
  single.finish();
  CHECK(!single.scan.held() && single.scan.stats().misses == 0);

  d.peer = 0;
  d.role = 2;
  d.delay = 32;
  Rig independent(d, 1);
  CHECK(independent.scan.peer_final());
  independent.finish();
  CHECK(independent.scan.stats().issued == 199 && !independent.scan.held());
  CHECK(independent.scan.stats().misses == 0);

  Rig r(d, 1, true);
  const auto &s = r.scan.stats();
  while (!r.scan.held() || r.scan.staged() < 192) r.step();
  CHECK(s.issued == 192 && s.first_issue >= 100 + 32 * 256);
  CHECK(s.first_issue < 100 + 33 * 256);
  r.scan.peer(48, false);
  for (unsigned n = 0; n < 512; ++n) r.step();
  CHECK(r.scan.held() && s.issued == 192 && s.misses > 0);
  r.scan.peer(64, false);
  r.scan.peer(16, false);
  while (s.issued == 192) r.step();
  CHECK(!r.scan.held() && !r.scan.peer_final());
  r.scan.peer(64, true);
  r.scan.peer(48, false);
  r.finish();
  CHECK(r.scan.peer_final() && s.first_misses == 1);
}

void faults() {
  auto d = tile(4, 6, 16);
  d.valid_rows = 1;
  Rig bad(d);
  while (!bad.scan.failed()) bad.step(false, true);
  CHECK(!bad.scan.done() && !bad.scan.request() && bad.scan.pending());
  while (!bad.scan.drained()) bad.step();
  uint64_t old = 1;
  ++d.generation;
  bad.scan.start(d, 0, bad.cycle, bad.cycle);
  bad.step();
  CHECK(bad.scan.pending() == 1 && bad.scan.reply(old, nullptr, true));
  CHECK(bad.scan.pending() == 1 && !bad.scan.failed());
  bad.scan.abort();
  CHECK(!bad.scan.request() && !bad.scan.drained());
  bad.step();
  CHECK(bad.scan.failed() && bad.scan.drained());

  // Keep stores outstanding, then return a terminal error during export.
  Rig store(d);
  while (!store.scan.stats().store_requests) store.step();
  while (store.scan.pending() < 4) {
    store.scan.tick(++store.cycle);
    const Request *r = store.scan.request();
    if (r) {
      CHECK(r->store);
      store.flight.push_back(*r);
      store.scan.accepted();
    }
  }
  store.scan.tick(++store.cycle);
  CHECK(store.scan.reply(store.flight.front().token, nullptr, true));
  store.flight.pop_front();
  CHECK(store.scan.failed() && !store.scan.drained());
  while (!store.scan.drained()) store.step();
  CHECK(!store.scan.done());
}
}  // namespace

int main(int argc, char **argv) {
  CHECK(argc == 1 || (argc == 2 && !std::strcmp(argv[1], "--long")));
  modes(529);
  if (argc == 2)
    for (unsigned tokens : {131072u, 262144u, 524288u}) modes(tokens / 4);
  partial();
  admission();
  progress();
  faults();
  std::puts("Scan timing, DMA and peer checks passed.");
}
