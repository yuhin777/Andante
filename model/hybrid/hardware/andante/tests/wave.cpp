#include "../wave.h"

#include <cstdio>
#include <cstdlib>

using namespace andante;

namespace {

#define CHECK(expr)                                                         \
  do {                                                                      \
    if (!(expr)) {                                                          \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);       \
      std::abort();                                                         \
    }                                                                       \
  } while (false)

const Assignment idle{0, no_peer, 3}, single{0, no_peer, 0};
const Assignment leader{0, 1, 1}, follower{0, 0, 2};
const Schedule one{{single}, {idle}}, pair_grid{{leader, follower}, {idle, idle}};

Descriptor tile(Assignment a = single, unsigned row = 0, uint64_t gen = 1) {
  Descriptor d{};
  d.generation = gen;
  d.position = row;
  d.key = 0x10000000;
  d.q = 0x30000001 + row * 4096;
  d.scales = 0x40000002 + row * 256;
  d.weights = 0x50000003 + row * 256;
  d.output = 0x60000000 + row * 2048;
  d.stride = 2048;
  d.pair = a.pair;
  d.peer = a.peer;
  d.compressed = 131072;
  d.valid_rows = d.rows = 8;
  d.slots = 6;
  d.role = a.role;
  return d;
}

template <class F>
void malformed(F f) {
  try {
    f();
    CHECK(false);
  } catch (const std::invalid_argument &) {
  }
}

void arrivals(Wave &w, unsigned j) {
  for (unsigned k = 0; k < 12; ++k) w.arrive(j, k, w.generation());
}

void launch() {
  Wave w(one, 8, 6, 2, 168);
  CHECK(w.scratch() == 98048 && w.allocation() == 98304);
  Wave small(one, 4, 6, 1, 168);
  CHECK(small.scratch() == 67328 && small.allocation() == 67584);
  malformed([] { Wave(one, 8, 6, 1, 169); });
  malformed([] { Wave(one, 8, 6, 3, 1); });
  malformed([] { Wave(one, 5, 5, 2, 1); });
  malformed([] { Wave(one, 7, 4, 2, 1); });
  malformed([] { Wave(one, 8, 7, 2, 1); });
  malformed([] { Wave({{single}}, 8, 6, 1, 1); });
  malformed([] { Wave({{leader, idle}, {idle, idle}}, 8, 6, 1, 1); });
  malformed([] { Wave({{single, single}, {idle, idle}}, 8, 6, 1, 1); });
  malformed([] { Wave({{single}, {idle, idle}}, 8, 6, 1, 1); });
  malformed([] { Wave({std::vector<Assignment>(171, idle)}, 8, 6, 1, 1); });
  malformed([&] { w.arrive(0, 8, 1); });
  malformed([&] { w.arrive(0, 0, 2); });
  malformed([&] { w.arrive(0, 12, 1); });
  w.arrive(0, 0, 1);
  malformed([&] { w.arrive(0, 0, 1); });
  w.submit(0, w.scratch(), tile());
  malformed([&] { w.submit(0, w.scratch(), tile()); });
  Wave empty({{idle}}, 8, 6, 1, 1);
  malformed([&] { empty.submit(0, empty.scratch(), tile()); });
  arrivals(empty, 0);
  empty.tick();
  CHECK(empty.sync() == Status::success && !empty.advance());
}

void rejected(Descriptor d, unsigned offset = 98048) {
  Wave w(one, 8, 6, 2, 168);
  w.submit(0, offset, d);
  w.tick();
  CHECK(w.failed() && w.submission(0) == Status::failure);
  CHECK(w.sync() == Status::pending);
  arrivals(w, 0);
  w.tick();
  CHECK(w.sync() == Status::failure && !w.advance());
}

void ranges() {
  rejected(tile(), 0);
  for (auto field : {&Descriptor::generation, &Descriptor::reserved,
                     &Descriptor::key}) {
    Descriptor d = tile();
    d.*field ^= 1;
    rejected(d);
  }
  for (auto field : {&Descriptor::pair, &Descriptor::peer, &Descriptor::role,
                     &Descriptor::rows, &Descriptor::slots, &Descriptor::delay,
                     &Descriptor::valid_rows}) {
    Descriptor d = tile();
    d.*field ^= 1;
    rejected(d);
  }
  for (auto field : {&Descriptor::q, &Descriptor::scales, &Descriptor::weights,
                     &Descriptor::output, &Descriptor::position,
                     &Descriptor::stride, &Descriptor::key}) {
    Descriptor d = tile();
    d.*field = UINT64_MAX - 127;
    if (field == &Descriptor::position) d.position = UINT64_MAX - 6;
    rejected(d);
  }
  Descriptor d = tile();
  d.stride = 2047;
  rejected(d);
  d = tile();
  d.output = d.key + 8192 * 1088 - 1;
  rejected(d);
  d = tile();
  d.output = d.q - 2048 * 8 + 1;
  rejected(d);
  d = tile();
  d.position = 524288;
  ++d.compressed;
  rejected(d);
  d.valid_rows = 0;
  Wave w(one, 8, 6, 2, 168);
  w.submit(0, w.scratch(), d);
  w.tick();
  CHECK(w.submission(0) == Status::success);

  // The last addressable byte can belong to a row. A one-byte overlap
  // with an earlier generation must still reject the later submission.
  for (unsigned mode = 0; mode < 4; ++mode) {
    Wave grid({{single}, {single}, {idle}}, 8, 6, 1, 168);
    d = tile();
    d.output = UINT64_MAX - 8 * 2048 + 1;
    if (mode == 0) d.position = UINT64_MAX - 7;
    grid.submit(0, grid.scratch(), d);
    grid.tick();
    grid.published(0);
    arrivals(grid, 0);
    grid.tick();
    CHECK(grid.advance());
    auto next = tile(single, 8, 2);
    if (mode == 0) next.output = d.output - 8 * 2048 + 1;
    if (mode == 1) next.q = d.output - 8 * 4096 + 1;
    if (mode == 2) next.position = 7;
    if (mode == 3) ++next.epoch;
    grid.submit(0, grid.scratch(), next);
    grid.tick();
    CHECK(grid.failed() && !grid.consumer(0));
  }
}

void pairs() {
  for (unsigned variant = 0; variant < 10; ++variant) {
    Wave w(pair_grid, 8, 6, 2, 168);
    auto b = tile(follower, 8);
    b.delay = 32;
    switch (variant) {
      case 1: b.role = 0; b.peer = no_peer; b.delay = 0; break;
      case 2: ++b.position; break;
      case 3: ++b.request; break;
      case 4: ++b.layer; break;
      case 5: ++b.epoch; break;
      case 6: b.key += 128; break;
      case 7: --b.compressed; break;
      case 8: --b.output; break;
      case 9: b.delay = 31; break;
    }
    w.submit(1, w.scratch(), b);
    b.delay = 123;  // Snapshot belongs to the controller.
    for (unsigned i = 0; i < 100; ++i) w.tick();
    CHECK(w.submission(1) == Status::pending);
    w.submit(0, w.scratch(), tile(leader));
    w.tick();
    for (unsigned j : {0, 1})
      CHECK(w.submission(j) == (variant ? Status::failure : Status::success));
    if (variant) continue;
    CHECK(w.descriptor(1).delay == 32);
    arrivals(w, 0);
    arrivals(w, 1);
    w.published(1);
    w.tick();
    CHECK(w.sync() == Status::pending);
    w.published(0);
    w.fail();  // Fault wins even on the last publication.
    w.tick();
    CHECK(w.sync() == Status::failure && !w.advance());
  }
}

void abort_order() {
  const Assignment x{1, no_peer, 0}, y{2, no_peer, 0}, z{3, no_peer, 0};
  Wave w({{single, x, y, z}, {leader, follower, y, idle}, {idle, idle, idle, idle}},
         8, 6, 2, 168);
  unsigned j = 0;
  for (auto a : {single, x, y, z}) {
    w.submit(j, w.scratch(), tile(a, 8 * j));
    ++j;
  }
  w.tick();
  for (j = 0; j < 4; ++j) {
    arrivals(w, j);
    w.published(j);
  }
  w.tick();
  CHECK(w.advance());
  CHECK(!w.consumer(0) && !w.consumer(1) && !w.consumer(2) && w.consumer(3));
  arrivals(w, 3);
  w.submit(0, w.scratch(), tile(leader, 32, 2));
  w.submit(2, w.scratch(), tile(y, 48, 2));
  w.tick();
  CHECK(w.consumer(2) && w.submission(0) == Status::pending);
  w.fail();
  w.tick();
  CHECK(w.consumer(2) && w.consumer(3) && w.submission(2) == Status::success);
  CHECK(w.submission(0) == Status::failure);
  w.submit(1, w.scratch(), tile(follower, 40, 2));
  w.tick();
  CHECK(w.submission(1) == Status::failure && !w.consumer(1));
  for (j = 0; j < 3; ++j) arrivals(w, j);
  w.tick();
  CHECK(w.sync() == Status::failure);

  // A simultaneous rejection also vetoes an unrelated ready singleton.
  Wave bad({{single, x}, {idle, idle}}, 8, 6, 2, 168);
  bad.submit(0, bad.scratch(), tile());
  bad.submit(1, bad.scratch(), tile(x, 8, 42));
  bad.tick();
  CHECK(bad.submission(0) == Status::failure);
  CHECK(bad.submission(1) == Status::failure);
}

void b32(unsigned rows, unsigned slots) {
  const auto grid = b32_schedule(rows);
  Wave w(grid, rows, slots, 2, 168);
  unsigned reports = 0, tiles = 0, total = 0, previous = 0;
  for (const auto &wave : grid) {
    unsigned scans = 0, consumers = 0;
    for (unsigned j = 0; j < 170; ++j) {
      const auto &a = wave[j];
      if (a.role == 3) continue;
      CHECK(a.pair == 85 * (w.generation() - 1) + j / 2);
      const unsigned row = 2 * rows * (a.pair / 32) + (j % 2) * rows;
      CHECK(row < 1024);
      auto d = tile(a, 1024 * (a.pair % 32) + row, w.generation());
      d.request = a.pair % 32;
      d.key += d.request * 8192 * 1088;
      d.position = 524288 - 1024 + row;
      d.valid_rows = std::min(rows, 1024 - row);
      d.rows = rows;
      d.slots = slots;
      w.submit(j, w.scratch(), d);
      total += d.valid_rows;
      ++scans;
    }
    w.tick();
    CHECK(!w.failed());
    for (unsigned j = 0; j < 170; ++j) {
      if (w.consumer(j)) ++consumers;
      if (w.scheduled(j)) w.published(j);
      arrivals(w, j);
      ++reports;
      w.tick();
      CHECK(w.sync() == (j == 169 ? Status::success : Status::pending));
    }
    CHECK(consumers == previous);
    if (rows == 8 && w.generation() == 25) CHECK(scans == 16 && consumers == 170);
    if (rows == 8 && w.generation() == 26) CHECK(scans == 0 && consumers == 16);
    previous = scans;
    tiles += scans;
    const bool more = w.generation() < grid.size();
    CHECK(w.advance() == more);
  }
  CHECK(total == 32768 && tiles == 32 * ((1024 + rows - 1) / rows));
  if (rows == 8) CHECK(tiles == 4096 && reports == 4420);
}

}  // namespace

int main() {
  launch();
  ranges();
  pairs();
  abort_order();
  for (unsigned r = 4; r <= 8; ++r)
    for (unsigned d = 4; d <= 6; ++d)
      if ((d - 2) * r >= 16) b32(r, d);
  std::puts("Wave controller checks passed");
}
