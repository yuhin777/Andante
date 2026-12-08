#include "measurement.hpp"
#include "wave.h"

using namespace measurement;

int main() {
  const auto grid = andante::b32_schedule(8);
  constexpr U origin = 10000, admission = 1337;
  unsigned direct = 0, submitted = 0;

  for (unsigned w = 1; w < grid.size(); ++w) {
    for (unsigned j = 0; j < SM; ++j) {
      if (grid[w-1][j].role == 3) continue;
      const bool scan = grid[w][j].role != 3;
      const U start = consumer_open(origin, admission, scan);
      if (w == 25 || (w == 24 && j >= 16)) {
        assert(start == origin);
        ++direct;
      } else {
        assert(start == origin + admission);
        ++submitted;
      }
    }
  }
  assert(direct == 154 + 16 && direct + submitted == 4096);
  assert(overlap(9, 21, 19, 42) == 2 && overlap(9, 21, 21, 42) == 0);

  // The first miss predates attention. Its retry retains its original label.
  Service s;
  s.filter({{1,true,true}, {3,false,false}, {4,true,true}, {5,false,false}}, 3, 5);
  assert(s.checks == 2 && s.misses == 1 && s.first_checks == 1 && s.first_misses == 1);

  // A critical path may move to a different ordinal after control subtraction.
  assert(corrected_end(100, 130, 20, 30) == 120);
  assert(corrected_end(100, 125, 20, 21) == 124);
  assert(corrected_end(100, 125, 20, 26) == 119);
  cout << "Tail, staging interval, overlap and differential checks passed.\n";
}
