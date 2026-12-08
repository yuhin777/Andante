#include "panels.h"

#include <cassert>

template <int N>
void check() {
  andante::Cursor<N> cursor;
  int uses[N] = {}, issued = 0;
  // Start with consecutive one-tile passes, then traverse every list tail.
  for (int local = 1; local <= 128; ++local) {
    for (int compressed = 0; compressed <= 512; ++compressed) {
      andante::Lists lists{local, compressed};
      for (int pass = 0; pass < 2; ++pass) {
        int next_local = 0, next_extra = 0;
        for (int t = 0; t < lists.tiles(); ++t) {
          const int slot = cursor.slot(t);
          assert(slot == issued++ % N);
          assert(cursor.phase(t) == uses[slot]++ % 2);
          const int m = lists.valid(t);
          assert(m > 0 && m <= 64);
          if (next_local < local) {
            assert(lists.offset(t) == next_local);
            next_local += m;
          } else {
            assert(lists.offset(t) == 128 + next_extra);
            next_extra += m;
          }
        }
        assert(next_local == local && next_extra == compressed);
        cursor.advance(lists.tiles());
      }
    }
  }
}

int main() {
  check<1>();
  check<2>();
}
