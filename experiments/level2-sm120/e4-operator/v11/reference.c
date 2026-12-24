// CPU oracle for pair.cu. Iterate over logical records and scatter to the
// owning lanes, independent of the GPU kernel's per-thread nested schedule.
#include <stdint.h>
#include <stdio.h>

typedef uint32_t U;
enum { records_per_mib = 2048 };

U digest(U sm, U size_mib, U fan, U stride, U laps, U base_mib) {
  // fan == 0 stripes a region across all SMs on this arm. A nonzero
  // fan gives each consecutive group of replicas the same interval.
  U count = size_mib * records_per_mib;
  U slots = fan ? 1 : sm;
  U cycle = 16 * slots;
  U sum[84][512] = {0};
  for (U copy = 0; copy < sm / slots; ++copy) {
    U base = (base_mib + (fan ? (copy / fan) * size_mib : 0)) * records_per_mib;
    for (U ordinal = 0; ordinal < count; ++ordinal) {
      U row = (base + (ordinal * stride) % count) * 32;
      U k = (ordinal / cycle) % 8;
      U block = copy + (ordinal / 16) % slots;
      U lane0 = (ordinal % 16) * 32;
      U *local = sum[block];
      for (U lane = 0; lane < 32; ++lane) {
        U j = row + lane;
        U word = (j ^ 0x12345u) * 2654435761u;
        U value = (word >> 13) + ((word * 67u) ^ ((word << 7) + j));
        local[lane0 + lane] += value ^ (k * 65537u);
      }
    }
  }
  U result = 0;
  for (U b = 0; b < sm; ++b) {
    U hash = 0;
    for (U t = 0; t < 512; ++t) {
      U first = (b % slots) * 16 + t / 32;
      U visits = first < count ? (count - first + cycle - 1) / cycle : 0;
      U total = sum[b][t];
      // Padding in the final eight-load group contributes xor constants only.
      for (U k = visits % 8; k && k < 8; ++k) total += k * 65537u;
      hash = (hash * 31u) ^ (total * laps);
    }
    result = result * 31u + hash;
  }
  return result;
}

int main(void) {
  char name[64];
  U i, a, k, fan, size, laps, stride;
  while (scanf("%63s %u %u %u %u %u %u %u", name, &i, &a, &k, &fan, &size, &laps, &stride) == 8) {
    if (!i || i >= 84 || a != 84-i || !fan) return 1;
    printf("%s %u %u\n", name, digest(i, k, fan, 1, 1, 0),
           digest(a, size, 0, stride, laps, 1024));
  }
  U hot = digest(84, 16, 0, 1, 64, 0), cold = digest(84, 384, 0, 1, 1, 0);
  printf("L2_pre %u 0\nDRAM_pre %u 0\nL2_post %u 0\nDRAM_post %u 0\n", hot, cold, hot, cold);
  return 0;
}
