#ifndef ANDANTE_B_MAILBOX_H
#define ANDANTE_B_MAILBOX_H

#include <stdint.h>

// One eight-byte doorbell per logical SM. The target is the publication GPU
// model's global address space. A live slot belongs to exactly one row.
#define ANDANTE_B_MAILBOX_BASE UINT64_C(0x60000000)
#define ANDANTE_B_ABI_VERSION 1u
enum andante_b_family { ANDANTE_B_M3, ANDANTE_B_QSA, ANDANTE_B_CSA, ANDANTE_B_DSA };

struct andante_b_command {
  uint32_t version, family, candidates, heads;
  uint32_t k, group, forced_id, generation;
  uint64_t q, keys, weights, ids, completion, scores;
};

#endif
