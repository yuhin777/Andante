#ifndef ANDANTE_B_MAILBOX_H
#define ANDANTE_B_MAILBOX_H

#include <stdint.h>

// Global MMIO address map for the RTX 5090 execution-driven endpoint model.
// Legacy batch mailbox [0x60000000, 0x60008000) preserves ABI v1 compatibility.
// Cycle-accurate in-kernel MMIO stores cover [0x60008000, 0x60100000).
#define ANDANTE_B_MAILBOX_BASE  UINT64_C(0x60000000)
#define ANDANTE_B_RING_BASE     UINT64_C(0x60008000)
#define ANDANTE_B_RELEASE_BASE  UINT64_C(0x60010000)
#define ANDANTE_B_TRACE_BASE    UINT64_C(0x60020000)
#define ANDANTE_B_MMIO_END      UINT64_C(0x60100000)

#define ANDANTE_B_RING_ADDR(slot) \
  (ANDANTE_B_RING_BASE + UINT64_C(8) * (uint64_t)(slot))
#define ANDANTE_B_RELEASE_ADDR(domain, pair, tag) \
  (ANDANTE_B_RELEASE_BASE + UINT64_C(64) * (uint64_t)(domain) + UINT64_C(16) * (uint64_t)(pair) + UINT64_C(4) * (uint64_t)(tag))

// Trace MMIO registers and markers under ANDANTE_B_TRACE_BASE.
#define ANDANTE_B_TRACE_OUT_BEGIN    (ANDANTE_B_TRACE_BASE + UINT64_C(0x00))
#define ANDANTE_B_TRACE_OUT_END      (ANDANTE_B_TRACE_BASE + UINT64_C(0x08))
#define ANDANTE_B_TRACE_GROUP_BYTES  (ANDANTE_B_TRACE_BASE + UINT64_C(0x10))
#define ANDANTE_B_TRACE_ROW_BYTES    (ANDANTE_B_TRACE_BASE + UINT64_C(0x18))
// Output row r belongs to the published descriptor with generation r + 1.
#define ANDANTE_B_TRACE_BY_GENERATION UINT64_MAX
#define ANDANTE_B_TRACE_GROUP_DONE(group_id) \
  (ANDANTE_B_TRACE_BASE + UINT64_C(0x1000) + UINT64_C(4) * (uint64_t)(group_id))
#define ANDANTE_B_TRACE_ROW_DONE(group_id, row_in_group) \
  (ANDANTE_B_TRACE_BASE + UINT64_C(0x8000) + UINT64_C(64) * (uint64_t)(group_id) + UINT64_C(4) * (uint64_t)(row_in_group))

#define ANDANTE_B_SLOT_TAG(group_id, row_in_group, tag) \
  ((((uint32_t)(group_id) & 0xFFFFu) << 16) | (((uint32_t)(row_in_group) & 0xFFu) << 8) | ((uint32_t)(tag) & 0xFFu))

#define ANDANTE_B_ABI_VERSION 1u
#define ANDANTE_B_ABI_V2      2u

enum andante_b_family { ANDANTE_B_M3 = 0, ANDANTE_B_QSA = 1, ANDANTE_B_CSA = 2, ANDANTE_B_DSA = 3 };
enum andante_b_mode   { ANDANTE_B_MODE_SCORE_SELECT = 0, ANDANTE_B_MODE_SCORE_SHARD = 1, ANDANTE_B_MODE_SELECT_MERGE = 2 };

struct andante_b_tuple {
  float score;
  uint32_t id;
};

struct andante_b_command {
  uint32_t version, family, candidates, heads;
  uint32_t k, group, forced_id, generation;
  uint64_t q, keys, weights, ids, completion, scores;
};

struct andante_b_command_v2 {
  uint32_t version, family, candidates, heads;
  uint32_t k, group;
  int32_t  forced_id;
  uint32_t generation;
  uint64_t q, keys, weights, ids, completion, scores;
  uint32_t mode;             // andante_b_mode
  uint32_t base_id;          // added to local candidate index 0..candidates-1
  uint32_t expected_readers; // 0 = auto-release on completion ACK; >0 = hold output slot until expected_readers MMIO release writes arrive
  uint32_t slot_tag;         // bits [7:0] = output slot tag (0 to configured count minus one); bits [15:8] = row_in_group; bits [31:16] = group_id
};

#endif
