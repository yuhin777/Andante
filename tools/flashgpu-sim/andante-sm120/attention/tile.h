#pragma once

#include "../../../../model/hybrid/hardware/andante/types.h"

namespace andante {

// Immutable per-ordinal work record. The consumer retains this record from
// the previous generation even when the next scan reuses descriptor scratch.
struct Tile {
  Descriptor scan;
  const uint16_t* query;  // BF16 [valid_rows, 64, 512]
  const int32_t* local_pages;
  const int32_t* compressed_pages;
  const uint8_t* local_kv;
  const uint8_t* compressed_kv;
  const float* sink;      // [64], natural logits
  int32_t* mapped;        // [valid_rows, 128 + 512]
  uint16_t* output;       // BF16 [valid_rows, 64, 512]
  float* lse;             // base two [valid_rows, 64]
};

}  // namespace andante
