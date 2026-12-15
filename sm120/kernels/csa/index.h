#pragma once
#include <cstdint>

// Device views produced by the resident row kernel. Read only after stream completion.
struct CsaRowBounds {
  const int32_t *lo, *hi;
  const uint32_t *classes;
  int row_ctas;
};

// One process-lifetime setup, then repeated launches on the default stream.
// Keep Q, K, scales and weights allocated through the final launch. The
// even prefix changes the grid, never the storage backing the tensor maps.
CsaRowBounds csa_prepare_index(int prefix, uint8_t* q, uint8_t* k,
                               uint32_t* qs, uint32_t* ks, float* w);
void csa_launch_index(int32_t* device_ids);
