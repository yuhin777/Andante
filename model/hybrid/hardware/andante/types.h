#pragma once

#include <cstdint>

namespace andante {

// Persistent-wave CTA descriptor in little-endian byte-offset order.
// https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/supported_ptx.md#4-submission-descriptor
struct Descriptor {
  uint64_t generation, request, layer, epoch, key, q, scales, weights;
  uint64_t output, stride, position;
  uint32_t pair, peer, compressed, valid_rows, rows, slots, delay, role;
  uint64_t reserved;
};
static_assert(sizeof(Descriptor) == 128, "Unexpected descriptor layout");

constexpr unsigned no_peer = 0xffffffffu;
enum class Status { pending, success, failure };

// A transaction never crosses a 32-byte sector. The store payload starts at
// data[0] even when the first byte is not at the start of the sector.
struct Request {
  uint64_t token, address;
  unsigned size;
  bool store;
  uint8_t data[32];
};

}  // namespace andante
