#pragma once

// Simulator-only markers. Use labels because cuobjdump strips comments.
// Emit one site per operation in the registered entry.
namespace andante {
__device__ __forceinline__ unsigned submit(unsigned scratch) {
  unsigned status;
  asm volatile("andante_idx_submit:\nmov.u32 %0, %1;\n"
               : "=r"(status) : "r"(scratch) : "memory");
  return status;
}

__device__ __forceinline__ unsigned sync(unsigned long long generation) {
  unsigned status;
  asm volatile("andante_idx_wave_sync:\ncvt.u32.u64 %0, %1;\n"
               : "=r"(status) : "l"(generation) : "memory");
  return status;
}
}  // namespace andante
