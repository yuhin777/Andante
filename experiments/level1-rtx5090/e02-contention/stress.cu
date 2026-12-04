// One block per SM, fixed launch shape for both isolated and concurrent roles.
#include <cuda_runtime.h>
using Tick = unsigned long long;
constexpr int shared_bytes = 56 * 1024, threads = 288;
constexpr int selection_steps = 256, gather_steps = 1024, mma_steps = 4096;
struct Record { Tick sm, slot, begin, end, cycle_begin, cycle_end; };
__device__ __forceinline__ Tick now() {
  Tick value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}
__device__ __forceinline__ unsigned candidate(unsigned i, unsigned block) {
  return (i * 1664525u + (block + 1u) * 1013904223u) ^ (i * 2654435761u >> 13);
}
// Exact register-resident Top16 of a succession of 16 fresh 32-bit keys.
// Retain the first half of a descending bitonic sort after each merge.
__device__ unsigned select_keys(int lane) {
  unsigned key = 0;
  for (int step = 0; step < selection_steps; ++step) {
    if (lane >= 16) key = candidate(16 * step + lane - 16, blockIdx.x);
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
      for (int offset = width / 2; offset > 0; offset /= 2) {
        unsigned other = __shfl_xor_sync(0xffffffff, key, offset);
        bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
        key = keep_max ? max(key, other) : min(key, other);
      }
    }
  }
  return key;
}
// One 128-byte sector group from each selected compressed entry. Pages contain
// 64 consecutive 576-byte payloads followed by all scale footers.
__device__ unsigned gather(const unsigned *cache, const int *slots,
                           volatile unsigned *stage, int lane) {
  unsigned hash = blockIdx.x + lane;
  for (int step = 0; step < gather_steps; ++step) {
    int row = (blockIdx.x + step / 512) % 128;
    int slot = slots[row * 512 + step % 512];
    int word = (slot / 64) * (64 * 584 / 4) + (slot % 64) * (576 / 4);
    stage[lane] = cache[word + lane];
    __syncwarp();
    hash = (hash << 5 | hash >> 27) ^ stage[(lane * 5 + 3) & 31];
    __syncwarp();
  }
  return hash;
}
// Refresh the BF16 operand fragments from shared memory at each MMA. 1.0
// operands make the complete FP32 accumulation exactly checkable on the host.
__device__ unsigned tensor_math(volatile unsigned *tile, int lane) {
  float d[4] = {};
#pragma unroll 1
  for (int i = 0; i < mma_steps; ++i) {
    unsigned a[4], b[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = tile[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 2; ++j) b[j] = tile[(4 + j) * 32 + lane];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
  return unsigned(d[0] + d[1] + d[2] + d[3]);
}
__global__ void paired(int kind, int mma_warps, int mask, const unsigned *cache,
                       const int *slots, Record *records, unsigned *results) {
  extern __shared__ unsigned memory[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x < 192) memory[threadIdx.x] = 0x3f803f80;
  __syncthreads();
  const int role = warp / 4; // Physical slot IDs are sampled below.
  if (warp % 4 || role > mma_warps || !(mask & (role == 0 ? 1 : 2))) return;
  unsigned sm, slot;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(slot));
  Tick start = now();
  Tick cycle_start = clock64();
  unsigned value;
  if (role) value = tensor_math(memory, lane);
  else if (kind == 0) value = select_keys(lane);
  else value = gather(cache, slots, memory + 192, lane);
  results[(blockIdx.x * 3 + role) * 32 + lane] = value;
  __syncwarp();
  Tick cycle_stop = clock64();
  Tick stop = now();
  if (lane == 0) records[blockIdx.x * 3 + role] = {sm, slot, start, stop, cycle_start, cycle_stop};
}
extern "C" int stress_configure(int *active_ctas) {
  auto err = cudaFuncSetAttribute(paired, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
  if (err != cudaSuccess) return err;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(active_ctas, paired, threads, shared_bytes);
}
extern "C" int stress_launch(int sms, int kind, int nmma, int mask, const unsigned *cache,
                             const int *slots, Record *trace, unsigned *result, cudaStream_t stream) {
  paired<<<sms, threads, shared_bytes, stream>>>(kind, nmma, mask, cache, slots, trace, result);
  return cudaGetLastError();
}
