// Exercise independent publication, polling, and same-stream slot reuse.
#include "mailbox.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

template <typename T> static T *device_copy(const std::vector<T> &host) {
  T *device;
  check(cudaMalloc(&device, host.size() * sizeof(T)));
  check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

__device__ void publish(const andante_b_command *commands) {
  unsigned i = threadIdx.x;
  if (i < 2) {
    uint64_t address = ANDANTE_B_MAILBOX_BASE + 8 * (i * 2);
    asm volatile("st.global.u64 [%0], %1;" :: "l"(address), "l"(commands + i) : "memory");
  }
}
extern "C" __global__ void andante_b_submit(const andante_b_command *commands) { publish(commands); }
extern "C" __global__ void andante_b_enqueue(const andante_b_command *commands) { publish(commands); }

extern "C" __global__ void consume(const uint32_t *completion, const uint32_t *ids,
                                    unsigned expected, uint32_t *observed) {
  unsigned row = blockIdx.x;
  unsigned generation;
  do {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(generation) : "l"(completion + 2 * row + 1) : "memory");
  } while (generation != expected);
  unsigned other;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(other) : "l"(completion + 3) : "memory");
  observed[3 * row] = completion[2 * row];
  observed[3 * row + 1] = ids[2 * row];
  observed[3 * row + 2] = other;
}

int main() {
  constexpr unsigned n = 640, width = 132;
  std::vector<unsigned char> packed(n * width, 0x38);
  float one = 1;
  for (unsigned i = 0; i < n; ++i) std::memcpy(&packed[i * width + 128], &one, 4);
  auto keys = device_copy(packed);
  auto q = device_copy(std::vector<unsigned char>(packed.begin(), packed.begin() + 4 * width));
  auto weights = device_copy(std::vector<float>(4, 1.0f));
  auto ids = device_copy(std::vector<uint32_t>(4, UINT32_MAX));
  auto completion = device_copy(std::vector<uint32_t>(4, 0));
  auto observed = device_copy(std::vector<uint32_t>(6, UINT32_MAX));
  std::vector<andante_b_command> commands(2);
  for (unsigned r = 0; r < 2; ++r) {
    commands[r] = {ANDANTE_B_ABI_VERSION, ANDANTE_B_QSA, 1, 4, 2, 1, UINT32_MAX, 11,
                   (uintptr_t)q, (uintptr_t)keys, (uintptr_t)weights, (uintptr_t)(ids + r * 2),
                   (uintptr_t)(completion + r * 2), 0};
  }
  auto cmd = device_copy(commands);
  andante_b_submit<<<1, 2>>>(cmd);
  check(cudaDeviceSynchronize());
  uint32_t first[4];
  check(cudaMemcpy(first, completion, sizeof(first), cudaMemcpyDeviceToHost));
  if (first[0] != 1 || first[1] != 11 || first[2] != 1 || first[3] != 11) return 2;
  commands[1].candidates = n;
  commands[0].generation = commands[1].generation = 12;
  check(cudaMemcpy(cmd, commands.data(), commands.size() * sizeof(commands[0]), cudaMemcpyHostToDevice));
  andante_b_enqueue<<<1, 2>>>(cmd);
  consume<<<2, 1>>>(completion, ids, 12, observed);
  check(cudaDeviceSynchronize());
  uint32_t out[6];
  check(cudaMemcpy(out, observed, sizeof(out), cudaMemcpyDeviceToHost));
  std::printf("row0 count=%u first=%u peer_generation=%u; row1 count=%u first=%u peer_generation=%u\n",
              out[0], out[1], out[2], out[3], out[4], out[5]);
  if (out[0] != 1 || out[1] != 0 || out[2] != 11 ||
      out[3] != 2 || out[4] != 0 || out[5] != 12) return 3;
  std::puts("PASS independent completion and generation reuse");
  return 0;
}
