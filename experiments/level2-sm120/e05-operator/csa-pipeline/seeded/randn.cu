// Reproduce the E1 170-SM grid for contiguous PyTorch CUDA normal draws.
// Use only during fixture construction, never around a timed kernel.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

__global__ void fill(float* dst, int n, uint64_t seed, uint64_t offset) {
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  const int step = blockDim.x * gridDim.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, lane, offset, &state);
  for (int i = lane; i < n; i += 4 * step) {
    const float4 v = curand_normal4(&state);
    dst[i] = v.x;
    if (i + step < n) dst[i + step] = v.y;
    if (i + 2 * step < n) dst[i + 2 * step] = v.z;
    if (i + 3 * step < n) dst[i + 3 * step] = v.w;
  }
}

extern "C" int draw(float* dst, int n, uint64_t seed, uint64_t offset,
                    cudaStream_t stream) {
  constexpr int limit = 170 * 1536 / 256;
  const int blocks = (n + 255) / 256 < limit ? (n + 255) / 256 : limit;
  fill<<<blocks, 256, 0, stream>>>(dst, n, seed, offset);
  if (cudaGetLastError() != cudaSuccess) return -1;
  return ((n - 1) / (blocks * 256 * 4) + 1) * 4;
}
