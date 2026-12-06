// Independent warp ballots must not share state across simulated SM workers.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
constexpr int blocks = 170, threads = 128;
__global__ void ballots(unsigned *out) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned lane = tid % 32;
  const unsigned mask = 0x9e3779b9u * (tid / 32 + 1);
  const unsigned half = lane < 16 ? 0xffffu : 0xffff0000u;
  const bool flag = (mask >> lane) & 1;
  out[tid * 3] = __ballot_sync(~0u, flag);
  out[tid * 3 + 1] = __ballot_sync(half, flag);
  out[tid * 3 + 2] = __ballot_sync(~0u, !flag);
}

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}  // namespace

int main() try {
  std::vector<unsigned> host(blocks * threads * 3);
  const auto bytes = host.size() * sizeof(unsigned);
  unsigned *device = nullptr;
  check(cudaMalloc(&device, bytes));
  check(cudaMemset(device, 0, bytes));
  ballots<<<blocks, threads>>>(device);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  for (unsigned i = 0; i < blocks * threads; ++i) {
    const unsigned mask = 0x9e3779b9u * (i / 32 + 1);
    const unsigned half = i % 32 < 16 ? 0xffffu : 0xffff0000u;
    if (host[3*i] != mask || host[3*i+1] != (mask & half) || host[3*i+2] != ~mask) {
      std::fprintf(stderr, "Bad ballot at thread %u: %08x %08x %08x expected %08x %08x %08x\n",
                   i, host[3*i], host[3*i+1], host[3*i+2], mask, mask & half, ~mask);
      return 1;
    }
  }
  std::puts("PASS independent warp and subwarp ballots");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
