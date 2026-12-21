// A timing probe for the control work of a device-resident, prebuilt sparse graph.
// It is a software proxy, not a measurement of a new command processor.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#define CHECK(call) do { const auto err = (call); if (err != cudaSuccess) { \
  std::fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(2); } } while (0)

constexpr int tiles = 128;

struct Descriptor {
  uint64_t word[8];
};

__global__ void submit(const Descriptor *source, Descriptor *ready, int n) {
  // One warp per 64-byte tile descriptor. Exercise both 32-byte chunks.
  const int i = blockIdx.x;
  if (i < n * tiles && threadIdx.x < 8)
    ready[i].word[threadIdx.x] = source[i].word[threadIdx.x];
}

__global__ void handoff(const Descriptor *ready, uint64_t *done, int i) {
  if (!threadIdx.x) done[i] = ready[i * tiles].word[0];
}

int main(int argc, char **argv) {
  const bool probe = argc == 2 && std::strcmp(argv[1], "probe") == 0;
  int count;
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceCount(&count));
  CHECK(cudaGetDeviceProperties(&prop, 0));
  if (count != 1 || prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount != 170 ||
      std::strcmp(prop.name, "NVIDIA GeForce RTX 5090") || (argc != 1 && !probe)) return 3;
  Descriptor *src, *ready, host[16 * tiles]{};
  uint64_t *done, out[16];
  for (int i = 0; i < 16 * tiles; ++i)
    for (int j = 0; j < 8; ++j) host[i].word[j] = i * 8 + j + 1;
  CHECK(cudaMalloc(&src, sizeof(host)));
  CHECK(cudaMalloc(&ready, sizeof(host)));
  CHECK(cudaMalloc(&done, sizeof(out)));
  CHECK(cudaMemcpy(src, host, sizeof(host), cudaMemcpyHostToDevice));
  cudaStream_t s;
  CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t a, z;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&z));
  submit<<<16 * tiles,32,0,s>>>(src, ready, 16);
  CHECK(cudaStreamSynchronize(s));
  if (probe) return 0;
  std::puts("batch,pair,arm,device_us,host_submit_us,host_complete_us");
  for (int b = 1; b <= 16; ++b) {
    cudaGraph_t graphs[2];
    cudaGraphExec_t exec[2];
    for (int arm = 0; arm < 2; ++arm) {
      CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
      submit<<<b * tiles,32,0,s>>>(src, ready, b);
      if (arm) for (int i = 0; i < b; ++i) handoff<<<1,32,0,s>>>(ready, done, i);
      CHECK(cudaStreamEndCapture(s, &graphs[arm]));
      CHECK(cudaGraphInstantiate(&exec[arm], graphs[arm], 0));
      CHECK(cudaMemsetAsync(ready, 0, sizeof(host), s));
      CHECK(cudaMemsetAsync(done, 0, sizeof(out), s));
      for (int j = 0; j < 16; ++j) CHECK(cudaGraphLaunch(exec[arm], s));
      CHECK(cudaStreamSynchronize(s));
      Descriptor copy[16 * tiles];
      CHECK(cudaMemcpy(copy, ready, sizeof(copy), cudaMemcpyDeviceToHost));
      if (std::memcmp(host, copy, sizeof(Descriptor) * b * tiles) != 0) return 5;
      CHECK(cudaMemcpy(out, done, sizeof(out), cudaMemcpyDeviceToHost));
      for (int j = 0; j < 16; ++j) if (out[j] != (arm && j < b ? host[j * tiles].word[0] : 0)) return 4;
    }
    using clock = std::chrono::steady_clock;
    using us = std::chrono::duration<double, std::micro>;
    for (int r = -10; r < 101; ++r) {
      for (int j = 0; j < 2; ++j) {
        int arm = (r + j + 10) % 2;
        CHECK(cudaEventRecord(a, s));
        auto start = clock::now();
        CHECK(cudaGraphLaunch(exec[arm], s));
        auto launch = clock::now();
        CHECK(cudaEventRecord(z, s));
        CHECK(cudaEventSynchronize(z));
        auto end = clock::now();
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, z));
        if (r >= 0) std::printf("%d,%d,%s,%.6f,%.6f,%.6f\n", b, r, arm ? "chain" : "submit",
          1000. * ms, us(launch-start).count(), us(end-start).count());
      }
    }
    for (int j = 0; j < 2; ++j) {
      CHECK(cudaGraphExecDestroy(exec[j]));
      CHECK(cudaGraphDestroy(graphs[j]));
    }
  }
  CHECK(cudaEventDestroy(a));
  CHECK(cudaEventDestroy(z));
  CHECK(cudaStreamDestroy(s));
  CHECK(cudaFree(src));
  CHECK(cudaFree(ready));
  CHECK(cudaFree(done));
}
