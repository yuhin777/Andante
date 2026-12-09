// Sustained device-to-device copy bandwidth, timed with CUDA events.
#include <cuda_runtime.h>

// See arch_marker in bench_gemm.cu.
__global__ void arch_marker() {}
#include <algorithm>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { cudaError_t s=(expr); if(s!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s\n", cudaGetErrorString(s)); return 1; } } while(0)

int main() {
    const size_t n = (size_t)1 << 30; // 1 GiB
    char *a, *b;
    CHECK(cudaMalloc(&a, n));
    CHECK(cudaMalloc(&b, n));
    CHECK(cudaMemset(a, 1, n));
    for (int i = 0; i < 3; ++i) CHECK(cudaMemcpy(b, a, n, cudaMemcpyDeviceToDevice));
    CHECK(cudaDeviceSynchronize());
    std::vector<float> samples;
    cudaEvent_t start, stop; CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 10; ++i) {
        CHECK(cudaEventRecord(start));
        CHECK(cudaMemcpy(b, a, n, cudaMemcpyDeviceToDevice));
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms; CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    double ms = samples[samples.size()/2];
    printf("median %.3f ms, %.1f GB/s\n", ms, (n/(ms*1e-3))/1e9);
    return 0;
}
