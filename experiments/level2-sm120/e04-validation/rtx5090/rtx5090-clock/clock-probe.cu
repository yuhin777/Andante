#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void dependent_chain(unsigned *state) {
    unsigned value = state[threadIdx.x];
#pragma unroll 1
    for (int i = 0; i < 100000; ++i) {
        asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(value));
    }
    state[threadIdx.x] = value;
}

int main() {
    unsigned *state;
    check(cudaMalloc(&state, 256 * sizeof(unsigned)));
    check(cudaMemset(state, 0, 256 * sizeof(unsigned)));
    check(cudaDeviceSynchronize());
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    std::printf("start %.9f\n", std::chrono::duration<double>(start.time_since_epoch()).count());
    do {
        dependent_chain<<<1, 256>>>(state);
        check(cudaDeviceSynchronize());
    } while (Clock::now() - start < std::chrono::seconds(8));
    check(cudaFree(state));
}
