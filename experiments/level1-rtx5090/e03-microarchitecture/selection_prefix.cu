// Dependent warp prefix sums used by the long-context selection finalizer.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void prefix(unsigned loops, unsigned* lanes, unsigned* spans) {
    unsigned lane = threadIdx.x;
    unsigned x = lane + 1;
    unsigned begin;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(begin));
    for (unsigned i = 0; i < loops; ++i) {
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            unsigned peer = __shfl_up_sync(0xffffffffu, x, offset);
            if (lane >= offset) x += peer;
        }
    }
    reinterpret_cast<volatile unsigned*>(lanes)[lane] = x;
    unsigned end;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(end));
    spans[lane] = end - begin;
}

unsigned measure(unsigned loops, unsigned* output) {
    prefix<<<1, 32>>>(loops, output, output + 32);
    check(cudaGetLastError());
    std::array<unsigned, 64> actual;
    check(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost));
    std::array<unsigned, 32> expected;
    for (unsigned i = 0; i < 32; ++i) expected[i] = i + 1;
    for (unsigned n = 0; n < loops; ++n)
        for (unsigned i = 1; i < 32; ++i) expected[i] += expected[i - 1];
    for (unsigned i = 0; i < 32; ++i) {
        if (actual[i] != expected[i]) std::exit(2);
    }
    return actual[63];
}

int main() {
    unsigned* output;
    check(cudaMalloc(&output, 64 * sizeof(unsigned)));
    std::puts("repetition,short_cycles,long_cycles,cycles_per_warp_prefix");
    for (int r = -3; r < 13; ++r) {
        unsigned short_time, long_time;
        if (r % 2 == 0) {
            short_time = measure(64, output);
            long_time = measure(512, output);
        } else {
            long_time = measure(512, output);
            short_time = measure(64, output);
        }
        if (long_time <= short_time) std::exit(3);
        if (r >= 0) std::printf("%d,%u,%u,%.6f\n", r, short_time, long_time,
                                (long_time - short_time) / 448.0);
    }
    check(cudaFree(output));
}
