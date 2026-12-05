// Widen every BF16 encoding, preserving the device's raw f32 result.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr unsigned encodings = 1u << 16;
constexpr unsigned threads = 256;

__global__ void widen(uint32_t* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float result;
    asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(result) : "h"(static_cast<uint16_t>(i)));
    output[i] = __float_as_uint(result);
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    std::vector<uint32_t> output(encodings);
    uint32_t* device_output;
    size_t bytes = output.size() * sizeof(uint32_t);
    check(cudaMalloc(&device_output, bytes), "allocate output");
    check(cudaMemset(device_output, 0x55, bytes), "initialize output");
    widen<<<encodings / threads, threads>>>(device_output);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost), "read");
    unsigned errors = 0;
    std::puts("bf16,expected,received");
    for (uint32_t i = 0; i < encodings; ++i) {
        // On SM120a this conversion preserves every sign, exponent and fraction bit.
        uint32_t expected = i << 16;
        std::printf("%04x,%08x,%08x\n", i, expected, output[i]);
        errors += output[i] != expected;
    }
    check(cudaFree(device_output), "free output");
    std::printf("encodings=%u mismatches=%u\n", encodings, errors);
    return errors != 0;
}
