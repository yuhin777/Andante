// Build with nvcc -std=c++17 -O2 --cudart shared -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]'.
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr unsigned pairs = 256;

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}

__global__ void convert(const uint16_t* source, uint32_t* dest) {
    unsigned i = threadIdx.x;
    uint32_t word;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(word) : "h"(source[i]));
    dest[i] = word;
}

// E4M3 uses a bias of 7, three fraction bits, and a single NaN magnitude.
// Its finite nonzero values all fit exactly in the normal binary16 range.
uint16_t half_bits(uint8_t byte) {
    unsigned magnitude = byte & 0x7f;
    unsigned sign = (byte & 0x80u) << 8;
    if (magnitude == 0x7f) return 0x7fff;
    if (!magnitude) return sign;
    int exponent = static_cast<int>(magnitude >> 3) - 7;
    unsigned fraction = magnitude & 7;
    if (magnitude < 8) {
        exponent = -6;
        while (fraction < 8) {
            fraction <<= 1;
            --exponent;
        }
        fraction -= 8;
    }
    return sign | ((exponent + 15) << 10) | (fraction << 7);
}
}  // namespace

int main() {
    std::array<uint16_t, pairs> source{};
    std::array<uint32_t, pairs> dest{};
    for (unsigned i = 0; i < pairs; ++i)
        source[i] = static_cast<uint16_t>((i ^ 0xa5u) << 8 | i);

    uint16_t* device_source;
    uint32_t* device_dest;
    check(cudaMalloc(&device_source, sizeof(source)), "allocate source");
    check(cudaMalloc(&device_dest, sizeof(dest)), "allocate destination");
    check(cudaMemcpy(device_source, source.data(), sizeof(source), cudaMemcpyHostToDevice),
          "upload inputs");
    check(cudaMemset(device_dest, 0x55, sizeof(dest)), "initialize destination");
    convert<<<1, pairs>>>(device_source, device_dest);
    check(cudaGetLastError(), "launch conversion");
    check(cudaDeviceSynchronize(), "execute conversion");
    check(cudaMemcpy(dest.data(), device_dest, sizeof(dest), cudaMemcpyDeviceToHost),
          "read results");
    unsigned errors = 0;
    std::puts("input,expected,received");
    for (unsigned i = 0; i < pairs; ++i) {
        uint32_t lo = half_bits(source[i] & 0xff);
        uint32_t hi = half_bits(source[i] >> 8);
        uint32_t expected = (hi << 16) | lo;
        std::printf("%04x,%08x,%08x\n", unsigned(source[i]), expected, dest[i]);
        errors += dest[i] != expected;
    }
    check(cudaFree(device_source), "free source");
    check(cudaFree(device_dest), "free destination");
    std::printf("pairs=%u mismatches=%u\n", pairs, errors);
    return errors != 0;
}
