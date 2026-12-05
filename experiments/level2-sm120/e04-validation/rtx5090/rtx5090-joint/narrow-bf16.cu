// Test scalar f32 to BF16 round-to-nearest-even conversion with raw IEEE input bits.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr std::array<uint32_t, 24> data = {
    0x00000000, 0x80000000, 0x3f800000, 0xc0200000,
    0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000,
    0xbf807fff, 0xbf808000, 0xbf808001, 0xbf818000,
    0x00010000, 0x80010000, 0x00800000, 0x80800000,
    0x7f7f7fff, 0x7f7f8000, 0xff7f8000, 0x7f800000,
    0xff800000, 0x7fc12345, 0xffc12345, 0x7f810001,
};

using Source = uint32_t;
using Dest = uint16_t;
Source input(uint32_t bits) { return bits; }
Dest reference(Source bits) {
    if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fff;
    uint32_t high = bits >> 16;
    uint32_t remainder = bits & 0xffff;
    return high + (remainder > 0x8000 || (remainder == 0x8000 && (high & 1)));
}
__global__ void convert(const Source* source, Dest* dest) {
    uint16_t result;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(__uint_as_float(source[threadIdx.x])));
    dest[threadIdx.x] = result;
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    std::array<Source, data.size()> src{};
    std::array<Dest, data.size()> dst{};
    for (unsigned i = 0; i < data.size(); ++i) src[i] = input(data[i]);
    Source* device_src;
    Dest* device_dst;
    check(cudaMalloc(&device_src, sizeof(src)), "allocate source");
    check(cudaMalloc(&device_dst, sizeof(dst)), "allocate destination");
    check(cudaMemcpy(device_src, src.data(), sizeof(src), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_dst, 0x55, sizeof(dst)), "initialize output");
    convert<<<1, data.size()>>>(device_src, device_dst);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(dst.data(), device_dst, sizeof(dst), cudaMemcpyDeviceToHost), "read");
    unsigned mismatches = 0;
    std::puts("input,expected,received");
    for (unsigned i = 0; i < data.size(); ++i) {
        Dest expected = reference(src[i]);
        std::printf("%08x,%08x,%08x\n", unsigned(src[i]), unsigned(expected), unsigned(dst[i]));
        mismatches += expected != dst[i];
    }
    check(cudaFree(device_src), "free source");
    check(cudaFree(device_dst), "free destination");
    std::printf("samples=%zu mismatches=%u\n", data.size(), mismatches);
    return mismatches != 0;
}
