// Exercise the three PRMT instructions that assemble four FP8 values for the K32 B fragment.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr unsigned lanes = 16;
struct Output {
    uint32_t lo, hi, packed;
};

__global__ void permute(const uint32_t* source, Output* outputs) {
    unsigned lane = threadIdx.x;
    unsigned selector = 0x40 | ((lane / 4) << 4) | (lane % 4);
    Output v;
    asm volatile("prmt.b32 %0, %1, %2, %3;"
                 : "=r"(v.lo) : "r"(source[0]), "r"(source[1]), "r"(selector));
    asm volatile("prmt.b32 %0, %1, %2, %3;"
                 : "=r"(v.hi) : "r"(source[2]), "r"(source[3]), "r"(selector));
    asm volatile("prmt.b32 %0, %1, %2, 0x5410;"
                 : "=r"(v.packed) : "r"(v.lo), "r"(v.hi));
    outputs[lane] = v;
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}

uint32_t select_bytes(uint32_t a, uint32_t b, unsigned selector) {
    uint64_t both = uint64_t(a) | (uint64_t(b) << 32);
    uint32_t word = 0;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned index = (selector >> (4 * i)) & 7;
        uint32_t byte = (both >> (8 * index)) & 255;
        word |= byte << (8 * i);
    }
    return word;
}
}  // namespace

int main() {
    constexpr std::array<uint32_t, 4> source = {
        0xd3ef50ec, 0x7470eeed, 0x3cf5f2f0, 0xe8e4f479
    };
    std::array<Output, lanes> output{};
    uint32_t* device_source;
    Output* device_output;
    check(cudaMalloc(&device_source, sizeof(source)), "allocate inputs");
    check(cudaMalloc(&device_output, sizeof(output)), "allocate outputs");
    check(cudaMemcpy(device_source, source.data(), sizeof(source), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_output, 0x55, sizeof(output)), "initialize outputs");
    permute<<<1, lanes>>>(device_source, device_output);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(output.data(), device_output, sizeof(output), cudaMemcpyDeviceToHost), "read");
    unsigned mismatches = 0;
    std::puts("selector,expected_low,received_low,expected_high,received_high,expected_packed,received_packed");
    for (unsigned i = 0; i < lanes; ++i) {
        unsigned selector = 0x40 | ((i / 4) << 4) | (i % 4);
        uint32_t lo = select_bytes(source[0], source[1], selector);
        uint32_t hi = select_bytes(source[2], source[3], selector);
        uint32_t packed = select_bytes(lo, hi, 0x5410);
        std::printf("%02x,%08x,%08x,%08x,%08x,%08x,%08x\n", selector, lo,
                    output[i].lo, hi, output[i].hi, packed, output[i].packed);
        mismatches += lo != output[i].lo || hi != output[i].hi || packed != output[i].packed;
    }
    check(cudaFree(device_source), "free inputs");
    check(cudaFree(device_output), "free outputs");
    std::printf("selectors=%u mismatches=%u\n", lanes, mismatches);
    return mismatches != 0;
}
