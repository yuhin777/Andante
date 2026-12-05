// A single device instruction packs two f32 source registers into one bf16x2 result.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr std::array<uint32_t, 32> inputs = {
    0x00000000, 0x80000000, 0x3f800000, 0xc0200000,  // zeros and exact values
    0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000,  // below, at, above; odd tie
    0xbf807fff, 0xbf808000, 0xbf808001, 0xbf818000,
    0x007f8000, 0x807f8000, 0x00800000, 0x80800000,  // smallest normals
    0x00000001, 0x00008000, 0x00008001, 0x00010000,  // subnormal results
    0x80000001, 0x80008000, 0x80008001, 0x80010000,
    0x7f7f7fff, 0x7f7f8000, 0xff7f8000, 0x7f800000,  // overflow and infinities
    0xff800000, 0x7fc12345, 0xffc12345, 0x7f800001   // quiet and signaling NaNs
};

uint16_t expected_bf16(uint32_t value) {
    if ((value & 0x7fffffff) > 0x7f800000) return 0x7fff;
    uint32_t retained = value >> 16;
    uint32_t discarded = value & 0xffff;
    return retained + (discarded > 0x8000 || (discarded == 0x8000 && (retained & 1)));
}

__global__ void pack(const uint32_t* values, uint32_t* words) {
    unsigned i = threadIdx.x;
    uint32_t hi = values[i];
    uint32_t lo = values[i ^ 15];
    uint32_t packed;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;"
                 : "=r"(packed) : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
    words[i] = packed;
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    uint32_t *device_in, *device_out;
    std::array<uint32_t, inputs.size()> result{};
    check(cudaMalloc(&device_in, sizeof(inputs)), "allocate inputs");
    check(cudaMalloc(&device_out, sizeof(result)), "allocate outputs");
    check(cudaMemcpy(device_in, inputs.data(), sizeof(inputs), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_out, 0x55, sizeof(result)), "initialize outputs");
    pack<<<1, inputs.size()>>>(device_in, device_out);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(result.data(), device_out, sizeof(result), cudaMemcpyDeviceToHost), "read");
    unsigned mismatches = 0;
    std::puts("first,second,expected,received");
    for (unsigned i = 0; i < inputs.size(); ++i) {
        const uint32_t hi = expected_bf16(inputs[i]);
        const uint32_t lo = expected_bf16(inputs[i ^ 15]);
        uint32_t expected = (hi << 16) | lo;
        std::printf("%08x,%08x,%08x,%08x\n", inputs[i], inputs[i ^ 15], expected, result[i]);
        mismatches += expected != result[i];
    }
    check(cudaFree(device_in), "free inputs");
    check(cudaFree(device_out), "free outputs");
    std::printf("pairs=%zu mismatches=%u\n", inputs.size(), mismatches);
    return mismatches != 0;
}
