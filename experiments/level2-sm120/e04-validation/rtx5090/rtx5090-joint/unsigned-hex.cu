// Define PLAIN_HEX to build the suffix-free control. All other PTX stays identical.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef PLAIN_HEX
#define HEX(value) #value
#else
#define HEX(value) #value "U"
#endif

namespace {
struct Result {
    uint32_t selected;
    uint64_t wide;
};

__global__ void select_bytes(const uint2* inputs, Result* results) {
    unsigned lane = threadIdx.x;
    uint2 input = inputs[lane];
    uint32_t selected;
    uint64_t wide;
    asm volatile("prmt.b32 %0, %1, %2, " HEX(0x7772) ";"
                 : "=r"(selected) : "r"(input.x), "r"(input.y));
    asm volatile("mov.b64 %0, " HEX(0xfedcba9876543210) ";" : "=l"(wide));
    results[lane].selected = selected;
    results[lane].wide = wide;
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    std::array<uint2, 4> inputs = {{
        {0x12345678, 0}, {0x7f80ff00, 0x27abcdef},
        {0x0192a3b4, 0x81020304}, {0, 0xff000000}
    }};
    std::array<Result, 4> results{};
    uint2* device_inputs;
    Result* device_results;
    check(cudaMalloc(&device_inputs, sizeof(inputs)), "allocate input");
    check(cudaMalloc(&device_results, sizeof(results)), "allocate output");
    check(cudaMemcpy(device_inputs, inputs.data(), sizeof(inputs), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_results, 0x55, sizeof(results)), "initialize output");
    select_bytes<<<1, inputs.size()>>>(device_inputs, device_results);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(results.data(), device_results, sizeof(results), cudaMemcpyDeviceToHost), "read");
    unsigned errors = 0;
    std::puts("a,b,expected,received,wide");
    for (unsigned i = 0; i < inputs.size(); ++i) {
        unsigned repeated = (inputs[i].y >> 24) * 0x01010100u;
        uint32_t expected = repeated | ((inputs[i].x >> 16) & 0xffu);
        std::printf("%08x,%08x,%08x,%08x,%016llx\n", inputs[i].x, inputs[i].y,
                    expected, results[i].selected, static_cast<unsigned long long>(results[i].wide));
        errors += results[i].selected != expected || results[i].wide != 0xfedcba9876543210ULL;
    }
    check(cudaFree(device_inputs), "free input");
    check(cudaFree(device_results), "free output");
    std::printf("samples=%zu mismatches=%u\n", inputs.size(), errors);
    return errors != 0;
}
