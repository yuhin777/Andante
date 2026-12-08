// An aligned sector contains two 16-byte stores. A mask for the first word
// alone undercounts each lane. Counting a whole sector would hide a hole.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

extern "C" void observe_output_arm(const void*, uint64_t) __attribute__((weak));
extern "C" void observe_output_status(uint64_t*, uint64_t*) __attribute__((weak));

__global__ void store(uint4* dst, unsigned limit) {
    const unsigned i = threadIdx.x;
    if (i < limit) dst[i] = make_uint4(i, i + 1, i + 2, i + 3);
}

static void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

int main(int argc, char** argv) try {
    const bool hole = argc == 2 && !std::strcmp(argv[1], "--hole");
    if ((!hole && argc != 1) || !observe_output_arm || !observe_output_status) return 2;
    constexpr unsigned lanes = 128;
    uint4* out;
    uint4 data[lanes];
    check(cudaMalloc(&out, sizeof(data)));
    check(cudaMemset(out, 0xff, sizeof(data)));
    check(cudaDeviceSynchronize());
    observe_output_arm(out, sizeof(data));
    const unsigned n = lanes - unsigned(hole);
    store<<<1, lanes>>>(out, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    uint64_t bytes = 0, last = 0;
    observe_output_status(&bytes, &last);
    check(cudaMemcpy(data, out, sizeof(data), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < lanes; ++i) {
        const auto expected = i < n ? make_uint4(i, i + 1, i + 2, i + 3)
                                    : make_uint4(~0u, ~0u, ~0u, ~0u);
        if (std::memcmp(&data[i], &expected, sizeof(uint4))) return 1;
    }
    std::printf("store lanes=%u bytes=%llu complete=%d\n", n,
                static_cast<unsigned long long>(bytes), int(last != 0));
    return bytes != n * sizeof(uint4) || (last == 0) != hole;
} catch (const std::exception& err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 2;
}
