// One warp exercises one predicated PTX shared-load site with fixed setup traffic.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

constexpr unsigned sentinel = 31337;

__global__ void probe(unsigned *output, unsigned stride, unsigned mask, int repeats) {
    __shared__ unsigned tile[1024];
    const unsigned lane = threadIdx.x;
    tile[lane] = 1 + lane;
    tile[lane * 32] = 1 + lane * 32;
    __syncthreads();
    const unsigned address = __cvta_generic_to_shared(tile + lane * stride);
    const unsigned enabled = (mask >> lane) & 1u;
    unsigned sum = 0;
#pragma unroll 1
    for (int i = 0; i < repeats; ++i) {
        unsigned value = sentinel;
        asm volatile("{ .reg .pred p; setp.ne.u32 p,%2,0;"
                     " @p ld.volatile.shared.u32 %0,[%1]; }"
                     : "+r"(value) : "r"(address), "r"(enabled) : "memory");
        sum += value;
    }
    output[lane] = sum;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const unsigned stride = std::strtoul(argv[1], nullptr, 0);
    const unsigned mask = std::strtoul(argv[2], nullptr, 0);
    const int repeats = std::atoi(argv[3]);
    if ((stride != 0 && stride != 1 && stride != 32) || repeats <= 0) return 2;
    unsigned *device;
    check(cudaMalloc(&device, 32 * sizeof(*device)));
    probe<<<1, 32>>>(device, stride, mask, repeats);
    check(cudaGetLastError());
    unsigned values[32];
    check(cudaMemcpy(values, device, sizeof(values), cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    for (unsigned lane = 0; lane != 32; ++lane) {
        const unsigned word = ((mask >> lane) & 1u) ? 1 + stride * lane : sentinel;
        if (values[lane] != word * repeats) {
            std::fprintf(stderr, "lane %u returned %u, expected %u\n",
                         lane, values[lane], word * repeats);
            return 1;
        }
    }
    std::printf("PASS 32 lanes stride=%u mask=%08x repeats=%d\n", stride, mask, repeats);
}
