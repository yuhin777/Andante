// One warp chases lane-private shared addresses through seven rows.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

constexpr int lanes = 32;
constexpr int rows = 7;
constexpr int loads_per_group = 32;
struct Result {
    unsigned long long ticks;
    unsigned offset_words;
    unsigned y, z, w;
};

template<int words>
__global__ void chase(Result *out, int groups) {
    __shared__ __align__(128) unsigned tile[rows][lanes][words];
    const unsigned lane = threadIdx.x;
#pragma unroll
    for (int row = 0; row < rows; ++row) {
        const unsigned next = __cvta_generic_to_shared(tile[(row + 1) % rows][lane]);
        tile[row][lane][0] = next;
        if constexpr (words == 4) {
            tile[row][lane][1] = row;
            tile[row][lane][2] = lane;
            tile[row][lane][3] = row ^ lane;
        }
    }
    __syncthreads();
    const unsigned base = __cvta_generic_to_shared(tile);
    unsigned p = __cvta_generic_to_shared(tile[0][lane]);
    unsigned y = 0, z = 0, w = 0;
    const unsigned long long start = clock64();
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
#pragma unroll
        for (int i = 0; i < loads_per_group; ++i) {
            if constexpr (words == 1) {
                asm volatile("ld.volatile.shared.b32 %0, [%0];"
                             : "+r"(p) : : "memory");
            } else {
                asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3}, [%0];"
                             : "+r"(p), "=r"(y), "=r"(z), "=r"(w) : : "memory");
            }
        }
    }
    const unsigned long long end = clock64();
    out[lane] = {end - start, (p - base) / 4, y, z, w};
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int words = std::atoi(argv[1]);
    const int groups = std::atoi(argv[2]);
    const int samples = std::atoi(argv[3]);
    if ((words != 1 && words != 4) || groups < 1 || groups > 65536 || samples < 1)
        return 2;
    Result *device;
    check(cudaMalloc(&device, lanes * sizeof(Result)));
    const unsigned loads = groups * loads_per_group;
    for (int sample = 0; sample < samples; ++sample) {
        if (words == 1) chase<1><<<1, lanes>>>(device, groups);
        else chase<4><<<1, lanes>>>(device, groups);
        check(cudaGetLastError());
        Result result[lanes];
        check(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost));
        const unsigned last_row = (loads - 1) % rows;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const Result &r = result[lane];
            if (r.offset_words != ((loads % rows) * lanes + lane) * words ||
                r.ticks != result[0].ticks || r.ticks == 0 ||
                (words == 4 && (r.y != last_row || r.z != lane || r.w != (last_row ^ lane)))) {
                std::fprintf(stderr, "Failed sample=%d lane=%u ticks=%llu offset=%u payload=%u,%u,%u\n",
                             sample, lane, r.ticks, r.offset_words, r.y, r.z, r.w);
                return 1;
            }
        }
        std::printf("PASS words=%d groups=%d loads=%u sample=%d lanes=%d ticks=%llu\n",
                    words, groups, loads, sample, lanes, result[0].ticks);
    }
    check(cudaFree(device));
}
