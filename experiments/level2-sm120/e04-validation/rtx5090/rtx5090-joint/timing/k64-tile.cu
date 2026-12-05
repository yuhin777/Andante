#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

struct Lane {
    unsigned begin, end;
    float result[6][4];
};

// Retain the six m16n8 output fragments of a logical 32x24 tile in registers.
// Uniform packed operands give an independent exact host oracle for every lane.
__global__ void tile_32x24(int slices, Lane* result) {
    __syncthreads();
    unsigned begin = clock();
    float acc[6][4];
#pragma unroll
    for (int fragment = 0; fragment < 6; ++fragment)
#pragma unroll
        for (int d = 0; d < 4; ++d)
            acc[fragment][d] = float(fragment + d + (begin >> 31));
    const unsigned scale = 0x7f7f7f7fu;
#pragma unroll 1
    for (int k = 0; k < slices; ++k) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                const unsigned a = m == 0 ? 0x22222222u : 0x44444444u;
                const unsigned b = n == 0 ? 0x22222222u : (n == 1 ? 0x33333333u : 0x44444444u);
                auto& v = acc[3*m+n];
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                             "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3}, %6, {0,0}, %6, {0,0};"
                             : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "r"(a), "r"(b), "r"(scale));
            }
        }
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i) sum += acc[i][0];
    unsigned end;
    asm volatile("{ .reg .pred p; setp.ge.f32 p,%1,0f00000000; mov.u32 %0,0; @p mov.u32 %0,%%clock; }"
                 : "=r"(end) : "f"(sum));
    auto& row = result[threadIdx.x];
    row.begin = begin;
    row.end = end;
#pragma unroll
    for (int f = 0; f < 6; ++f)
#pragma unroll
        for (int d = 0; d < 4; ++d)
            row.result[f][d] = acc[f][d];
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int slices = std::atoi(argv[1]), samples = std::atoi(argv[2]);
    if ((slices != 12 && slices != 36) || samples < 1) return 2;
    constexpr int lanes = 96;
    Lane* device;
    check(cudaMalloc(&device, lanes * sizeof(Lane)));
    std::vector<Lane> result(lanes);
    for (int sample = 0; sample < samples; ++sample) {
        tile_32x24<<<1,lanes>>>(slices,device);
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), device, lanes * sizeof(Lane), cudaMemcpyDeviceToHost));
        int first = 0, last = 0;
        for (const auto& row : result) {
            first = std::min(first, int(row.begin - result[0].begin));
            last = std::max(last, int(row.end - result[0].begin));
            for (int f = 0; f < 6; ++f) {
                const int a = 1 + f / 3;
                const int twice_b = 2 + f % 3;
                for (int d = 0; d < 4; ++d) {
                    float expected = float(32 * slices * a * twice_b + f + d + (row.begin >> 31));
                    if (row.result[f][d] != expected) {
                        std::fprintf(stderr, "fragment %d accumulator %d got %f expected %f\n",
                                     f, d, row.result[f][d], expected);
                        return 1;
                    }
                }
            }
        }
        if (last <= first || last - first > 1000000) return 1;
        std::printf("TILE32x24 warps=3 slices=%d sample=%d span=%d\n", slices, sample, last-first);
    }
    check(cudaFree(device));
}
