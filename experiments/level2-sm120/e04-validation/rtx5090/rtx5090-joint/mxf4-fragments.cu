// One warp performs one dense m16n8k64 MMA on a signed integer-valued MXFP4 tile with asymmetric per-block scales.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int rows = 16, cols = 8, inner = 64, lanes = 32;
struct Fragment {
    uint32_t a[4], b[2];
    float c[4];
    uint32_t scale_a, scale_b;
};

__global__ void mma(const Fragment* input, float* output) {
    unsigned lane = threadIdx.x;
    const Fragment& f = input[lane];
    float d[4];
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {2,1}, %15, {0,3};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(f.a[0]), "r"(f.a[1]), "r"(f.a[2]), "r"(f.a[3]),
                   "r"(f.b[0]), "r"(f.b[1]),
                   "f"(f.c[0]), "f"(f.c[1]), "f"(f.c[2]), "f"(f.c[3]), "r"(f.scale_a), "r"(f.scale_b));
    for (int i = 0; i < 4; ++i) output[4 * lane + i] = d[i];
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}

int sample(uint32_t& state) {
    state = 1664525u * state + 1013904223u;
    return int((state >> 16) % 9) - 4;
}

uint32_t e2m1(int value) {
    constexpr int magnitude[] = {0,2,4,5,6};
    return value < 0 ? 8 | magnitude[-value] : magnitude[value];
}

int accumulator(int row, int col) {
    return 1 + row * cols + col;
}
}  // namespace

int main() {
    int a[rows][inner], b[inner][cols];
    uint32_t state = 12345;
    for (auto& row : a)
        for (int& item : row) item = sample(state);
    for (auto& row : b)
        for (int& item : row) item = sample(state);

    // Pack each warp fragment according to PTX ISA, Matrix Fragments for mma.m16n8k64.
    std::array<Fragment, lanes> inputs{};
    for (int lane = 0; lane < lanes; ++lane) {
        int group = lane / 4, member = lane % 4;
        for (int byte = 0; byte < 4; ++byte) {
            inputs[lane].scale_a |= uint32_t(127 + (byte + lane) % 3) << (8 * byte);
            inputs[lane].scale_b |= uint32_t(127 + (byte + 2 * lane) % 3) << (8 * byte);
        }
        for (int reg = 0; reg < 4; ++reg) {
            int row = group + (reg % 2) * 8;
            for (int nibble = 0; nibble < 8; ++nibble) {
                int k = 8 * member + nibble + (reg / 2) * 32;
                inputs[lane].a[reg] |= e2m1(a[row][k]) << (4 * nibble);
            }
            inputs[lane].c[reg] = accumulator(group + 8 * (reg / 2), 2 * member + reg % 2);
        }
        for (int reg = 0; reg < 2; ++reg) {
            for (int nibble = 0; nibble < 8; ++nibble) {
                int k = 8 * member + nibble + reg * 32;
                inputs[lane].b[reg] |= e2m1(b[k][group]) << (4 * nibble);
            }
        }
    }

    std::array<float, rows * cols> results{};
    Fragment* device_input;
    float* device_output;
    check(cudaMalloc(&device_input, sizeof(inputs)), "allocate inputs");
    check(cudaMalloc(&device_output, sizeof(results)), "allocate outputs");
    check(cudaMemcpy(device_input, inputs.data(), sizeof(inputs), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_output, 0xff, sizeof(results)), "initialize outputs");
    mma<<<1, lanes>>>(device_input, device_output);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(results.data(), device_output, sizeof(results), cudaMemcpyDeviceToHost), "read");

    unsigned mismatches = 0;
    std::puts("row,column,expected,received");
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            int expected = accumulator(row, col);
            for (int k = 0; k < inner; ++k) {
                int lane_a = 4 * (row % 8) + 2 + row / 8, lane_b = 4 * col + 3;
                int block = k / 32;
                int scale_a = 1 << ((block + 2 + lane_a) % 3);
                int scale_b = 1 << ((block + 2 * lane_b) % 3);
                expected += a[row][k] * b[k][col] * scale_a * scale_b;
            }
            int lane = 4 * (row % 8) + col / 2;
            int reg = 2 * (row / 8) + col % 2;
            float received = results[lane * 4 + reg];
            std::printf("%d,%d,%d,%g\n", row, col, expected, received);
            mismatches += received != expected;
        }
    }
    check(cudaFree(device_input), "free inputs");
    check(cudaFree(device_output), "free outputs");
    std::printf("elements=%d mismatches=%u\n", rows * cols, mismatches);
    return mismatches != 0;
}
