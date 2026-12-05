// One warp performs one dense m16n8k32 MMA on a signed integer-valued E4M3 tile.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int rows = 16, cols = 8, inner = 32, lanes = 32;
struct Fragment {
    uint32_t a[4], b[2];
    float c[4];
};

__global__ void mma(const Fragment* input, float* output) {
    unsigned lane = threadIdx.x;
    const Fragment& f = input[lane];
    float d[4];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(f.a[0]), "r"(f.a[1]), "r"(f.a[2]), "r"(f.a[3]),
                   "r"(f.b[0]), "r"(f.b[1]),
                   "f"(f.c[0]), "f"(f.c[1]), "f"(f.c[2]), "f"(f.c[3]));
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

uint32_t e4m3(int value) {
    constexpr int magnitude[] = {0x00, 0x38, 0x40, 0x44, 0x48};
    return value < 0 ? 0x80 | magnitude[-value] : magnitude[value];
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

    // Pack each warp fragment according to PTX ISA, Matrix Fragments for mma.m16n8k32.
    std::array<Fragment, lanes> inputs{};
    for (int lane = 0; lane < lanes; ++lane) {
        int group = lane / 4, member = lane % 4;
        for (int reg = 0; reg < 4; ++reg) {
            int row = group + (reg % 2) * 8;
            for (int byte = 0; byte < 4; ++byte) {
                int k = 4 * member + byte + (reg / 2) * 16;
                inputs[lane].a[reg] |= e4m3(a[row][k]) << (8 * byte);
            }
            inputs[lane].c[reg] = accumulator(group + 8 * (reg / 2), 2 * member + reg % 2);
        }
        for (int reg = 0; reg < 2; ++reg) {
            for (int byte = 0; byte < 4; ++byte) {
                int k = 4 * member + byte + reg * 16;
                inputs[lane].b[reg] |= e4m3(b[k][group]) << (8 * byte);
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
            for (int k = 0; k < inner; ++k) expected += a[row][k] * b[k][col];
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
