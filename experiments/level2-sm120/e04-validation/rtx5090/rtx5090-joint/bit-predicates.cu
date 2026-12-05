// Build with -DBIT_WIDTH=16, 32 (default) or 64. Each image tests one comparison width.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef BIT_WIDTH
#define BIT_WIDTH 32
#endif
#if BIT_WIDTH == 16
using Word = uint16_t;
#define WIDTH "16"
#define REG "h"
#elif BIT_WIDTH == 32
using Word = uint32_t;
#define WIDTH "32"
#define REG "r"
#elif BIT_WIDTH == 64
using Word = uint64_t;
#define WIDTH "64"
#define REG "l"
#else
#error Unsupported bit width
#endif

namespace {
struct Row {
    Word value;
    uint32_t eq_zero, ne_zero, eq_ref, ne_ref;
};

__global__ void compare(const Word* magnitude, const Word* reference, Row* output) {
    unsigned i = threadIdx.x;
    Word value;
    asm volatile("neg.s" WIDTH " %0, %1;" : "=" REG(value) : REG(magnitude[i]));
#pragma unroll
    for (int step = 0; step < 10; ++step)
        asm volatile("add.s" WIDTH " %0, %0, 1;" : "+" REG(value));
    Row row;
    row.value = value;
    asm volatile("{ .reg .pred eq, ne, match, differ;\n"
                 "setp.eq.b" WIDTH " eq, %4, 0; selp.u32 %0, 1, 0, eq;\n"
                 "setp.ne.b" WIDTH " ne, %4, 0; selp.u32 %1, 1, 0, ne;\n"
                 "setp.eq.b" WIDTH " match, %4, %5; selp.u32 %2, 1, 0, match;\n"
                 "setp.ne.b" WIDTH " differ, %4, %5; selp.u32 %3, 1, 0, differ; }"
                 : "=&r"(row.eq_zero), "=&r"(row.ne_zero), "=&r"(row.eq_ref), "=r"(row.ne_ref)
                 : REG(value), REG(reference[i]));
    output[i] = row;
}

void check(cudaError_t error, const char* op) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    // At width 64 the last pair differs only above bit 31 after the ten additions.
    constexpr std::array<Word, 7> magnitude = {11, 10, 9, 10, 0, 11, static_cast<Word>(0x10000000aULL)};
    constexpr std::array<Word, 7> reference = {static_cast<Word>(-1), 0, 1, 1, 10, 0, 0};
    std::array<Row, magnitude.size()> output{};
    Word *device_mag, *device_ref;
    Row* device_out;
    check(cudaMalloc(&device_mag, sizeof(magnitude)), "allocate magnitudes");
    check(cudaMalloc(&device_ref, sizeof(reference)), "allocate references");
    check(cudaMalloc(&device_out, sizeof(output)), "allocate outputs");
    check(cudaMemcpy(device_mag, magnitude.data(), sizeof(magnitude), cudaMemcpyHostToDevice), "upload magnitudes");
    check(cudaMemcpy(device_ref, reference.data(), sizeof(reference), cudaMemcpyHostToDevice), "upload references");
    check(cudaMemset(device_out, 0x55, sizeof(output)), "initialize outputs");
    compare<<<1, magnitude.size()>>>(device_mag, device_ref, device_out);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(output.data(), device_out, sizeof(output), cudaMemcpyDeviceToHost), "read");
    unsigned errors = 0;
    std::puts("magnitude,reference,expected_value,value,expected_eq0,eq0,ne0,expected_match,match,differ");
    for (unsigned i = 0; i < magnitude.size(); ++i) {
        Word expected = static_cast<Word>(Word(10) - magnitude[i]);
        const Row& row = output[i];
        bool zero = expected == 0, equal = expected == reference[i];
        std::printf("%016llx,%016llx,%016llx,%016llx,%d,%u,%u,%d,%u,%u\n",
                    static_cast<unsigned long long>(magnitude[i]), static_cast<unsigned long long>(reference[i]),
                    static_cast<unsigned long long>(expected), static_cast<unsigned long long>(row.value),
                    zero, row.eq_zero, row.ne_zero, equal, row.eq_ref, row.ne_ref);
        errors += row.value != expected || row.eq_zero != zero || row.ne_zero != !zero ||
                  row.eq_ref != equal || row.ne_ref != !equal;
    }
    check(cudaFree(device_mag), "free magnitudes");
    check(cudaFree(device_ref), "free references");
    check(cudaFree(device_out), "free outputs");
    std::printf("width=%d samples=%zu mismatches=%u\n", BIT_WIDTH, output.size(), errors);
    return errors != 0;
}
