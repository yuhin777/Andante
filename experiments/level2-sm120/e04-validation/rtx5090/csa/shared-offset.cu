// Exercise the descending shared histogram addresses used by the CSA selector.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr unsigned lanes = 32;
struct Result {
    unsigned loaded, stored, old_value, new_value, global;
};

__global__ void probe(const unsigned* input, Result* output) {
    __shared__ unsigned words[512];
    const unsigned lane = threadIdx.x;
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(words));
    const unsigned tag = 0x12340000u + lane;
    Result result;

    // Both bases equal base + 1024 - 32 * lane. Only the test path uses
    // subtraction, which can leave a carry above bit 31 in the simulator.
    unsigned clean;
    asm volatile("add.u32 %0, %1, %2;"
                 : "=r"(clean) : "r"(base), "r"(32u * ((lane ^ 31u) + 1u)));
    asm volatile("st.shared.u32 [%0+1016], %1;\n"
                 "st.shared.u32 [%0+1012], 0;\n"
                 "st.shared.u32 [%0+1008], %2;"
                 :: "r"(clean), "r"(tag), "r"(tag + 2) : "memory");
    __syncthreads();
    asm volatile("{ .reg .b32 addr;\n"
                 "sub.s32 addr, %2, %3;\n"
                 "st.shared.u32 [addr+1012], %4;\n"
                 "ld.shared.u32 %0, [addr+1016];\n"
                 "atom.shared.add.u32 %1, [addr+1008], 7; }"
                 : "=r"(result.loaded), "=r"(result.old_value)
                 : "r"(base + 1024u), "r"(32u * lane), "r"(tag + 1) : "memory");
    __syncthreads();
    asm volatile("ld.shared.u32 %0, [%1+1012];"
                 : "=r"(result.stored) : "r"(clean) : "memory");
    asm volatile("ld.shared.u32 %0, [%1+1008];"
                 : "=r"(result.new_value) : "r"(clean) : "memory");
    asm volatile("ld.global.u32 %0, [%1];"
                 : "=r"(result.global) : "l"(input + lane) : "memory");
    output[lane] = result;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed (%s)\n", operation, cudaGetErrorString(status));
        std::exit(2);
    }
}
}  // namespace

int main() {
    unsigned input[lanes], *source;
    Result observed[lanes], *dest;
    for (unsigned i = 0; i < lanes; ++i) input[i] = 0xcafe0000u + i;
    check(cudaMalloc(&source, sizeof(input)), "allocate input");
    check(cudaMalloc(&dest, sizeof(observed)), "allocate output");
    check(cudaMemcpy(source, input, sizeof(input), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(dest, 0xa5, sizeof(observed)), "initialize output");
    probe<<<1, lanes>>>(source, dest);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(observed, dest, sizeof(observed), cudaMemcpyDeviceToHost), "download");
    const bool high_address = reinterpret_cast<std::uintptr_t>(source) > UINT32_MAX;
    check(cudaFree(source), "free input");
    check(cudaFree(dest), "free output");

    unsigned failures = 0;
    for (unsigned i = 0; i < lanes; ++i) {
        const unsigned tag = 0x12340000u + i;
        const Result& r = observed[i];
        if (r.loaded == tag && r.stored == tag + 1 && r.old_value == tag + 2 &&
            r.new_value == tag + 9 && r.global == input[i]) continue;
        if (failures++ == 0)
            std::fprintf(stderr, "lane=%u load=%08x store=%08x atomic_old=%08x "
                         "atomic_new=%08x global=%08x\n",
                         i, r.loaded, r.stored, r.old_value, r.new_value, r.global);
    }
    std::printf("lanes=%u failed_lanes=%u global_above_4GiB=%u\n",
                lanes, failures, unsigned(high_address));
    return failures != 0;
}
