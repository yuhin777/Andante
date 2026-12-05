// SPMD linear bulk copies. One or 32 issuing lanes share a completion barrier.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr unsigned lanes = 32, bytes = 448, words = bytes / sizeof(uint32_t);
constexpr uint32_t initial = 0xa55a5aa5;

__global__ void copy(const uint32_t* source, uint32_t* result, unsigned single) {
    __shared__ __align__(128) uint32_t tile[lanes][words];
    __shared__ __align__(8) uint64_t barrier;
    unsigned lane = threadIdx.x;
    unsigned addr = __cvta_generic_to_shared(&barrier);
    unsigned dest = __cvta_generic_to_shared(tile[lane]);
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    if (lane == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr) : "memory");
#pragma unroll 1
    for (unsigned phase = 0; phase < 2; ++phase) {
#pragma unroll 1
        for (unsigned w = 0; w < words; ++w)
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(dest + 4 * w), "r"(initial) : "memory");
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        unsigned mask = single ? 1u : (phase ? 0x80020022u : 0xffffffffu);
        unsigned count = single ? 1 : (phase ? 4 : lanes);
        if (lane == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(addr), "r"(count * bytes) : "memory");
        }
        __syncthreads();
        unsigned base = (phase * lanes + lane) * words;
        if (mask & (1u << lane))
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                         "[%0], [%1], %2, [%3], %4;"
                         :: "r"(dest), "l"(source + base), "r"(bytes), "r"(addr), "l"(policy) : "memory");
        __syncthreads();
        asm volatile("{ .reg .pred done; AGAIN: mbarrier.try_wait.parity.shared::cta.b64 "
                     "done, [%0], %1; @!done bra AGAIN; }" :: "r"(addr), "r"(phase) : "memory");
        for (unsigned w = 0; w < words; ++w) result[base + w] = tile[lane][w];
        __syncthreads();
    }
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main(int argc, char** argv) {
    bool single = argc == 2 && !std::strcmp(argv[1], "single");
    if (argc != 1 && !single) return 2;
    std::vector<uint32_t> input(2 * lanes * words), result(input.size());
    for (unsigned i = 0; i < input.size(); ++i) input[i] = 0xf0123456u + 0x9e3779b9u * i;
    size_t size = input.size() * sizeof(uint32_t);
    uint32_t *device_in, *device_out;
    check(cudaMalloc(&device_in, size), "allocate inputs");
    check(cudaMalloc(&device_out, size), "allocate outputs");
    check(cudaMemcpy(device_in, input.data(), size, cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_out, 0x55, size), "initialize outputs");
    copy<<<1, lanes>>>(device_in, device_out, single);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(result.data(), device_out, size, cudaMemcpyDeviceToHost), "read");
    unsigned errors = 0;
    std::puts("phase,lane,word,expected,received");
    for (unsigned i = 0; i < result.size(); ++i) {
        unsigned phase = i / (lanes * words);
        unsigned lane = (i / words) % lanes;
        bool active = single ? lane == 0 : (!phase || lane == 1 || lane == 5 || lane == 17 || lane == 31);
        uint32_t expected = active ? input[i] : initial;
        std::printf("%u,%u,%u,%08x,%08x\n", phase, lane, i % words, expected, result[i]);
        errors += result[i] != expected;
    }
    check(cudaFree(device_in), "free inputs");
    check(cudaFree(device_out), "free outputs");
    std::printf("words=%zu mismatches=%u\n", result.size(), errors);
    return errors != 0;
}
