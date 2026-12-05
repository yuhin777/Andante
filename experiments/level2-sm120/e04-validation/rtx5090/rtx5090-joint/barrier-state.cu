// Two phases copy independent 16-byte groups and check completion through parity waits.
// Define SINK_STATE for a discard operand, or WAIT_ON_TOKEN for a live-token control.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
__global__ void transfer(const uint32_t* source, uint32_t* result) {
    __shared__ __align__(16) uint32_t tile[4];
    __shared__ __align__(8) uint64_t barrier;
    unsigned address = __cvta_generic_to_shared(&barrier);
    unsigned dest = __cvta_generic_to_shared(tile);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "fence.proxy.async.shared::cta;" :: "r"(address) : "memory");
    for (unsigned phase = 0; phase < 2; ++phase) {
#ifdef SINK_STATE
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;"
                     :: "r"(address) : "memory");
#elif defined(WAIT_ON_TOKEN)
        unsigned long long token;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], 16;"
                     : "=l"(token) : "r"(address) : "memory");
#else
        asm volatile("{ .reg .b64 state;\n"
                     "mbarrier.arrive.expect_tx.shared::cta.b64 state, [%0], 16;\n}"
                     :: "r"(address) : "memory");
#endif
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], 16, [%2];" :: "r"(dest), "l"(source + 4 * phase),
                     "r"(address) : "memory");
#ifdef WAIT_ON_TOKEN
        asm volatile("{ .reg .pred done; AGAIN: mbarrier.try_wait.shared::cta.b64 "
                     "done, [%0], %1; @!done bra AGAIN; }" :: "r"(address), "l"(token) : "memory");
#else
        asm volatile("{ .reg .pred done; AGAIN: mbarrier.try_wait.parity.shared::cta.b64 "
                     "done, [%0], %1; @!done bra AGAIN; }" :: "r"(address), "r"(phase) : "memory");
#endif
        for (int i = 0; i < 4; ++i) result[4 * phase + i] = tile[i];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    constexpr std::array<uint32_t, 8> source = {
        0x10203040, 0xcafefeed, 0xffffffff, 0,
        0x99887766, 0x13371337, 0, 0xaabbccdd
    };
    std::array<uint32_t, 8> result{};
    uint32_t *device_source, *device_result;
    check(cudaMalloc(&device_source, sizeof(source)), "allocate source");
    check(cudaMalloc(&device_result, sizeof(result)), "allocate result");
    check(cudaMemcpy(device_source, source.data(), sizeof(source), cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_result, 0x55, sizeof(result)), "initialize results");
    transfer<<<1, 1>>>(device_source, device_result);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(result.data(), device_result, sizeof(result), cudaMemcpyDeviceToHost), "read");
    unsigned mismatches = 0;
    std::puts("phase,word,expected,received");
    for (unsigned i = 0; i < result.size(); ++i) {
        std::printf("%u,%u,%08x,%08x\n", i / 4, i % 4, source[i], result[i]);
        mismatches += result[i] != source[i];
    }
    check(cudaFree(device_source), "free source");
    check(cudaFree(device_result), "free result");
    std::printf("words=%zu mismatches=%u\n", result.size(), mismatches);
    return mismatches != 0;
}
