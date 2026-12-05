// One arrival and two byte completions per phase. Swap the first two events
// to exercise both legal orders with identical totals and output.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void balance(unsigned* results, bool early) {
    __shared__ __align__(8) uint64_t barrier;
    const unsigned addr = __cvta_generic_to_shared(&barrier);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr) : "memory");
    for (unsigned phase = 0; phase < 2; ++phase) {
        if (early) {
            asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], 16;"
                         :: "r"(addr) : "memory");
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32;"
                     :: "r"(addr) : "memory");
        if (!early) {
            asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], 16;"
                         :: "r"(addr) : "memory");
        }
        asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], 16;"
                     :: "r"(addr) : "memory");
        asm volatile("{ .reg .pred p; AGAIN: mbarrier.try_wait.parity.shared::cta.b64 "
                     "p, [%0], %1; @!p bra AGAIN; }"
                     :: "r"(addr), "r"(phase) : "memory");
        results[phase] = 0xc0de0000u + phase;
    }
}

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "early") && std::strcmp(argv[1], "ordered"))) {
        std::fprintf(stderr, "usage: barrier-tx-balance early|ordered\n");
        return 2;
    }
    unsigned actual[2] = {};
    unsigned* out;
    check(cudaMalloc(&out, sizeof(actual)));
    check(cudaMemset(out, 0, sizeof(actual)));
    balance<<<1, 1>>>(out, std::strcmp(argv[1], "early") == 0);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(actual, out, sizeof(actual), cudaMemcpyDeviceToHost));
    check(cudaFree(out));
    std::printf("%s phase0=%08x phase1=%08x\n", argv[1], actual[0], actual[1]);
    return actual[0] != 0xc0de0000u || actual[1] != 0xc0de0001u;
}
