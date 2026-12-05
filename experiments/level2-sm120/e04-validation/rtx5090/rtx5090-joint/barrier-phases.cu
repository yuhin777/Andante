// Observe opaque state returned by two consecutive arrivals on one live barrier.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__global__ void observe(uint64_t* tokens) {
    __shared__ __align__(8) uint64_t barrier;
    unsigned addr = __cvta_generic_to_shared(&barrier);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr) : "memory");
    for (unsigned phase = 0; phase < 2; ++phase) {
        uint64_t token;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], 16;"
                     : "=l"(token) : "r"(addr) : "memory");
        tokens[phase] = token;
        asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], 16;\n"
                     "{ .reg .pred done; AGAIN: mbarrier.try_wait.parity.shared::cta.b64 "
                     "done, [%0], %1; @!done bra AGAIN; }" :: "r"(addr), "r"(phase) : "memory");
    }
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}

int main() {
    uint64_t states[2];
    uint64_t* device_states;
    check(cudaMalloc(&device_states, sizeof(states)), "allocate states");
    check(cudaMemset(device_states, 0x55, sizeof(states)), "initialize states");
    observe<<<1, 1>>>(device_states);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(states, device_states, sizeof(states), cudaMemcpyDeviceToHost), "read");
    check(cudaFree(device_states), "free states");
    std::printf("phase0=%016llx phase1=%016llx distinct=%d\n",
                static_cast<unsigned long long>(states[0]), static_cast<unsigned long long>(states[1]),
                states[0] != states[1]);
    return states[0] == states[1];
}
