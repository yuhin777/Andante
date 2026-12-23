// Reproduce the contiguous FP32/BF16 normal draws in the E5 CUDA fixtures.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

template <class T>
__global__ void draw(T* out, int64_t n, uint64_t seed, uint64_t offset,
                     float mean, float stddev) {
    const int64_t id = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = gridDim.x * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, id, offset, &state);
    for (int64_t i = id; i < n; i += 4 * stride) {
        // PyTorch interleaves the four components across the whole grid.
        const float4 r = curand_normal4(&state);
        const float values[] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t k = i + j * stride;
            if (k < n) out[k] = T(mean + stddev * values[j]);
        }
    }
}

extern "C" int fixture_normal(void* out, int64_t n, bool bf16, float mean, float stddev,
                              uint64_t seed, uint64_t offset, int blocks, int threads,
                              cudaStream_t stream) {
    if (bf16)
        draw<<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat16*>(out), n, seed,
                                             offset, mean, stddev);
    else
        draw<<<blocks, threads, 0, stream>>>(static_cast<float*>(out), n, seed,
                                             offset, mean, stddev);
    return cudaGetLastError();
}
