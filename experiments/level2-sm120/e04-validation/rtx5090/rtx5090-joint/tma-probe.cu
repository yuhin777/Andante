// Sweep the maximum bytes submitted between TMA waits at fixed total work.
#include <cuda_runtime.h>
#ifdef TMA_PROBE_TENSOR_MAP
#include <cuda.h>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

constexpr int total_bytes = 32 * 1024;
constexpr int warpsize = 32;

__global__ void tma_probe(const uint32_t* source, uint32_t* sums,
                          uint64_t* elapsed, int window) {
    extern __shared__ __align__(128) uint32_t dest[];
    int lane = threadIdx.x;
    if (lane == 0) {
        uint32_t barrier = __cvta_generic_to_shared(dest + total_bytes / sizeof(*dest));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        uint64_t start = clock64();
        for (int offset = 0, phase = 0; offset < total_bytes; offset += window, phase ^= 1) {
            uint32_t shared = __cvta_generic_to_shared(dest + offset / sizeof(*dest));
#ifdef TMA_PROBE_TENSOR_MAP
            int row = offset / (128 * sizeof(*source));
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n\t"
                         "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%2], [%3, {%5, %4}], [%0];"
                         :: "r"(barrier), "r"(window), "r"(shared), "l"(source), "r"(row), "r"(0) : "memory");
#else
            const uint32_t* global = source + offset / sizeof(*source);
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n\t"
                         "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%3], %1, [%0];\n\t"
                         :: "r"(barrier), "r"(window), "r"(shared), "l"(global) : "memory");
#endif
            asm volatile("{ .reg .pred done; wait_phase: mbarrier.try_wait.parity.shared.b64 done, [%0], %1;\n\t"
                         "@!done bra.uni wait_phase; }"
                         :: "r"(barrier), "r"(phase) : "memory");
        }
        *elapsed = clock64() - start;
    }
    __syncwarp();
    uint32_t sum = 0;
    for (int i = lane; i < total_bytes / sizeof(*dest); i += warpsize)
        sum += dest[i];
    sums[lane] = sum;
}

// A streamed read visits every 32-byte sector of a separate 128 MiB allocation.
__global__ void evict(const uint32_t* data, uint32_t* sinks, int words) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t sum = 0;
    for (int i = index; i < words; i += gridDim.x * blockDim.x) {
        uint32_t value;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(data + i));
        sum += value;
    }
    sinks[index] = sum;
}

int main(int argc, char** argv) {
    bool native = argc == 2 && !std::strcmp(argv[1], "native");
    if (!native && (argc != 3 || std::strcmp(argv[1], "sim"))) return 2;
    int window = native ? 0 : std::atoi(argv[2]);
    if (!native && window != 8192 && window != 16384 && window != 32768) return 2;
    constexpr int words = total_bytes / sizeof(uint32_t);
    std::vector<uint32_t> input(words);
    std::array<uint32_t, warpsize> expected{}, received{};
    for (int i = 0; i < words; ++i) {
        input[i] = uint32_t(i) * 1664525u + 1013904223u;
        expected[i % warpsize] += input[i];
    }
    uint32_t *source, *sums, *trash = nullptr, *sink = nullptr;
    uint64_t* ticks;
    CUDA(cudaMalloc(&source, total_bytes));
    CUDA(cudaMalloc(&sums, sizeof(expected)));
    CUDA(cudaMalloc(&ticks, sizeof(*ticks)));
    CUDA(cudaMemcpy(source, input.data(), total_bytes, cudaMemcpyHostToDevice));
    constexpr int trash_bytes = 128 * 1024 * 1024;
    if (native) {
        CUDA(cudaMalloc(&trash, trash_bytes));
        CUDA(cudaMalloc(&sink, 256 * 256 * sizeof(*sink)));
        CUDA(cudaMemset(trash, 0x5a, trash_bytes));
    }
    const int sizes[] = {8192, 16384, 32768};
#ifdef TMA_PROBE_TENSOR_MAP
    // Build each tile descriptor before timing and preserve its required alignment.
    CUtensorMap* descriptors;
    CUDA(cudaMalloc(&descriptors, 3 * sizeof(CUtensorMap)));
    for (int i = 0; i < 3; ++i) {
        alignas(128) CUtensorMap descriptor;
        cuuint64_t dims[] = {128, 64};
        cuuint64_t strides[] = {128 * sizeof(uint32_t)};
        cuuint32_t box[] = {128, static_cast<cuuint32_t>(sizes[i] / strides[0])};
        cuuint32_t steps[] = {1, 1};
        CUresult result = cuTensorMapEncodeTiled(&descriptor, CU_TENSOR_MAP_DATA_TYPE_UINT32,
            2, source, dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (result != CUDA_SUCCESS) { std::fprintf(stderr, "Tensor-map encoding failed: %d\n", result); return 1; }
        CUDA(cudaMemcpy(descriptors + i, &descriptor, sizeof(descriptor), cudaMemcpyHostToDevice));
    }
#endif
    for (int block = 0; block < (native ? 10 : 1); ++block) {
        for (int pos = 0; pos < (native ? 3 : 1); ++pos) {
            if (native) {
                window = sizes[(block + pos) % 3];
                evict<<<256,256>>>(trash, sink, trash_bytes / sizeof(*trash));
                CUDA(cudaGetLastError());
            }
            const uint32_t* operand = source;
#ifdef TMA_PROBE_TENSOR_MAP
            int descriptor_index = (window == sizes[0]) ? 0 : (window == sizes[1]) ? 1 : 2;
            operand = reinterpret_cast<const uint32_t*>(descriptors + descriptor_index);
#endif
            tma_probe<<<1,warpsize,total_bytes + 8>>>(operand, sums, ticks, window);
            CUDA(cudaGetLastError());
            uint64_t elapsed;
            CUDA(cudaMemcpy(&elapsed, ticks, sizeof(elapsed), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(received.data(), sums, sizeof(received), cudaMemcpyDeviceToHost));
            if (received != expected || !elapsed) return 1;
            std::printf("PROBE,%d,%d,%d,%llu,PASS\n", block, pos, window,
                        static_cast<unsigned long long>(elapsed));
            std::fflush(stdout);
        }
    }
    return 0;
}
