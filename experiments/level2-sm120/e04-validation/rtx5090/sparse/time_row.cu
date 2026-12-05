// The existing row harness calls this after it has narrowed the grid to the selected prefix.
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
constexpr int words_per_block = 1024;
constexpr int threads = 256;
constexpr int sweep_bytes = 192 * 1024 * 1024;
constexpr int blocks = sweep_bytes / sizeof(uint32_t) / words_per_block;
constexpr int sums_per_block = threads / 32;

__global__ void sweep(const uint32_t* scratch, uint32_t* sums) {
    uint32_t sum = 0;
    for (int i = threadIdx.x; i < words_per_block; i += blockDim.x)
        sum += __ldcg(scratch + blockIdx.x * words_per_block + i);
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (!(threadIdx.x % 32)) sums[blockIdx.x * sums_per_block + threadIdx.x / 32] = sum;
}

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

long long epoch_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
}

extern "C" unsigned attention_prefix_ctas();
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t measure_cudaLaunchKernel(const void* kernel, dim3 grid, dim3 block,
                                                void** args, size_t shared, cudaStream_t original) {
    if (original || grid.x != attention_prefix_ctas() || grid.y != 1 || grid.z != 1) return cudaErrorInvalidConfiguration;
    uint32_t *scratch, *sums;
    check(cudaMalloc(&scratch, sweep_bytes));
    check(cudaMalloc(&sums, blocks * sums_per_block * sizeof(uint32_t)));
    check(cudaMemset(scratch, 1, sweep_bytes));
    check(cudaDeviceSynchronize());
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    void* sweep_args[] = {&scratch, &sums};
    check(__real_cudaLaunchKernel(reinterpret_cast<const void*>(sweep), blocks, threads, sweep_args, 0, stream));
    check(cudaEventRecordWithFlags(start, stream, cudaEventRecordExternal));
    check(__real_cudaLaunchKernel(kernel, grid, block, args, shared, stream));
    check(cudaEventRecordWithFlags(end, stream, cudaEventRecordExternal));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    auto replay = [&] {
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
    };
    const auto warm_end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    do { replay(); } while (std::chrono::steady_clock::now() < warm_end);
    for (int i = 0; i < 5; ++i) replay();
    const bool profile = std::getenv("TRACE_ROW") != nullptr;
    if (profile) check(cudaProfilerStart());
    std::printf("samples_begin_unix_us=%lld\n", epoch_us());
    std::vector<float> times;
    for (int i = 0; i < 21; ++i) {
        replay();
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        times.push_back(1000 * ms);
        std::printf("sample=%d event_us=%.6f\n", i + 1, times.back());
    }
    std::printf("samples_end_unix_us=%lld\n", epoch_us());
    if (profile) check(cudaProfilerStop());
    std::sort(times.begin(), times.end());
    std::printf("median_event_us=%.6f sweep_bytes=%d\n", times[10], sweep_bytes);
    std::vector<uint32_t> checksums(blocks * sums_per_block);
    check(cudaMemcpy(checksums.data(), sums, checksums.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (!std::all_of(checksums.begin(), checksums.end(), [](uint32_t sum) {
        return sum == (words_per_block / sums_per_block) * 0x01010101u;
    })) throw std::runtime_error("L2 sweep checksum mismatch");
    std::puts("PASS L2 sweep checksums");
    return cudaSuccess;
}
