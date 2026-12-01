// Time the full E4 replay's captured attention launch after a 192 MiB L2 sweep.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void csa_launch_attention(__nv_bfloat16*, uint8_t*, int32_t*, uint8_t*, int32_t*,
                          int32_t*, int32_t*, const float*, __nv_bfloat16*, float*);

namespace {
constexpr int rows = 1024, heads = 64, width = 512;
constexpr int sweep_bytes = 192 * 1024 * 1024, words_per_block = 1024;
constexpr int sweep_blocks = sweep_bytes / sizeof(uint32_t) / words_per_block;
cudaStream_t stream;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* allocate(size_t n) {
    T* ptr;
    check(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

template<class T> std::vector<T> read(const std::string& file, size_t n) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (in.tellg() != std::streamoff(n * sizeof(T))) throw std::runtime_error(file);
    std::vector<T> data(n);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), n * sizeof(T))) throw std::runtime_error(file);
    return data;
}

template<class T> T* upload(const std::string& file, size_t n) {
    const auto data = read<T>(file, n);
    T* ptr = allocate<T>(n);
    check(cudaMemcpy(ptr, data.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

// One checksum per warp keeps every 32-bit L2 load live without atomic traffic.
__global__ void sweep(const uint32_t* scratch, uint32_t* sums) {
    uint32_t sum = 0;
    for (int i = threadIdx.x; i < words_per_block; i += blockDim.x)
        sum += __ldcg(scratch + blockIdx.x * words_per_block + i);
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (!(threadIdx.x % 32)) sums[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = sum;
}
}

// Route the replay object's default-stream launch into the captured graph.
// All launch parameters, including its grid and cold descriptor, pass through intact.
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* kernel, dim3 grid, dim3 block,
                                               void** args, size_t shared, cudaStream_t original) {
    return __real_cudaLaunchKernel(kernel, grid, block, args, shared, original ? original : stream);
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: attention_only CAPTURE");
    const std::string dir = std::string(argv[1]) + "/";
    cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device, 0));
    std::printf("GPU %s SMs=%d cc=%d.%d uuid=", device.name, device.multiProcessorCount,
                device.major, device.minor);
    for (const auto byte : device.uuid.bytes) std::printf("%02x", static_cast<unsigned char>(byte));
    std::puts("");
    const size_t elements = rows * heads * width;
    auto* query = upload<__nv_bfloat16>(dir+"query.bin", elements);
    auto* main_pool = upload<uint8_t>(dir+"pool_main.bin", 18*64*584);
    auto* extra_pool = upload<uint8_t>(dir+"pool_extra.bin", 512*64*584);
    auto* local = upload<int32_t>(dir+"local.bin", rows*128);
    auto* extra = upload<int32_t>(dir+"extra.bin", rows*512);
    auto* lens = upload<int32_t>(dir+"lens.bin", rows);
    auto* counts = upload<int32_t>(dir+"counts.bin", rows);
    auto* sink = upload<float>(dir+"sink.bin", heads);
    auto* out = allocate<__nv_bfloat16>(elements);
    auto* lse = allocate<float>(rows*heads);
    auto* scratch = allocate<uint32_t>(sweep_bytes / sizeof(uint32_t));
    auto* sums = allocate<uint32_t>(sweep_blocks * 8);
    check(cudaMemset(scratch, 1, sweep_bytes));
    check(cudaMemset(out, 0xff, elements*sizeof(*out)));
    check(cudaDeviceSynchronize());

    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    sweep<<<sweep_blocks,256,0,stream>>>(scratch, sums);
    check(cudaGetLastError());
    check(cudaEventRecordWithFlags(start, stream, cudaEventRecordExternal));
    csa_launch_attention(query, main_pool, local, extra_pool, extra, lens, counts, sink, out, lse);
    check(cudaEventRecordWithFlags(stop, stream, cudaEventRecordExternal));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    auto replay = [&] {
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
    };
    const auto warm_end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    do { replay(); } while (std::chrono::steady_clock::now() < warm_end);
    for (int i = 0; i < 5; ++i) replay();

    const auto epoch_us = [] {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    std::printf("samples_begin_unix_us=%lld\n", static_cast<long long>(epoch_us()));
    std::vector<float> samples;
    for (int i = 0; i < 21; ++i) {
        replay();
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(1000 * ms);
        std::printf("sample=%d event_us=%.6f\n", i+1, samples.back());
    }
    std::printf("samples_end_unix_us=%lld\n", static_cast<long long>(epoch_us()));
    std::sort(samples.begin(), samples.end());
    std::printf("median_event_us=%.6f sweep_bytes=%d\n", samples[10], sweep_bytes);
    std::vector<uint32_t> checksums(sweep_blocks * 8);
    check(cudaMemcpy(checksums.data(), sums, checksums.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (!std::all_of(checksums.begin(), checksums.end(), [](uint32_t sum) {
        return sum == (words_per_block / 8) * 0x01010101u;
    })) throw std::runtime_error("L2 sweep checksum mismatch");
    std::vector<uint16_t> actual(elements);
    check(cudaMemcpy(actual.data(), out, elements*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const auto expected = read<uint16_t>(dir+"out.bin", elements);
    const auto decode = [](uint16_t bf16) {
        uint32_t bits = uint32_t(bf16) << 16;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return static_cast<double>(f);
    };
    size_t unequal = 0, outside = 0;
    double error2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < elements; ++i) {
        double x = decode(actual[i]), ref = decode(expected[i]);
        if (!std::isfinite(x) || !std::isfinite(ref)) throw std::runtime_error("nonfinite BF16");
        double diff = std::abs(x - ref);
        unequal += actual[i] != expected[i];
        outside += diff > 0.005 + 0.03 * std::abs(ref);
        max_abs = std::max(max_abs, diff);
        error2 += diff * diff;
        ref2 += ref * ref;
    }
    const double rel = std::sqrt(ref2 ? error2 / ref2 : error2);
    std::printf("BF16 elements=%zu unequal_bits=%zu outside_tolerance=%zu max_abs=%.9g relative_rms=%.9g\n",
                elements, unequal, outside, max_abs, rel);
    if (outside || rel >= 0.05) throw std::runtime_error("BF16 output outside E4 tolerance");
    std::puts("PASS sweep checksums and BF16 output");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
