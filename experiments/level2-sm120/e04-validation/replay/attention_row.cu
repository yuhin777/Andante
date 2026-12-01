// Run the captured first query through both 32-head attention CTAs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void csa_launch_attention(__nv_bfloat16*, uint8_t*, int32_t*, uint8_t*, int32_t*,
                          int32_t*, int32_t*, const float*, __nv_bfloat16*, float*);

namespace {
constexpr size_t elements = 64 * 512;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
std::vector<T> read_prefix(const std::string& dir, const char* name, size_t n) {
    std::ifstream file(dir + "/" + name + ".bin", std::ios::binary);
    std::vector<T> data(n);
    if (!file.read(reinterpret_cast<char*>(data.data()), n*sizeof(T))) throw std::runtime_error(name);
    return data;
}

template<class T>
T* upload(const std::string& dir, const char* name, size_t n) {
    auto data = read_prefix<T>(dir, name, n);
    T* ptr;
    check(cudaMalloc(&ptr, n*sizeof(T)));
    check(cudaMemcpy(ptr, data.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

float decode(uint16_t value) {
    uint32_t raw = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &raw, sizeof(result));
    return result;
}
}

// Limit the grid at the host boundary while linking the full replay's
// attention object, including its original cold.num_tokens and both sink arguments.
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* kernel, dim3 grid, dim3 block,
                                               void** args, size_t shared, cudaStream_t stream) {
    if (grid.x != 2048 || grid.y != 1 || grid.z != 1 || block.x != 384 ||
        block.y != 1 || block.z != 1 || shared != 97936) return cudaErrorInvalidConfiguration;
    std::puts("First-query probe launches 2 of 2048 CTAs with the original cold descriptor");
    return __real_cudaLaunchKernel(kernel, dim3(2), block, args, shared, stream);
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: attention_row CAPTURE");
    const std::string dir = argv[1];
    auto* q = upload<__nv_bfloat16>(dir, "query", elements);
    auto* main = upload<uint8_t>(dir, "pool_main", 18*64*584);
    auto* extra = upload<uint8_t>(dir, "pool_extra", 512*64*584);
    auto* local_slots = upload<int32_t>(dir, "local", 128);
    auto* extra_slots = upload<int32_t>(dir, "extra", 512);
    auto* lens = upload<int32_t>(dir, "lens", 1);
    auto* counts = upload<int32_t>(dir, "counts", 1);
    auto* sink = upload<float>(dir, "sink", 64);
    __nv_bfloat16* out;
    float* lse;
    check(cudaMalloc(&out, elements*sizeof(*out)));
    check(cudaMemset(out, 0xff, elements*sizeof(*out)));
    check(cudaMalloc(&lse, 64*sizeof(*lse)));
    csa_launch_attention(q, main, local_slots, extra, extra_slots, lens, counts, sink, out, lse);
    check(cudaDeviceSynchronize());
    std::vector<uint16_t> got(elements);
    check(cudaMemcpy(got.data(), out, elements*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const auto expected = read_prefix<uint16_t>(dir, "out", elements);
    size_t outside = 0, changed = 0;
    double error2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < elements; ++i) {
        const double x = decode(got[i]), ref = decode(expected[i]);
        if (!std::isfinite(x) || !std::isfinite(ref)) throw std::runtime_error("nonfinite head output");
        const double e = std::abs(x-ref);
        changed += got[i] != expected[i];
        outside += e > 0.005 + 0.03*std::abs(ref);
        max_abs = std::max(max_abs, e);
        error2 += e*e;
        ref2 += ref*ref;
    }
    const double rel = std::sqrt(ref2 ? error2/ref2 : error2);
    std::printf("First query BF16 elements=%zu unequal_bits=%zu max_abs=%.9g relative_rms=%.9g outside_tolerance=%zu\n",
                elements, changed, max_abs, rel, outside);
    if (outside || rel >= 0.05) throw std::runtime_error("attention numerical mismatch");
    std::puts("PASS all 64 heads of the first query");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
