// Run a single full-grid launch using the captured attention inputs in a fresh process.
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
constexpr size_t rows = 1024, heads = 64, width = 512;
constexpr size_t elements = rows * heads * width;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> T* allocate(size_t n) {
    T* ptr;
    check(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

template<class T> std::vector<T> read(const std::string& path, size_t n) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const size_t bytes = n * sizeof(T);
    if (in.tellg() != std::streamoff(bytes)) throw std::runtime_error(path);
    std::vector<T> data(n);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), bytes)) throw std::runtime_error(path);
    return data;
}

template<class T> T* upload(const std::string& path, size_t n) {
    const auto data = read<T>(path, n);
    T* ptr = allocate<T>(n);
    check(cudaMemcpy(ptr, data.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

double decode(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: attention_only CAPTURE");
    const auto dir = std::string(argv[1]) + "/";
    auto* query = upload<__nv_bfloat16>(dir + "query.bin", elements);
    auto* main_pool = upload<uint8_t>(dir + "pool_main.bin", 18 * 64 * 584);
    auto* extra_pool = upload<uint8_t>(dir + "pool_extra.bin", 512 * 64 * 584);
    auto* local = upload<int32_t>(dir + "local.bin", rows * 128);
    auto* extra = upload<int32_t>(dir + "extra.bin", rows * 512);
    auto* lens = upload<int32_t>(dir + "lens.bin", rows);
    auto* counts = upload<int32_t>(dir + "counts.bin", rows);
    auto* sink = upload<float>(dir + "sink.bin", heads);
    auto* out = allocate<__nv_bfloat16>(elements);
    auto* lse = allocate<float>(rows * heads);
    check(cudaMemset(out, 0xff, elements * sizeof(*out)));
    check(cudaDeviceSynchronize());
    csa_launch_attention(query, main_pool, local, extra_pool, extra, lens, counts, sink, out, lse);
    check(cudaDeviceSynchronize());

    std::vector<uint16_t> actual(elements);
    check(cudaMemcpy(actual.data(), out, elements * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const auto expected = read<uint16_t>(dir + "out.bin", elements);
    size_t unequal = 0, outside = 0;
    double max_abs = 0, error2 = 0, ref2 = 0;
    for (size_t i = 0; i < elements; ++i) {
        const double x = decode(actual[i]), ref = decode(expected[i]);
        if (!std::isfinite(x) || !std::isfinite(ref)) throw std::runtime_error("nonfinite BF16 output");
        const double error = std::abs(x - ref);
        unequal += actual[i] != expected[i];
        outside += error > 0.005 + 0.03 * std::abs(ref);
        error2 += error * error;
        ref2 += ref * ref;
        max_abs = std::max(max_abs, error);
    }
    const double rel = std::sqrt(ref2 ? error2 / ref2 : error2);
    std::printf("BF16 elements=%zu unequal_bits=%zu outside_tolerance=%zu max_abs=%.9g relative_rms=%.9g\n",
                elements, unequal, outside, max_abs, rel);
    if (outside || rel >= 0.05) throw std::runtime_error("BF16 output outside E4 tolerance");
    std::puts("PASS full-grid attention output");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
