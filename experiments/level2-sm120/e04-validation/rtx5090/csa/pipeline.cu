// Launch the native indexer, captured Triton kernels and DSv4 attention on a single stream.
#include "index.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <charconv>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void csa_launch_attention(__nv_bfloat16*, uint8_t*, int32_t*, uint8_t*, int32_t*,
                          int32_t*, int32_t*, const float*, __nv_bfloat16*, float*);

namespace {
unsigned rows;
constexpr unsigned capacity = 1024, heads = 64, width = 512, k = 512, window = 128;
using std::string;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(e, &msg);
        throw std::runtime_error(msg ? msg : "CUDA driver API failure");
    }
}
template<typename T>
std::vector<T> read_file(const string& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (bytes <= 0 || static_cast<size_t>(bytes) % sizeof(T)) throw std::runtime_error(file);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), bytes)) throw std::runtime_error(file);
    return data;
}
template<typename T>
T* allocate(size_t n) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, sizeof(T) * n));
    return ptr;
}
template<typename T>
T* upload(const string& file, size_t n = 0) {
    auto x = read_file<T>(file);
    if (n && n != x.size()) throw std::runtime_error("input length: " + file);
    T* ptr = allocate<T>(x.size());
    check(cudaMemcpy(ptr, x.data(), x.size()*sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}
template<typename T>
void verify(const T* device, size_t n, const string& file) {
    auto expected = read_file<T>(file);
    if (expected.size() < n) throw std::runtime_error("reference length: " + file);
    std::vector<T> actual(n);
    check(cudaMemcpy(actual.data(), device, n*sizeof(T), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        if (actual[i] != expected[i]) throw std::runtime_error(
            file + ": first mismatch at " + std::to_string(i));
    }
    std::printf("PASS %s (%zu elements)\n", file.c_str(), n);
}
template<typename T>
T* poisoned(size_t n) {
    T* ptr = allocate<T>(n);
    check(cudaMemset(ptr, 0xa5, n * sizeof(T)));
    return ptr;
}

void verify_metadata(const CsaRowBounds& bounds) {
    std::vector<int32_t> lo(rows), hi(rows);
    std::vector<uint32_t> masks(bounds.row_ctas);
    check(cudaMemcpy(lo.data(), bounds.lo, lo.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(hi.data(), bounds.hi, hi.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(masks.data(), bounds.classes, masks.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < rows; ++i) {
        if (lo[i] != 0 || hi[i] != (130048 + static_cast<int>(i) + 1) / 4)
            throw std::runtime_error("row bounds mismatch at " + std::to_string(i));
    }
    for (auto mask : masks) {
        if (mask != 2) throw std::runtime_error("resident class mask mismatch");
    }
    std::printf("PASS %u causal row bounds and %d resident class masks\n", rows, bounds.row_ctas);
}

struct TritonKernel {
    CUmodule module;
    CUfunction function;
    TritonKernel(const string& dir, const char* name) {
        check(cuModuleLoad(&module, (dir + "/" + name + ".fatbin").c_str()));
        check(cuModuleGetFunction(&function, module, name));
    }
    void launch(void** args, unsigned shared) const {
        check(cuLaunchKernel(function, rows,1,1,128,1,1,shared,nullptr,args,nullptr));
    }
};

float decode_bf16(uint16_t bits) {
    uint32_t raw = uint32_t(bits) << 16;
    float result;
    std::memcpy(&result, &raw, sizeof(result));
    return result;
}

void verify_attention(const __nv_bfloat16* device, const string& path) {
    const auto expected = read_file<uint16_t>(path);
    if (expected.size() != capacity*heads*width) throw std::runtime_error(path);
    std::vector<uint16_t> actual(rows*heads*width);
    check(cudaMemcpy(actual.data(), device, actual.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t changed = 0, outside = 0;
    double err2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double x = decode_bf16(actual[i]), ref = decode_bf16(expected[i]);
        if (!std::isfinite(x) || !std::isfinite(ref))
            throw std::runtime_error("nonfinite attention at " + std::to_string(i));
        const double error = std::abs(x - ref);
        changed += actual[i] != expected[i];
        outside += error > 0.005 + 0.03*std::abs(ref);
        err2 += error*error;
        ref2 += ref*ref;
        if (error > max_abs) max_abs = error;
    }
    const double rel = ref2 ? std::sqrt(err2/ref2) : std::sqrt(err2);
    std::printf("Attention BF16 elements=%zu unequal_bits=%zu max_abs=%.9g relative_rms=%.9g outside_tolerance=%zu\n",
                actual.size(), changed, max_abs, rel, outside);
    if (outside || rel >= 0.05) throw std::runtime_error("attention numerical validation failed");
    std::printf("PASS %s (%zu elements)\n", path.c_str(), actual.size());
}
}

// The registered attention entry is unchanged. Only the host grid is limited.
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* kernel, dim3 grid, dim3 block,
                                                void** args, size_t shared, cudaStream_t stream) {
    if (grid.x != 2*capacity || grid.y != 1 || grid.z != 1 || block.x != 384 ||
        block.y != 1 || block.z != 1 || shared != 97936) return cudaErrorInvalidConfiguration;
    return __real_cudaLaunchKernel(kernel, dim3(2*rows), block, args, shared, stream);
}

extern "C" void observe_output_arm(const void*, uint64_t) __attribute__((weak));
extern "C" void observe_output_status(uint64_t*, uint64_t*) __attribute__((weak));

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: replay CAPTURE MODULES EVEN_PREFIX");
    const string dir = argv[1];
    const char* end = argv[3] + std::strlen(argv[3]);
    const auto value = std::from_chars(argv[3], end, rows);
    if (value.ec != std::errc{} || value.ptr != end || !rows || rows > capacity || rows % 2)
        throw std::runtime_error("prefix must be an even integer from 2 through 1024");
    check(cudaFree(nullptr));
    auto* ids = poisoned<int32_t>(capacity*k);
    // Keep the allocation order and full TMA backing extents of the registered replay.
    constexpr int nkeys = 32768;
    auto* q_index = upload<uint8_t>(dir+"/q_index.bin", capacity*heads*64);
    auto* keys = upload<uint8_t>(dir+"/k.bin", nkeys*64);
    auto* qs = upload<uint32_t>(dir+"/qs.bin", capacity*heads);
    auto* ks = upload<uint32_t>(dir+"/ks.bin", nkeys);
    auto* weights = upload<float>(dir+"/weights.bin", capacity*heads);
    const auto bounds = csa_prepare_index(rows, q_index, keys, qs, ks, weights);
    TritonKernel count(argv[2], "count_ids"), map(argv[2], "map_batch");
    auto* main_pages = upload<int32_t>(dir+"/table_main.bin", 2048);
    auto* extra_pages = upload<int32_t>(dir+"/table_extra.bin", 512);
    auto* counts = poisoned<int32_t>(capacity);
    auto* lens = poisoned<int32_t>(capacity);
    auto* selected = poisoned<int32_t>(capacity*k);
    auto* local = poisoned<int32_t>(capacity*window);
    auto* q = upload<__nv_bfloat16>(dir+"/query.bin", capacity*heads*width);
    auto* main_pool = upload<uint8_t>(dir+"/pool_main.bin", 18*64*584);
    auto* extra_pool = upload<uint8_t>(dir+"/pool_extra.bin", 512*64*584);
    auto* sink = upload<float>(dir+"/sink.bin", heads);
    auto* out = allocate<__nv_bfloat16>(capacity*heads*width);
    check(cudaMemset(out, 0xff, rows*heads*width*sizeof(*out)));
    auto* lse = poisoned<float>(capacity*heads);
    void* scratch = nullptr;
    void* ca[] = {&ids, &counts, &scratch, &scratch};
    void* ma[] = {&ids, &counts, &main_pages, &extra_pages, &local, &selected,
                  &lens, &scratch, &scratch};
    check(cudaDeviceSynchronize());
    const size_t bytes = rows*heads*width*sizeof(*out);
    if (!observe_output_arm || !observe_output_status) throw std::runtime_error("missing output observer");
    observe_output_arm(out, bytes);
    csa_launch_index(ids);
    count.launch(ca, 16);
    map.launch(ma, 0);
    csa_launch_attention(q, main_pool, local, extra_pool, selected, lens, counts, sink, out, lse);
    check(cudaDeviceSynchronize());
    uint64_t ack = 0, cycle = 0;
    observe_output_status(&ack, &cycle);
    verify_metadata(bounds);
    verify(ids, rows*k, dir+"/ids.bin");
    verify(counts, rows, dir+"/counts.bin");
    verify(lens, rows, dir+"/lens.bin");
    verify(local, rows*window, dir+"/local.bin");
    verify(selected, rows*k, dir+"/extra.bin");
    verify_attention(out, dir+"/out.bin");
    if (ack != bytes || !cycle)
        throw std::runtime_error("BF16 bytes acknowledged " + std::to_string(ack)
                                 + " of " + std::to_string(bytes));
    std::printf("FINAL_OUTPUT bytes=%llu cycle=%llu\n",
                static_cast<unsigned long long>(ack), static_cast<unsigned long long>(cycle));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
