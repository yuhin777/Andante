// Launch the native indexer, captured Triton kernels and DSv4 attention on a single stream.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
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
void csa_prepare_index(const char*, int, int);
void csa_launch_index(int32_t*, bool);
void csa_verify_metadata();

namespace {
constexpr unsigned rows = 1024, heads = 64, width = 512, k = 512, window = 128;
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
    if (expected.size() != n) throw std::runtime_error("reference length: " + file);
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
    if (expected.size() != rows*heads*width) throw std::runtime_error(path);
    std::vector<uint16_t> actual(expected.size());
    check(cudaMemcpy(actual.data(), device, actual.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t changed = 0, outside = 0;
    double err2 = 0, ref2 = 0, max_abs = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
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

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: replay CAPTURE MODULES full|mapping|metadata");
    const string dir = argv[1], mode = argv[3];
    const bool mapping = mode == "mapping", metadata = mode == "metadata";
    if (!mapping && !metadata && mode != "full") throw std::runtime_error("unknown replay mode");
    constexpr int first = 130048, keys = 32768;
    check(cudaFree(nullptr));
    auto* ids = mapping ? upload<int32_t>(dir+"/ids.bin", rows*k) : poisoned<int32_t>(rows*k);
    if (!mapping) csa_prepare_index(dir.c_str(), first, keys);
    if (metadata) {
        csa_launch_index(ids, true);
        check(cudaDeviceSynchronize());
        csa_verify_metadata();
        std::vector<int32_t> actual(rows*k);
        check(cudaMemcpy(actual.data(), ids, actual.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (const auto value : actual) {
            if (uint32_t(value) != 0xa5a5a5a5u)
                throw std::runtime_error("inactive resident class wrote an ID");
        }
        std::puts("PASS inactive resident class preserved all 524288 poisoned IDs");
        return 0;
    }
    TritonKernel count(argv[2], "count_ids"), map(argv[2], "map_batch");
    auto* main_pages = upload<int32_t>(dir+"/table_main.bin", (first+rows)/64);
    auto* extra_pages = upload<int32_t>(dir+"/table_extra.bin", keys/64);
    auto* counts = poisoned<int32_t>(rows);
    auto* lens = poisoned<int32_t>(rows);
    auto* selected = poisoned<int32_t>(rows*k);
    auto* local = poisoned<int32_t>(rows*window);
    __nv_bfloat16 *q = nullptr, *out = nullptr;
    uint8_t *main_pool = nullptr, *extra_pool = nullptr;
    float *lse = nullptr, *sink = nullptr;
    if (!mapping) {
        q = upload<__nv_bfloat16>(dir+"/query.bin", rows*heads*width);
        constexpr int first_page = (first + 1 - window) / 64;
        main_pool = upload<uint8_t>(dir+"/pool_main.bin", ((first+rows)/64-first_page)*64*584);
        extra_pool = upload<uint8_t>(dir+"/pool_extra.bin", keys*584);
        sink = upload<float>(dir+"/sink.bin", heads);
        out = poisoned<__nv_bfloat16>(rows*heads*width);
        check(cudaMemset(out, 0xff, rows*heads*width*sizeof(*out)));
        lse = poisoned<float>(rows*heads);
    }

    // The captured map_batch compiles all shape/offset arguments as constants.
    // The last two PTX parameters in each module are Triton scratch pointers.
    void* scratch = nullptr;
    void* ca[] = {&ids, &counts, &scratch, &scratch};
    void* ma[] = {&ids, &counts, &main_pages, &extra_pages, &local, &selected,
                  &lens, &scratch, &scratch};
    for (const char* phase : {"cold", "warm"}) {
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start));
        if (!mapping) csa_launch_index(ids, false);
        count.launch(ca,16);
        map.launch(ma,0);
        if (!mapping)
            csa_launch_attention(q,main_pool,local,extra_pool,selected,lens,counts,sink,out,lse);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float elapsed;
        check(cudaEventElapsedTime(&elapsed, start, end));
        std::printf("INTERVAL mode=%s phase=%s device_event_ms=%.9g\n", mode.c_str(), phase, elapsed);
        if (!mapping) {
            csa_verify_metadata();
            verify(ids, rows*k, dir+"/ids.bin");
        }
        verify(counts, rows, dir+"/counts.bin");
        verify(lens, rows, dir+"/lens.bin");
        verify(local, rows*window, dir+"/local.bin");
        verify(selected, rows*k, dir+"/extra.bin");
        if (!mapping) verify_attention(out, dir+"/out.bin");
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n", e.what());
    return 1;
}
