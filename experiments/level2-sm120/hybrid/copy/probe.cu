// Single-kernel, coalesced copy on the native RTX 5090 CUDA runtime.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(call) do {                                                     \
    cudaError_t error = (call);                                              \
    if (error != cudaSuccess) {                                              \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error));   \
        std::exit(2);                                                        \
    }                                                                        \
} while (0)

constexpr unsigned MiB = 1u << 20;
constexpr unsigned threads = 256;
constexpr int warmups = 5, samples = 21;
struct Case {
    const char* role;
    unsigned bytes;
    float elapsed_ms[samples];
};
Case cases[] = {
    {"calibration", 256 * MiB, {}},
    {"calibration", 768 * MiB, {}},
    {"holdout", 512 * MiB, {}},
};

// An odd multiplier permutes 32-bit word indices. Change the pattern on
// every trial so an earlier copy cannot satisfy the next check.
__device__ unsigned pattern(unsigned word, unsigned trial) {
    return word * 0x9e3779b9u + trial * 0x85ebca6bu;
}

__global__ void prepare(unsigned* src, unsigned* dst, unsigned trial) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned value = pattern(i, trial);
    src[i] = value;
    dst[i] = ~value;
}

__global__ void stream_copy(const uint4* __restrict__ src, uint4* __restrict__ dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

__global__ void verify(const unsigned* src, const unsigned* dst, unsigned trial,
                       unsigned* first_bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned expected = pattern(i, trial);
    if (src[i] != expected || dst[i] != expected) atomicMin(first_bad, i);
}

void collect() {
    constexpr unsigned capacity = 768 * MiB;
    unsigned *src, *dst, *first_bad;
    CHECK(cudaMalloc(&src, capacity));
    CHECK(cudaMalloc(&dst, capacity));
    CHECK(cudaMalloc(&first_bad, sizeof(unsigned)));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    unsigned trial = 0;
    for (int rep = -warmups; rep < samples; ++rep) {
        // Rotate the starting size each round to distribute clock drift.
        constexpr int count = sizeof(cases) / sizeof(cases[0]);
        for (int j = 0; j < count; ++j) {
            Case& c = cases[(rep + warmups + j) % count];
            if (c.bytes > capacity || c.bytes % (threads * sizeof(uint4))) {
                std::fprintf(stderr, "Invalid copy size %u\n", c.bytes);
                std::exit(3);
            }
            unsigned blocks = c.bytes / (threads * sizeof(unsigned));
            ++trial;
            prepare<<<blocks, threads>>>(src, dst, trial);
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(start));
            stream_copy<<<blocks / 4, threads>>>(reinterpret_cast<const uint4*>(src),
                                                 reinterpret_cast<uint4*>(dst));
            CHECK(cudaEventRecord(stop));
            CHECK(cudaGetLastError());
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (!std::isfinite(ms) || ms <= 0) {
                std::fprintf(stderr, "Invalid duration on trial %u\n", trial);
                std::exit(4);
            }

            CHECK(cudaMemset(first_bad, 0xff, sizeof(unsigned)));
            verify<<<blocks, threads>>>(src, dst, trial, first_bad);
            CHECK(cudaGetLastError());
            unsigned bad;
            CHECK(cudaMemcpy(&bad, first_bad, sizeof(bad), cudaMemcpyDeviceToHost));
            if (bad != ~0u) {
                std::fprintf(stderr, "Trial %u, size %u: mismatch at word %u\n",
                             trial, c.bytes, bad);
                std::exit(5);
            }
            if (rep >= 0) c.elapsed_ms[rep] = ms;
        }
    }
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaFree(first_bad));
    CHECK(cudaFree(dst));
    CHECK(cudaFree(src));
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s OUTPUT.json\n", argv[0]);
        return 1;
    }
    CHECK(cudaSetDevice(0));
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d, 0));
    if (std::strcmp(d.name, "NVIDIA GeForce RTX 5090") || d.major != 12 ||
        d.minor != 0 || d.multiProcessorCount != 170 || d.l2CacheSize != 96 * MiB) {
        std::fprintf(stderr, "Expected a desktop RTX 5090 on visible device 0, got %s\n", d.name);
        return 3;
    }
    int driver, runtime;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    collect();

    // Exclusive creation protects prior runs, including concurrent writers.
    FILE* out = std::fopen(argv[1], "wx");
    if (!out) {
        std::perror(argv[1]);
        return 6;
    }
    std::fprintf(out,
        "{\n  \"schema\":\"sm120-copy-v1\",\n"
        "  \"device\":{\"name\":\"%s\",\"compute_capability\":\"%d.%d\","
        "\"sm_count\":%d,\"l2_bytes\":%d,\"driver_version\":%d,\"runtime_version\":%d},\n"
        "  \"warmups\":%d,\"samples\":%d,\"validated\":true,\n  \"cases\":[",
        d.name, d.major, d.minor, d.multiProcessorCount, d.l2CacheSize, driver, runtime,
        warmups, samples);
    const char* sep = "";
    for (const Case& c : cases) {
        std::fprintf(out, "%s\n    {\"role\":\"%s\",\"size_bytes\":%u,"
                     "\"traffic_bytes\":%u,\"elapsed_ms\":[", sep, c.role, c.bytes, 2 * c.bytes);
        for (int i = 0; i < samples; ++i)
            std::fprintf(out, "%s%.9g", i ? "," : "", c.elapsed_ms[i]);
        std::fputs("]}", out);
        sep = ",";
    }
    std::fputs("\n  ]\n}\n", out);
    bool failed = std::ferror(out);
    if (std::fclose(out) || failed) {
        std::fprintf(stderr, "Failed to write %s\n", argv[1]);
        std::remove(argv[1]);
        return 6;
    }
}
