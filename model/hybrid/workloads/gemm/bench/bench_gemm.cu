// Dense GEMM latency on one GPU through cuBLAS, timed with CUDA events.
// Median of TIMING_RUNS after WARMUP_RUNS. Writes one JSON object to the path
// given as argv[1].

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                       \
    do {                                                                       \
        cudaError_t _st = (expr);                                              \
        if (_st != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(_st), __FILE__, __LINE__);              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS(expr)                                                     \
    do {                                                                       \
        cublasStatus_t _st = (expr);                                          \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_st, __FILE__,  \
                    __LINE__);                                                 \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static const int WARMUP_RUNS = 5;
static const int TIMING_RUNS = 20;

struct Problem { int M, N, K; const char* precision; };

static const Problem PROBLEMS[] = {
    {128, 256, 64, "tf32"},    {256, 256, 128, "tf32"},
    {1024, 1024, 512, "tf32"}, {2048, 4096, 1024, "tf32"},
    {4096, 4096, 4096, "tf32"},{8192, 8192, 2048, "tf32"},
    {128, 256, 64, "fp16"},    {256, 256, 128, "fp16"},
    {1024, 1024, 512, "fp16"}, {2048, 4096, 1024, "fp16"},
    {4096, 4096, 4096, "fp16"},{8192, 8192, 2048, "fp16"},
};

template <typename T>
static T* alloc_filled(size_t count, unsigned seed) {
    std::vector<float> host(count);
    unsigned s = seed;
    for (size_t i = 0; i < count; ++i) {
        s = s * 1664525u + 1013904223u;
        host[i] = (float)(s % 1000) / 500.0f - 1.0f;
    }
    T* dev = nullptr;
    CHECK_CUDA(cudaMalloc(&dev, count * sizeof(T)));
    if constexpr (sizeof(T) == sizeof(float)) {
        CHECK_CUDA(cudaMemcpy(dev, host.data(), count * sizeof(float),
                              cudaMemcpyHostToDevice));
    } else {
        __half* tmp = new __half[count];
        for (size_t i = 0; i < count; ++i) tmp[i] = __float2half(host[i]);
        CHECK_CUDA(cudaMemcpy(dev, tmp, count * sizeof(__half),
                              cudaMemcpyHostToDevice));
        delete[] tmp;
    }
    return dev;
}

// Returns the median latency in milliseconds.
template <typename T>
static double bench(cublasHandle_t handle, int M, int N, int K, bool tf32) {
    const size_t a_count = (size_t)M * K;
    const size_t b_count = (size_t)K * N;
    const size_t c_count = (size_t)M * N;
    T* A = alloc_filled<T>(a_count, 1);
    T* B = alloc_filled<T>(b_count, 2);
    T* C = alloc_filled<T>(c_count, 3);

    // Column-major: C(MxN) = A(MxK) * B(KxN).
    const int lda = M, ldb = K, ldc = M;
    const float alpha = 1.0f, beta = 0.0f;

    CHECK_CUBLAS(cublasSetMathMode(
        handle, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));

    auto once = [&]() {
        if constexpr (sizeof(T) == sizeof(float)) {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                     &alpha, A, lda, B, ldb, &beta, C, ldc));
        } else {
            CHECK_CUBLAS(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, A,
                CUDA_R_16F, lda, B, CUDA_R_16F, ldb, &beta, C, CUDA_R_16F, ldc,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    };

    for (int i = 0; i < WARMUP_RUNS; ++i) once();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> samples;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    for (int i = 0; i < TIMING_RUNS; ++i) {
        CHECK_CUDA(cudaEventRecord(start));
        once();
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return median;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s output.json\n", argv[0]);
        return 2;
    }
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    FILE* out = fopen(argv[1], "w");
    if (!out) {
        perror(argv[1]);
        return 1;
    }
    fprintf(out, "{\n  \"schema\": \"andante.gemm_benchmark.v1\",\n");
    fprintf(out, "  \"gpu_name\": \"%s\",\n", prop.name);
    fprintf(out, "  \"clock_mhz\": %d,\n", prop.clockRate / 1000);
    fprintf(out, "  \"warmup_runs\": %d,\n  \"timing_runs\": %d,\n",
            WARMUP_RUNS, TIMING_RUNS);
    fprintf(out, "  \"results\": {\n");

    const int n = (int)(sizeof(PROBLEMS) / sizeof(PROBLEMS[0]));
    for (int i = 0; i < n; ++i) {
        const Problem& p = PROBLEMS[i];
        const bool tf32 = std::string(p.precision) == "tf32";
        const double ms = tf32 ? bench<float>(handle, p.M, p.N, p.K, true)
                               : bench<__half>(handle, p.M, p.N, p.K, false);
        const double us = ms * 1000.0;
        const double flops = 2.0 * (double)p.M * p.N * p.K;
        const double tflops = flops / (ms * 1e-3) / 1e12;
        char id[64];
        snprintf(id, sizeof(id), "m%d_n%d_k%d_%s", p.M, p.N, p.K, p.precision);
        fprintf(stderr, "%s  %.2f us  %.2f TFLOP/s\n", id, us, tflops);
        fprintf(out,
                "    \"%s\": {\"M\": %d, \"N\": %d, \"K\": %d, \"batch\": 1, "
                "\"precision\": \"%s\", \"latency_us\": %.4f, \"tflops\": %.4f}%s\n",
                id, p.M, p.N, p.K, p.precision, us, tflops, i == n - 1 ? "" : ",");
    }
    fprintf(out, "  }\n}\n");
    fclose(out);
    cublasDestroy(handle);
    return 0;
}
