// Sustained SM clock regime probe for RTX 5090 (SM120).
// Measures SM clock via clock64() vs %globaltimer across sustained single-CTA compute,
// full-SM compute, and full-SM memory workloads, paired with external nvidia-smi sampling.
// Reused dependent IMAD loop and clock sampling structure from:
//   - experiments/level2-sm120/e04-validation/rtx5090/rtx5090-clock/clock-probe.cu (rev c4e36a7)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/independent.cu (rev cfe35f5)

#include "common.cuh"

#include <chrono>
#include <cmath>
#include <vector>

namespace {

using namespace sm120_probe;

struct ClockSample {
    U64 cycles;
    U64 ns;
    U32 sm;
};

__global__ void sustained_compute_kernel(U32* state, int iters, ClockSample* out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    U32 v = state[tid];
    const U32 sm = sm_id();
    __syncthreads();
    const U64 t0 = global_timer_ns();
    const U64 c0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(v));
    }
    __syncthreads();
    const U64 c1 = clock64();
    const U64 t1 = global_timer_ns();
    state[tid] = v;
    if (threadIdx.x == 0) {
        out[blockIdx.x] = ClockSample{c1 - c0, t1 - t0, sm};
    }
}

__global__ void sustained_memory_kernel(const uint4* __restrict__ src,
                                        uint4* __restrict__ dst,
                                        size_t n_vec,
                                        int passes,
                                        ClockSample* out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const U32 sm = sm_id();
    __syncthreads();
    const U64 t0 = global_timer_ns();
    const U64 c0 = clock64();
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec; i += stride) {
            dst[i] = src[i];
        }
    }
    __syncthreads();
    const U64 c1 = clock64();
    const U64 t1 = global_timer_ns();
    if (threadIdx.x == 0) {
        out[blockIdx.x] = ClockSample{c1 - c0, t1 - t0, sm};
    }
}

void run_compute_regime(const char* config_id, const char* subprobe,
                        int blocks, int threads, int duration_s,
                        U32* d_state, ClockSample* d_samples, int regs) {
    using Clock = std::chrono::steady_clock;
    std::vector<ClockSample> host(blocks);
    // Warm up for 0.5 s to let P-state ramp from idle before recording repetitions.
    const auto warmup_start = Clock::now();
    while (Clock::now() - warmup_start < std::chrono::milliseconds(500)) {
        sustained_compute_kernel<<<blocks, threads>>>(d_state, 200000, d_samples);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    const auto start = Clock::now();
    std::fprintf(stderr, "CLOCK_WINDOW_BEGIN %s %.9f\n",
                 config_id, std::chrono::duration<double>(start.time_since_epoch()).count());
    int rep = 0;
    while (Clock::now() - start < std::chrono::seconds(duration_s)) {
        sustained_compute_kernel<<<blocks, threads>>>(d_state, 200000, d_samples);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(host.data(), d_samples, blocks * sizeof(ClockSample), cudaMemcpyDeviceToHost));
        std::vector<double> mhz_list;
        std::vector<U32> sms;
        for (int b = 0; b < blocks; ++b) {
            if (host[b].ns == 0 || host[b].cycles == 0) {
                std::fprintf(stderr, "Invalid zero clock/timer sample in %s\n", config_id);
                std::exit(4);
            }
            mhz_list.push_back(1000.0 * static_cast<double>(host[b].cycles) / static_cast<double>(host[b].ns));
            sms.push_back(host[b].sm);
        }
        std::sort(mhz_list.begin(), mhz_list.end());
        std::sort(sms.begin(), sms.end());
        sms.erase(std::unique(sms.begin(), sms.end()), sms.end());
        const double med_mhz = mhz_list[mhz_list.size() / 2];
        emit_row(config_id, subprobe, rep, "sustained_sm_mhz", "MHz",
                 med_mhz, med_mhz, regs, 0, static_cast<int>(sms.size()), 1);
        ++rep;
    }
    const auto end = Clock::now();
    std::fprintf(stderr, "CLOCK_WINDOW_END %s %.9f reps=%d\n",
                 config_id, std::chrono::duration<double>(end.time_since_epoch()).count(), rep);
}

void run_memory_regime(const char* config_id, const char* subprobe,
                       int blocks, int threads, int duration_s,
                       const uint4* d_src, uint4* d_dst, size_t n_vec,
                       ClockSample* d_samples, int regs) {
    using Clock = std::chrono::steady_clock;
    std::vector<ClockSample> host(blocks);
    const auto warmup_start = Clock::now();
    while (Clock::now() - warmup_start < std::chrono::milliseconds(500)) {
        sustained_memory_kernel<<<blocks, threads>>>(d_src, d_dst, n_vec, 2, d_samples);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    const auto start = Clock::now();
    std::fprintf(stderr, "CLOCK_WINDOW_BEGIN %s %.9f\n",
                 config_id, std::chrono::duration<double>(start.time_since_epoch()).count());
    int rep = 0;
    while (Clock::now() - start < std::chrono::seconds(duration_s)) {
        sustained_memory_kernel<<<blocks, threads>>>(d_src, d_dst, n_vec, 4, d_samples);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(host.data(), d_samples, blocks * sizeof(ClockSample), cudaMemcpyDeviceToHost));
        std::vector<double> mhz_list;
        std::vector<U32> sms;
        for (int b = 0; b < blocks; ++b) {
            if (host[b].ns == 0 || host[b].cycles == 0) {
                std::fprintf(stderr, "Invalid zero clock/timer sample in %s\n", config_id);
                std::exit(4);
            }
            mhz_list.push_back(1000.0 * static_cast<double>(host[b].cycles) / static_cast<double>(host[b].ns));
            sms.push_back(host[b].sm);
        }
        std::sort(mhz_list.begin(), mhz_list.end());
        std::sort(sms.begin(), sms.end());
        sms.erase(std::unique(sms.begin(), sms.end()), sms.end());
        const double med_mhz = mhz_list[mhz_list.size() / 2];
        emit_row(config_id, subprobe, rep, "sustained_sm_mhz", "MHz",
                 med_mhz, med_mhz, regs, 0, static_cast<int>(sms.size()), 1);
        ++rep;
    }
    const auto end = Clock::now();
    std::fprintf(stderr, "CLOCK_WINDOW_END %s %.9f reps=%d\n",
                 config_id, std::chrono::duration<double>(end.time_since_epoch()).count(), rep);
}

}  // namespace

int main(int argc, char** argv) {
    int duration_s = 3;
    if (argc >= 2) {
        duration_s = std::atoi(argv[1]);
        if (duration_s < 1 || duration_s > 30) {
            std::fprintf(stderr, "duration_s must be in [1, 30]\n");
            return 1;
        }
    }
    require_rtx5090();

    cudaFuncAttributes attr_comp{}, attr_mem{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr_comp, sustained_compute_kernel));
    CHECK_CUDA(cudaFuncGetAttributes(&attr_mem, sustained_memory_kernel));

    const int blocks = kExpectedSMs;
    const int threads = 256;
    constexpr size_t copy_bytes = 256ULL << 20;
    const size_t n_vec = copy_bytes / sizeof(uint4);

    U32* d_state = nullptr;
    ClockSample* d_samples = nullptr;
    uint4* d_src = nullptr;
    uint4* d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, static_cast<size_t>(blocks) * threads * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_samples, static_cast<size_t>(blocks) * sizeof(ClockSample)));
    CHECK_CUDA(cudaMalloc(&d_src, copy_bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, copy_bytes));
    CHECK_CUDA(cudaMemset(d_state, 1, static_cast<size_t>(blocks) * threads * sizeof(U32)));
    CHECK_CUDA(cudaMemset(d_src, 0x3a, copy_bytes));
    CHECK_CUDA(cudaMemset(d_dst, 0x00, copy_bytes));

    print_csv_header();
    run_compute_regime("clock_single_cta_compute", "single_cta_compute",
                       1, threads, duration_s, d_state, d_samples, attr_comp.numRegs);
    run_compute_regime("clock_full_sm_compute", "full_sm_compute",
                       blocks, threads, duration_s, d_state, d_samples, attr_comp.numRegs);
    run_memory_regime("clock_full_sm_memory", "full_sm_memory",
                      blocks, threads, duration_s, d_src, d_dst, n_vec, d_samples, attr_mem.numRegs);

    CHECK_CUDA(cudaFree(d_dst));
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_samples));
    CHECK_CUDA(cudaFree(d_state));
    return 0;
}
