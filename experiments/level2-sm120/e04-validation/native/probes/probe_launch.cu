// Grid launch interval, CTA dispatch/launch rate, and __syncthreads() barrier release
// probes for RTX 5090 (SM120).
// Reused empty graph chain, CTA marker validation, and peer-checked __syncthreads() loop from:
//   - workspace/sm120-analytical/model/sm120-analytical/probes/independent.cu (rev cfe35f5)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/dispatch.cu (rev cfe35f5)
//   - workspace/sm120-analytical/model/sm120-analytical/probes/cta_barrier.cu (rev cfe35f5)

#include "common.cuh"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

namespace {

using namespace sm120_probe;

constexpr int kWarmups = 3;
constexpr int kReps = 13;

struct DispatchStamp {
    U64 start_ns;
    U64 end_ns;
    U64 start_c;
    U64 end_c;
    U32 sm;
};

struct BarrierRec {
    U64 cycles;
    U64 ns;
    U32 sm;
    int errors;
};

__global__ void empty_kernel() {
    asm volatile("");
}

__global__ void dispatch_stamp_kernel(U32* marker, DispatchStamp* stamps, int stamp_limit) {
    if (threadIdx.x == 0) {
        const U64 c0 = clock64();
        const U64 ns0 = global_timer_ns();
        const U32 sm = sm_id();
        marker[blockIdx.x] = blockIdx.x + 1u;
        const U64 c1 = clock64();
        const U64 ns1 = global_timer_ns();
        if (static_cast<int>(blockIdx.x) < stamp_limit) {
            stamps[blockIdx.x] = DispatchStamp{ns0, ns1, c0, c1, sm};
        }
    }
}

__global__ void barrier_kernel(BarrierRec* out, int groups) {
    extern __shared__ U32 scratch[];
    const U32 t = threadIdx.x;
    const U32 sm = sm_id();
    scratch[t] = t + blockIdx.x;
    __syncthreads();
    const U64 ns0 = global_timer_ns();
    const U64 c0 = clock64();
    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            __syncthreads();
        }
    }
    __syncthreads();
    const U64 c1 = clock64();
    const U64 ns1 = global_timer_ns();
    const U32 peer = blockDim.x - 1 - t;
    const int errors = __syncthreads_count(scratch[peer] != peer + blockIdx.x);
    if (t == 0) {
        out[blockIdx.x] = BarrierRec{c1 - c0, ns1 - ns0, sm, errors};
    }
}

void run_grid_graph(int ctas, int threads, int chain_len, cudaStream_t stream, U64* d_clock) {
    char cid[64];
    std::snprintf(cid, sizeof(cid), "graph_c%d_t%d_n%d", ctas, threads, chain_len);

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, empty_kernel));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < chain_len; ++i) {
        empty_kernel<<<ctas, threads, 0, stream>>>();
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_a));
    CHECK_CUDA(cudaEventCreate(&ev_b));

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        // Pre-fill stream with 250 us clock measurement so graph replay starts from active P0
        // and is insulated from CPU cudaGraphLaunch overhead.
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 250000ULL);
        CHECK_CUDA(cudaEventRecord(ev_a, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaEventRecord(ev_b, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_b));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_a, ev_b));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpy(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost));
        const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;
        if (rep >= 0) {
            emit_row(cid, "grid_graph", rep, "total_us", "us",
                     static_cast<double>(ms) * 1000.0, mhz, attr.numRegs, attr.localSizeBytes,
                     std::min(ctas, kExpectedSMs), 1);
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev_b));
    CHECK_CUDA(cudaEventDestroy(ev_a));
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
}

void run_cta_dispatch(int ctas, int threads, cudaStream_t stream,
                      U32* d_marker, DispatchStamp* d_stamps, U64* d_clock) {
    char cid[64];
    std::snprintf(cid, sizeof(cid), "dispatch_c%d_t%d", ctas, threads);
    constexpr int kReplay = 16;
    constexpr int kStampLimit = 2720;

    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, dispatch_stamp_kernel));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < kReplay; ++k) {
        dispatch_stamp_kernel<<<ctas, threads, 0, stream>>>(d_marker, d_stamps, 0);
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_a));
    CHECK_CUDA(cudaEventCreate(&ev_b));

    std::vector<U32> h_marker(ctas);
    const int n_stamps = std::min(ctas, kStampLimit);
    std::vector<DispatchStamp> h_stamps(n_stamps);

    for (int rep = -kWarmups; rep < kReps; ++rep) {
        CHECK_CUDA(cudaMemsetAsync(d_marker, 0, static_cast<size_t>(ctas) * sizeof(U32), stream));
        clock_ratio_kernel<<<1, 1, 0, stream>>>(d_clock, 250000ULL);
        CHECK_CUDA(cudaEventRecord(ev_a, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaEventRecord(ev_b, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_a, ev_b));
        U64 h_clk[2] = {0, 0};
        CHECK_CUDA(cudaMemcpy(h_clk, d_clock, sizeof(h_clk), cudaMemcpyDeviceToHost));
        const double mhz = (h_clk[1] > 0) ? (1000.0 * h_clk[0] / h_clk[1]) : 0.0;

        // Also run a single stamped launch to collect %globaltimer start spread and %smid coverage.
        CHECK_CUDA(cudaMemset(d_marker, 0, static_cast<size_t>(ctas) * sizeof(U32)));
        dispatch_stamp_kernel<<<ctas, threads, 0, stream>>>(d_marker, d_stamps, n_stamps);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(h_marker.data(), d_marker,
                                   static_cast<size_t>(ctas) * sizeof(U32),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_stamps.data(), d_stamps,
                                   static_cast<size_t>(n_stamps) * sizeof(DispatchStamp),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int i = 0; i < ctas; ++i) {
            if (h_marker[i] != static_cast<U32>(i + 1)) {
                std::fprintf(stderr, "Marker mismatch in %s at %d\n", cid, i);
                std::exit(4);
            }
        }

        if (rep >= 0) {
            std::vector<U64> starts;
            std::vector<U64> body_c;
            std::set<U32> sms;
            starts.reserve(n_stamps);
            body_c.reserve(n_stamps);
            U64 min_s = ~0ULL;
            U64 max_e = 0ULL;
            for (int i = 0; i < n_stamps; ++i) {
                starts.push_back(h_stamps[i].start_ns);
                body_c.push_back(h_stamps[i].end_c - h_stamps[i].start_c);
                sms.insert(h_stamps[i].sm);
                min_s = std::min(min_s, h_stamps[i].start_ns);
                max_e = std::max(max_e, h_stamps[i].end_ns);
            }
            std::sort(starts.begin(), starts.end());
            std::sort(body_c.begin(), body_c.end());
            const int wave1_n = std::min(n_stamps, kExpectedSMs);
            const double wave1_stagger = static_cast<double>(starts[wave1_n - 1] - starts[0]);
            const double all_start_span = static_cast<double>(starts.back() - starts.front());
            const double stamp_span_ns = static_cast<double>(max_e - min_s);
            const double med_body_c = static_cast<double>(body_c[body_c.size() / 2]);
            const int n_sms = static_cast<int>(sms.size());

            emit_row(cid, "cta_dispatch", rep, "elapsed_us_and_stagger", "us",
                     static_cast<double>(ms) * 1000.0 / kReplay, mhz,
                     attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "cta_dispatch", rep, "wave1_stagger_ns", "ns",
                     wave1_stagger, mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "cta_dispatch", rep, "all_start_span_ns", "ns",
                     all_start_span, mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "cta_dispatch", rep, "stamped_total_ns", "ns",
                     stamp_span_ns, mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
            emit_row(cid, "cta_dispatch", rep, "cta_stamp_body_cycles", "cycles",
                     med_body_c, mhz, attr.numRegs, attr.localSizeBytes, n_sms, 1);
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev_b));
    CHECK_CUDA(cudaEventDestroy(ev_a));
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
}

void run_barrier(int blocks, int warps, BarrierRec* d_out) {
    char cid[64];
    std::snprintf(cid, sizeof(cid), "barrier_b%d_w%d", blocks, warps);
    const int threads = warps * 32;
    const int ctas_per_sm = (blocks > kExpectedSMs) ? 2 : 1;
    const int smem_bytes = (ctas_per_sm == 2) ? kSmemReserve40K : kSmemReserve52K;
    const int joins = 4096;
    const int groups = joins / 32;

    CHECK_CUDA(cudaFuncSetAttribute(barrier_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    cudaFuncAttributes attr{};
    CHECK_CUDA(cudaFuncGetAttributes(&attr, barrier_kernel));
    int active = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, barrier_kernel, threads, smem_bytes));
    if (active < ctas_per_sm || attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Occupancy/spill error in %s: active=%d expected>=%d local=%zu\n",
                     cid, active, ctas_per_sm, attr.localSizeBytes);
        std::exit(4);
    }

    std::vector<BarrierRec> host(blocks);
    for (int rep = -kWarmups; rep < kReps; ++rep) {
        barrier_kernel<<<blocks, threads, smem_bytes>>>(d_out, groups);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(host.data(), d_out, blocks * sizeof(BarrierRec), cudaMemcpyDeviceToHost));

        std::map<U32, int> sm_counts;
        std::vector<double> cyc_per_join, mhz_list;
        for (int b = 0; b < blocks; ++b) {
            if (host[b].errors != 0 || host[b].cycles == 0 || host[b].ns == 0) {
                std::fprintf(stderr, "Barrier peer check failed in %s block %d\n", cid, b);
                std::exit(6);
            }
            sm_counts[host[b].sm] += 1;
            cyc_per_join.push_back(static_cast<double>(host[b].cycles) / joins);
            mhz_list.push_back(1000.0 * static_cast<double>(host[b].cycles) / static_cast<double>(host[b].ns));
        }
        if (blocks >= kExpectedSMs && static_cast<int>(sm_counts.size()) != kExpectedSMs) {
            std::fprintf(stderr, "Expected %d SMs in %s, got %zu\n", kExpectedSMs, cid, sm_counts.size());
            std::exit(5);
        }
        if (rep >= 0) {
            std::sort(cyc_per_join.begin(), cyc_per_join.end());
            std::sort(mhz_list.begin(), mhz_list.end());
            emit_row(cid, "barrier_release", rep, "cycles_per_join", "cycles",
                     cyc_per_join[cyc_per_join.size() / 2], mhz_list[mhz_list.size() / 2],
                     attr.numRegs, attr.localSizeBytes, static_cast<int>(sm_counts.size()), 1);
        }
    }
}

}  // namespace

int main() {
    require_rtx5090();

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    U64* d_clock = nullptr;
    U32* d_marker = nullptr;
    DispatchStamp* d_stamps = nullptr;
    BarrierRec* d_barrier = nullptr;
    CHECK_CUDA(cudaMalloc(&d_clock, 2 * sizeof(U64)));
    CHECK_CUDA(cudaMalloc(&d_marker, 10880 * sizeof(U32)));
    CHECK_CUDA(cudaMalloc(&d_stamps, 2720 * sizeof(DispatchStamp)));
    CHECK_CUDA(cudaMalloc(&d_barrier, 340 * sizeof(BarrierRec)));

    print_csv_header();

    // 1. Grid launch interval via CUDA Graph chains
    for (int n : {1, 8, 16, 32, 64, 128, 256}) {
        run_grid_graph(1, 32, n, stream, d_clock);
        run_grid_graph(170, 256, n, stream, d_clock);
    }
    for (int n : {1, 32, 128}) {
        run_grid_graph(85, 128, n, stream, d_clock);
        run_grid_graph(340, 512, n, stream, d_clock);
    }

    // 2. CTA launch latency & dispatch rate
    for (int t : {32, 256}) {
        for (int c : {1, 85, 170, 340, 680, 1360, 2720, 5440, 10880}) {
            run_cta_dispatch(c, t, stream, d_marker, d_stamps, d_clock);
        }
    }
    for (int t : {128, 512}) {
        for (int c : {170, 680, 2720}) {
            run_cta_dispatch(c, t, stream, d_marker, d_stamps, d_clock);
        }
    }

    // 3. __syncthreads() barrier release latency
    for (int b : {1, 170}) {
        for (int w : {1, 2, 4, 8, 12, 16, 24, 32}) {
            run_barrier(b, w, d_barrier);
        }
    }
    run_barrier(340, 16, d_barrier);

    CHECK_CUDA(cudaFree(d_barrier));
    CHECK_CUDA(cudaFree(d_stamps));
    CHECK_CUDA(cudaFree(d_marker));
    CHECK_CUDA(cudaFree(d_clock));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
