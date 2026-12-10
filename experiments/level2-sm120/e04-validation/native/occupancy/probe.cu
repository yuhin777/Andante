// RTX 5090 (SM120) CUDA occupancy and device-attribute probe.
// Reports device attributes via cudaDeviceGetAttribute, kernel compile attributes
// via cudaFuncGetAttributes, carveout sensitivity, and occupancy sweeps via
// cudaOccupancyMaxActiveBlocksPerMultiprocessor as JSON to stdout.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

template <int N_REGS, int STATIC_SMEM_BYTES>
__device__ __forceinline__ void force_pressure_body(const float* __restrict__ in,
                                                    float* __restrict__ out,
                                                    unsigned long long* smem_sink) {
    extern __shared__ unsigned char dyn_smem[];
    const int tid = threadIdx.x;
    if (out != nullptr && tid == 0) {
        dyn_smem[0] = static_cast<unsigned char>(blockIdx.x & 0xff);
    }
    __syncthreads();
    if constexpr (STATIC_SMEM_BYTES > 0) {
        __shared__ unsigned char static_smem[STATIC_SMEM_BYTES];
        if (out != nullptr) {
            static_smem[tid % STATIC_SMEM_BYTES] = dyn_smem[0] ^ static_cast<unsigned char>(tid & 0xff);
        }
        __syncthreads();
        if (out != nullptr && tid == 0 && smem_sink != nullptr) {
            *smem_sink = static_cast<unsigned long long>(static_smem[0]);
        }
    }
    if constexpr (N_REGS > 0) {
        float acc[N_REGS];
        #pragma unroll
        for (int i = 0; i < N_REGS; ++i) {
            acc[i] = (in != nullptr) ? in[tid + i * 1024] : static_cast<float>(tid + i);
            asm volatile("" : "+f"(acc[i]));
        }
        const int half = (N_REGS > 1) ? (N_REGS / 2) : 0;
        #pragma unroll
        for (int i = 0; i < N_REGS; ++i) {
            acc[i] = acc[i] * 1.0001f + acc[(i + half) % N_REGS] * 0.5f;
        }
        #pragma unroll
        for (int i = 0; i < N_REGS; ++i) {
            asm volatile("" : "+f"(acc[i]));
        }
        if (out != nullptr) {
            #pragma unroll
            for (int i = 0; i < N_REGS; ++i) {
                out[tid + i * 1024] = acc[i];
            }
        }
    } else {
        if (out != nullptr && tid == 0) {
            out[0] = static_cast<float>(dyn_smem[0]);
        }
    }
}

#ifdef REG_VARIANT_ONLY
// Separate translation unit compiled with -maxrregcount=R to obtain exact
// register-capped image variants without restricting maxThreadsPerBlock via launch_bounds.
__global__ void REG_VARIANT_KERNEL(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   unsigned long long* smem_sink) {
    force_pressure_body<240, 0>(in, out, smem_sink);
}

extern "C" const void* REG_VARIANT_FN() {
    return reinterpret_cast<const void*>(REG_VARIANT_KERNEL);
}

#else

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t rc__ = (call);                                                                 \
        if (rc__ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__,             \
                         cudaGetErrorName(rc__), cudaGetErrorString(rc__));                        \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

template <int N_REGS, int STATIC_SMEM_BYTES>
__global__ void k_pressure(const float* __restrict__ in,
                           float* __restrict__ out,
                           unsigned long long* smem_sink) {
    force_pressure_body<N_REGS, STATIC_SMEM_BYTES>(in, out, smem_sink);
}

template <int MAX_THREADS, int MIN_BLOCKS>
__global__ void __launch_bounds__(MAX_THREADS, MIN_BLOCKS)
k_launch_bounds(const float* __restrict__ in,
                float* __restrict__ out,
                unsigned long long* smem_sink) {
    force_pressure_body<220, 0>(in, out, smem_sink);
}

#ifdef WITH_REG_VARIANTS
#define DECLARE_REG_VARIANT(R) extern "C" const void* get_kernel_rc##R();
DECLARE_REG_VARIANT(24)
DECLARE_REG_VARIANT(26)
DECLARE_REG_VARIANT(28)
DECLARE_REG_VARIANT(32)
DECLARE_REG_VARIANT(34)
DECLARE_REG_VARIANT(36)
DECLARE_REG_VARIANT(40)
DECLARE_REG_VARIANT(42)
DECLARE_REG_VARIANT(48)
DECLARE_REG_VARIANT(50)
DECLARE_REG_VARIANT(56)
DECLARE_REG_VARIANT(64)
DECLARE_REG_VARIANT(66)
DECLARE_REG_VARIANT(72)
DECLARE_REG_VARIANT(80)
DECLARE_REG_VARIANT(96)
DECLARE_REG_VARIANT(112)
DECLARE_REG_VARIANT(128)
DECLARE_REG_VARIANT(144)
DECLARE_REG_VARIANT(168)
DECLARE_REG_VARIANT(192)
DECLARE_REG_VARIANT(255)
#undef DECLARE_REG_VARIANT
#endif

struct KernelSpec {
    std::string name;
    std::string category;
    int target_param;
    int target_static_smem;
    int launch_bounds_threads;
    int launch_bounds_min_blocks;
    const void* func;
    cudaFuncAttributes attr_default;
    cudaFuncAttributes attr_after_optin;
    int optin_set_value;
    int optin_set_error;
    bool sweep_blocks;
    bool sweep_dynamic_smem;
};

struct AttrRow {
    const char* json_key;
    const char* cuda_name;
    cudaDeviceAttr attr;
    int value;
    cudaError_t rc;
};

struct SweepRow {
    std::string kernel;
    std::string sweep_group;
    int threads;
    int regs_per_thread;
    size_t static_smem;
    size_t dynamic_smem;
    int carveout;
    int active_blocks;
    int cuda_error;
    const char* cuda_error_name;
};

struct AvailDynRow {
    std::string kernel;
    int threads;
    int carveout;
    int num_blocks;
    size_t available_dynamic_smem;
    int cuda_error;
    const char* cuda_error_name;
};

static std::string json_escape(const char* s) {
    std::string out = "\"";
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') {
            out.push_back('\\');
        }
        out.push_back(*p);
    }
    out.push_back('"');
    return out;
}

static std::string format_uuid(const cudaUUID_t& u) {
    char buf[64];
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        static_cast<unsigned char>(u.bytes[0]), static_cast<unsigned char>(u.bytes[1]),
        static_cast<unsigned char>(u.bytes[2]), static_cast<unsigned char>(u.bytes[3]),
        static_cast<unsigned char>(u.bytes[4]), static_cast<unsigned char>(u.bytes[5]),
        static_cast<unsigned char>(u.bytes[6]), static_cast<unsigned char>(u.bytes[7]),
        static_cast<unsigned char>(u.bytes[8]), static_cast<unsigned char>(u.bytes[9]),
        static_cast<unsigned char>(u.bytes[10]), static_cast<unsigned char>(u.bytes[11]),
        static_cast<unsigned char>(u.bytes[12]), static_cast<unsigned char>(u.bytes[13]),
        static_cast<unsigned char>(u.bytes[14]), static_cast<unsigned char>(u.bytes[15]));
    return std::string(buf);
}

static void record_sweep_point(std::vector<SweepRow>& rows, const KernelSpec& ks,
                               const std::string& group, int threads, size_t dyn_smem,
                               int carveout, const cudaFuncAttributes& attr) {
    int active_blocks = -1;
    cudaError_t rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, ks.func, threads, dyn_smem);
    if (rc != cudaSuccess) {
        active_blocks = 0;
    }
    rows.push_back(SweepRow{
        ks.name,
        group,
        threads,
        attr.numRegs,
        attr.sharedSizeBytes,
        dyn_smem,
        carveout,
        active_blocks,
        static_cast<int>(rc),
        cudaGetErrorName(rc),
    });
}

static std::vector<size_t> build_dyn_smem_points(size_t static_smem, size_t max_dyn,
                                                 int smem_per_sm_attr, int smem_optin_attr,
                                                 int reserved_attr) {
    std::set<size_t> pts;
    auto add = [&](long long total_bytes) {
        if (total_bytes < 0) {
            return;
        }
        size_t val = static_cast<size_t>(total_bytes);
        if (val <= max_dyn) {
            pts.insert(val);
        }
    };

    // Coarse 128-byte grid across 0 .. max_dyn to capture every standard allocation step.
    for (size_t d = 0; d <= max_dyn; d += 128) {
        pts.insert(d);
    }
    pts.insert(max_dyn);

    // Explicit points near opt-in (e.g. 101,376) and key KiB milestones.
    const long long key_totals[] = {
        0, 1, 32, 64, 127, 128, 129, 255, 256, 257, 512, 1024, 2048, 3072, 4096, 8192,
        16384, 32768, 49152, 65536, 98304, 100352, 101376, 102400
    };
    for (long long tot : key_totals) {
        for (int off : {-128, -64, -1, 0, 1, 64, 128}) {
            add(tot + off - static_cast<long long>(static_smem));
        }
    }

    // Fine sub-unit steps around per-SM capacity transitions for B = 1 .. 24 blocks,
    // testing both maxSharedMemoryPerMultiprocessor and maxSharedMemoryPerBlockOptin,
    // and candidate reservations (0, device reserved attribute, 1024, 2048).
    const int cap_candidates[] = {smem_per_sm_attr, smem_optin_attr};
    const int res_candidates[] = {0, reserved_attr, 1024, 2048};
    for (int cap : cap_candidates) {
        if (cap <= 0) {
            continue;
        }
        for (int B = 1; B <= 24; ++B) {
            const long long per_block = cap / B;
            for (int res : res_candidates) {
                const long long target_dyn = per_block - res - static_cast<long long>(static_smem);
                for (int off : {-256, -129, -128, -127, -65, -64, -63, -32, -16, -2, -1, 0, 1, 2, 16, 32, 63, 64, 65, 127, 128, 129, 256}) {
                    add(target_dyn + off);
                }
            }
        }
    }
    return std::vector<size_t>(pts.begin(), pts.end());
}

int main() {
    const int dev = 0;
    CHECK_CUDA(cudaSetDevice(dev));

    int driver_ver = 0;
    int runtime_ver = 0;
    CHECK_CUDA(cudaDriverGetVersion(&driver_ver));
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime_ver));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    std::vector<AttrRow> dev_attrs = {
        {"multiProcessorCount", "cudaDevAttrMultiProcessorCount", cudaDevAttrMultiProcessorCount, 0, cudaSuccess},
        {"maxThreadsPerBlock", "cudaDevAttrMaxThreadsPerBlock", cudaDevAttrMaxThreadsPerBlock, 0, cudaSuccess},
        {"maxThreadsPerMultiProcessor", "cudaDevAttrMaxThreadsPerMultiProcessor", cudaDevAttrMaxThreadsPerMultiProcessor, 0, cudaSuccess},
        {"maxBlocksPerMultiprocessor", "cudaDevAttrMaxBlocksPerMultiprocessor", cudaDevAttrMaxBlocksPerMultiprocessor, 0, cudaSuccess},
        {"maxRegistersPerMultiprocessor", "cudaDevAttrMaxRegistersPerMultiprocessor", cudaDevAttrMaxRegistersPerMultiprocessor, 0, cudaSuccess},
        {"maxRegistersPerBlock", "cudaDevAttrMaxRegistersPerBlock", cudaDevAttrMaxRegistersPerBlock, 0, cudaSuccess},
        {"maxSharedMemoryPerMultiprocessor", "cudaDevAttrMaxSharedMemoryPerMultiprocessor", cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0, cudaSuccess},
        {"maxSharedMemoryPerBlock", "cudaDevAttrMaxSharedMemoryPerBlock", cudaDevAttrMaxSharedMemoryPerBlock, 0, cudaSuccess},
        {"maxSharedMemoryPerBlockOptin", "cudaDevAttrMaxSharedMemoryPerBlockOptin", cudaDevAttrMaxSharedMemoryPerBlockOptin, 0, cudaSuccess},
        {"reservedSharedMemoryPerBlock", "cudaDevAttrReservedSharedMemoryPerBlock", cudaDevAttrReservedSharedMemoryPerBlock, 0, cudaSuccess},
        {"warpSize", "cudaDevAttrWarpSize", cudaDevAttrWarpSize, 0, cudaSuccess},
        {"clockRate", "cudaDevAttrClockRate", cudaDevAttrClockRate, 0, cudaSuccess},
        {"memoryClockRate", "cudaDevAttrMemoryClockRate", cudaDevAttrMemoryClockRate, 0, cudaSuccess},
        {"computeCapabilityMajor", "cudaDevAttrComputeCapabilityMajor", cudaDevAttrComputeCapabilityMajor, 0, cudaSuccess},
        {"computeCapabilityMinor", "cudaDevAttrComputeCapabilityMinor", cudaDevAttrComputeCapabilityMinor, 0, cudaSuccess},
        {"l2CacheSize", "cudaDevAttrL2CacheSize", cudaDevAttrL2CacheSize, 0, cudaSuccess},
    };

    auto get_attr_val = [&](const char* key) -> int {
        for (const auto& row : dev_attrs) {
            if (std::strcmp(row.json_key, key) == 0 && row.rc == cudaSuccess) {
                return row.value;
            }
        }
        return -1;
    };

    for (auto& row : dev_attrs) {
        row.rc = cudaDeviceGetAttribute(&row.value, row.attr, dev);
    }

    const int smem_per_sm_attr = get_attr_val("maxSharedMemoryPerMultiprocessor");
    const int smem_optin_attr = get_attr_val("maxSharedMemoryPerBlockOptin");
    const int smem_reserved_attr = get_attr_val("reservedSharedMemoryPerBlock");

    std::vector<KernelSpec> kernels;
    auto add_kernel = [&](const std::string& name, const std::string& cat, int param,
                          int static_smem, int lb_threads, int lb_blocks, const void* fn,
                          bool sweep_blocks, bool sweep_dyn) {
        KernelSpec ks{};
        ks.name = name;
        ks.category = cat;
        ks.target_param = param;
        ks.target_static_smem = static_smem;
        ks.launch_bounds_threads = lb_threads;
        ks.launch_bounds_min_blocks = lb_blocks;
        ks.func = fn;
        ks.sweep_blocks = sweep_blocks;
        ks.sweep_dynamic_smem = sweep_dyn;
        CHECK_CUDA(cudaFuncGetAttributes(&ks.attr_default, ks.func));
        const int max_dyn = smem_optin_attr - static_cast<int>(ks.attr_default.sharedSizeBytes);
        ks.optin_set_value = max_dyn;
        cudaError_t set_rc = cudaFuncSetAttribute(ks.func, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
        ks.optin_set_error = static_cast<int>(set_rc);
        CHECK_CUDA(cudaFuncGetAttributes(&ks.attr_after_optin, ks.func));
        kernels.push_back(ks);
    };

    // Static SMEM variants (0, 1 KiB, 48 KiB)
    add_kernel("k_smem_0", "static_smem", 0, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<0, 0>), true, true);
    add_kernel("k_smem_1k", "static_smem", 0, 1024, 0, 0, reinterpret_cast<const void*>(k_pressure<0, 1024>), true, true);
    add_kernel("k_smem_48k", "static_smem", 0, 49152, 0, 0, reinterpret_cast<const void*>(k_pressure<0, 49152>), true, true);

    // Forced register pressure variants
    add_kernel("k_press_16", "forced_pressure", 16, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<16, 0>), true, false);
    add_kernel("k_press_24", "forced_pressure", 24, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<24, 0>), true, false);
    add_kernel("k_press_32", "forced_pressure", 32, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<32, 0>), true, false);
    add_kernel("k_press_40", "forced_pressure", 40, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<40, 0>), true, false);
    add_kernel("k_press_48", "forced_pressure", 48, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<48, 0>), true, false);
    add_kernel("k_press_64", "forced_pressure", 64, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<64, 0>), true, false);
    add_kernel("k_press_80", "forced_pressure", 80, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<80, 0>), true, false);
    add_kernel("k_press_96", "forced_pressure", 96, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<96, 0>), true, false);
    add_kernel("k_press_128", "forced_pressure", 128, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<128, 0>), true, false);
    add_kernel("k_press_160", "forced_pressure", 160, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<160, 0>), true, false);
    add_kernel("k_press_200", "forced_pressure", 200, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<200, 0>), true, false);
    add_kernel("k_press_250", "forced_pressure", 250, 0, 0, 0, reinterpret_cast<const void*>(k_pressure<250, 0>), true, false);

    // __launch_bounds__ variants
    add_kernel("k_lb_1024_1", "launch_bounds", 0, 0, 1024, 1, reinterpret_cast<const void*>(k_launch_bounds<1024, 1>), true, false);
    add_kernel("k_lb_1024_2", "launch_bounds", 0, 0, 1024, 2, reinterpret_cast<const void*>(k_launch_bounds<1024, 2>), true, false);
    add_kernel("k_lb_512_3", "launch_bounds", 0, 0, 512, 3, reinterpret_cast<const void*>(k_launch_bounds<512, 3>), true, false);
    add_kernel("k_lb_256_3", "launch_bounds", 0, 0, 256, 3, reinterpret_cast<const void*>(k_launch_bounds<256, 3>), true, false);
    add_kernel("k_lb_256_4", "launch_bounds", 0, 0, 256, 4, reinterpret_cast<const void*>(k_launch_bounds<256, 4>), true, false);
    add_kernel("k_lb_256_6", "launch_bounds", 0, 0, 256, 6, reinterpret_cast<const void*>(k_launch_bounds<256, 6>), true, false);
    add_kernel("k_lb_128_5", "launch_bounds", 0, 0, 128, 5, reinterpret_cast<const void*>(k_launch_bounds<128, 5>), true, false);
    add_kernel("k_lb_128_10", "launch_bounds", 0, 0, 128, 10, reinterpret_cast<const void*>(k_launch_bounds<128, 10>), true, false);
    add_kernel("k_lb_64_1", "launch_bounds", 0, 0, 64, 1, reinterpret_cast<const void*>(k_launch_bounds<64, 1>), true, false);

#ifdef WITH_REG_VARIANTS
#define ADD_REG_VARIANT(R) \
    add_kernel("k_rc_" #R, "maxrregcount", R, 0, 0, 0, get_kernel_rc##R(), true, false);
    ADD_REG_VARIANT(24)
    ADD_REG_VARIANT(26)
    ADD_REG_VARIANT(28)
    ADD_REG_VARIANT(32)
    ADD_REG_VARIANT(34)
    ADD_REG_VARIANT(36)
    ADD_REG_VARIANT(40)
    ADD_REG_VARIANT(42)
    ADD_REG_VARIANT(48)
    ADD_REG_VARIANT(50)
    ADD_REG_VARIANT(56)
    ADD_REG_VARIANT(64)
    ADD_REG_VARIANT(66)
    ADD_REG_VARIANT(72)
    ADD_REG_VARIANT(80)
    ADD_REG_VARIANT(96)
    ADD_REG_VARIANT(112)
    ADD_REG_VARIANT(128)
    ADD_REG_VARIANT(144)
    ADD_REG_VARIANT(168)
    ADD_REG_VARIANT(192)
    ADD_REG_VARIANT(255)
#undef ADD_REG_VARIANT
#endif

    const int block_sizes[] = {
        1, 16, 31, 32, 33, 64, 65, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 640, 768, 896, 1024
    };

    std::vector<SweepRow> main_sweep;
    std::vector<SweepRow> carveout_comparison;
    std::vector<SweepRow> boundary_checks;
    std::vector<AvailDynRow> avail_dyn_checks;

    // 1. Carveout comparison on k_smem_0 (and k_smem_1k, k_smem_48k):
    // Test default carveout (-1) vs explicit carveouts {0, 25, 50, 75, 100} on representative sizes,
    // and compare full dynamic smem sweep between default carveout and carveout = 100.
    {
        const KernelSpec& k0 = kernels[0];  // k_smem_0
        const int diag_carveouts[] = {-1, 0, 25, 50, 75, 100};
        const size_t diag_dyn[] = {0, 4096, 16384, 32768, 49152, 65536, 81920, 98304, 100352, 101376};
        for (int c : diag_carveouts) {
            CHECK_CUDA(cudaFuncSetAttribute(k0.func, cudaFuncAttributePreferredSharedMemoryCarveout, c));
            cudaFuncAttributes cur_attr{};
            CHECK_CUDA(cudaFuncGetAttributes(&cur_attr, k0.func));
            for (size_t d : diag_dyn) {
                if (d <= static_cast<size_t>(k0.optin_set_value)) {
                    record_sweep_point(carveout_comparison, k0, "carveout_diag", 32, d, c, cur_attr);
                }
            }
            for (int b = 1; b <= 24; ++b) {
                size_t avail = 0;
                cudaError_t arc = cudaOccupancyAvailableDynamicSMemPerBlock(&avail, k0.func, b, 32);
                avail_dyn_checks.push_back(AvailDynRow{
                    k0.name, 32, c, b, avail, static_cast<int>(arc), cudaGetErrorName(arc)
                });
            }
        }
        // Reset k_smem_0 back to default carveout (-1) before default-vs-100 sweeps.
        CHECK_CUDA(cudaFuncSetAttribute(k0.func, cudaFuncAttributePreferredSharedMemoryCarveout, -1));
    }

    // 2. Main sweep:
    // Record default carveout (-1) sweeps for static-SMEM kernels, then explicitly set
    // cudaFuncAttributePreferredSharedMemoryCarveout = 100 (max shared) on all kernels for
    // the primary sweep so every point in `sweep` runs under a single documented carveout setting.
    for (const auto& ks : kernels) {
        if (ks.sweep_dynamic_smem) {
            const size_t max_dyn = static_cast<size_t>(std::max(0, ks.optin_set_value));
            const std::vector<size_t> dyn_pts = build_dyn_smem_points(
                ks.attr_after_optin.sharedSizeBytes, max_dyn,
                smem_per_sm_attr, smem_optin_attr, smem_reserved_attr);

            CHECK_CUDA(cudaFuncSetAttribute(ks.func, cudaFuncAttributePreferredSharedMemoryCarveout, -1));
            cudaFuncAttributes attr_def{};
            CHECK_CUDA(cudaFuncGetAttributes(&attr_def, ks.func));
            for (size_t d : dyn_pts) {
                record_sweep_point(carveout_comparison, ks, "full_dyn_default_carveout",
                                   32, d, attr_def.preferredShmemCarveout, attr_def);
            }
        }

        CHECK_CUDA(cudaFuncSetAttribute(ks.func, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        cudaFuncAttributes attr_100{};
        CHECK_CUDA(cudaFuncGetAttributes(&attr_100, ks.func));

        if (ks.sweep_blocks) {
            for (int bs : block_sizes) {
                if (bs <= attr_100.maxThreadsPerBlock) {
                    record_sweep_point(main_sweep, ks, "block_and_regs", bs, 0,
                                       attr_100.preferredShmemCarveout, attr_100);
                } else {
                    record_sweep_point(boundary_checks, ks, "exceeds_func_max_threads", bs, 0,
                                       attr_100.preferredShmemCarveout, attr_100);
                }
            }
            if (ks.name == "k_smem_0") {
                record_sweep_point(boundary_checks, ks, "exceeds_device_max_threads", 1025, 0,
                                   attr_100.preferredShmemCarveout, attr_100);
            }
        }

        if (ks.sweep_dynamic_smem) {
            const size_t max_dyn = static_cast<size_t>(std::max(0, ks.optin_set_value));
            const std::vector<size_t> dyn_pts = build_dyn_smem_points(
                attr_100.sharedSizeBytes, max_dyn,
                smem_per_sm_attr, smem_optin_attr, smem_reserved_attr);

            // Fine dynamic SMEM sweep at threads = 32 (warps=1, isolates SMEM and block limit)
            for (size_t d : dyn_pts) {
                record_sweep_point(main_sweep, ks, "dyn_smem_carveout100_t32",
                                   32, d, attr_100.preferredShmemCarveout, attr_100);
            }

            // Joint warp + static/dynamic SMEM checks across representative block sizes
            const int joint_threads[] = {33, 96, 128, 256, 512, 1024};
            const size_t joint_dyn[] = {0, 1, 1024, 16384, 32768, 49152, 50176, 50177, 101248, 101376};
            for (int jt : joint_threads) {
                if (jt > attr_100.maxThreadsPerBlock) {
                    continue;
                }
                for (size_t jd : joint_dyn) {
                    if (jd <= max_dyn) {
                        record_sweep_point(main_sweep, ks, "dyn_smem_carveout100_joint",
                                           jt, jd, attr_100.preferredShmemCarveout, attr_100);
                    }
                }
            }

            // Boundary check: 1 byte and 128 bytes above opt-in limit
            record_sweep_point(boundary_checks, ks, "exceeds_optin_plus_1",
                               32, max_dyn + 1, attr_100.preferredShmemCarveout, attr_100);
            record_sweep_point(boundary_checks, ks, "exceeds_optin_plus_128",
                               32, max_dyn + 128, attr_100.preferredShmemCarveout, attr_100);
        }
    }

    // Emit JSON to stdout
    std::printf("{\n");
    std::printf("  \"schema\": \"andante.sm120.occupancy-probe.v1\",\n");
    std::printf("  \"cuda_driver_version\": %d,\n", driver_ver);
    std::printf("  \"cuda_runtime_version\": %d,\n", runtime_ver);
    std::printf("  \"primary_sweep_carveout_setting\": 100,\n");
    std::printf("  \"device_properties\": {\n");
    std::printf("    \"name\": %s,\n", json_escape(prop.name).c_str());
    std::printf("    \"uuid\": %s,\n", json_escape(format_uuid(prop.uuid).c_str()).c_str());
    std::printf("    \"totalGlobalMem\": %zu,\n", prop.totalGlobalMem);
    std::printf("    \"sharedMemPerBlock\": %zu,\n", prop.sharedMemPerBlock);
    std::printf("    \"sharedMemPerMultiprocessor\": %zu,\n", prop.sharedMemPerMultiprocessor);
    std::printf("    \"regsPerBlock\": %d,\n", prop.regsPerBlock);
    std::printf("    \"regsPerMultiprocessor\": %d,\n", prop.regsPerMultiprocessor);
    std::printf("    \"l2CacheSize\": %d,\n", prop.l2CacheSize);
    std::printf("    \"warpSize\": %d,\n", prop.warpSize);
    std::printf("    \"multiProcessorCount\": %d,\n", prop.multiProcessorCount);
    std::printf("    \"maxThreadsPerBlock\": %d,\n", prop.maxThreadsPerBlock);
    std::printf("    \"maxThreadsPerMultiProcessor\": %d,\n", prop.maxThreadsPerMultiProcessor);
    std::printf("    \"maxBlocksPerMultiProcessor\": %d,\n", prop.maxBlocksPerMultiProcessor);
    std::printf("    \"reservedSharedMemPerBlock\": %zu,\n", prop.reservedSharedMemPerBlock);
    std::printf("    \"sharedMemPerBlockOptin\": %zu\n", prop.sharedMemPerBlockOptin);
    std::printf("  },\n");

    std::printf("  \"device_attributes\": {\n");
    for (size_t i = 0; i < dev_attrs.size(); ++i) {
        const auto& a = dev_attrs[i];
        std::printf("    %s: {\"attribute\": %s, \"value\": ",
                    json_escape(a.json_key).c_str(), json_escape(a.cuda_name).c_str());
        if (a.rc == cudaSuccess) {
            std::printf("%d", a.value);
        } else {
            std::printf("null");
        }
        std::printf(", \"cuda_error\": %d, \"cuda_error_name\": %s}%s\n",
                    static_cast<int>(a.rc), json_escape(cudaGetErrorName(a.rc)).c_str(),
                    (i + 1 < dev_attrs.size()) ? "," : "");
    }
    std::printf("  },\n");

    std::printf("  \"kernels\": [\n");
    for (size_t i = 0; i < kernels.size(); ++i) {
        const auto& k = kernels[i];
        std::printf(
            "    {\"name\": %s, \"category\": %s, \"target_param\": %d, \"target_static_smem\": %d, "
            "\"launch_bounds_threads\": %d, \"launch_bounds_min_blocks\": %d, "
            "\"optin_set_value\": %d, \"optin_set_error\": %d, "
            "\"default_attrs\": {\"numRegs\": %d, \"sharedSizeBytes\": %zu, \"constSizeBytes\": %zu, "
            "\"localSizeBytes\": %zu, \"maxThreadsPerBlock\": %d, \"ptxVersion\": %d, "
            "\"binaryVersion\": %d, \"maxDynamicSharedSizeBytes\": %d, \"preferredShmemCarveout\": %d}, "
            "\"after_optin_attrs\": {\"numRegs\": %d, \"sharedSizeBytes\": %zu, "
            "\"maxThreadsPerBlock\": %d, \"maxDynamicSharedSizeBytes\": %d, \"preferredShmemCarveout\": %d}}%s\n",
            json_escape(k.name.c_str()).c_str(), json_escape(k.category.c_str()).c_str(),
            k.target_param, k.target_static_smem, k.launch_bounds_threads, k.launch_bounds_min_blocks,
            k.optin_set_value, k.optin_set_error,
            k.attr_default.numRegs, k.attr_default.sharedSizeBytes, k.attr_default.constSizeBytes,
            k.attr_default.localSizeBytes, k.attr_default.maxThreadsPerBlock, k.attr_default.ptxVersion,
            k.attr_default.binaryVersion, k.attr_default.maxDynamicSharedSizeBytes,
            k.attr_default.preferredShmemCarveout,
            k.attr_after_optin.numRegs, k.attr_after_optin.sharedSizeBytes,
            k.attr_after_optin.maxThreadsPerBlock, k.attr_after_optin.maxDynamicSharedSizeBytes,
            k.attr_after_optin.preferredShmemCarveout,
            (i + 1 < kernels.size()) ? "," : "");
    }
    std::printf("  ],\n");

    auto print_sweep_array = [&](const char* key, const std::vector<SweepRow>& arr, bool trailing_comma) {
        std::printf("  %s: [\n", json_escape(key).c_str());
        for (size_t i = 0; i < arr.size(); ++i) {
            const auto& r = arr[i];
            std::printf(
                "    {\"kernel\": %s, \"sweep_group\": %s, \"threads\": %d, \"regs_per_thread\": %d, "
                "\"static_smem\": %zu, \"dynamic_smem\": %zu, \"carveout\": %d, "
                "\"device_occupancy\": %d, \"cuda_error\": %d, \"cuda_error_name\": %s}%s\n",
                json_escape(r.kernel.c_str()).c_str(), json_escape(r.sweep_group.c_str()).c_str(),
                r.threads, r.regs_per_thread, r.static_smem, r.dynamic_smem, r.carveout,
                r.active_blocks, r.cuda_error, json_escape(r.cuda_error_name).c_str(),
                (i + 1 < arr.size()) ? "," : "");
        }
        std::printf("  ]%s\n", trailing_comma ? "," : "");
    };

    print_sweep_array("sweep", main_sweep, true);
    print_sweep_array("carveout_comparison", carveout_comparison, true);
    print_sweep_array("boundary_checks", boundary_checks, true);

    std::printf("  \"available_dynamic_smem_checks\": [\n");
    for (size_t i = 0; i < avail_dyn_checks.size(); ++i) {
        const auto& a = avail_dyn_checks[i];
        std::printf(
            "    {\"kernel\": %s, \"threads\": %d, \"carveout\": %d, \"num_blocks\": %d, "
            "\"available_dynamic_smem\": %zu, \"cuda_error\": %d, \"cuda_error_name\": %s}%s\n",
            json_escape(a.kernel.c_str()).c_str(), a.threads, a.carveout, a.num_blocks,
            a.available_dynamic_smem, a.cuda_error, json_escape(a.cuda_error_name).c_str(),
            (i + 1 < avail_dyn_checks.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");
    return 0;
}
#endif
