#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>
#ifdef PROBE_POW2_DIV
// CUDA 12.8 may lack cuda::fast_mod_div. This local override only handles
// power-of-two pages. Both divisors are initialized to 64 by the launcher.
#define FLASHINFER_FASTDIV_CUH_
namespace flashinfer {
struct uint_fastdiv {
    unsigned shift, d;
    __host__ __device__ uint_fastdiv() : shift(0), d(0) {}
    __host__ uint_fastdiv(unsigned v) : shift(0), d(v) {
        if (!v || (v & (v - 1))) std::abort();
        while (v > 1) { ++shift; v >>= 1; }
    }
    __host__ __device__ operator unsigned() const { return d; }
    __host__ __device__ __forceinline__ void divmod(unsigned n, unsigned& q, unsigned& r) const {
        q = n >> shift;
        r = n & (d - 1);
    }
};
}
#endif
#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>
