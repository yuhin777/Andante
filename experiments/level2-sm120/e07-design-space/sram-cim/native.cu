// Check both orientations of the native SM120 oracle. The GPU does not emulate SRAM-CIM.
// Fragment convention follows e04-validation/rtx5090/rtx5090-joint/mxf4-fragments.cu.
#include "profiles.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int count = max_visible;
struct Vector {
    unsigned words[16], scales;
};
struct Dot {
    unsigned low;
    float full;
};

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// Two warps cover the same 16-head, 16-key rectangle in either orientation.
template<bool q_rows>
__global__ void dots(const Vector* q, const Vector* k, int heads, Dot* out) {
    int g = threadIdx.x / 4, m = threadIdx.x % 4;
    int h0 = blockIdx.y * 16, k0 = blockIdx.x * 16, half = blockIdx.z * 8;
    const Vector* a = (q_rows ? q + h0 : k + k0) + g;
    const Vector& b = (q_rows ? k[k0 + half + g] : q[h0 + half + g]);
    float d[4] = {};
    unsigned low[4];
    for (int s = 0; s < 2; ++s) {
        int j = s * 8 + m;
        unsigned sa = a[(m & 1) * 8].scales >> (16 * s);
        unsigned sb = b.scales >> (16 * s);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0].words[j]), "r"(a[8].words[j]), "r"(a[0].words[j+4]), "r"(a[8].words[j+4]),
              "r"(b.words[j]), "r"(b.words[j+4]), "r"(sa), "r"(sb));
        if (s == 0) {
            for (int i = 0; i < 4; ++i) low[i] = __float_as_uint(d[i]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        int row = g + (i / 2) * 8, col = half + 2 * m + i % 2;
        int key = k0 + (q_rows ? col : row), head = h0 + (q_rows ? row : col);
        out[key * heads + head] = {low[i], d[i]};
    }
}

__global__ void reduce(const Dot* base, const Dot* transposed, int heads,
                       const float* weights, float* scores, unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Dot *a = base + i * heads, *b = transposed + i * heads;
    float x[4] = {}, y[4] = {};
    // Anchor the orientation check with a known asymmetric fragment and K64 cancellation.
    if (i == 0)
        printf("H=%d cancellation low=%08x full=%08x\n", heads, a[0].low, __float_as_uint(a[0].full));
    if (i == 0 && (a[0].low != 0x3f800000u || __float_as_uint(a[0].full) != 0))
        atomicAdd(errors, 1u);
    if (i == 1 && (a[0].low != 0x40400000u || a[0].full != 15.f))
        atomicAdd(errors, 1u);
    for (int h = 0; h < heads; ++h) {
        if (a[h].low != b[h].low || !isfinite(a[h].full) ||
            __float_as_uint(a[h].full) != __float_as_uint(b[h].full))
            atomicAdd(errors, 1u);
    }
    for (int h = 0; h < heads; h += 8) {
        for (int l = 0; l < 4; ++l) {
            int j = h + 2*l;
            float odd = __fmul_rn(fmaxf(a[j+1].full, 0.f), weights[j+1]);
            float pair = __fmaf_rn(fmaxf(a[j].full, 0.f), weights[j], odd);
            x[l] = __fadd_rn(x[l], pair);
        }
    }
    for (int h = 0; h < heads; h += 16) {
        float pair[8];
        for (int l = 0; l < 8; ++l) {
            int j = h + 2*l;
            float odd = __fmul_rn(fmaxf(b[j+1].full, 0.f), weights[j+1]);
            pair[l] = __fmaf_rn(fmaxf(b[j].full, 0.f), weights[j], odd);
        }
        for (int l = 0; l < 4; ++l)
            y[l] = __fadd_rn(__fadd_rn(y[l], pair[l]), pair[l+4]);
    }
    float ref = __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3]));
    float test = __fadd_rn(__fadd_rn(y[0], y[1]), __fadd_rn(y[2], y[3]));
    if (!isfinite(ref) || __float_as_uint(ref) != __float_as_uint(test)) atomicAdd(errors, 1u);
    scores[i] = test;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::mt19937 rng(56);
    Vector* vectors;
    check(cudaMallocManaged(&vectors, (count + 64) * sizeof(Vector)));
    for (int i = 0; i < count + 64; ++i) {
        auto& v = vectors[i];
        for (auto& word : v.words) word = rng();
        v.scales = 0;
        for (int s = 0; s < 4; ++s) v.scales |= (111u + rng() % 33) << (8 * s);
        // Duplicate some keys to exercise ties at full scale.
        if (i < count && i % 5 == 1) v = vectors[i-1];
    }
    // Only dimensions 0,32,64,96 are live in these vectors. Low byte is the first scale.
    vectors[count] = {{2,0,0,0, 2,0,0,0, 2,0,0,0, 2}, 0x7f7f7f7fu};
    vectors[0] = {{2,0,0,0, 3,0,0,0, 10}, 0x7f7f677fu};
    vectors[1] = {{2,0,0,0, 2,0,0,0, 2,0,0,0, 2}, 0x8281807fu};
    float *weights, *scores;
    Dot *base, *transposed;
    unsigned* errors;
    check(cudaMallocManaged(&weights, 64 * sizeof(float)));
    check(cudaMallocManaged(&errors, sizeof(unsigned)));
    check(cudaMallocManaged(&scores, count * sizeof(float)));
    check(cudaMalloc(&base, count * 64 * sizeof(Dot)));
    check(cudaMalloc(&transposed, count * 64 * sizeof(Dot)));
    auto* file = std::fopen(argv[1], "wb");
    if (!file) return 2;
    // Distinct signed weights for each profile, including the two H32 token scans.
    for (auto profile : profiles) {
        const int heads = profile.heads;
        for (int h = 0; h < heads; ++h) weights[h] = (int(rng() % 401) - 200) / 201.f;
        *errors = 0;
        dim3 grid(count / 16, heads / 16, 2);
        dots<false><<<grid,32>>>(vectors + count, vectors, heads, base);
        check(cudaGetLastError());
        dots<true><<<grid,32>>>(vectors + count, vectors, heads, transposed);
        check(cudaGetLastError());
        reduce<<<count/128,128>>>(base, transposed, heads, weights, scores, errors);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        std::printf("%s H=%d dots=%d scores=%d mismatches=%u\n",
                    profile.name, heads, heads*count, count, *errors);
        if (*errors || std::fwrite(scores, sizeof(float), count, file) != count) return 1;
    }
    return std::fclose(file) != 0;
}
