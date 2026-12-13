// Compare the digital CIM arithmetic model to both native SM120 K64 instructions.
// Grouping and alignment follow MMA-Sim, Alg. 9 and Table III (arXiv:2511.10909).
// Fragment convention follows e04-validation/rtx5090/rtx5090-joint/mxf4-fragments.cu.
#include "profiles.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <functional>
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

// Two warps cover the same 16-head, 16-key rectangle.
__global__ void dots(const Vector* q, const Vector* k, int heads, Dot* out) {
    int g = threadIdx.x / 4, m = threadIdx.x % 4;
    int h0 = blockIdx.y * 16, k0 = blockIdx.x * 16, half = blockIdx.z * 8;
    const Vector* a = k + k0 + g;
    const Vector& b = q[h0 + half + g];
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
        int key = k0 + row, head = h0 + col;
        out[key * heads + head] = {low[i], d[i]};
    }
}

__device__ int twice(unsigned word) {
    constexpr int magnitude[] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int v = magnitude[word & 7];
    return (word & 8) ? -v : v;
}

// Each pair of 16-term sums shares one exponent. Shift magnitudes before
// restoring signs so negative terms also truncate toward zero.
__device__ long long align_term(int value, int shift) {
    long long mag = (long long)abs(value);
    if (shift <= -32) return 0;
    mag = shift >= 0 ? mag << shift : mag >> -shift;
    return value < 0 ? -mag : mag;
}

__device__ float half_dot(const Vector& q, const Vector& k, int half, float c) {
    int ex[2];
    unsigned bits = __float_as_uint(c);
    int biased = (bits >> 23) & 255;
    int ce = max(1, biased) - 127;
    int mantissa = int(bits & 0x7fffff) + (biased ? 1 << 23 : 0);
    int common = ce;
    for (int b = 0; b < 2; ++b) {
        int shift = 16 * half + 8 * b;
        int qa = (q.scales >> shift) & 255, kb = (k.scales >> shift) & 255;
        if (qa == 255 || kb == 255 || !isfinite(c)) return CUDART_NAN_F;
        ex[b] = qa + kb - 254;
    }
    int partial[4];
    for (int group = 0; group < 4; ++group) {
        int sum = 0;
        bool live = false;
        for (int d = 0; d < 16; ++d) {
            int w = half * 8 + group * 2 + d / 8, shift = (d % 8) * 4;
            int product = twice(q.words[w] >> shift) * twice(k.words[w] >> shift);
            sum += product;
            live |= product != 0;
        }
        partial[group] = sum;
        // A cancelled sum still contributes its exponent. A block with
        // no nonzero products does not, including disjoint nonzero lanes.
        if (live) common = max(common, ex[group / 2]);
    }
    long long acc = align_term(bits >> 31 ? -mantissa : mantissa, ce - common + 12);
    for (int g = 0; g < 4; ++g)
        if (partial[g]) acc += align_term(partial[g], ex[g / 2] - common + 33);
    return __double2float_rz(ldexp(double(acc), common - 35));
}

__global__ void grouped(const Vector* q, const Vector* k, int heads, Dot* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Vector& a = q[i % heads];
    const Vector& b = k[i / heads];
    float lo = half_dot(a, b, 0, 0.f);
    out[i] = {__float_as_uint(lo), half_dot(a, b, 1, lo)};
}

__global__ void reduce(const Dot* base, const Dot* model, int heads, int row,
                       const float* weights, float* scores, unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Dot *a = base + i * heads, *b = model + i * heads;
    float x[4] = {}, y[4] = {};
    // Anchor the native check with a known asymmetric fragment and K64 cancellation.
    if (!row && i == 0)
        printf("H=%d cancellation low=%08x full=%08x\n", heads, a[0].low, __float_as_uint(a[0].full));
    if (!row && i == 0 && (a[0].low != 0x3f800000u || __float_as_uint(a[0].full) != 0))
        atomicAdd(errors, 1u);
    if (!row && i == 1 && (a[0].low != 0x40400000u || a[0].full != 15.f))
        atomicAdd(errors, 1u);
    if (!row && ((i == 2 && a[1].low != 0u) || (i == 3 && a[1].low != 0x27800000u)))
        atomicAdd(errors, 1u);
    for (int h = 0; h < heads; ++h) {
        if (a[h].low != b[h].low || !isfinite(a[h].full) ||
            __float_as_uint(a[h].full) != __float_as_uint(b[h].full)) {
            if (atomicAdd(errors, 1u) < 4)
                printf("key=%d head=%d low=%08x/%08x full=%08x/%08x\n", i, h, a[h].low,
                       b[h].low, __float_as_uint(a[h].full), __float_as_uint(b[h].full));
        }
    }
    for (int h = 0; h < heads; h += 8) {
        for (int l = 0; l < 4; ++l) {
            int j = h + 2*l;
            float odd = __fmul_rn(fmaxf(a[j+1].full, 0.f), weights[j+1]);
            float pair = __fmaf_rn(fmaxf(a[j].full, 0.f), weights[j], odd);
            x[l] = __fadd_rn(x[l], pair);
        }
    }
    for (int p = 0; p < heads / 2; ++p) {
        float odd = __fmul_rn(fmaxf(b[2*p+1].full, 0.f), weights[2*p+1]);
        float pair = __fmaf_rn(fmaxf(b[2*p].full, 0.f), weights[2*p], odd);
        y[p % 4] = __fadd_rn(y[p % 4], pair);
    }
    float ref = __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3]));
    float test = __fadd_rn(__fadd_rn(y[0], y[1]), __fadd_rn(y[2], y[3]));
    if (!isfinite(ref) || __float_as_uint(ref) != __float_as_uint(test)) atomicAdd(errors, 1u);
    scores[i] = test;
}

// Snapshot the post-seed append count before a final partial merge.
// Repeat these eight rows across adjacent tiles at the actual causal bounds.
void admissions(FILE* csv, Profile p, int row, const float* scores) {
    std::vector<int> prefix(count + 1);
    std::vector<float> buffer;
    float cutoff = INFINITY;
    for (int i = 0; i < count; ++i) {
        prefix[i+1] = prefix[i];
        if (i < p.k) cutoff = std::min(cutoff, scores[i]);
        else if (scores[i] < cutoff) continue;
        else ++prefix[i+1];
        buffer.push_back(scores[i]);
        if (int(buffer.size()) == p.k + 512) {
            auto last = buffer.begin() + p.k - 1;
            std::nth_element(buffer.begin(), last, buffer.end(), std::greater<float>());
            cutoff = *last;
            buffer.resize(p.k);
        }
    }
    for (int n : {131072, 262144, 524288}) {
        for (int i = row; i < 1024; i += 8) {
            int v = (n - 1023 + i - p.window) / p.pool;
            std::fprintf(csv, "%s,%d,%d,%d,%d\n", p.name, n, i, v, prefix[v]);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::mt19937 rng(56);
    Vector* vectors;
    check(cudaMallocManaged(&vectors, (count + 64 * 8) * sizeof(Vector)));
    for (int i = 0; i < count + 64 * 8; ++i) {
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
    // The first block cancels at key 2 and has no common live lanes at key 3.
    // Its scale must suppress the tiny second term only in the cancellation case.
    vectors[count+1] = {{0x22,0,0,0, 2}, 0x7f7f7f7fu};
    vectors[2] = {{0xa2,0,0,0, 2}, 0x7f7f4f7fu};
    vectors[3] = {{0x200,0,0,0, 2}, 0x7f7f4f7fu};
    float *weights, *scores;
    Dot *base, *model;
    unsigned* errors;
    check(cudaMallocManaged(&weights, 64 * sizeof(float)));
    check(cudaMallocManaged(&errors, sizeof(unsigned)));
    check(cudaMallocManaged(&scores, count * sizeof(float)));
    check(cudaMalloc(&base, count * 64 * sizeof(Dot)));
    check(cudaMalloc(&model, count * 64 * sizeof(Dot)));
    auto* file = std::fopen(argv[1], "wb");
    auto* csv = std::fopen(argv[2], "w");
    if (!file || !csv) return 2;
    std::fprintf(csv, "profile,length,row,bound,extra\n");
    for (auto profile : profiles) {
        const int heads = profile.heads;
        for (int row = 0; row < 8; ++row) {
            for (int h = 0; h < heads; ++h) weights[h] = (int(rng() % 401) - 200) / 201.f;
            *errors = 0;
            auto* q = vectors + count + row * 64;
            dim3 grid(count / 16, heads / 16, 2);
            dots<<<grid,32>>>(q, vectors, heads, base);
            check(cudaGetLastError());
            grouped<<<count*heads/128,128>>>(q, vectors, heads, model);
            check(cudaGetLastError());
            reduce<<<count/128,128>>>(base, model, heads, row, weights, scores, errors);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            std::printf("%s row=%d dots=%d scores=%d mismatches=%u\n",
                        profile.name, row, heads*count, count, *errors);
            if (*errors) return 1;
            if (std::fwrite(scores, sizeof(float), count, file) != count) return 1;
            admissions(csv, profile, row, scores);
        }
    }
    return std::fclose(file) != 0 || std::fclose(csv) != 0;
}
