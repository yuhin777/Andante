#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>

namespace csa::prep {

__device__ __forceinline__ float widen(uint16_t x) {
  return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ uint16_t narrow(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

template<class Output>
__device__ __forceinline__ void store_projection(Output* out, int n, int row, int col,
                                                  const float (&accum)[2][4][4]) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int i = (warp / 2) * 32 + lane / 4;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int y = row + i + u * 16 + (t / 2) * 8;
        const int xcol = col + (warp % 2) * 32 + v * 8 + (lane % 4) * 2 + t % 2;
        const float value = accum[u][v][t];
        if constexpr (std::is_same_v<Output, float>) out[y * n + xcol] = value;
        else out[y * n + xcol] = narrow(value);
      }
    }
  }
}

// X[M,K] times W[N,K] transposed. All CSA projections are multiples of
// 64x64x32. Four warps each own a 32x32 output tile in the CTA.
template <class Output>
__global__ void project(const uint16_t* x, const uint16_t* w, Output* out, int n, int k) {
  __shared__ uint32_t sx[64][20], sw[64][20];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  const int i = (warp / 2) * 32 + lane / 4, j = (warp % 2) * 32 + lane / 4;
  float accum[2][4][4] = {};
  const int part = k / gridDim.z;
  out += blockIdx.z * gridDim.y * 64 * n;
  for (int kk = blockIdx.z * part; kk < (blockIdx.z + 1) * part; kk += 32) {
    #pragma unroll
    for (int t = tid; t < 64 * 16; t += 128) {
      const int a = t / 16, b = t % 16;
      sx[a][b] = reinterpret_cast<const uint32_t*>(x + (row + a) * k + kk)[b];
      sw[a][b] = reinterpret_cast<const uint32_t*>(w + (col + a) * k + kk)[b];
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int z = 8 * half + lane % 4;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int r = i + u * 16;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
          const int s = j + v * 8;
          auto& a = accum[u][v];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
                       : "r"(sx[r][z]), "r"(sx[r+8][z]), "r"(sx[r][z+4]),
                         "r"(sx[r+8][z+4]), "r"(sw[s][z]), "r"(sw[s][z+4]));
        }
      }
    }
    __syncthreads();
  }
  store_projection(out, n, row, col, accum);
}

// A 64x64 BF16 tile. XOR the vector column with the row within each
// eight-row group so that an x4 matrix load touches disjoint bank groups.
struct ProjectionTile {
  uint4 x[64][8], w[64][8];
};

template<bool Async>
__device__ __forceinline__ void copy_vector(uint4* dst, const uint16_t* src) {
  if constexpr (Async) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
  } else {
    *dst = *reinterpret_cast<const uint4*>(src);
  }
}

template<bool Async>
__device__ __forceinline__ void fill_tile(ProjectionTile& tile, const uint16_t* x,
                                           const uint16_t* w, int k, int kk) {
  #pragma unroll
  for (int t = threadIdx.x; t < 512; t += 128) {
    const int r = t / 8, q = t % 8, slot = q ^ (r % 8);
    const int offset = r * k + kk + 8 * q;
    copy_vector<Async>(&tile.x[r][slot], x + offset);
    copy_vector<Async>(&tile.w[r][slot], w + offset);
  }
  if constexpr (Async) asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_fragment(uint32_t (&frag)[4], const uint4 (*tile)[8],
                                               int row, int h) {
  const int lane = threadIdx.x % 32, r = row + lane % 16;
  const int q = (2 * h + lane / 16) ^ (r % 8);
  const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(&tile[r][q]));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
               : "r"(address) : "memory");
}

// One CTA owns a 64x64 output tile, as in project. Each split must contain
// whole K64 tiles. The MMA order, split rounding and epilogue are identical.
template<bool Async, class Output>
__global__ void project_matrix(const uint16_t* x, const uint16_t* w, Output* out, int n, int k) {
  __shared__ ProjectionTile tiles[Async ? 2 : 1];
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  const int warp = threadIdx.x / 32, part = k / gridDim.z;
  x += row * k + blockIdx.z * part;
  w += col * k + blockIdx.z * part;
  out += blockIdx.z * gridDim.y * 64 * n;
  float accum[2][4][4] = {};
  if constexpr (Async) fill_tile<true>(tiles[0], x, w, k, 0);
  for (int kk = 0; kk < part; kk += 64) {
    const int stage = Async ? (kk / 64) % 2 : 0;
    auto& tile = tiles[stage];
    if constexpr (Async) {
      asm volatile("cp.async.wait_all;" ::: "memory");
      // Publish this stage and retire all reads of the other stage.
      __syncthreads();
      if (kk + 64 < part) fill_tile<true>(tiles[stage ^ 1], x, w, k, kk + 64);
    } else {
      fill_tile<false>(tile, x, w, k, kk);
      __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t a[2][4], b[2][4];
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        load_fragment(a[i], tile.x, (warp / 2) * 32 + 16 * i, h);
        load_fragment(b[i], tile.w, (warp % 2) * 32 + 16 * i, h);
      }
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
          auto& c = accum[u][v];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                       : "r"(a[u][0]), "r"(a[u][1]), "r"(a[u][2]), "r"(a[u][3]),
                         "r"(b[v/2][v%2]), "r"(b[v/2][2 + v%2]));
        }
      }
    }
    if constexpr (!Async) __syncthreads();
  }
  store_projection(out, n, row, col, accum);
}

template <class T>
__global__ void reduce_parts(const T* partial, T* out, int count, int parts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0.f;
  for (int z = 0; z < parts; ++z) {
    if constexpr (std::is_same_v<T, float>) acc += partial[i + z * count];
    else acc += widen(partial[i + z * count]);
  }
  if constexpr (std::is_same_v<T, float>) out[i] = acc;
  else out[i] = narrow(acc);
}

// Each block consumes one full vector. Only the final 64 features use RoPE.
// Normalize in float, round to BF16 before the paired rotation, and round again.
template <int D, bool Norm, bool Rotate>
__global__ void transform(uint16_t* x, const float* gain, const float* cosine,
                          const float* sine, int heads, int rows) {
  __shared__ float sums[32];
  // E1 launches 128 threads. D1024 visits two four-wide stripes per lane.
  constexpr int V = D / 128;
  const int tid = threadIdx.x, d = tid * (D == 1024 ? 4 : V), row = blockIdx.x;
  float v[V];
  #pragma unroll
  for (int j = 0; j < V; ++j) v[j] = widen(x[row * D + d + j % 4 + (j / 4) * 512]);
  if constexpr (Norm) {
    // E1's vectorized D512/D1024 reduction folds four consecutive features per
    // thread before the warp reduction. Different orders can change BF16 ties.
    float sum = v[0] * v[0];
    #pragma unroll
    for (int j = 1; j < V; ++j) sum += v[j] * v[j];
    #pragma unroll
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, m);
    if (tid % 32 == 0) sums[tid / 32] = sum;
    __syncthreads();
    sum = (tid % 32 < D / (32 * V)) ? sums[tid % 32] : 0.f;
    #pragma unroll
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, m);
    const float inv = rsqrtf(sum / D + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < V; ++j) v[j] = widen(narrow(v[j] * (inv * gain[d + j % 4 + (j / 4) * 512])));
  }
  #pragma unroll
  for (int j = 0; j < V; ++j) {
    float y = v[j];
    if constexpr (Rotate) {
      if (d >= D - 64) {
        float partner;
        if constexpr (V == 1) partner = __shfl_xor_sync(0xffffffff, y, 1);
        else partner = v[j ^ 1];
        const int a = (row / heads % rows) * 32 + (d+j) % 64 / 2;
        y = __fmaf_rn(y, cosine[a], ((d+j) & 1 ? partner : -partner) * sine[a]);
      }
    }
    x[row * D + d + j % 4 + (j / 4) * 512] = narrow(y);
  }
}

__global__ void scale_heads(const uint16_t* input, float* weights) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  weights[i] = widen(narrow(widen(input[i]) * 0.011048543456039806f));
}

// The first four positions use the preceding block's first feature half.
// A request's first group draws those four projections from its own history.
template <int D>
__global__ void pool(const float* projection, const float* previous, const float* bias,
                     uint16_t* output) {
  const int d = threadIdx.x, group = blockIdx.x, batch = group / 256;
  float kv[8], gate[8], high = -CUDART_INF_F;
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    const int col = d + (t >= 4 ? D : 0);
    const int pos = 4 * (group % 256) + t - 4;
    const float* p = pos < 0 ? previous + (batch * 4 + t) * (4 * D)
                             : projection + (batch * 1024 + pos) * (4 * D);
    kv[t] = p[col];
    gate[t] = p[col + 2 * D] + bias[(t % 4) * 2 * D + col];
    high = fmaxf(high, gate[t]);
  }
  float num[4], den[4];
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const float a = __expf(gate[2*t] - high), b = __expf(gate[2*t+1] - high);
    den[t] = a + b;
    num[t] = __fmaf_rn(a, kv[2*t], b * kv[2*t+1]);
  }
  const float total = (num[0]+num[2]) + (num[1]+num[3]);
  const float divisor = (den[0]+den[2]) + (den[1]+den[3]);
  output[group * D + d] = narrow(__fdividef(total, divisor));
}

__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, m));
  return v;
}

__device__ __forceinline__ uint8_t e2m1(float x) {
  const float a = fabsf(x);
  const int q = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
  return ((__float_as_uint(x) >> 28) & 8) | q;
}

__device__ __forceinline__ uint8_t e4m3(float x) {
  const uint32_t u = __float_as_uint(fabsf(x));
  const unsigned sign = (__float_as_uint(x) >> 24) & 128;
  const unsigned rounded = (u + 0x7ffff + ((u >> 20) & 1)) >> 20;
  const unsigned mag = u < 0x3c800000 ? __float2uint_rn(fabsf(x) * 512.f)
                                      : min(126u, rounded - 120u * 8);
  return sign | mag;
}

__global__ void pack_index(const uint16_t* x, uint8_t* records, int per_request, int stride) {
  const int row = blockIdx.x, d = threadIdx.x;
  uint8_t* dst = records + (row / per_request * stride + stride - per_request + row % per_request) * 68;
  const float v = widen(x[row * 128 + d]);
  const float high = fmaxf(warp_max(fabsf(v)), 6.f * 0x1p-126f);
  const int e = __float2int_ru(log2f(high / 6.f));
  const unsigned q = e2m1(v * exp2f(-e));
  const unsigned peer = __shfl_xor_sync(0xffffffff, q, 1);
  if ((d & 1) == 0) dst[d / 2] = q | (peer << 4);
  if (d % 32 == 0) dst[64 + d / 32] = e + 127;
}

constexpr int page_bytes = 64 * 584;

// One warp packs one 64-feature block, retaining the final 64 RoPE values in BF16.
__global__ void append(const uint16_t* x, uint8_t* cache, const int32_t* table,
                       int rows, int length, int resident_pages) {
  const int row = blockIdx.x, req = row / rows;
  const int pos = length - rows + row % rows;
  const int page = table[req * (length / 64) + pos / 64];
  uint8_t* base = cache + static_cast<size_t>(req * resident_pages + page) * page_bytes;
  uint8_t* dst = base + (pos % 64) * 576;
  const int d = threadIdx.x * 2, g = d / 64;
  const uint16_t* pair = x + row * 512 + d;
  const float a = widen(pair[0]), b = widen(pair[1]);
  const float high = fmaxf(warp_max(fmaxf(fabsf(a), fabsf(b))), 1.e-4f);
  const int e = __float2int_ru(log2f(high / 448.f));
  if (g < 7) {
    const float scale = exp2f(-e);
    dst[d] = e4m3(a * scale);
    dst[d+1] = e4m3(b * scale);
  } else {
    auto* tail = reinterpret_cast<uint16_t*>(dst + 448);
    tail[d-448] = pair[0];
    tail[d-447] = pair[1];
  }
  if (d % 64 == 0) base[64 * 576 + (pos % 64) * 8 + g] = g == 7 ? 0 : e + 127;
}

}  // namespace csa::prep
