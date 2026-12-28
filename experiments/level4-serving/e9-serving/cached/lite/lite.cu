// MXFP4 D128, two dependent K64 instructions. Register layout follows the
// frozen SM120 sram-cim/native.cu probe. Each warp reuses K over T queries.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/block/block_scan.cuh>
#include <stdint.h>
#include <math.h>
using u32 = unsigned;
template <int T>
__global__ void scores(const u32* __restrict__ q, const u32* __restrict__ qs, const u32* __restrict__ k,
                       const u32* __restrict__ ks, const float* __restrict__ w, float* __restrict__ out,
                       int n, int stride, int len) {
  int t = threadIdx.x;
  int g = (t >> 2) & 7, m = t & 3;
  int key = (blockIdx.x * 4 + (t >> 5)) * 16, row = blockIdx.y * T;
  int base = blockIdx.z * stride + key + g;
  unsigned a[8], as = ks[base + (m & 1) * 8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a[2 * i] = k[base * 16 + m + 4 * i];
    a[2 * i + 1] = k[(base + 8) * 16 + m + 4 * i];
  }
#pragma unroll
  for (int r = 0; r < T; r++) {
    int j = blockIdx.z * len + row + r;
    int h = j * 8 + g;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    u32 bs = qs[h];
#pragma unroll
    for (int s = 0; s < 2; s++) {
      int p = h * 16 + 8 * s + m;
      asm volatile(
          "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a[4 * s]), "r"(a[4 * s + 1]), "r"(a[4 * s + 2]), "r"(a[4 * s + 3]), "r"(q[p]),
            "r"(q[p + 4]), "r"(as >> (16 * s)), "r"(bs >> (16 * s)));
    }
    float wa = w[j * 8 + 2 * m], wb = w[j * 8 + 2 * m + 1];
    float x = __fmaf_rn(fmaxf(0.f, d0), wa, __fmul_rn(fmaxf(0.f, d1), wb));
    float y = __fmaf_rn(fmaxf(0.f, d2), wa, __fmul_rn(fmaxf(0.f, d3), wb));
    x += __shfl_xor_sync(0xffffffff, x, 1);
    y += __shfl_xor_sync(0xffffffff, y, 1);
    x += __shfl_xor_sync(0xffffffff, x, 2);
    y += __shfl_xor_sync(0xffffffff, y, 2);
    if (m == 0) {
      out[j * n + key + g] = x;
      out[j * n + key + g + 8] = y;
    }
  }
}
// Select the kth score exactly. Each deterministic tie favors a later token.
// Keys are kept in thread registers. The final scans write ascending IDs.
template <int N>
__global__ __launch_bounds__(1024, 1) void select_ids(const float* __restrict__ scores,
                                                      int* __restrict__ out, int len, int valid) {
  using Scan = cub::BlockScan<int, 1024>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int hist[2048], digit, left, neq;
  int t = threadIdx.x;
  constexpr int W = N / 1024;
  int row = blockIdx.x;
  int end = valid - len + row % len + 1;
  int k = min(end, 2048);
  out += row * 2048;
  if (end <= 2048) {
    for (int i = t; i < 2048; i += 1024) out[i] = (i < end ? i : -1);
    return;
  }
  u32 keys[W];
#pragma unroll
  for (int i = 0; i < W; i++) {
    int id = i * 1024 + t;
    float score = scores[row * N + id];
    u32 raw = score == 0.f ? 0 : __float_as_uint(score);
    keys[i] = id < end ? (raw ^ ((int(raw) >> 31) | 0x80000000u)) : 0;
  }
  if (!t) left = k;
  u32 hi = 0, mask = 0;
#pragma unroll
  for (int pass = 0; pass < 3; pass++) {
    hist[t] = hist[t + 1024] = 0;
    __syncthreads();
    int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
    u32 digit_mask = pass == 2 ? 1023 : 2047;
#pragma unroll
    for (int i = 0; i < W; i++) {
      u32 a = keys[i];
      if ((a & mask) == hi) atomicAdd(&hist[(a >> shift) & digit_mask], 1);
    }
    __syncthreads();
    int goal = left;
    int h = 2047 - 2 * t;
    int greater, a = hist[h], b = hist[h - 1];
    Scan(scratch).ExclusiveSum(a + b, greater);
    __syncthreads();
    if (greater < goal && greater + a + b >= goal) {
      bool first = greater + a >= goal;
      digit = h - !first;
      left = goal - greater - (first ? 0 : a);
      neq = first ? a : b;
    }
    __syncthreads();
    hi |= u32(digit) << shift;
    mask |= digit_mask << shift;
    __syncthreads();
  }
  int skip = neq - left;
  // Generate one count per warp per 1024-key group.
  __shared__ int offsets[W * 32];
  int lane = t & 31, warp = t >> 5;
  if (skip) {
#pragma unroll
    for (int i = 0; i < W; i++) {
      int count = __popc(__ballot_sync(0xffffffff, keys[i] == hi));
      if (!lane) offsets[i * 32 + warp] = count;
    }
    __syncthreads();
    int sofar = 0;
#pragma unroll
    for (int i = 0; i < (W * 32 + 1023) / 1024; i++) {
      int ind = i * 1024 + t, sum, before, val = (ind < W * 32 ? offsets[ind] : 0);
      Scan(scratch).ExclusiveSum(val, before, sum);
      if (ind < W * 32) offsets[ind] = sofar + before;
      sofar += sum;
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < W; i++) {
      unsigned equal = __ballot_sync(0xffffffff, keys[i] == hi);
      if (keys[i] == hi && offsets[i * 32 + warp] + __popc(equal & ((1u << lane) - 1)) < skip) keys[i] = 0;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < W; i++) {
    int count = __popc(__ballot_sync(0xffffffff, keys[i] >= hi));
    if (!lane) offsets[i * 32 + warp] = count;
  }
  __syncthreads();
  int sofar = 0;
#pragma unroll
  for (int i = 0; i < (W * 32 + 1023) / 1024; i++) {
    int ind = i * 1024 + t, sum, before, val = ind < W * 32 ? offsets[ind] : 0;
    Scan(scratch).ExclusiveSum(val, before, sum);
    if (ind < W * 32) offsets[ind] = sofar + before;
    sofar += sum;
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < W; i++) {
    unsigned win = __ballot_sync(0xffffffff, keys[i] >= hi);
    if (keys[i] >= hi) out[offsets[i * 32 + warp] + __popc(win & ((1u << lane) - 1))] = i * 1024 + t;
  }
}
// Bounded-scratch selector, including 128 Ki. Re-read scores instead of
// retaining 128 keys per thread inside a 1024-thread CTA. At most 2047
// scores are strictly greater, and at most 131072 tie at the cutoff.
__device__ __forceinline__ u32 rank_of(float f) {
  u32 u = f == 0.f ? 0 : __float_as_uint(f);
  return u ^ ((int(u) >> 31) | 0x80000000u);
}
__global__ __launch_bounds__(1024, 1) void stream_ids(const float* __restrict__ scores,
                                                      int* __restrict__ out, int n, int len, int valid) {
  using Scan = cub::BlockScan<int, 1024>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int hist[2048], digit, left, neq, offsets[4096];
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int end = valid - len + row % len + 1;
  out += row * 2048;
  scores += row * n;
  if (end <= 2048) {
    for (int i = t; i < 2048; i += 1024) out[i] = i < end ? i : -1;
    return;
  }
  if (!t) left = 2048;
  u32 hi = 0, mask = 0;
  for (int pass = 0; pass < 3; pass++) {
    hist[t] = hist[t + 1024] = 0;
    __syncthreads();
    int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
    u32 digit_mask = pass == 2 ? 1023 : 2047;
    for (int id = t; id < end; id += 1024) {
      u32 a = rank_of(scores[id]);
      if ((a & mask) == hi) atomicAdd(&hist[(a >> shift) & digit_mask], 1);
    }
    __syncthreads();
    int goal = left;
    int h = 2047 - 2 * t, greater, a = hist[h], b = hist[h - 1];
    Scan(scratch).ExclusiveSum(a + b, greater);
    __syncthreads();
    if (greater < goal && greater + a + b >= goal) {
      bool first = greater + a >= goal;
      digit = h - !first;
      left = goal - greater - (first ? 0 : a);
      neq = first ? a : b;
    }
    __syncthreads();
    hi |= u32(digit) << shift;
    mask |= digit_mask << shift;
    __syncthreads();
  }
  const int skip = neq - left;
  int blocks = (end + 1023) / 1024;
  for (int i = 0; i < blocks; i++) {
    int id = i * 1024 + t;
    u32 rank = id < end ? rank_of(scores[id]) : 0;
    int gt = __popc(__ballot_sync(0xffffffff, rank > hi));
    int eq = __popc(__ballot_sync(0xffffffff, rank == hi));
    if (!lane) offsets[i * 32 + warp] = (gt << 18) + eq;
  }
  __syncthreads();
  int carry = 0;
  for (int j = 0; j < blocks * 32; j += 1024) {
    int pos = j + t;
    int value = pos < blocks * 32 ? offsets[pos] : 0, before, sum;
    Scan(scratch).ExclusiveSum(value, before, sum);
    if (pos < blocks * 32) offsets[pos] = carry + before;
    carry += sum;
    __syncthreads();
  }
  for (int i = 0; i < blocks; i++) {
    int id = i * 1024 + t;
    u32 rank = id < end ? rank_of(scores[id]) : 0;
    int start = offsets[i * 32 + warp];
    u32 prior = (1u << lane) - 1;
    int gt = (start >> 18) + __popc(__ballot_sync(0xffffffff, rank > hi) & prior);
    int eq = (start & ((1 << 18) - 1)) + __popc(__ballot_sync(0xffffffff, rank == hi) & prior);
    if (rank > hi || (rank == hi && eq >= skip)) out[gt + max(0, eq - skip)] = id;
  }
}
#include "bucket.cuh"
// 0 full legacy, 1 legacy Top-K only, 2 score only, 3 full stream,
// 4 stream Top-K only, 5 full bucket (128 Ki only), 6 bucket Top-K only.
extern "C" int index8(cudaStream_t s, const u32* q, const u32* qs, const u32* k, const u32* ks,
                      const float* w, float* scr, int* ids, int b, int n, int stride, int len, int mode,
                      int valid) {
  if (n > 131072 || b > 8 || len != 1024 || valid > n || valid < len || n > stride || mode < 0 ||
      mode > 6 || (mode >= 5 && n != 131072))
    return -1;
  if (mode != 1 && mode != 4 && mode != 6)
    scores<8><<<dim3(n / 64, len / 8, b), 128, 0, s>>>(q, qs, k, ks, w, scr, n, stride, len);
  if (mode != 2) {
    if (mode >= 5)
      bucket_ids<<<len * b, 1024, 0, s>>>(scr, ids, len, valid);
    else if (mode >= 3 || n == 131072)
      stream_ids<<<len * b, 1024, 0, s>>>(scr, ids, n, len, valid);
    else {
#define TOP(X)                                                    \
  case X:                                                         \
    select_ids<X><<<len * b, 1024, 0, s>>>(scr, ids, len, valid); \
    break
      switch (n) {
        TOP(4096);
        TOP(8192);
        TOP(16384);
        TOP(32768);
        TOP(65536);
        default:
          return -1;
      }
    }
  }
  return cudaGetLastError();
}
