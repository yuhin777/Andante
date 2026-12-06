// Optimized Native SM120 MXFP4 CSA producer (stock_score_v2 + stock_select_v2)
// and Native whole-batch / dual-stream operator schedules.
#ifndef CSA_PIPELINE_NATIVE_CSA_CUH_
#define CSA_PIPELINE_NATIVE_CSA_CUH_

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "csa_abi.h"

namespace csa {

constexpr int SCORE_THREADS  = 128;  // 4 warps per CTA
constexpr int SELECT_THREADS = 256;  // 8 warps per CTA

#define CSA_FP4_MMA_INLINE(c, a0, a1, a2, a3, b0, b1, sa, sb) \
  asm volatile( \
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 " \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};" \
      : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]) \
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb))

// Canonical total-order mapping for CSA FP32 scores:
//   - NaN maps to 0u (strictly below -infinity = 0x007fffff).
//   - -0.0f canonicalizes to +0.0f (0x80000000u).
//   - Strictly order-preserving on all non-NaN IEEE-754 floats.
__device__ __forceinline__ uint32_t csa_score_ord(float s) {
  if (isnan(s)) return 0u;
  const uint32_t bits = __float_as_uint(s == 0.0f ? 0.0f : s);
  return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

// Reuse Q fragments across adjacent Key tiles. Build with one tile for the
// matched no-reuse ablation. The final iteration may have fewer than 16 keys.
#ifndef CSA_KEY_TILES
#define CSA_KEY_TILES 8
#endif
constexpr int key_tiles = CSA_KEY_TILES;
static_assert(key_tiles >= 1 && key_tiles <= 32);

// Multi-query tiled SM120 MXFP4 scorer:
//   - Grid: dim3(k_tiles, q_tiles, 1), Block: dim3(128, 1, 1)
//   - Reuses global Key loads across BLOCK_Q queries when key_stride_rows == 0.
//   - Preserves exact SM120 pair-FMA + 8-tile + 2-step butterfly reduction order.
template <int BLOCK_Q>
__global__ __launch_bounds__(SCORE_THREADS) void stock_score_v2_kernel(
    const uint8_t* __restrict__  q_all,
    const uint8_t* __restrict__  k_all,
    const float* __restrict__    w_all,
    const uint32_t* __restrict__ n_visible,
    float* __restrict__          scores,
    int row_start,
    int num_rows,
    int key_stride_rows,
    int score_stride) {
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int member = lane & 3;

  const int qt   = blockIdx.y;

  const int q_rel0 = (qt * BLOCK_Q < num_rows) ? (qt * BLOCK_Q) : (num_rows - 1);
  const int q_abs0 = row_start + q_rel0;

  uint32_t max_vis = 0u;
  uint32_t q_vis[BLOCK_Q];
  #pragma unroll
  for (int qi = 0; qi < BLOCK_Q; ++qi) {
    const int q_rel = qt * BLOCK_Q + qi;
    const int q_clamped = (q_rel < num_rows) ? (row_start + q_rel) : q_abs0;
    const uint32_t nv = (q_rel < num_rows) ? n_visible[q_clamped] : 0u;
    // Rows with nv <= CSA_TOPK take the direct selector fast-path without reading scores.
    const uint32_t eff_nv = (nv > CSA_TOPK) ? nv : 0u;
    q_vis[qi] = eff_nv;
    if (eff_nv > max_vis) max_vis = eff_nv;
  }

  uint32_t qb0_0[BLOCK_Q][2], qb1_0[BLOCK_Q][2], qb0_1[BLOCK_Q][2], qb1_1[BLOCK_Q][2];
  uint32_t qsb0[BLOCK_Q][2], qsb1[BLOCK_Q][2];
  float    qw0[BLOCK_Q][2], qw1[BLOCK_Q][2];

  #pragma unroll
  for (int qi = 0; qi < BLOCK_Q; ++qi) {
    const int q_rel = qt * BLOCK_Q + qi;
    const int q_abs = (q_rel < num_rows) ? (row_start + q_rel) : q_abs0;
    const uint8_t* q_row = q_all + static_cast<size_t>(q_abs) * CSA_H_IDX * CSA_REC_B;
    const float*   w_row = w_all + static_cast<size_t>(q_abs) * CSA_H_IDX;
    #pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
      const int htile = warp + ht * 4;
      const int h     = htile * 8 + g;
      const uint8_t* qp = q_row + h * CSA_REC_B;
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(qb0_0[qi][ht]) : "l"(qp + member * 4));
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(qb1_0[qi][ht]) : "l"(qp + 16 + member * 4));
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(qb0_1[qi][ht]) : "l"(qp + 32 + member * 4));
      asm volatile("ld.global.u32 %0, [%1];" : "=r"(qb1_1[qi][ht]) : "l"(qp + 48 + member * 4));
      asm volatile("ld.global.u16 %0, [%1];" : "=r"(qsb0[qi][ht])  : "l"(qp + 64));
      asm volatile("ld.global.u16 %0, [%1];" : "=r"(qsb1[qi][ht])  : "l"(qp + 66));
      const int whead = htile * 8 + member * 2;
      asm volatile("ld.global.f32 %0, [%1];" : "=f"(qw0[qi][ht]) : "l"(w_row + whead));
      asm volatile("ld.global.f32 %0, [%1];" : "=f"(qw1[qi][ht]) : "l"(w_row + whead + 1));
    }
  }

  __shared__ float products[BLOCK_Q][16][32];
  const int first = blockIdx.x * key_tiles;
  const int count = min(key_tiles, int((max_vis + 15) / 16) - first);
  #pragma unroll 1
  for (int tile = 0; tile < count; ++tile) {
    const int base = (first + tile) * 16;
    const uint8_t* k_base = k_all + static_cast<size_t>(q_abs0) * static_cast<size_t>(key_stride_rows) * CSA_REC_B;
    const int row0 = (static_cast<uint32_t>(base + g) < max_vis) ? (base + g) : 0;
    const int row1 = (static_cast<uint32_t>(base + g + 8) < max_vis) ? (base + g + 8) : 0;
    const uint8_t* kp0 = k_base + static_cast<size_t>(row0) * CSA_REC_B;
    const uint8_t* kp1 = k_base + static_cast<size_t>(row1) * CSA_REC_B;
    const uint8_t* kps = (member & 1) ? kp1 : kp0;

    uint32_t ka0_0, ka1_0, ka2_0, ka3_0;
    uint32_t ka0_1, ka1_1, ka2_1, ka3_1;
    uint32_t ksa0, ksa1;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka0_0) : "l"(kp0 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka1_0) : "l"(kp1 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka2_0) : "l"(kp0 + 16 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka3_0) : "l"(kp1 + 16 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka0_1) : "l"(kp0 + 32 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka1_1) : "l"(kp1 + 32 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka2_1) : "l"(kp0 + 48 + member * 4));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(ka3_1) : "l"(kp1 + 48 + member * 4));
    asm volatile("ld.global.u16 %0, [%1];" : "=r"(ksa0)  : "l"(kps + 64));
    asm volatile("ld.global.u16 %0, [%1];" : "=r"(ksa1)  : "l"(kps + 66));

    float acc[BLOCK_Q][2][4];
    #pragma unroll
    for (int qi = 0; qi < BLOCK_Q; ++qi) {
      #pragma unroll
      for (int ht = 0; ht < 2; ++ht) {
        acc[qi][ht][0] = 0.0f;
        acc[qi][ht][1] = 0.0f;
        acc[qi][ht][2] = 0.0f;
        acc[qi][ht][3] = 0.0f;
      }
    }

    #pragma unroll
    for (int qi = 0; qi < BLOCK_Q; ++qi) {
      #pragma unroll
      for (int ht = 0; ht < 2; ++ht) {
        CSA_FP4_MMA_INLINE(acc[qi][ht], ka0_0, ka1_0, ka2_0, ka3_0,
                           qb0_0[qi][ht], qb1_0[qi][ht], ksa0, qsb0[qi][ht]);
        CSA_FP4_MMA_INLINE(acc[qi][ht], ka0_1, ka1_1, ka2_1, ka3_1,
                           qb0_1[qi][ht], qb1_1[qi][ht], ksa1, qsb1[qi][ht]);
      }
    }

    #pragma unroll
    for (int qi = 0; qi < BLOCK_Q; ++qi) {
      #pragma unroll
      for (int ht = 0; ht < 2; ++ht) {
        const int htile = warp + ht * 4;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float odd = __fmul_rn(fmaxf(acc[qi][ht][2 * r + 1], 0.0f), qw1[qi][ht]);
          products[qi][g + 8 * r][htile * 4 + member] =
              __fmaf_rn(fmaxf(acc[qi][ht][2 * r], 0.0f), qw0[qi][ht], odd);
        }
      }
    }
    __syncthreads();

    const int grp    = tid >> 2;   // 0..31
    const int tok    = grp & 15;   // 0..15
    const int q_half = grp >> 4;   // 0..1
    constexpr int PASSES = (BLOCK_Q == 1) ? 1 : (BLOCK_Q / 2);

    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      const int qi = (BLOCK_Q == 1) ? 0 : (pass * 2 + q_half);
      float partial = 0.0f;
      #pragma unroll
      for (int i = member; i < 32; i += 4) {
        partial += products[qi][tok][i];
      }
      partial += __shfl_xor_sync(0xffffffffu, partial, 1);
      partial += __shfl_xor_sync(0xffffffffu, partial, 2);

      const int q_rel   = qt * BLOCK_Q + qi;
      const uint32_t nv = (BLOCK_Q == 1 && q_half != 0) ? 0u : q_vis[qi];
      const bool valid  = (member == 0) && (q_rel < num_rows) && (static_cast<uint32_t>(base + tok) < nv);
      if (valid) {
        scores[static_cast<size_t>(row_start + q_rel) * score_stride + base + tok] = partial;
      }
    }
    // No warp may overwrite the shared reduction tile while a peer reads it.
    if (tile + 1 < count) __syncthreads();
  }
}

// Inclusive prefix sum across 256 threads in one CTA.
__device__ __forceinline__ uint32_t csa_cta_prefix_256(uint32_t x, uint32_t* warp_sums) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  uint32_t base = 0u;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < warp) base += warp_sums[w];
  }
  __syncthreads();
  return x + base;
}

// In-SMEM 512-element bitonic sort (ascending) on 256 threads.
template <typename T>
__device__ __forceinline__ void csa_bitonic_sort_512(T* data) {
  const int t = threadIdx.x;
  #pragma unroll 1
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int low = t & (j - 1);
      const int i   = ((t - low) << 1) + low;
      const int ixj = i ^ j;
      const bool asc = ((i & k) == 0);
      const T vi = data[i];
      const T vx = data[ixj];
      if ((vi > vx) == asc) {
        data[i]   = vx;
        data[ixj] = vi;
      }
      __syncthreads();
    }
  }
}

struct CsaSelectSmem {
  uint32_t hist[256];
  uint32_t warp_sums[8];
  uint32_t prefix_val;
  uint32_t rem_k;
  uint32_t prefix_mask;
  uint32_t out_pos;
  uint32_t ties_left;
  union {
    uint32_t ids512[512];
    uint64_t pairs512[512];
  };
};

// Stage-1 parallel shard prefilter for small-Q, long-history Native selection
// (used when num_rows <= 8 and max_n_vis >= 4096 so up to 32 CTAs/row run in parallel).
// Each shard selects top-min(512, shard_len) from [shard_lo, shard_hi) and emits
// (uint64_t(orig_id) << 32) | ord sorted by ascending orig_id.
__global__ __launch_bounds__(SELECT_THREADS) void stock_shard_prefilter_v2_kernel(
    const float* __restrict__    scores,
    const uint32_t* __restrict__ n_visible,
    uint64_t* __restrict__       shard_pairs,   // [Q, max_shards * 512]
    uint32_t* __restrict__       shard_counts,  // [Q, max_shards]
    int row_start,
    int score_stride,
    int num_shards,
    int shard_chunk) {
  __shared__ CsaSelectSmem smem;
  const int t        = threadIdx.x;
  const int shard_id = blockIdx.x;
  const int r_rel    = blockIdx.y;
  const int row      = row_start + r_rel;

  const uint32_t nv = n_visible[row];
  if (nv <= CSA_TOPK) {
    if (t == 0) shard_counts[r_rel * num_shards + shard_id] = 0u;
    return;
  }

  const int lo = shard_id * shard_chunk;
  int hi = lo + shard_chunk;
  if (hi > static_cast<int>(nv)) hi = static_cast<int>(nv);
  const int M = (hi > lo) ? (hi - lo) : 0;

  uint64_t* out_pairs = shard_pairs + (static_cast<size_t>(r_rel) * num_shards + shard_id) * CSA_TOPK;
  if (M <= 0) {
    if (t == 0) shard_counts[r_rel * num_shards + shard_id] = 0u;
    return;
  }

  const float* row_scores = scores + static_cast<size_t>(row) * static_cast<size_t>(score_stride) + lo;

  if (M <= CSA_TOPK) {
    for (int i = t; i < CSA_TOPK; i += SELECT_THREADS) {
      if (i < M) {
        const uint32_t ord = csa_score_ord(row_scores[i]);
        const uint32_t id  = static_cast<uint32_t>(lo + i);
        out_pairs[i] = (static_cast<uint64_t>(id) << 32) | static_cast<uint64_t>(ord);
      }
    }
    if (t == 0) shard_counts[r_rel * num_shards + shard_id] = static_cast<uint32_t>(M);
    return;
  }

  // 4-pass 256-bin radix threshold over ord
  if (t == 0) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.prefix_val)),  "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.prefix_mask)), "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.rem_k)),       "r"(static_cast<uint32_t>(CSA_TOPK)) : "memory");
  }
  __syncthreads();

  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    smem.hist[t] = 0u;
    __syncthreads();

    const int shift      = 24 - pass * 8;
    const uint32_t pval  = smem.prefix_val;
    const uint32_t pmask = smem.prefix_mask;
    for (int i = t; i < M; i += SELECT_THREADS) {
      const uint32_t ord = csa_score_ord(row_scores[i]);
      if ((ord & pmask) == pval) {
        atomicAdd(&smem.hist[(ord >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();

    if (t == 0) {
      uint32_t cum = 0u;
      const uint32_t target = smem.rem_k;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = smem.hist[b];
        if (cum + c >= target) {
          chosen = static_cast<uint32_t>(b);
          smem.rem_k = target - cum;
          break;
        }
        cum += c;
      }
      smem.prefix_val  |= (chosen << shift);
      smem.prefix_mask |= (0xffu << shift);
    }
    __syncthreads();
  }

  const uint32_t ord_cut = smem.prefix_val;
  if (t == 0) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.out_pos)),   "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.ties_left)), "r"(smem.rem_k) : "memory");
  }
  __syncthreads();

  for (int tile_base = ((M - 1) & ~255); tile_base >= 0; tile_base -= 256) {
    const int idx = tile_base + (255 - t);
    uint32_t ord = 0u;
    const bool valid = (idx < M);
    if (valid) ord = csa_score_ord(row_scores[idx]);

    const uint32_t cur_ties = smem.ties_left;
    const uint32_t cur_pos  = smem.out_pos;
    const bool is_gt = valid && (ord > ord_cut);
    const bool is_eq = valid && (ord == ord_cut) && (cur_ties > 0u);

    const uint32_t eq_inc   = csa_cta_prefix_256(is_eq ? 1u : 0u, smem.warp_sums);
    const bool take         = is_gt || (is_eq && (eq_inc <= cur_ties));
    const uint32_t take_inc = csa_cta_prefix_256(take ? 1u : 0u, smem.warp_sums);

    if (take) {
      const uint32_t orig_id = static_cast<uint32_t>(lo + idx);
      smem.pairs512[cur_pos + take_inc - 1u] =
          (static_cast<uint64_t>(orig_id) << 32) | static_cast<uint64_t>(ord);
    }
    if (t == 255) {
      smem.out_pos   = cur_pos + take_inc;
      smem.ties_left = (cur_ties > eq_inc) ? (cur_ties - eq_inc) : 0u;
    }
    __syncthreads();
    if (smem.out_pos >= CSA_TOPK) break;
  }

  // Sort the 512 selected pairs by ascending orig_id (upper 32 bits)
  csa_bitonic_sort_512<uint64_t>(smem.pairs512);

  out_pairs[t]       = smem.pairs512[t];
  out_pairs[t + 256] = smem.pairs512[t + 256];
  if (t == 0) shard_counts[r_rel * num_shards + shard_id] = CSA_TOPK;
}

// Exact O(N_c) Top-512 selector (either directly over scores[row] or over prefiltered shard_pairs).
__global__ __launch_bounds__(SELECT_THREADS) void stock_select_v2_kernel(
    const float* __restrict__    scores,
    const uint64_t* __restrict__ shard_pairs,
    const uint32_t* __restrict__ shard_counts,
    const uint32_t* __restrict__ n_visible,
    uint32_t* __restrict__       ids,
    uint64_t* __restrict__       completion,
    int      row_start,
    int      score_stride,
    int      num_shards,
    uint32_t base_gen,
    int      gen_stride_per_row) {
  __shared__ CsaSelectSmem smem;
  __shared__ int shard_offsets[65];

  const int t     = threadIdx.x;
  const int r_rel = blockIdx.x;
  const int row   = row_start + r_rel;

  uint32_t* row_ids = ids + static_cast<size_t>(row) * CSA_TOPK;
  const uint32_t nv = n_visible[row];
  const uint32_t vk = (nv < CSA_TOPK) ? nv : CSA_TOPK;
  const uint32_t gen = base_gen + static_cast<uint32_t>(r_rel * gen_stride_per_row);

  // Fast-path when n_visible <= K (includes n_visible == 0)
  if (nv <= CSA_TOPK) {
    row_ids[t]       = (static_cast<uint32_t>(t) < nv) ? static_cast<uint32_t>(t) : CSA_PAD_ID;
    row_ids[t + 256] = (static_cast<uint32_t>(t + 256) < nv) ? static_cast<uint32_t>(t + 256) : CSA_PAD_ID;
    __syncthreads();
    if (completion != nullptr && t == 0) {
      csa_membar_gl();
      csa_st_cg_u64(&completion[row], (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(vk));
    }
    return;
  }

  const bool use_shards = (num_shards > 1) && (shard_pairs != nullptr);
  int M = static_cast<int>(nv);
  if (use_shards) {
    if (t == 0) {
      int acc = 0;
      shard_offsets[0] = 0;
      for (int s = 0; s < num_shards; ++s) {
        acc += static_cast<int>(shard_counts[r_rel * num_shards + s]);
        shard_offsets[s + 1] = acc;
      }
    }
    __syncthreads();
    M = shard_offsets[num_shards];
  }

  const float* row_scores = scores + static_cast<size_t>(row) * static_cast<size_t>(score_stride);
  const uint64_t* row_shards = use_shards
                                   ? (shard_pairs + static_cast<size_t>(r_rel) * num_shards * CSA_TOPK)
                                   : nullptr;

  auto fetch_item = [&](int idx, uint32_t& ord_out, uint32_t& id_out) {
    if (!use_shards) {
      ord_out = csa_score_ord(row_scores[idx]);
      id_out  = static_cast<uint32_t>(idx);
    } else {
      // Binary search shard_offsets[0..num_shards] (num_shards <= 64 -> <= 6 steps)
      int lo = 0, hi = num_shards - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (shard_offsets[mid] <= idx) lo = mid;
        else hi = mid - 1;
      }
      const int off_in_shard = idx - shard_offsets[lo];
      const uint64_t packed = row_shards[lo * CSA_TOPK + off_in_shard];
      ord_out = static_cast<uint32_t>(packed & 0xffffffffull);
      id_out  = static_cast<uint32_t>(packed >> 32);
    }
  };

  if (t == 0) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.prefix_val)),  "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.prefix_mask)), "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.rem_k)),       "r"(static_cast<uint32_t>(CSA_TOPK)) : "memory");
  }
  __syncthreads();

  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    smem.hist[t] = 0u;
    __syncthreads();

    const int shift      = 24 - pass * 8;
    const uint32_t pval  = smem.prefix_val;
    const uint32_t pmask = smem.prefix_mask;
    for (int i = t; i < M; i += SELECT_THREADS) {
      uint32_t ord, orig_id;
      fetch_item(i, ord, orig_id);
      if ((ord & pmask) == pval) {
        atomicAdd(&smem.hist[(ord >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();

    if (t == 0) {
      uint32_t cum = 0u;
      const uint32_t target = smem.rem_k;
      uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = smem.hist[b];
        if (cum + c >= target) {
          chosen = static_cast<uint32_t>(b);
          smem.rem_k = target - cum;
          break;
        }
        cum += c;
      }
      smem.prefix_val  |= (chosen << shift);
      smem.prefix_mask |= (0xffu << shift);
    }
    __syncthreads();
  }

  const uint32_t ord_cut = smem.prefix_val;
  if (t == 0) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.out_pos)),   "r"(0u) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(csa_smem_u32(&smem.ties_left)), "r"(smem.rem_k) : "memory");
  }
  __syncthreads();

  for (int tile_base = ((M - 1) & ~255); tile_base >= 0; tile_base -= 256) {
    const int idx = tile_base + (255 - t);
    uint32_t ord = 0u, orig_id = 0u;
    const bool valid = (idx < M);
    if (valid) fetch_item(idx, ord, orig_id);

    const uint32_t cur_ties = smem.ties_left;
    const uint32_t cur_pos  = smem.out_pos;
    const bool is_gt = valid && (ord > ord_cut);
    const bool is_eq = valid && (ord == ord_cut) && (cur_ties > 0u);

    const uint32_t eq_inc   = csa_cta_prefix_256(is_eq ? 1u : 0u, smem.warp_sums);
    const bool take         = is_gt || (is_eq && (eq_inc <= cur_ties));
    const uint32_t take_inc = csa_cta_prefix_256(take ? 1u : 0u, smem.warp_sums);

    if (take) {
      smem.ids512[cur_pos + take_inc - 1u] = orig_id;
    }
    if (t == 255) {
      smem.out_pos   = cur_pos + take_inc;
      smem.ties_left = (cur_ties > eq_inc) ? (cur_ties - eq_inc) : 0u;
    }
    __syncthreads();
    if (smem.out_pos >= CSA_TOPK) break;
  }

  csa_bitonic_sort_512<uint32_t>(smem.ids512);

  row_ids[t]       = smem.ids512[t];
  row_ids[t + 256] = smem.ids512[t + 256];
  __syncthreads();

  if (completion != nullptr && t == 0) {
    csa_membar_gl();
    csa_st_cg_u64(&completion[row], (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(CSA_TOPK));
  }
}

struct CsaNativeWorkspace {
  float*    d_scores;        // [Q, score_stride]
  uint64_t* d_shard_pairs;   // [Q, 32 * 512]
  uint32_t* d_shard_counts;  // [Q, 32]
  int       score_stride;
};

inline void csa_launch_native_producer(
    cudaStream_t stream,
    int row_start,
    int num_rows,
    int max_n_vis_in_group,
    int key_stride_rows,
    const uint8_t*  d_q_idx,
    const uint8_t*  d_k_idx,
    const float*    d_weights,
    const uint32_t* d_n_visible,
    uint32_t*       d_ids,
    uint64_t*       d_completion,
    uint32_t        base_gen,
    CsaNativeWorkspace& nws) {
  if (num_rows <= 0) return;

  // Fast-path: if every row in [row_start, row_start + num_rows) has n_visible <= 512,
  // skip scoring entirely and emit ascending IDs + 0xffffffff padding directly!
  if (max_n_vis_in_group > CSA_TOPK) {
    const int k_tiles = (max_n_vis_in_group + 16 * key_tiles - 1) / (16 * key_tiles);
    if (key_stride_rows == 0 && num_rows >= 4) {
      const int q_tiles = (num_rows + 3) / 4;
      stock_score_v2_kernel<4><<<dim3(k_tiles, q_tiles, 1), SCORE_THREADS, 0, stream>>>(
          d_q_idx, d_k_idx, d_weights, d_n_visible,
          nws.d_scores, row_start, num_rows, key_stride_rows, nws.score_stride);
    } else if (key_stride_rows == 0 && num_rows >= 2) {
      const int q_tiles = (num_rows + 1) / 2;
      stock_score_v2_kernel<2><<<dim3(k_tiles, q_tiles, 1), SCORE_THREADS, 0, stream>>>(
          d_q_idx, d_k_idx, d_weights, d_n_visible,
          nws.d_scores, row_start, num_rows, key_stride_rows, nws.score_stride);
    } else {
      stock_score_v2_kernel<1><<<dim3(k_tiles, num_rows, 1), SCORE_THREADS, 0, stream>>>(
          d_q_idx, d_k_idx, d_weights, d_n_visible,
          nws.d_scores, row_start, num_rows, key_stride_rows, nws.score_stride);
    }

    int num_shards = 1;
    if (num_rows <= 8 && max_n_vis_in_group >= 4096) {
      num_shards = (max_n_vis_in_group + 2047) / 2048;
      if (num_shards > 32) num_shards = 32;
      if (num_shards < 2) num_shards = 2;
      const int shard_chunk = (max_n_vis_in_group + num_shards - 1) / num_shards;
      stock_shard_prefilter_v2_kernel<<<dim3(num_shards, num_rows, 1), SELECT_THREADS, 0, stream>>>(
          nws.d_scores, d_n_visible,
          nws.d_shard_pairs + static_cast<size_t>(row_start) * 32 * CSA_TOPK,
          nws.d_shard_counts + static_cast<size_t>(row_start) * 32,
          row_start, nws.score_stride, num_shards, shard_chunk);
    }

    stock_select_v2_kernel<<<dim3(num_rows, 1, 1), SELECT_THREADS, 0, stream>>>(
        nws.d_scores,
        (num_shards > 1) ? (nws.d_shard_pairs + static_cast<size_t>(row_start) * 32 * CSA_TOPK) : nullptr,
        (num_shards > 1) ? (nws.d_shard_counts + static_cast<size_t>(row_start) * 32) : nullptr,
        d_n_visible, d_ids, d_completion,
        row_start, nws.score_stride, num_shards, base_gen, 1);
  } else {
    stock_select_v2_kernel<<<dim3(num_rows, 1, 1), SELECT_THREADS, 0, stream>>>(
        nws.d_scores, nullptr, nullptr,
        d_n_visible, d_ids, d_completion,
        row_start, nws.score_stride, 1, base_gen, 1);
  }
}

}  // namespace csa

#endif  // CSA_PIPELINE_NATIVE_CSA_CUH_
