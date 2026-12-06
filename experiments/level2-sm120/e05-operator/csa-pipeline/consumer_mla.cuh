// Shared high-performance fused SM120 BF16 Sparse MLA consumer.
// Used identically across Native, Native-DualStream, Oracle-Consumer,
// Andante Serial, and Andante Pipeline schedules.
#ifndef CSA_PIPELINE_CONSUMER_MLA_CUH_
#define CSA_PIPELINE_CONSUMER_MLA_CUH_

#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#include "csa_abi.h"

namespace csa {

constexpr int MLA_THREADS      = 256;  // 8 warps per CTA
constexpr int MLA_WARPS        = 8;
constexpr int MLA_HEAD_GROUPS  = 4;    // 4 x 16 = 64 query heads
constexpr int MLA_HG_HEADS     = 16;
constexpr int MLA_TILE_N       = 32;   // 32 KV tokens per tile
constexpr int MLA_STRIDE_D     = 520;  // 512 + 8 BF16 padding (16B aligned, bank-conflict-free)
constexpr int MLA_MAX_SPLITS   = 5;

struct CsaConsumerSmem {
  alignas(16) uint16_t q_smem[MLA_HG_HEADS][MLA_STRIDE_D];
  alignas(16) uint16_t kv_smem[2][MLA_TILE_N][MLA_STRIDE_D];
  alignas(16) uint16_t p_smem[MLA_HG_HEADS][MLA_TILE_N];
  alignas(16) float    s_smem[MLA_HG_HEADS][MLA_TILE_N];
  float    m_row[MLA_HG_HEADS];
  float    d_row[MLA_HG_HEADS];
  float    alpha_row[MLA_HG_HEADS];
  int32_t  local_slots[CSA_WINDOW];
  int32_t  hist_slots[CSA_TOPK];
  uint32_t shared_valid_k;
  uint32_t shared_is_last;
};

constexpr size_t kCsaConsumerSmemBytes = sizeof(CsaConsumerSmem);
static_assert(kCsaConsumerSmemBytes <= 101376, "Consumer dynamic SMEM exceeds SM120 opt-in limit");
static_assert(sizeof(((CsaConsumerSmem*)nullptr)->kv_smem[0]) >= MLA_HG_HEADS * CSA_D_QK * sizeof(float),
              "Each kv_smem buffer must hold a full 32 KiB Split-KV head-group partial");

// Shared split ownership & ring-reader count helpers across Consumer and Andante Producer:
//   - splits == 1: Split 0 owns 128 local + 512 hist (4 readers/row).
//   - splits == 2: Split 0 owns 128 local + 192 hist (320 tokens); Split 1 owns 320 hist (8 readers/row).
//   - splits >= 3: Split 0 owns 128 local only; Splits 1..splits-1 own 512 hist
//                  (4*(splits-1) readers/row when local_first==1, 4*splits when local_first==0).
__host__ __device__ __forceinline__ bool csa_split_owns_hist(int splits, int split_id) {
  return (splits <= 2) || (split_id > 0);
}

__host__ __device__ __forceinline__ bool csa_split_releases_ring(int splits, int split_id, int local_first) {
  return csa_split_owns_hist(splits, split_id) || (local_first == 0);
}

__host__ __device__ __forceinline__ uint32_t csa_andante_readers_per_row(int splits, int local_first) {
  if (splits <= 1) return 4u;
  if (splits == 2) return 8u;
  return (local_first != 0) ? static_cast<uint32_t>(4 * (splits - 1))
                            : static_cast<uint32_t>(4 * splits);
}

// Split-KV workspace indexing helpers:
// For each workspace slot (ws_slot in 0..ws_capacity-1) and head-group (hg in 0..3):
//   slot_hg = ws_slot * 4 + hg
//   ws_O: [ws_capacity * 4][MLA_MAX_SPLITS][16 * 512] float
//   ws_m: [ws_capacity * 4][MLA_MAX_SPLITS][16]       float
//   ws_d: [ws_capacity * 4][MLA_MAX_SPLITS][16]       float
//   ws_arrive: [ws_capacity * 4]                      uint32_t
struct CsaSplitWorkspace {
  float*    ws_O;
  float*    ws_m;
  float*    ws_d;
  uint32_t* ws_arrive;
};

__device__ __forceinline__ void csa_bf16_mma(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void csa_stage_kv_tile_async(
    CsaConsumerSmem* smem,
    int buf,
    const int32_t* slots_smem,
    int tile_cnt,
    const uint16_t* ak_r) {
  const int tid = threadIdx.x;
  const int sub_row = tid >> 6;   // 0..3
  const int vec_col = tid & 63;   // 0..63 (64 x 8 BF16 = 512)
  #pragma unroll
  for (int iter = 0; iter < 8; ++iter) {
    const int r_tok = iter * 4 + sub_row;
    uint16_t* dst_ptr = &smem->kv_smem[buf][r_tok][vec_col * 8];
    if (r_tok < tile_cnt) {
      const int32_t phys = slots_smem[r_tok];
      const uint16_t* src_ptr = ak_r + static_cast<size_t>(phys) * CSA_D_QK + vec_col * 8;
      const uint32_t dst_smem = csa_smem_u32(dst_ptr);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(dst_smem), "l"(src_ptr)
                   : "memory");
    } else {
      const uint32_t dst_smem = csa_smem_u32(dst_ptr);
      uint32_t z;
      asm volatile("mov.u32 %0, 0;\n\t"
                   "st.shared.v4.u32 [%1], {%0, %0, %0, %0};\n"
                   : "=r"(z)
                   : "r"(dst_smem)
                   : "memory");
      (void)z;
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void csa_wait_kv_tile() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();
}

__device__ __forceinline__ void csa_process_kv_tile(
    CsaConsumerSmem* smem,
    int buf,
    int tile_cnt,
    float sm_scale,
    float (&O_acc)[8][4]) {
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;         // 0..7
  const int o    = 2 * (lane & 3);    // 0, 2, 4, 6

  // 1. QK GEMM: [16, 512] x [32, 512]^T -> [16, 32] across all 8 warps
  const int n_tile = warp >> 1;       // 0..3 (8 tokens per n_tile)
  const int k_half = warp & 1;        // 0 -> [0..256), 1 -> [256..512)
  float qk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll
  for (int k = k_half * 256; k < k_half * 256 + 256; k += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem->q_smem[g][k + o]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem->q_smem[g + 8][k + o]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem->q_smem[g][k + o + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem->q_smem[g + 8][k + o + 8]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem->kv_smem[buf][n_tile * 8 + g][k + o]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem->kv_smem[buf][n_tile * 8 + g][k + o + 8]);
    csa_bf16_mma(qk_acc, a0, a1, a2, a3, b0, b1);
  }

  if (k_half == 1) {
    smem->s_smem[g][n_tile * 8 + o + 0]     = qk_acc[0];
    smem->s_smem[g][n_tile * 8 + o + 1]     = qk_acc[1];
    smem->s_smem[g + 8][n_tile * 8 + o + 0] = qk_acc[2];
    smem->s_smem[g + 8][n_tile * 8 + o + 1] = qk_acc[3];
  }
  __syncthreads();

  if (k_half == 0) {
    const int tok0 = n_tile * 8 + o + 0;
    const int tok1 = n_tile * 8 + o + 1;
    const float s00 = (qk_acc[0] + smem->s_smem[g][tok0]) * sm_scale;
    const float s01 = (qk_acc[1] + smem->s_smem[g][tok1]) * sm_scale;
    const float s10 = (qk_acc[2] + smem->s_smem[g + 8][tok0]) * sm_scale;
    const float s11 = (qk_acc[3] + smem->s_smem[g + 8][tok1]) * sm_scale;
    smem->s_smem[g][tok0]     = (tok0 < tile_cnt) ? s00 : -CUDART_INF_F;
    smem->s_smem[g][tok1]     = (tok1 < tile_cnt) ? s01 : -CUDART_INF_F;
    smem->s_smem[g + 8][tok0] = (tok0 < tile_cnt) ? s10 : -CUDART_INF_F;
    smem->s_smem[g + 8][tok1] = (tok1 < tile_cnt) ? s11 : -CUDART_INF_F;
  }
  __syncthreads();

  // 2. Online softmax state update over 32-token tile (2 heads per warp)
  #pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int h = warp * 2 + sub;
    const float s = (lane < tile_cnt) ? smem->s_smem[h][lane] : -CUDART_INF_F;
    float m_tile = s;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, mask));
    }
    const float m_old = smem->m_row[h];
    const float m_new = fmaxf(m_old, m_tile);
    const float alpha = (m_old == -CUDART_INF_F) ? 0.0f : __expf(m_old - m_new);
    const float p     = (lane < tile_cnt && m_new > -CUDART_INF_F) ? __expf(s - m_new) : 0.0f;
    smem->p_smem[h][lane] = csa_bf16_round(p);

    float d_tile = p;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      d_tile += __shfl_xor_sync(0xffffffffu, d_tile, mask);
    }
    if (lane == 0) {
      smem->alpha_row[h] = alpha;
      smem->m_row[h]     = m_new;
      smem->d_row[h]     = smem->d_row[h] * alpha + d_tile;
    }
  }
  __syncthreads();

  // 3. Rescale O_acc and accumulate PV GEMM: [16, 32] x [32, 512] -> [16, 512]
  const float a0_scale = smem->alpha_row[g];
  const float a1_scale = smem->alpha_row[g + 8];
  #pragma unroll
  for (int vt = 0; vt < 8; ++vt) {
    O_acc[vt][0] *= a0_scale;
    O_acc[vt][1] *= a0_scale;
    O_acc[vt][2] *= a1_scale;
    O_acc[vt][3] *= a1_scale;
  }

  const int ld_row_off = (lane < 16) ? lane : 0;
  #pragma unroll
  for (int ks = 0; ks < 32; ks += 16) {
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smem->p_smem[g][ks + o]);
    const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smem->p_smem[g + 8][ks + o]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smem->p_smem[g][ks + o + 8]);
    const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smem->p_smem[g + 8][ks + o + 8]);
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
      const int v0 = warp * 64 + vt * 8;
      uint32_t vb0, vb1;
      const uint32_t v_addr = csa_smem_u32(&smem->kv_smem[buf][ks + ld_row_off][v0]);
      asm volatile(
          "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
          : "=r"(vb0), "=r"(vb1)
          : "r"(v_addr));
      csa_bf16_mma(O_acc[vt], pa0, pa1, pa2, pa3, vb0, vb1);
    }
  }
}

__device__ __forceinline__ void csa_run_tile_sequence(
    CsaConsumerSmem* smem,
    const int32_t* slots_smem,
    int total_tokens,
    const uint16_t* ak_r,
    float sm_scale,
    float (&O_acc)[8][4]) {
  if (total_tokens <= 0) return;
  const int num_tiles = (total_tokens + MLA_TILE_N - 1) / MLA_TILE_N;

  // Stage first tile into buffer 0
  const int first_cnt = (total_tokens < MLA_TILE_N) ? total_tokens : MLA_TILE_N;
  csa_stage_kv_tile_async(smem, 0, slots_smem, first_cnt, ak_r);
  csa_wait_kv_tile();

  for (int t = 0; t < num_tiles; ++t) {
    const int cur_buf  = t & 1;
    const int cur_cnt  = ((total_tokens - t * MLA_TILE_N) < MLA_TILE_N)
                             ? (total_tokens - t * MLA_TILE_N)
                             : MLA_TILE_N;
    if (t + 1 < num_tiles) {
      const int nxt_buf = (t + 1) & 1;
      const int rem     = total_tokens - (t + 1) * MLA_TILE_N;
      const int nxt_cnt = (rem < MLA_TILE_N) ? rem : MLA_TILE_N;
      csa_stage_kv_tile_async(smem, nxt_buf, slots_smem + (t + 1) * MLA_TILE_N, nxt_cnt, ak_r);
    }

    csa_process_kv_tile(smem, cur_buf, cur_cnt, sm_scale, O_acc);

    if (t + 1 < num_tiles) {
      csa_wait_kv_tile();
    } else {
      __syncthreads();
    }
  }
}

// Core per-(row, head_group, split) consumer execution.
__device__ __forceinline__ void csa_mla_consume_one(
    CsaConsumerSmem* smem,
    int row,
    int hg,
    int split_id,
    int splits,
    int local_first,
    // Fixture tensors & geometry
    const uint16_t* aq,
    const uint16_t* ak,
    const int32_t*  token_map,
    const int32_t*  local_map,
    const uint32_t* n_visible,
    const uint32_t* local_cnt,
    const float*    sink,
    uint16_t*       out,
    int N_c,
    int kv_rows,
    int kv_stride_rows,
    float sm_scale,
    // Producer handoff & optional MMIO slot release
    bool            poll_completion,
    bool            per_row_ready,
    int             r_in_group,
    int             group_rows,
    uint32_t        group_base_gen,
    const uint64_t* group_comp_base,
    uint32_t        expected_gen,
    const uint64_t* completion_ptr,
    const uint32_t* ids_src_ptr,
    uint32_t*       ids_archive_ptr,
    bool            issue_mmio_release,
    uint32_t        rel_domain,
    uint32_t        rel_pair,
    uint32_t        rel_tag,
    bool            allow_mmio,
    uint32_t*       ring_released_counter,
    // Split-KV workspace & optional group completion signaling
    CsaSplitWorkspace split_ws,
    int               ws_slot,
    uint32_t*         group_done_counter) {
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int o    = 2 * (lane & 3);

  // 1. Initialize online softmax state & stage Q_smem[16][512] + local_slots
  if (tid < MLA_HG_HEADS) {
    smem->m_row[tid]     = -CUDART_INF_F;
    smem->d_row[tid]     = 0.0f;
    smem->alpha_row[tid] = 1.0f;
  }

  const uint16_t* aq_hg = aq + (static_cast<size_t>(row) * CSA_H_Q + hg * MLA_HG_HEADS) * CSA_D_QK;
  const int sub_row = tid >> 6;   // 0..3
  const int vec_col = tid & 63;   // 0..63
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int h_local = iter * 4 + sub_row;
    const uint4 qv = *reinterpret_cast<const uint4*>(aq_hg + h_local * CSA_D_QK + vec_col * 8);
    *reinterpret_cast<uint4*>(&smem->q_smem[h_local][vec_col * 8]) = qv;
  }

  const uint32_t lcnt_raw = local_cnt[row];
  const int lcnt = static_cast<int>((lcnt_raw <= CSA_WINDOW) ? lcnt_raw : CSA_WINDOW);
  if (tid < CSA_WINDOW) {
    int32_t slot = (tid < lcnt) ? local_map[static_cast<size_t>(row) * CSA_WINDOW + tid] : 0;
    if (slot < 0 || slot >= kv_rows) slot = 0;
    smem->local_slots[tid] = slot;
  }
  __syncthreads();

  const uint16_t* ak_r = ak + (kv_stride_rows > 0
                                   ? static_cast<size_t>(row) * static_cast<size_t>(kv_stride_rows) * CSA_D_QK
                                   : 0ull);
  const int32_t* tmap_r = token_map + (kv_stride_rows > 0
                                           ? static_cast<size_t>(row) * static_cast<size_t>(N_c)
                                           : 0ull);

  float O_acc[8][4];
  #pragma unroll
  for (int vt = 0; vt < 8; ++vt) {
    O_acc[vt][0] = 0.0f;
    O_acc[vt][1] = 0.0f;
    O_acc[vt][2] = 0.0f;
    O_acc[vt][3] = 0.0f;
  }

  const bool owns_local = (splits == 1) || (split_id == 0);
  const bool owns_hist  = csa_split_owns_hist(splits, split_id);
  const bool waits_comp = poll_completion && (owns_hist || (local_first == 0));

  // Helper lambda to poll completion, read our slice of ids, archive if hg==0, and issue MMIO_RELEASE
  int my_hist_cnt = 0;
  auto fetch_hist_and_release = [&]() {
    uint32_t valid_k = 0u;
    if (waits_comp) {
      if (tid == 0) {
        if (!per_row_ready && group_comp_base != nullptr) {
          for (int gr = 0; gr < group_rows; ++gr) {
            const uint32_t want = group_base_gen + static_cast<uint32_t>(gr);
            uint64_t gc = 0ull;
            do {
              gc = csa_ld_cg_u64(group_comp_base + gr);
            } while (static_cast<uint32_t>(gc >> 32) != want);
            if (gr == r_in_group) {
              uint32_t cnt = static_cast<uint32_t>(gc & 0xffffffffu);
              if (cnt > CSA_TOPK) cnt = CSA_TOPK;
              smem->shared_valid_k = cnt;
            }
          }
        } else {
          uint64_t comp = 0ull;
          do {
            comp = csa_ld_cg_u64(completion_ptr);
          } while (static_cast<uint32_t>(comp >> 32) != expected_gen);
          uint32_t cnt = static_cast<uint32_t>(comp & 0xffffffffu);
          if (cnt > CSA_TOPK) cnt = CSA_TOPK;
          smem->shared_valid_k = cnt;
        }
      }
      __syncthreads();
      valid_k = smem->shared_valid_k;
    } else if (owns_hist) {
      const uint32_t nv = n_visible[row];
      valid_k = (nv < CSA_TOPK) ? nv : CSA_TOPK;
    }

    if (owns_hist) {
      int idx_lo = 0;
      int idx_hi = CSA_TOPK;
      if (splits == 2) {
        // Balanced 2-split partition:
        //   Split 0: 128 local + 192 historical [0..192)   = 320 tokens (10 tiles of 32)
        //   Split 1:   0 local + 320 historical [192..512) = 320 tokens (10 tiles of 32)
        idx_lo = (split_id == 0) ? 0 : 192;
        idx_hi = (split_id == 0) ? 192 : CSA_TOPK;
      } else if (splits > 2) {
        const int h_splits = splits - 1;
        const int chunk_k  = (CSA_TOPK + h_splits - 1) / h_splits;
        idx_lo = (split_id - 1) * chunk_k;
        idx_hi = idx_lo + chunk_k;
        if (idx_hi > CSA_TOPK) idx_hi = CSA_TOPK;
      }
      const int slice_cap = (idx_hi > idx_lo) ? (idx_hi - idx_lo) : 0;
      const int v_hi = (static_cast<int>(valid_k) < idx_hi) ? static_cast<int>(valid_k) : idx_hi;
      my_hist_cnt = (v_hi > idx_lo) ? (v_hi - idx_lo) : 0;

      for (int off = tid; off < slice_cap; off += MLA_THREADS) {
        const int idx = idx_lo + off;
        uint32_t cid = CSA_PAD_ID;
        if (idx < static_cast<int>(valid_k)) {
          cid = poll_completion ? csa_ld_cg_u32(ids_src_ptr + idx) : ids_src_ptr[idx];
        }
        if (hg == 0 && ids_archive_ptr != nullptr) {
          ids_archive_ptr[idx] = (idx < static_cast<int>(valid_k)) ? cid : CSA_PAD_ID;
        }
        if (off < my_hist_cnt) {
          int32_t phys = (cid < static_cast<uint32_t>(N_c)) ? tmap_r[cid] : 0;
          if (phys < 0 || phys >= kv_rows) phys = 0;
          smem->hist_slots[off] = phys;
        }
      }
      __syncthreads();
    }

    if (issue_mmio_release) {
      if (tid == 0) {
        if (owns_hist && ids_archive_ptr != nullptr && hg == 0) {
          csa_membar_gl();
        }
        csa_mmio_release(rel_domain, rel_pair, rel_tag, expected_gen, allow_mmio);
        if (ring_released_counter != nullptr) {
          atomicAdd(ring_released_counter, 1u);
        }
      }
    }
  };

  // 2. Execute Local and Historical attention phases according to (splits, local_first)
  if (local_first != 0) {
    if (owns_local && lcnt > 0) {
      csa_run_tile_sequence(smem, smem->local_slots, lcnt, ak_r, sm_scale, O_acc);
    }
    if (owns_hist) {
      fetch_hist_and_release();
      if (my_hist_cnt > 0) {
        csa_run_tile_sequence(smem, smem->hist_slots, my_hist_cnt, ak_r, sm_scale, O_acc);
      }
    }
  } else {
    fetch_hist_and_release();
    if (owns_hist && my_hist_cnt > 0) {
      csa_run_tile_sequence(smem, smem->hist_slots, my_hist_cnt, ak_r, sm_scale, O_acc);
    }
    if (owns_local && lcnt > 0) {
      csa_run_tile_sequence(smem, smem->local_slots, lcnt, ak_r, sm_scale, O_acc);
    }
  }

  // 3. Epilogue: single-split sink-softmax OR Split-KV workspace + last-arriving associative LSE merge
  uint16_t* out_hg = out + (static_cast<size_t>(row) * CSA_H_Q + hg * MLA_HG_HEADS) * CSA_D_QK;

  if (splits == 1) {
    // Fold sink[h] directly and stage coalesced BF16 output via kv_smem[0]
    float inv_d_scaled[2];
    #pragma unroll
    for (int r_sub = 0; r_sub < 2; ++r_sub) {
      const int h_loc = g + 8 * r_sub;
      const float m_val = smem->m_row[h_loc];
      const float d_val = smem->d_row[h_loc];
      const float s_val = sink[hg * MLA_HG_HEADS + h_loc];
      const float M     = fmaxf(m_val, s_val);
      const float sc_o  = (m_val == -CUDART_INF_F) ? 0.0f : __expf(m_val - M);
      const float D     = d_val * sc_o + __expf(s_val - M);
      float inv_D;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_D) : "f"(D));
      inv_D = __fmaf_rn(inv_D, __fmaf_rn(-D, inv_D, 1.0f), inv_D);
      inv_d_scaled[r_sub] = sc_o * inv_D;
    }

    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
      const int col = warp * 64 + vt * 8 + o;
      *reinterpret_cast<uint32_t*>(&smem->kv_smem[0][g][col]) =
          csa_bf16x2_pack(O_acc[vt][0] * inv_d_scaled[0], O_acc[vt][1] * inv_d_scaled[0]);
      *reinterpret_cast<uint32_t*>(&smem->kv_smem[0][g + 8][col]) =
          csa_bf16x2_pack(O_acc[vt][2] * inv_d_scaled[1], O_acc[vt][3] * inv_d_scaled[1]);
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int h_loc = iter * 4 + sub_row;
      const uint4 ov = *reinterpret_cast<const uint4*>(&smem->kv_smem[0][h_loc][vec_col * 8]);
      *reinterpret_cast<uint4*>(out_hg + h_loc * CSA_D_QK + vec_col * 8) = ov;
    }

    if (group_done_counter != nullptr) {
      __syncthreads();
      csa_membar_gl();
      if (tid == 0) {
        atomicAdd(group_done_counter, 1u);
      }
    }
  } else {
    // Split-KV partial writeback to L2 workspace
    const size_t slot_hg = static_cast<size_t>(ws_slot) * MLA_HEAD_GROUPS + hg;
    float* dst_O = split_ws.ws_O + (slot_hg * MLA_MAX_SPLITS + split_id) * (MLA_HG_HEADS * CSA_D_QK);
    float* dst_m = split_ws.ws_m + (slot_hg * MLA_MAX_SPLITS + split_id) * MLA_HG_HEADS;
    float* dst_d = split_ws.ws_d + (slot_hg * MLA_MAX_SPLITS + split_id) * MLA_HG_HEADS;

    // Stage O_acc to s_smem/kv_smem (reinterpreted as float[16][512] = 32 KiB inside kv_smem[0..1]!)
    float* o_stage = reinterpret_cast<float*>(&smem->kv_smem[0][0][0]);
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
      const int col = warp * 64 + vt * 8 + o;
      o_stage[g * CSA_D_QK + col + 0]       = O_acc[vt][0];
      o_stage[g * CSA_D_QK + col + 1]       = O_acc[vt][1];
      o_stage[(g + 8) * CSA_D_QK + col + 0] = O_acc[vt][2];
      o_stage[(g + 8) * CSA_D_QK + col + 1] = O_acc[vt][3];
    }
    __syncthreads();

    // Coalesced 16B L2-resident stores (16 * 512 floats = 2048 float4s across 256 threads = 8 iters)
    uint4* dst_O_v4 = reinterpret_cast<uint4*>(dst_O);
    const uint4* src_O_v4 = reinterpret_cast<const uint4*>(o_stage);
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
      const int idx4 = iter * MLA_THREADS + tid;
      csa_st_cg_u128(dst_O_v4 + idx4, src_O_v4[idx4]);
    }
    if (tid < MLA_HG_HEADS) {
      csa_st_cg_f32(dst_m + tid, smem->m_row[tid]);
      csa_st_cg_f32(dst_d + tid, smem->d_row[tid]);
    }
    __syncthreads();
    csa_membar_gl();

    if (tid == 0) {
      const uint32_t prev = atomicAdd(&split_ws.ws_arrive[slot_hg], 1u);
      smem->shared_is_last = (prev == static_cast<uint32_t>(splits - 1)) ? 1u : 0u;
    }
    __syncthreads();

    if (smem->shared_is_last != 0u) {
      if (tid == 0) {
        csa_st_cg_u32(&split_ws.ws_arrive[slot_hg], 0u);
      }

      // Load all splits' (m_s, d_s) in one parallel wave (using SMEM for s == split_id)
      // and compute exact associative LSE weights:
      //   s_smem[0..splits-1][0..15] holds scale_s[s][h], m_row[0..15] holds inv_D[h].
      const float* base_m = split_ws.ws_m + (slot_hg * MLA_MAX_SPLITS) * MLA_HG_HEADS;
      const float* base_d = split_ws.ws_d + (slot_hg * MLA_MAX_SPLITS) * MLA_HG_HEADS;

      if (tid < splits * MLA_HG_HEADS) {
        const int s_md = tid >> 4;
        const int h_md = tid & 15;
        float ms, ds;
        if (s_md == split_id) {
          ms = smem->m_row[h_md];
          ds = smem->d_row[h_md];
        } else {
          ms = csa_ld_cg_f32(base_m + tid);
          ds = csa_ld_cg_f32(base_d + tid);
        }
        smem->s_smem[s_md][h_md]                  = ms;
        smem->s_smem[MLA_MAX_SPLITS + s_md][h_md] = ds;
      }
      __syncthreads();

      if (tid < MLA_HG_HEADS) {
        const int h = tid;
        const float sink_h = sink[hg * MLA_HG_HEADS + h];
        float M = sink_h;
        for (int s = 0; s < splits; ++s) {
          M = fmaxf(M, smem->s_smem[s][h]);
        }
        float D = __expf(sink_h - M);
        for (int s = 0; s < splits; ++s) {
          const float ms = smem->s_smem[s][h];
          const float ds = smem->s_smem[MLA_MAX_SPLITS + s][h];
          const float sc = (ms == -CUDART_INF_F) ? 0.0f : __expf(ms - M);
          smem->s_smem[s][h] = sc;
          D += ds * sc;
        }
        float inv_D;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_D) : "f"(D));
        inv_D = __fmaf_rn(inv_D, __fmaf_rn(-D, inv_D, 1.0f), inv_D);
        smem->m_row[h] = inv_D;
      }
      __syncthreads();

      // 1. Initialize O_acc[0..7][0..3] directly from this CTA's own o_stage still resident
      //    in kv_smem[0] (zero global re-reads for s == split_id!).
      #pragma unroll
      for (int iter = 0; iter < 8; ++iter) {
        const int idx4  = iter * MLA_THREADS + tid;
        const int h_loc = (iter * 2) + (tid >> 7);
        const float sc_own = smem->s_smem[split_id][h_loc];
        const float4 own_v = reinterpret_cast<const float4*>(o_stage)[idx4];
        O_acc[iter][0] = own_v.x * sc_own;
        O_acc[iter][1] = own_v.y * sc_own;
        O_acc[iter][2] = own_v.z * sc_own;
        O_acc[iter][3] = own_v.w * sc_own;
      }
      __syncthreads();

      // 2. Stage the remaining (splits - 1 <= 4) 32 KiB partials into kv_smem[0] and kv_smem[1]
      //    in pipelined bursts of up to 2 full splits per cp.async.cg.shared.global batch.
      const float* base_O = split_ws.ws_O + (slot_hg * MLA_MAX_SPLITS) * (MLA_HG_HEADS * CSA_D_QK);
      float* stage_buf0 = reinterpret_cast<float*>(&smem->kv_smem[0][0][0]);
      float* stage_buf1 = reinterpret_cast<float*>(&smem->kv_smem[1][0][0]);
      const int rem_splits = splits - 1;

      for (int b = 0; b < rem_splits; b += 2) {
        const int s0 = (b < split_id) ? b : (b + 1);
        const uint4* src0 = reinterpret_cast<const uint4*>(
            base_O + static_cast<size_t>(s0) * (MLA_HG_HEADS * CSA_D_QK));
        uint4* dst0 = reinterpret_cast<uint4*>(stage_buf0);
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
          const int idx4 = iter * MLA_THREADS + tid;
          const uint32_t dst_smem = csa_smem_u32(dst0 + idx4);
          const uint4* src_gmem   = src0 + idx4;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                       :: "r"(dst_smem), "l"(src_gmem)
                       : "memory");
        }

        const bool has_s1 = (b + 1 < rem_splits);
        int s1 = 0;
        if (has_s1) {
          s1 = ((b + 1) < split_id) ? (b + 1) : (b + 2);
          const uint4* src1 = reinterpret_cast<const uint4*>(
              base_O + static_cast<size_t>(s1) * (MLA_HG_HEADS * CSA_D_QK));
          uint4* dst1 = reinterpret_cast<uint4*>(stage_buf1);
          #pragma unroll
          for (int iter = 0; iter < 8; ++iter) {
            const int idx4 = iter * MLA_THREADS + tid;
            const uint32_t dst_smem = csa_smem_u32(dst1 + idx4);
            const uint4* src_gmem   = src1 + idx4;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(dst_smem), "l"(src_gmem)
                         : "memory");
          }
        }

        asm volatile("cp.async.commit_group;\n\t"
                     "cp.async.wait_all;\n"
                     ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
          const int idx4  = iter * MLA_THREADS + tid;
          const int h_loc = (iter * 2) + (tid >> 7);
          const float sc0 = smem->s_smem[s0][h_loc];
          const float4 v0 = reinterpret_cast<const float4*>(stage_buf0)[idx4];
          O_acc[iter][0] += v0.x * sc0;
          O_acc[iter][1] += v0.y * sc0;
          O_acc[iter][2] += v0.z * sc0;
          O_acc[iter][3] += v0.w * sc0;
        }

        if (has_s1) {
          #pragma unroll
          for (int iter = 0; iter < 8; ++iter) {
            const int idx4  = iter * MLA_THREADS + tid;
            const int h_loc = (iter * 2) + (tid >> 7);
            const float sc1 = smem->s_smem[s1][h_loc];
            const float4 v1 = reinterpret_cast<const float4*>(stage_buf1)[idx4];
            O_acc[iter][0] += v1.x * sc1;
            O_acc[iter][1] += v1.y * sc1;
            O_acc[iter][2] += v1.z * sc1;
            O_acc[iter][3] += v1.w * sc1;
          }
        }

        if (b + 2 < rem_splits) {
          __syncthreads();
        }
      }

      // 3. Pack normalized BF16 outputs directly from O_acc registers into global memory.
      #pragma unroll
      for (int iter = 0; iter < 8; ++iter) {
        const int idx4  = iter * MLA_THREADS + tid;
        const int h_loc = (iter * 2) + (tid >> 7);
        const int col0  = (idx4 & 127) * 4;
        const float inv_D = smem->m_row[h_loc];
        const uint32_t p01 = csa_bf16x2_pack(O_acc[iter][0] * inv_D, O_acc[iter][1] * inv_D);
        const uint32_t p23 = csa_bf16x2_pack(O_acc[iter][2] * inv_D, O_acc[iter][3] * inv_D);
        *reinterpret_cast<uint2*>(out_hg + h_loc * CSA_D_QK + col0) = make_uint2(p01, p23);
      }

      if (group_done_counter != nullptr) {
        __syncthreads();
        csa_membar_gl();
        if (tid == 0) {
          atomicAdd(group_done_counter, 1u);
        }
      }
    }
  }
}

// Standalone kernel wrapper for Native, Native-DualStream, Oracle-Consumer, and Multilaunch Andante.
// Grid: dim3(num_rows * 4 * splits, 1, 1), Block: dim3(256, 1, 1), Dynamic SMEM: kCsaConsumerSmemBytes.
__global__ __launch_bounds__(MLA_THREADS) void csa_consumer_mla_kernel(
    int row_start,
    int num_rows,
    int splits,
    int local_first,
    const uint16_t* aq,
    const uint16_t* ak,
    const int32_t*  token_map,
    const int32_t*  local_map,
    const uint32_t* n_visible,
    const uint32_t* local_cnt,
    const float*    sink,
    uint16_t*       out,
    int N_c,
    int kv_rows,
    int kv_stride_rows,
    float sm_scale,
    int             poll_completion,
    int             per_row_ready,
    uint32_t        base_gen,
    int             gen_stride_per_row,
    const uint64_t* completion_base,
    const uint32_t* ids_base,
    int             ids_stride_elems,
    uint32_t*       ids_archive_base,
    int             issue_mmio_release,
    int             rows_per_domain,
    uint32_t        fixed_tag,
    int             use_slot_parity_tag,
    int             allow_mmio,
    CsaSplitWorkspace split_ws,
    int             ws_row_offset) {
  extern __shared__ char raw_smem[];
  CsaConsumerSmem* smem = reinterpret_cast<CsaConsumerSmem*>(raw_smem);

  // Interleave rows across blockIdx.x when per-row readiness matters so earliest ready rows start first:
  // cta_id = (hg_split) * num_rows + r_in_batch
  const int r_in_batch = blockIdx.x % num_rows;
  const int hg_split   = blockIdx.x / num_rows;
  const int hg         = hg_split % MLA_HEAD_GROUPS;
  const int split_id   = hg_split / MLA_HEAD_GROUPS;
  const int row        = row_start + r_in_batch;

  const uint32_t expected_gen = base_gen + static_cast<uint32_t>(r_in_batch * gen_stride_per_row);
  const uint64_t* comp_ptr    = completion_base ? (completion_base + r_in_batch) : nullptr;
  const uint32_t* ids_ptr     = ids_base + static_cast<size_t>(r_in_batch) * ids_stride_elems;
  uint32_t* archive_ptr       = ids_archive_base ? (ids_archive_base + static_cast<size_t>(row) * CSA_TOPK) : nullptr;

  // Compute (domain, pair, tag) for optional MMIO release in multilaunch Andante mode
  uint32_t rel_domain = 0u, rel_pair = 0u, rel_tag = fixed_tag;
  if (issue_mmio_release != 0) {
    uint32_t slot = 0u;
    if (rows_per_domain == 1) {
      slot = static_cast<uint32_t>(4 * r_in_batch);
    } else if (rows_per_domain == 2) {
      slot = static_cast<uint32_t>(4 * (r_in_batch / 2) + 2 * (r_in_batch % 2));
    } else {
      slot = static_cast<uint32_t>(4 * (r_in_batch / 4) + (r_in_batch % 4));
    }
    rel_domain = slot / 4u;
    rel_pair   = (slot % 4u) / 2u;
    if (use_slot_parity_tag != 0) {
      rel_tag = slot & 1u;
    }
  }

  const bool reader_releases =
      (issue_mmio_release != 0) && csa_split_releases_ring(splits, split_id, local_first);

  csa_mla_consume_one(
      smem, row, hg, split_id, splits, local_first,
      aq, ak, token_map, local_map, n_visible, local_cnt, sink, out,
      N_c, kv_rows, kv_stride_rows, sm_scale,
      poll_completion != 0, per_row_ready != 0, r_in_batch, num_rows, base_gen, completion_base,
      expected_gen, comp_ptr, ids_ptr, archive_ptr,
      reader_releases, rel_domain, rel_pair, rel_tag, allow_mmio != 0, nullptr,
      split_ws, ws_row_offset + r_in_batch, nullptr);
}

inline cudaError_t csa_configure_consumer_smem() {
  return cudaFuncSetAttribute(
      csa_consumer_mla_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kCsaConsumerSmemBytes));
}

}  // namespace csa

#endif  // CSA_PIPELINE_CONSUMER_MLA_CUH_
