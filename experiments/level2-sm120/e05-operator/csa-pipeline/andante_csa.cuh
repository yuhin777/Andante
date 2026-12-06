// Andante B ABI v2 GPU-side producer, shard-merge, ring queueing, and
// co-resident persistent-serial / persistent-pipeline schedules.
#ifndef CSA_PIPELINE_ANDANTE_CSA_CUH_
#define CSA_PIPELINE_ANDANTE_CSA_CUH_

#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#include "consumer_mla.cuh"
#include "csa_abi.h"

namespace csa {

constexpr int ANDANTE_NUM_DOMAINS = 42;   // 42 full 4-SM domains (slots 0..167 on 170-SM RTX 5090)
constexpr int ANDANTE_MAX_G       = 32;
constexpr int ANDANTE_MAX_SHARDS  = 16;

enum CsaAndanteSchedule {
  CSA_SCHED_MULTILAUNCH_SERIAL   = 0,
  CSA_SCHED_MULTILAUNCH_PIPELINE = 1,
  CSA_SCHED_PERSISTENT_SERIAL    = 2,
  CSA_SCHED_PERSISTENT_PIPELINE  = 3
};

struct CsaGroupTiming {
  uint64_t prod_start_clk;
  uint64_t prod_done_clk;
  uint64_t cons_done_clk;
  uint64_t prod_cycles;
  uint64_t cons_cycles;
};

struct CsaAndanteWorkspace {
  andante_b_command_v2* d_row_descs;     // [2, ANDANTE_MAX_G]
  andante_b_command_v2* d_shard_descs;   // [2, ANDANTE_MAX_G, ANDANTE_MAX_SHARDS]
  uint32_t*             d_ring_ids;      // [2, ANDANTE_MAX_G, CSA_TOPK]
  uint64_t*             d_ring_comp;     // [2, ANDANTE_MAX_G]
  andante_b_tuple*      d_shard_tuples;  // [2, ANDANTE_MAX_G, ANDANTE_MAX_SHARDS * CSA_TOPK]
  uint64_t*             d_shard_comp;    // [2, ANDANTE_MAX_G, ANDANTE_MAX_SHARDS]
  uint32_t*             d_group_done;    // [max_groups]
  uint32_t*             d_ring_released; // [max_groups]
  CsaGroupTiming*       d_group_timings; // [max_groups]
};

// Note: csa_andante_readers_per_row(splits, local_first) and csa_split_releases_ring(...)
// are defined in consumer_mla.cuh so Producer and Consumer share one single source of truth.

// Compute logical SM slot for row r_in_group given rows_per_domain R in {1, 2, 4}:
//   R=1 -> slot = 4*d + 0 (pair 0)
//   R=2 -> slots 4*d + 0 (pair 0) and 4*d + 2 (pair 1): dedicated Rank slices + shared Key banks!
//   R=4 -> slots 4*d + 0..3
__host__ __device__ __forceinline__ uint32_t csa_andante_slot(
    int r_in_group,
    int rows_per_domain,
    int domain_offset = 0) {
  int dom = 0;
  int sub = 0;
  if (rows_per_domain == 1) {
    dom = r_in_group;
    sub = 0;
  } else if (rows_per_domain == 2) {
    dom = r_in_group / 2;
    sub = 2 * (r_in_group % 2);
  } else {
    dom = r_in_group / 4;
    sub = r_in_group % 4;
  }
  const int phys_dom = (domain_offset + dom) % ANDANTE_NUM_DOMAINS;
  return static_cast<uint32_t>(4 * phys_dom + sub);
}

__host__ __device__ __forceinline__ uint32_t csa_andante_hw_tag(
    int group_id,
    uint32_t slot,
    int rows_per_domain) {
  if (rows_per_domain == 4) {
    return slot & 1u;
  }
  return static_cast<uint32_t>(group_id & 1);
}

// Configure trace MMIO window at start of timed Andante execution (guarded by allow_mmio).
__device__ __forceinline__ void csa_trace_configure_mmio(
    const uint16_t* d_out,
    int Q,
    int G,
    bool allow_mmio) {
  if (!allow_mmio) return;
  const uint64_t out_begin   = reinterpret_cast<uint64_t>(d_out);
  const uint64_t row_bytes   = static_cast<uint64_t>(CSA_H_Q) * CSA_D_QK * sizeof(uint16_t);
  const uint64_t out_end     = out_begin + static_cast<uint64_t>(Q) * row_bytes;
  const uint64_t group_bytes = static_cast<uint64_t>(G) * row_bytes;
  csa_st_cg_u64(reinterpret_cast<uint64_t*>(ANDANTE_B_TRACE_OUT_BEGIN), out_begin);
  csa_st_cg_u64(reinterpret_cast<uint64_t*>(ANDANTE_B_TRACE_OUT_END), out_end);
  csa_st_cg_u64(reinterpret_cast<uint64_t*>(ANDANTE_B_TRACE_GROUP_BYTES), group_bytes);
  csa_st_cg_u64(reinterpret_cast<uint64_t*>(ANDANTE_B_TRACE_ROW_BYTES), row_bytes);
}

// Device helper executed by Producer CTA (256 threads) to construct descriptors,
// optionally execute S-way shard scoring + merge, and push Group g into hardware rings.
__device__ __forceinline__ void csa_producer_submit_group(
    int g,
    int row_start,
    int g_rows,
    int G,
    int rows_per_domain,
    int shards,
    int splits,
    int local_first,
    int N_c,
    int key_stride_rows,
    const uint8_t*        d_q_idx,
    const uint8_t*        d_k_idx,
    const float*          d_weights,
    const uint32_t*       d_n_visible,
    CsaAndanteWorkspace&  aws,
    bool                  allow_mmio) {
  const int tid     = threadIdx.x;
  const int buf_idx = g & 1;

  andante_b_command_v2* row_descs = aws.d_row_descs + buf_idx * ANDANTE_MAX_G;
  uint32_t* ring_ids_buf          = aws.d_ring_ids + static_cast<size_t>(buf_idx) * ANDANTE_MAX_G * CSA_TOPK;
  uint64_t* ring_comp_buf         = aws.d_ring_comp + buf_idx * ANDANTE_MAX_G;

  const uint32_t group_base_gen = static_cast<uint32_t>(g * 64 + 1);
  const uint32_t readers_per_row = csa_andante_readers_per_row(splits, local_first);

  if (shards <= 1) {
    if (tid < g_rows) {
      const int r_in_g   = tid;
      const int row      = row_start + r_in_g;
      const uint32_t nv  = d_n_visible[row];
      const uint32_t slot   = csa_andante_slot(r_in_g, rows_per_domain, 0);
      const uint32_t hw_tag = csa_andante_hw_tag(g, slot, rows_per_domain);

      const uint8_t* q_ptr = d_q_idx + static_cast<size_t>(row) * CSA_H_IDX * CSA_REC_B;
      const uint8_t* k_ptr = d_k_idx + (key_stride_rows > 0
                                            ? static_cast<size_t>(row) * static_cast<size_t>(key_stride_rows) * CSA_REC_B
                                            : 0ull);
      const float*   w_ptr = d_weights + static_cast<size_t>(row) * CSA_H_IDX;

      andante_b_command_v2 cmd{};
      cmd.version          = ANDANTE_B_ABI_V2;
      cmd.family           = ANDANTE_B_CSA;
      cmd.candidates       = nv;
      cmd.heads            = CSA_H_IDX;
      cmd.k                = CSA_TOPK;
      cmd.group            = 1u;
      cmd.forced_id        = -1;
      cmd.generation       = group_base_gen + static_cast<uint32_t>(r_in_g);
      cmd.q                = reinterpret_cast<uint64_t>(q_ptr);
      cmd.keys             = reinterpret_cast<uint64_t>(k_ptr);
      cmd.weights          = reinterpret_cast<uint64_t>(w_ptr);
      cmd.ids              = reinterpret_cast<uint64_t>(ring_ids_buf + static_cast<size_t>(r_in_g) * CSA_TOPK);
      cmd.completion       = reinterpret_cast<uint64_t>(ring_comp_buf + r_in_g);
      cmd.scores           = 0ull;
      cmd.mode             = ANDANTE_B_MODE_SCORE_SELECT;
      cmd.base_id          = 0u;
      cmd.expected_readers = readers_per_row;
      cmd.slot_tag         = ANDANTE_B_SLOT_TAG(g, r_in_g, hw_tag);

      csa_write_cmd_v2_cg(&row_descs[r_in_g], cmd);
    }
    __syncthreads();
    csa_membar_gl();

    if (tid < g_rows) {
      const uint32_t slot = csa_andante_slot(tid, rows_per_domain, 0);
      csa_mmio_ring_push(slot, reinterpret_cast<uint64_t>(&row_descs[tid]), allow_mmio);
    }
    __syncthreads();
  } else {
    // Multi-shard long-history mode:
    // Hardware MODE_SCORE_SHARD pads underfilled shards to K=512 with {-inf, UINT32_MAX} sentinels.
    andante_b_tuple* shard_tuples_buf =
        aws.d_shard_tuples + static_cast<size_t>(buf_idx) * ANDANTE_MAX_G * ANDANTE_MAX_SHARDS * CSA_TOPK;
    uint64_t* shard_comp_buf =
        aws.d_shard_comp + static_cast<size_t>(buf_idx) * ANDANTE_MAX_G * ANDANTE_MAX_SHARDS;
    andante_b_command_v2* shard_descs_buf =
        aws.d_shard_descs + static_cast<size_t>(buf_idx) * ANDANTE_MAX_G * ANDANTE_MAX_SHARDS;

    // 1. Construct and submit g_rows * shards MODE_SCORE_SHARD commands across distinct domains.
    const int doms_per_shard = (G + rows_per_domain - 1) / rows_per_domain;
    const int chunk_n        = (N_c + shards - 1) / shards;
    const int total_shards   = g_rows * shards;
    const uint32_t shard_base_gen = static_cast<uint32_t>(0x10000u + g * 1024 + 1);

    for (int idx = tid; idx < total_shards; idx += MLA_THREADS) {
      const int r_in_g = idx / shards;
      const int s      = idx % shards;
      const int row    = row_start + r_in_g;
      const uint32_t nv = d_n_visible[row];

      const uint32_t s_lo = static_cast<uint32_t>(s * chunk_n);
      uint32_t s_hi       = static_cast<uint32_t>((s + 1) * chunk_n);
      if (s_hi > nv) s_hi = nv;
      const uint32_t s_len = (nv > s_lo) ? (s_hi - s_lo) : 0u;

      const uint32_t slot = csa_andante_slot(r_in_g, rows_per_domain, s * doms_per_shard);
      const uint32_t shard_hw_tag = csa_andante_hw_tag(g, slot, rows_per_domain);
      const uint8_t* q_ptr = d_q_idx + static_cast<size_t>(row) * CSA_H_IDX * CSA_REC_B;
      const uint8_t* k_row = d_k_idx + (key_stride_rows > 0
                                            ? static_cast<size_t>(row) * static_cast<size_t>(key_stride_rows) * CSA_REC_B
                                            : 0ull);
      const uint8_t* k_ptr = k_row + static_cast<size_t>(s_lo) * CSA_REC_B;
      const float*   w_ptr = d_weights + static_cast<size_t>(row) * CSA_H_IDX;

      andante_b_tuple* dst_tuples =
          shard_tuples_buf + (static_cast<size_t>(r_in_g) * ANDANTE_MAX_SHARDS + s) * CSA_TOPK;
      uint64_t* dst_scomp =
          shard_comp_buf + static_cast<size_t>(r_in_g) * ANDANTE_MAX_SHARDS + s;

      andante_b_command_v2 scmd{};
      scmd.version          = ANDANTE_B_ABI_V2;
      scmd.family           = ANDANTE_B_CSA;
      scmd.candidates       = s_len;
      scmd.heads            = CSA_H_IDX;
      scmd.k                = CSA_TOPK;
      scmd.group            = 1u;
      scmd.forced_id        = -1;
      scmd.generation       = shard_base_gen + static_cast<uint32_t>(idx);
      scmd.q                = reinterpret_cast<uint64_t>(q_ptr);
      scmd.keys             = reinterpret_cast<uint64_t>(k_ptr);
      scmd.weights          = reinterpret_cast<uint64_t>(w_ptr);
      scmd.ids              = reinterpret_cast<uint64_t>(dst_tuples);
      scmd.completion       = reinterpret_cast<uint64_t>(dst_scomp);
      scmd.scores           = 0ull;
      scmd.mode             = ANDANTE_B_MODE_SCORE_SHARD;
      scmd.base_id          = s_lo;
      scmd.expected_readers = 0u;
      scmd.slot_tag         = ANDANTE_B_SLOT_TAG(g, r_in_g, shard_hw_tag);

      csa_write_cmd_v2_cg(&shard_descs_buf[r_in_g * ANDANTE_MAX_SHARDS + s], scmd);
    }
    __syncthreads();
    csa_membar_gl();

    // Issue ring doorbells per slot in deterministic order
    if (tid == 0) {
      for (int s = 0; s < shards; ++s) {
        for (int r_in_g = 0; r_in_g < g_rows; ++r_in_g) {
          const uint32_t slot = csa_andante_slot(r_in_g, rows_per_domain, s * doms_per_shard);
          const uint64_t daddr = reinterpret_cast<uint64_t>(&shard_descs_buf[r_in_g * ANDANTE_MAX_SHARDS + s]);
          csa_mmio_ring_push(slot, daddr, allow_mmio);
        }
      }
    }
    __syncthreads();

    // 2. Each row's thread r_in_g polls its S shard completions and immediately enqueues MODE_SELECT_MERGE!
    if (tid < g_rows && allow_mmio) {
      const int r_in_g = tid;
      for (int s = 0; s < shards; ++s) {
        const uint32_t want_gen = shard_base_gen + static_cast<uint32_t>(r_in_g * shards + s);
        const uint64_t* scomp_ptr = shard_comp_buf + static_cast<size_t>(r_in_g) * ANDANTE_MAX_SHARDS + s;
        uint64_t val = 0ull;
        do {
          val = csa_ld_cg_u64(scomp_ptr);
        } while (static_cast<uint32_t>(val >> 32) != want_gen);
      }

      const uint32_t slot   = csa_andante_slot(r_in_g, rows_per_domain, 0);
      const uint32_t hw_tag = csa_andante_hw_tag(g, slot, rows_per_domain);
      andante_b_tuple* row_tuples =
          shard_tuples_buf + static_cast<size_t>(r_in_g) * ANDANTE_MAX_SHARDS * CSA_TOPK;
      uint64_t* row_scomp =
          shard_comp_buf + static_cast<size_t>(r_in_g) * ANDANTE_MAX_SHARDS;

      andante_b_command_v2 mcmd{};
      mcmd.version          = ANDANTE_B_ABI_V2;
      mcmd.family           = ANDANTE_B_CSA;
      mcmd.candidates       = static_cast<uint32_t>(shards);
      mcmd.heads            = CSA_H_IDX;
      mcmd.k                = CSA_TOPK;
      mcmd.group            = CSA_TOPK;
      mcmd.forced_id        = -1;
      mcmd.generation       = group_base_gen + static_cast<uint32_t>(r_in_g);
      mcmd.q                = 0ull;
      mcmd.keys             = reinterpret_cast<uint64_t>(row_tuples);
      mcmd.weights          = reinterpret_cast<uint64_t>(row_scomp);
      mcmd.ids              = reinterpret_cast<uint64_t>(ring_ids_buf + static_cast<size_t>(r_in_g) * CSA_TOPK);
      mcmd.completion       = reinterpret_cast<uint64_t>(ring_comp_buf + r_in_g);
      mcmd.scores           = 0ull;
      mcmd.mode             = ANDANTE_B_MODE_SELECT_MERGE;
      mcmd.base_id          = 0u;
      mcmd.expected_readers = readers_per_row;
      mcmd.slot_tag         = ANDANTE_B_SLOT_TAG(g, r_in_g, hw_tag);

      csa_write_cmd_v2_cg(&row_descs[r_in_g], mcmd);
      csa_membar_gl();
      csa_mmio_ring_push(slot, reinterpret_cast<uint64_t>(&row_descs[r_in_g]), allow_mmio);
    }
    __syncthreads();
  }
}

// Standalone Producer kernel for multilaunch-serial and multilaunch-pipeline modes.
__global__ __launch_bounds__(MLA_THREADS) void csa_andante_producer_group_kernel(
    int g,
    int row_start,
    int g_rows,
    int G,
    int Q,
    int rows_per_domain,
    int shards,
    int splits,
    int local_first,
    int N_c,
    int key_stride_rows,
    const uint8_t*      d_q_idx,
    const uint8_t*      d_k_idx,
    const float*        d_weights,
    const uint32_t*     d_n_visible,
    const uint16_t*     d_out,
    CsaAndanteWorkspace aws,
    int                 wait_group_completions,
    int                 configure_trace,
    int                 allow_mmio) {
  if (configure_trace != 0 && threadIdx.x == 0) {
    csa_trace_configure_mmio(d_out, Q, G, allow_mmio != 0);
  }
  __syncthreads();

  csa_producer_submit_group(
      g, row_start, g_rows, G, rows_per_domain, shards, splits, local_first,
      N_c, key_stride_rows, d_q_idx, d_k_idx, d_weights, d_n_visible, aws, allow_mmio != 0);

  if (wait_group_completions != 0 && allow_mmio != 0 && threadIdx.x < g_rows) {
    const int buf_idx         = g & 1;
    const uint64_t* comp_base = aws.d_ring_comp + buf_idx * ANDANTE_MAX_G;
    const uint32_t want       = static_cast<uint32_t>(g * 64 + 1 + threadIdx.x);
    uint64_t val = 0ull;
    do {
      val = csa_ld_cg_u64(comp_base + threadIdx.x);
    } while (static_cast<uint32_t>(val >> 32) != want);
  }
}

// Single-launch co-resident Persistent Serial & Persistent Pipeline kernel:
//   - blockIdx.x == 0: Producer CTA
//   - blockIdx.x in 1 .. G * 4 * splits: Consumer CTAs
__global__ __launch_bounds__(MLA_THREADS) void csa_andante_persistent_kernel(
    int Q,
    int G,
    int rows_per_domain,
    int shards,
    int splits,
    int per_row_ready,
    int local_first,
    int is_pipeline,
    int N_c,
    int kv_rows,
    int key_stride_rows,
    int kv_stride_rows,
    float sm_scale,
    const uint8_t*      d_q_idx,
    const uint8_t*      d_k_idx,
    const float*        d_weights,
    const uint32_t*     d_n_visible,
    const uint32_t*     d_local_cnt,
    const uint16_t*     d_aq,
    const uint16_t*     d_ak,
    const int32_t*      d_token_map,
    const int32_t*      d_local_map,
    const float*        d_sink,
    uint32_t*           d_ids_archive,
    uint16_t*           d_out,
    CsaAndanteWorkspace aws,
    CsaSplitWorkspace   split_ws,
    int                 allow_mmio) {
  const int num_groups = (Q + G - 1) / G;
  const uint32_t readers_per_row = csa_andante_readers_per_row(splits, local_first);

  if (blockIdx.x == 0) {
    // ================= PRODUCER CTA =================
    if (threadIdx.x == 0) {
      csa_trace_configure_mmio(d_out, Q, G, allow_mmio != 0);
    }
    __syncthreads();

    if (is_pipeline == 0) {
      // Persistent-Serial: submit Group g -> wait for all completions (record P_g)
      // -> wait for Consumer group_done[g] (record C_g) -> submit Group g+1!
      for (int g = 0; g < num_groups; ++g) {
        const int row_start = g * G;
        const int g_rows    = ((Q - row_start) < G) ? (Q - row_start) : G;

        uint64_t t0 = 0ull, t1 = 0ull, t2 = 0ull;
        if (threadIdx.x == 0) t0 = clock64();
        __syncthreads();

        csa_producer_submit_group(
            g, row_start, g_rows, G, rows_per_domain, shards, splits, local_first,
            N_c, key_stride_rows, d_q_idx, d_k_idx, d_weights, d_n_visible, aws, allow_mmio != 0);

        if (allow_mmio != 0 && threadIdx.x < g_rows) {
          const int buf_idx         = g & 1;
          const uint64_t* comp_base = aws.d_ring_comp + buf_idx * ANDANTE_MAX_G;
          const uint32_t want       = static_cast<uint32_t>(g * 64 + 1 + threadIdx.x);
          uint64_t val = 0ull;
          do {
            val = csa_ld_cg_u64(comp_base + threadIdx.x);
          } while (static_cast<uint32_t>(val >> 32) != want);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
          t1 = clock64();
          const uint32_t want_done = static_cast<uint32_t>(MLA_HEAD_GROUPS * g_rows);
          while (csa_ld_cg_u32(&aws.d_group_done[g]) != want_done) {}
          t2 = clock64();
          if (allow_mmio != 0) {
            csa_st_cg_u32(reinterpret_cast<uint32_t*>(ANDANTE_B_TRACE_GROUP_DONE(g)), 1u);
          }
          if (aws.d_group_timings != nullptr) {
            aws.d_group_timings[g].prod_start_clk = t0;
            aws.d_group_timings[g].prod_done_clk  = t1;
            aws.d_group_timings[g].cons_done_clk  = t2;
            aws.d_group_timings[g].prod_cycles    = t1 - t0;
            aws.d_group_timings[g].cons_cycles    = t2 - t1;
          }
        }
        __syncthreads();
      }
    } else {
      // Persistent-Pipeline: immediately enqueue Group 0 (buf 0) & Group 1 (buf 1);
      // for g >= 2, wait until Group g-2's consumers have released ring buffer (g & 1)
      // before overwriting Group g-2's descriptors / ring buffer!
      for (int g = 0; g < num_groups; ++g) {
        if (g >= 2) {
          if (threadIdx.x == 0) {
            const int prev_g    = g - 2;
            const int prev_rows = ((Q - prev_g * G) < G) ? (Q - prev_g * G) : G;
            const uint32_t want_rel = readers_per_row * static_cast<uint32_t>(prev_rows);
            while (csa_ld_cg_u32(&aws.d_ring_released[prev_g]) != want_rel) {}
          }
          __syncthreads();
        }

        const int row_start = g * G;
        const int g_rows    = ((Q - row_start) < G) ? (Q - row_start) : G;
        csa_producer_submit_group(
            g, row_start, g_rows, G, rows_per_domain, shards, splits, local_first,
            N_c, key_stride_rows, d_q_idx, d_k_idx, d_weights, d_n_visible, aws, allow_mmio != 0);
      }
    }
    return;
  }

  // ================= CONSUMER CTAS =================
  extern __shared__ char raw_smem[];
  CsaConsumerSmem* smem = reinterpret_cast<CsaConsumerSmem*>(raw_smem);

  const int cons_id   = blockIdx.x - 1;
  const int r_in_g    = cons_id % G;
  const int hg_split  = cons_id / G;
  const int hg        = hg_split % MLA_HEAD_GROUPS;
  const int split_id  = hg_split / MLA_HEAD_GROUPS;

  const uint32_t slot       = csa_andante_slot(r_in_g, rows_per_domain, 0);
  const uint32_t rel_domain = slot / 4u;
  const uint32_t rel_pair   = (slot % 4u) / 2u;
  const bool reader_releases = csa_split_releases_ring(splits, split_id, local_first);

  for (int g = 0; g < num_groups; ++g) {
    const int row_start = g * G;
    const int g_rows    = ((Q - row_start) < G) ? (Q - row_start) : G;
    if (r_in_g >= g_rows) break;

    const int row         = row_start + r_in_g;
    const int buf_idx     = g & 1;
    const uint32_t hw_tag = csa_andante_hw_tag(g, slot, rows_per_domain);

    const uint32_t group_base_gen = static_cast<uint32_t>(g * 64 + 1);
    const uint32_t expected_gen   = group_base_gen + static_cast<uint32_t>(r_in_g);
    const uint64_t* group_comp    = aws.d_ring_comp + buf_idx * ANDANTE_MAX_G;
    const uint64_t* comp_ptr      = group_comp + r_in_g;
    const uint32_t* ids_ptr       = aws.d_ring_ids + (static_cast<size_t>(buf_idx) * ANDANTE_MAX_G + r_in_g) * CSA_TOPK;
    uint32_t* archive_ptr         = d_ids_archive ? (d_ids_archive + static_cast<size_t>(row) * CSA_TOPK) : nullptr;

    const bool eff_per_row_ready = (is_pipeline != 0) && (per_row_ready != 0);
    uint32_t* group_done_ptr     = (is_pipeline == 0) ? (&aws.d_group_done[g]) : nullptr;
    uint32_t* ring_rel_ptr       = (is_pipeline != 0) ? (&aws.d_ring_released[g]) : nullptr;

    // In persistent-serial, enforce a strict group-wide producer-to-consumer barrier
    // before ANY consumer CTA (including local-only Split 0 when splits > 1) starts Group g.
    if (is_pipeline == 0 && allow_mmio != 0) {
      if (threadIdx.x == 0) {
        for (int gr = 0; gr < g_rows; ++gr) {
          const uint32_t want = group_base_gen + static_cast<uint32_t>(gr);
          uint64_t gc = 0ull;
          do {
            gc = csa_ld_cg_u64(group_comp + gr);
          } while (static_cast<uint32_t>(gc >> 32) != want);
        }
      }
      __syncthreads();
    }

    csa_mla_consume_one(
        smem, row, hg, split_id, splits, local_first,
        d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
        N_c, kv_rows, kv_stride_rows, sm_scale,
        true, eff_per_row_ready, r_in_g, g_rows, group_base_gen, group_comp,
        expected_gen, comp_ptr, ids_ptr, archive_ptr,
        reader_releases, rel_domain, rel_pair, hw_tag, allow_mmio != 0, ring_rel_ptr,
        split_ws, row, group_done_ptr);

    __syncthreads();
  }
}

inline cudaError_t csa_configure_andante_smem() {
  return cudaFuncSetAttribute(
      csa_andante_persistent_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kCsaConsumerSmemBytes));
}

}  // namespace csa

#endif  // CSA_PIPELINE_ANDANTE_CSA_CUH_
