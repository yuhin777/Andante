// Self-contained ABI mirror matching model/andante-b/mailbox.h byte-for-byte,
// plus SM120 / FlashGPU-Sim PTX memory ordering and conversion primitives.
#ifndef CSA_PIPELINE_CSA_ABI_H_
#define CSA_PIPELINE_CSA_ABI_H_

#include <stdint.h>

#define ANDANTE_B_MAILBOX_BASE  UINT64_C(0x60000000)
#define ANDANTE_B_RING_BASE     UINT64_C(0x60008000)
#define ANDANTE_B_RELEASE_BASE  UINT64_C(0x60010000)
#define ANDANTE_B_TRACE_BASE    UINT64_C(0x60020000)
#define ANDANTE_B_MMIO_END      UINT64_C(0x60100000)
#define ANDANTE_B_RING_ADDR(slot) (ANDANTE_B_RING_BASE + UINT64_C(8) * (uint64_t)(slot))
#define ANDANTE_B_RELEASE_ADDR(domain, pair, tag) \
  (ANDANTE_B_RELEASE_BASE + UINT64_C(64) * (uint64_t)(domain) + UINT64_C(16) * (uint64_t)(pair) + UINT64_C(4) * (uint64_t)(tag))

// Trace MMIO registers and markers under ANDANTE_B_TRACE_BASE.
#define ANDANTE_B_TRACE_OUT_BEGIN    (ANDANTE_B_TRACE_BASE + UINT64_C(0x00))
#define ANDANTE_B_TRACE_OUT_END      (ANDANTE_B_TRACE_BASE + UINT64_C(0x08))
#define ANDANTE_B_TRACE_GROUP_BYTES  (ANDANTE_B_TRACE_BASE + UINT64_C(0x10))
#define ANDANTE_B_TRACE_ROW_BYTES    (ANDANTE_B_TRACE_BASE + UINT64_C(0x18))
// Output row r belongs to the published descriptor with generation r + 1.
#define ANDANTE_B_TRACE_BY_GENERATION UINT64_MAX
#define ANDANTE_B_TRACE_GROUP_DONE(group_id) \
  (ANDANTE_B_TRACE_BASE + UINT64_C(0x1000) + UINT64_C(4) * (uint64_t)(group_id))
#define ANDANTE_B_TRACE_ROW_DONE(group_id, row_in_group) \
  (ANDANTE_B_TRACE_BASE + UINT64_C(0x8000) + UINT64_C(64) * (uint64_t)(group_id) + UINT64_C(4) * (uint64_t)(row_in_group))

#define ANDANTE_B_SLOT_TAG(group_id, row_in_group, tag) \
  ((((uint32_t)(group_id) & 0xFFFFu) << 16) | (((uint32_t)(row_in_group) & 0xFFu) << 8) | ((uint32_t)(tag) & 0xFFu))

#define ANDANTE_B_ABI_VERSION 1u
#define ANDANTE_B_ABI_V2      2u

enum andante_b_family {
  ANDANTE_B_M3  = 0,
  ANDANTE_B_QSA = 1,
  ANDANTE_B_CSA = 2,
  ANDANTE_B_DSA = 3
};

enum andante_b_mode {
  ANDANTE_B_MODE_SCORE_SELECT = 0,
  ANDANTE_B_MODE_SCORE_SHARD  = 1,
  ANDANTE_B_MODE_SELECT_MERGE = 2
};

struct andante_b_tuple {
  float score;
  uint32_t id;
};

struct andante_b_command {
  uint32_t version, family, candidates, heads;
  uint32_t k, group, forced_id, generation;
  uint64_t q, keys, weights, ids, completion, scores;
};

struct andante_b_command_v2 {
  uint32_t version, family, candidates, heads;
  uint32_t k, group;
  int32_t  forced_id;
  uint32_t generation;
  uint64_t q, keys, weights, ids, completion, scores;
  uint32_t mode, base_id, expected_readers, slot_tag;
};

static_assert(sizeof(andante_b_command) == 80, "80B v1 command");
static_assert(sizeof(andante_b_command_v2) == 96, "96B v2 command");
static_assert(sizeof(andante_b_tuple) == 8, "8B shard tuple");

// Constants for DeepSeek-V4-Flash CSA geometry.
constexpr int CSA_H_IDX  = 64;
constexpr int CSA_D_IDX  = 128;
constexpr int CSA_REC_B  = 68;
constexpr int CSA_TOPK   = 512;
constexpr int CSA_H_Q    = 64;
constexpr int CSA_D_QK   = 512;
constexpr int CSA_WINDOW = 128;
constexpr uint32_t CSA_PAD_ID = 0xffffffffu;

#ifdef __CUDACC__

// FlashGPU-Sim treats fence.acq_rel.gpu as a timing no-op; always emit membar.gl.
__device__ __forceinline__ void csa_membar_gl() {
  asm volatile("membar.gl;" ::: "memory");
}

// L1D-bypassing global loads/stores required for completion polling, dynamic ring
// buffer reuse, split-KV workspace handoff, descriptor publication, and MMIO.
__device__ __forceinline__ uint32_t csa_ld_cg_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t csa_ld_cg_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float csa_ld_cg_f32(const float* ptr) {
  return __uint_as_float(csa_ld_cg_u32(reinterpret_cast<const uint32_t*>(ptr)));
}

__device__ __forceinline__ uint4 csa_ld_cg_u128(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void csa_st_cg_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void csa_st_cg_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ void csa_st_cg_f32(float* ptr, float v) {
  csa_st_cg_u32(reinterpret_cast<uint32_t*>(ptr), __float_as_uint(v));
}

__device__ __forceinline__ void csa_st_cg_u128(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

namespace csa {
// Write a 96-byte v2 command descriptor using L1D-bypassing 64-bit / 32-bit stores.
__device__ __forceinline__ void csa_write_cmd_v2_cg(
    andante_b_command_v2* dst,
    const andante_b_command_v2& cmd) {
  const uint64_t* src64 = reinterpret_cast<const uint64_t*>(&cmd);
  uint64_t*       dst64 = reinterpret_cast<uint64_t*>(dst);
  #pragma unroll
  for (int i = 0; i < 12; ++i) {
    csa_st_cg_u64(dst64 + i, src64[i]);
  }
}

}  // namespace csa

// Guarded MMIO helpers: allow_mmio MUST be false on real GPU hardware (--real-gpu).
__device__ __forceinline__ void csa_mmio_ring_push(uint32_t slot, uint64_t desc_addr, bool allow_mmio) {
  if (allow_mmio) {
    uint64_t addr = ANDANTE_B_RING_ADDR(slot);
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(addr), "l"(desc_addr) : "memory");
  }
}

__device__ __forceinline__ void csa_mmio_mailbox_submit(uint32_t slot, uint64_t desc_addr, bool allow_mmio) {
  if (allow_mmio) {
    uint64_t addr = ANDANTE_B_MAILBOX_BASE + UINT64_C(8) * uint64_t(slot);
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(addr), "l"(desc_addr) : "memory");
  }
}

__device__ __forceinline__ void csa_mmio_release(
    uint32_t domain,
    uint32_t pair,
    uint32_t tag,
    uint32_t generation,
    bool allow_mmio) {
  if (allow_mmio) {
    uint64_t addr = ANDANTE_B_RELEASE_ADDR(domain, pair, tag);
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(addr), "r"(generation) : "memory");
  }
}

// Hardware RNE FP32 -> BF16 scalar and packed pair conversions.
__device__ __forceinline__ uint16_t csa_bf16_round(float v) {
  uint16_t out;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
  return out;
}

// Packs lo into bits [15:0] (even element) and hi into bits [31:16] (odd element).
__device__ __forceinline__ uint32_t csa_bf16x2_pack(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
  return out;
}

__device__ __forceinline__ uint32_t csa_smem_u32(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

#endif  // __CUDACC__

#endif  // CSA_PIPELINE_CSA_ABI_H_
