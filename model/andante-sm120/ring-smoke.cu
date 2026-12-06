// Smoke test for cycle-accurate MMIO ring doorbells, reader-counted output slot
// locks with alternate-tag concurrency, sharded score+merge exactness, underfill
// (candidates == 0 and candidates = 17 < k), and concurrent BF16 MMA tracing.
#include "mailbox.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

template <typename T>
static T *device_copy(const std::vector<T> &host) {
  T *device = nullptr;
  check(cudaMalloc(&device, host.size() * sizeof(T)));
  check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

__device__ __forceinline__ void mmio_ring_push(unsigned slot, const andante_b_command_v2 *desc) {
  __threadfence();
  const uint64_t addr = ANDANTE_B_RING_ADDR(slot);
  const uint64_t ptr = reinterpret_cast<uint64_t>(desc);
  asm volatile("st.global.u64 [%0], %1;" :: "l"(addr), "l"(ptr) : "memory");
}

__device__ __forceinline__ void mmio_release_slot(unsigned domain, unsigned pair, unsigned tag,
                                                  uint32_t generation) {
  const uint64_t addr = ANDANTE_B_RELEASE_ADDR(domain, pair, tag);
  asm volatile("st.global.u32 [%0], %1;" :: "l"(addr), "r"(generation) : "memory");
}

__device__ __forceinline__ uint32_t load_cg_u32(const uint32_t *ptr) {
  uint32_t val;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void poll_generation(const uint32_t *comp, uint32_t expected) {
  while (load_cg_u32(comp + 1) != expected) {
  }
}

// Test (a) & (b): Live in-kernel MMIO ring, expected_readers = 2 slot lock on (pair=0, tag=0),
// concurrent execution on alternate (pair=0, tag=1), and exact two-reader unlock.
extern "C" __global__ void test_slot_lock_kernel(
    andante_b_command_v2 *descs,
    const unsigned char *q,
    const unsigned char *keys,
    const float *weights,
    uint32_t *ids_buf,
    uint32_t *comp_buf,
    uint32_t *scratch_fence,
    uint32_t *status_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  // Command A: slot 0 (domain 0, pair 0), tag 0, expected_readers = 2, gen = 101.
  descs[0] = andante_b_command_v2{
      ANDANTE_B_ABI_V2, ANDANTE_B_QSA, 32, 4,
      4, 1, -1, 101u,
      reinterpret_cast<uint64_t>(q),
      reinterpret_cast<uint64_t>(keys),
      reinterpret_cast<uint64_t>(weights),
      reinterpret_cast<uint64_t>(ids_buf + 0),
      reinterpret_cast<uint64_t>(comp_buf + 0),
      0,
      ANDANTE_B_MODE_SCORE_SELECT, 0u, 2u,
      ANDANTE_B_SLOT_TAG(0, 0, 0)};
  mmio_ring_push(0, &descs[0]);
  poll_generation(comp_buf + 0, 101u);

  // Command B: younger command on SAME (pair=0, tag=0) -> MUST stall in slot_release_wait.
  descs[1] = andante_b_command_v2{
      ANDANTE_B_ABI_V2, ANDANTE_B_QSA, 16, 4,
      4, 1, -1, 102u,
      reinterpret_cast<uint64_t>(q),
      reinterpret_cast<uint64_t>(keys),
      reinterpret_cast<uint64_t>(weights),
      reinterpret_cast<uint64_t>(ids_buf + 8),
      reinterpret_cast<uint64_t>(comp_buf + 2),
      0,
      ANDANTE_B_MODE_SCORE_SELECT, 100u, 0u,
      ANDANTE_B_SLOT_TAG(1, 0, 0)};

  // Command C: alternate tag=1 on SAME pair=0 (slot 1) -> MUST run concurrently while tag=0 is locked!
  descs[2] = andante_b_command_v2{
      ANDANTE_B_ABI_V2, ANDANTE_B_QSA, 64, 4,
      4, 1, -1, 103u,
      reinterpret_cast<uint64_t>(q),
      reinterpret_cast<uint64_t>(keys),
      reinterpret_cast<uint64_t>(weights),
      reinterpret_cast<uint64_t>(ids_buf + 16),
      reinterpret_cast<uint64_t>(comp_buf + 4),
      0,
      ANDANTE_B_MODE_SCORE_SELECT, 200u, 0u,
      ANDANTE_B_SLOT_TAG(1, 1, 1)};

  mmio_ring_push(0, &descs[1]);
  mmio_ring_push(1, &descs[2]);

  // Wait for alternate tag=1 (Command C) to complete while tag=0 (Command B) is locked.
  poll_generation(comp_buf + 4, 103u);
  const uint32_t gen_b_while_locked = load_cg_u32(comp_buf + 3);

  // Reader 1 releases (domain=0, pair=0, tag=0): readers_left drops 2 -> 1 (still locked!).
  mmio_release_slot(0, 0, 0, 101u);
  __threadfence();
  // Perform several uncached global round-trips (>1500 cycles) to ensure Command B would have
  // finished if 1 release had erroneously unlocked the slot.
  uint32_t acc = 0;
  for (int spin = 0; spin < 6; ++spin) {
    scratch_fence[spin] = static_cast<uint32_t>(spin + 1);
    __threadfence();
    acc += load_cg_u32(scratch_fence + spin);
  }
  const uint32_t gen_b_after_one_reader = load_cg_u32(comp_buf + 3);

  // Reader 2 releases (domain=0, pair=0, tag=0): readers_left drops 1 -> 0 (unlocked!).
  mmio_release_slot(0, 0, 0, 101u);
  poll_generation(comp_buf + 2, 102u);

  status_out[0] = load_cg_u32(comp_buf + 0);   // Cmd A count (4)
  status_out[1] = gen_b_while_locked;          // Must be 0 (not 102)
  status_out[2] = gen_b_after_one_reader;      // Must be 0 (not 102)
  status_out[3] = load_cg_u32(comp_buf + 2);   // Cmd B count (4)
  status_out[4] = ids_buf[8];                  // Cmd B first ID (>= 100)
  status_out[5] = load_cg_u32(comp_buf + 4);   // Cmd C count (4)
  status_out[6] = ids_buf[16];                 // Cmd C first ID (>= 200)
  status_out[7] = acc;
}

// Test (c) & (d) & concurrent BF16 MMA:
// - Block 0 submits monolithic CSA MODE_SCORE_SELECT (N=600, k=32), 4-shard CSA MODE_SCORE_SHARD
//   (200 + 17 + 0 + 383 = 600) + MODE_SELECT_MERGE, and underfill tests (candidates=0, M3 forced,
//   and candidates=17 < k=32).
// - Block 1 runs concurrent SM120 BF16 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   while the endpoint executes CSA scanning + ranking, and writes to registered output range.
extern "C" __global__ void test_modes_underfill_and_mma_kernel(
    andante_b_command_v2 *descs,
    const unsigned char *csa_q,
    const unsigned char *csa_keys,
    const float *csa_weights,
    uint32_t *mono_ids,
    andante_b_tuple *shard_tuples,
    uint32_t *merge_ids,
    uint32_t *underfill_ids,
    uint32_t *comp_buf,
    float *attn_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Register attention output range via trace MMIO registers.
    const uint64_t out_begin = reinterpret_cast<uint64_t>(attn_out);
    const uint64_t out_end = reinterpret_cast<uint64_t>(attn_out + 64);
    const uint64_t grp_bytes = 32 * sizeof(float);
    asm volatile("st.global.u64 [%0], %1;" :: "l"(ANDANTE_B_TRACE_OUT_BEGIN), "l"(out_begin) : "memory");
    asm volatile("st.global.u64 [%0], %1;" :: "l"(ANDANTE_B_TRACE_OUT_END), "l"(out_end) : "memory");
    asm volatile("st.global.u64 [%0], %1;" :: "l"(ANDANTE_B_TRACE_GROUP_BYTES), "l"(grp_bytes) : "memory");
    __threadfence();

    constexpr unsigned kCsaWidth = 68;
    constexpr unsigned kTopK = 32;

    // 1. Monolithic CSA MODE_SCORE_SELECT over 600 keys on slot 4 (group_id = 2).
    descs[0] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_CSA, 600, 64,
        kTopK, 1, -1, 201u,
        reinterpret_cast<uint64_t>(csa_q),
        reinterpret_cast<uint64_t>(csa_keys),
        reinterpret_cast<uint64_t>(csa_weights),
        reinterpret_cast<uint64_t>(mono_ids),
        reinterpret_cast<uint64_t>(comp_buf + 0),
        0,
        ANDANTE_B_MODE_SCORE_SELECT, 0u, 0u,
        ANDANTE_B_SLOT_TAG(2, 0, 0)};
    mmio_ring_push(4, &descs[0]);

    // 2. Four uneven CSA shards: [0..199] (200), [200..216] (17 < k), [217..216] (0), [217..599] (383).
    const unsigned shard_offs[4] = {0, 200, 217, 217};
    const unsigned shard_cnts[4] = {200, 17, 0, 383};
    for (unsigned s = 0; s < 4; ++s) {
      descs[1 + s] = andante_b_command_v2{
          ANDANTE_B_ABI_V2, ANDANTE_B_CSA, shard_cnts[s], 64,
          kTopK, 1, -1, 210u + s,
          reinterpret_cast<uint64_t>(csa_q),
          reinterpret_cast<uint64_t>(csa_keys + shard_offs[s] * kCsaWidth),
          reinterpret_cast<uint64_t>(csa_weights),
          reinterpret_cast<uint64_t>(shard_tuples + s * kTopK),
          reinterpret_cast<uint64_t>(comp_buf + 2 * (1 + s)),
          0,
          ANDANTE_B_MODE_SCORE_SHARD, shard_offs[s], 0u,
          ANDANTE_B_SLOT_TAG(2, 1 + s, s & 1u)};
      mmio_ring_push(8 + s, &descs[1 + s]);
    }

    // 3. Underfill tests on slots 16, 17, 18:
    // 3a. CSA candidates = 0, forced_id = -1 -> valid_count = 0.
    descs[5] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_CSA, 0, 64,
        kTopK, 1, -1, 220u,
        0, 0, 0,
        reinterpret_cast<uint64_t>(underfill_ids + 0),
        reinterpret_cast<uint64_t>(comp_buf + 10),
        0,
        ANDANTE_B_MODE_SCORE_SELECT, 500u, 0u,
        ANDANTE_B_SLOT_TAG(3, 0, 0)};
    mmio_ring_push(16, &descs[5]);

    // 3b. M3 candidates = 0, forced_id = 77 -> valid_count = 1, ids[0] = 77.
    descs[6] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_M3, 0, 1,
        kTopK, 128, 77, 221u,
        0, 0, 0,
        reinterpret_cast<uint64_t>(underfill_ids + 32),
        reinterpret_cast<uint64_t>(comp_buf + 12),
        0,
        ANDANTE_B_MODE_SCORE_SELECT, 0u, 0u,
        ANDANTE_B_SLOT_TAG(3, 1, 0)};
    mmio_ring_push(17, &descs[6]);

    // 3c. CSA candidates = 17 < k=32, base_id = 1000 -> valid_count = 17.
    descs[7] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_CSA, 17, 64,
        kTopK, 1, -1, 222u,
        reinterpret_cast<uint64_t>(csa_q),
        reinterpret_cast<uint64_t>(csa_keys + 40 * kCsaWidth),
        reinterpret_cast<uint64_t>(csa_weights),
        reinterpret_cast<uint64_t>(underfill_ids + 64),
        reinterpret_cast<uint64_t>(comp_buf + 14),
        0,
        ANDANTE_B_MODE_SCORE_SELECT, 1000u, 0u,
        ANDANTE_B_SLOT_TAG(3, 2, 0)};
    mmio_ring_push(18, &descs[7]);

    // Wait for all 4 shards to publish, then enqueue MODE_SELECT_MERGE on slot 12!
    for (unsigned s = 0; s < 4; ++s) {
      poll_generation(comp_buf + 2 * (1 + s), 210u + s);
    }
    descs[8] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_CSA, 4, 64,
        kTopK, kTopK, -1, 230u,
        0,
        reinterpret_cast<uint64_t>(shard_tuples),
        0,
        reinterpret_cast<uint64_t>(merge_ids),
        reinterpret_cast<uint64_t>(comp_buf + 16),
        0,
        ANDANTE_B_MODE_SELECT_MERGE, 0u, 0u,
        ANDANTE_B_SLOT_TAG(2, 5, 0)};
    mmio_ring_push(12, &descs[8]);

    // Poll monolithic, merge, and underfill completions.
    poll_generation(comp_buf + 0, 201u);
    poll_generation(comp_buf + 10, 220u);
    poll_generation(comp_buf + 12, 221u);
    poll_generation(comp_buf + 14, 222u);
    poll_generation(comp_buf + 16, 230u);

    // Write Group 2 consumer output after gathering merged IDs.
    attn_out[32] = static_cast<float>(merge_ids[0]);
  } else if (blockIdx.x == 1) {
    // Full 32-thread warp executing BF16 mma.sync.aligned.m16n8k16 concurrently with CSA indexing!
    uint32_t a0 = 0x3f803f80u, a1 = 0x3f803f80u, a2 = 0x3f803f80u, a3 = 0x3f803f80u;
    uint32_t b0 = 0x3f803f80u, b1 = 0x3f803f80u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int iter = 0; iter < 96; ++iter) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    attn_out[threadIdx.x] = d0 + d1 + d2 + d3;
  }
}

// With FIFO depth one, a burst must stall the writer without preventing
// earlier DMA completions. Reusing the same Key pointer after completion must
// observe the second generation of data even for a single, resident tile.
__global__ void test_refill(andante_b_command_v2 *descs, const unsigned char *q,
                            unsigned char *keys, const float *weights,
                            uint32_t *ids, uint32_t *comp) {
  if (threadIdx.x) return;
  for (unsigned i = 0; i < 6; ++i) {
    descs[i] = andante_b_command_v2{
        ANDANTE_B_ABI_V2, ANDANTE_B_QSA, 32, 4, 1, 1, -1, 400 + i,
        reinterpret_cast<uint64_t>(q), reinterpret_cast<uint64_t>(keys),
        reinterpret_cast<uint64_t>(weights), reinterpret_cast<uint64_t>(ids + i),
        reinterpret_cast<uint64_t>(comp + 2 * i), 0,
        ANDANTE_B_MODE_SCORE_SELECT, 0, 0, ANDANTE_B_SLOT_TAG(10 + i, 0, 0)};
    if (i == 5) {
      for (unsigned j = 0; j < 5; ++j) poll_generation(comp + 2 * j, 400 + j);
      // Overwrite the winning record's scale with zero.
      *reinterpret_cast<uint32_t *>(keys + 31 * 132 + 128) = 0;
    }
    mmio_ring_push(8, descs + i);
  }
  poll_generation(comp + 10, 405);
}

int main() {
  // Prepare QSA inputs for Test (a)/(b).
  constexpr unsigned qsa_n = 128, qsa_w = 132;
  std::vector<unsigned char> qsa_packed(qsa_n * qsa_w, 0x38);
  for (unsigned i = 0; i < qsa_n; ++i) {
    float scale = 1.0f + 0.01f * float(i);
    std::memcpy(&qsa_packed[i * qsa_w + 128], &scale, 4);
  }
  auto *d_qsa_keys = device_copy(qsa_packed);
  auto *d_qsa_q = device_copy(std::vector<unsigned char>(qsa_packed.begin(), qsa_packed.begin() + 4 * qsa_w));
  auto *d_qsa_weights = device_copy(std::vector<float>(4, 1.0f));
  auto *d_lock_ids = device_copy(std::vector<uint32_t>(32, UINT32_MAX));
  auto *d_lock_comp = device_copy(std::vector<uint32_t>(8, 0));
  auto *d_scratch_fence = device_copy(std::vector<uint32_t>(8, 0));
  auto *d_lock_status = device_copy(std::vector<uint32_t>(8, UINT32_MAX));
  andante_b_command_v2 *d_descs = nullptr;
  check(cudaMalloc(&d_descs, 16 * sizeof(andante_b_command_v2)));

  test_slot_lock_kernel<<<1, 1>>>(d_descs, d_qsa_q, d_qsa_keys, d_qsa_weights,
                                  d_lock_ids, d_lock_comp, d_scratch_fence, d_lock_status);
  check(cudaDeviceSynchronize());

  uint32_t lock_st[8]{};
  check(cudaMemcpy(lock_st, d_lock_status, sizeof(lock_st), cudaMemcpyDeviceToHost));
  std::printf(
      "slot_lock: cmdA_cnt=%u genB_locked=%u genB_1reader=%u cmdB_cnt=%u cmdB_id0=%u "
      "cmdC_cnt=%u cmdC_id0=%u\n",
      lock_st[0], lock_st[1], lock_st[2], lock_st[3], lock_st[4], lock_st[5], lock_st[6]);
  if (lock_st[0] != 4 || lock_st[1] != 0 || lock_st[2] != 0 ||
      lock_st[3] != 4 || lock_st[4] != 115 ||
      lock_st[5] != 4 || lock_st[6] != 263) {
    std::fprintf(stderr, "FAIL: slot_lock invariants violated\n");
    return 2;
  }

  // Prepare CSA MXFP4 inputs for Test (c)/(d): 600 keys, 64 heads, width 68B (64B nibbles + 4B UE8M0).
  constexpr unsigned csa_n = 600, csa_heads = 64, csa_w = 68, csa_k = 32;
  std::vector<unsigned char> csa_q_host(csa_heads * csa_w, 0);
  for (unsigned h = 0; h < csa_heads; ++h) {
    for (unsigned b = 0; b < 64; ++b) {
      unsigned char lo = static_cast<unsigned char>(1 + ((h + b) % 6));
      unsigned char hi = static_cast<unsigned char>(1 + ((h * 3 + b) % 6));
      csa_q_host[h * csa_w + b] = static_cast<unsigned char>(lo | (hi << 4));
    }
    for (unsigned s = 0; s < 4; ++s) {
      csa_q_host[h * csa_w + 64 + s] = static_cast<unsigned char>(126 + ((h + s) % 3));
    }
  }

  std::vector<unsigned char> csa_keys_host(csa_n * csa_w, 0);
  for (unsigned i = 0; i < csa_n; ++i) {
    for (unsigned b = 0; b < 64; ++b) {
      unsigned char lo = static_cast<unsigned char>((i * 7 + b * 3) % 8);
      unsigned char hi = static_cast<unsigned char>((i * 5 + b * 11 + 1) % 8);
      csa_keys_host[i * csa_w + b] = static_cast<unsigned char>(lo | (hi << 4));
    }
    unsigned char exp_bias = static_cast<unsigned char>(125 + (i % 5));
    for (unsigned s = 0; s < 4; ++s) {
      csa_keys_host[i * csa_w + 64 + s] = static_cast<unsigned char>(exp_bias + ((i + s) & 1u));
    }
  }

  std::vector<float> csa_weights_host(csa_heads);
  for (unsigned h = 0; h < csa_heads; ++h) {
    csa_weights_host[h] = 0.25f + 0.05f * float(h % 11);
  }

  auto *d_csa_q = device_copy(csa_q_host);
  auto *d_csa_keys = device_copy(csa_keys_host);
  auto *d_csa_weights = device_copy(csa_weights_host);
  auto *d_mono_ids = device_copy(std::vector<uint32_t>(csa_k, UINT32_MAX));
  // Initialize shard_tuples with garbage non-sentinel IDs to verify SCORE_SHARD sentinel padding!
  auto *d_shard_tuples = device_copy(std::vector<andante_b_tuple>(4 * csa_k, andante_b_tuple{999.0f, 777u}));
  auto *d_merge_ids = device_copy(std::vector<uint32_t>(csa_k, UINT32_MAX));
  auto *d_underfill_ids = device_copy(std::vector<uint32_t>(128, UINT32_MAX));
  auto *d_modes_comp = device_copy(std::vector<uint32_t>(20, 0));
  auto *d_attn_out = device_copy(std::vector<float>(64, 0.0f));

  test_modes_underfill_and_mma_kernel<<<2, 32>>>(
      d_descs, d_csa_q, d_csa_keys, d_csa_weights,
      d_mono_ids, d_shard_tuples, d_merge_ids, d_underfill_ids,
      d_modes_comp, d_attn_out);
  check(cudaDeviceSynchronize());

  std::vector<uint32_t> h_mono(csa_k), h_merge(csa_k), h_underfill(128), h_comp(20);
  check(cudaMemcpy(h_mono.data(), d_mono_ids, csa_k * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(h_merge.data(), d_merge_ids, csa_k * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(h_underfill.data(), d_underfill_ids, 128 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(h_comp.data(), d_modes_comp, 20 * sizeof(uint32_t), cudaMemcpyDeviceToHost));

  std::printf("modes: mono_cnt=%u merge_cnt=%u shard_cnts=[%u,%u,%u,%u] uf0=%u ufm3=%u(id=%u) uf17=%u\n",
              h_comp[0], h_comp[16],
              h_comp[2], h_comp[4], h_comp[6], h_comp[8],
              h_comp[10], h_comp[12], h_underfill[32], h_comp[14]);

  if (h_comp[0] != csa_k || h_comp[16] != csa_k) {
    std::fprintf(stderr, "FAIL: monolithic or merged count != %u\n", csa_k);
    return 3;
  }
  if (h_comp[2] != csa_k || h_comp[4] != 17 || h_comp[6] != 0 || h_comp[8] != csa_k) {
    std::fprintf(stderr, "FAIL: unexpected shard valid_counts\n");
    return 4;
  }
  for (unsigned i = 0; i < csa_k; ++i) {
    if (h_mono[i] != h_merge[i]) {
      std::fprintf(stderr, "FAIL: SCORE_SHARD + SELECT_MERGE mismatch at %u: mono=%u merge=%u\n",
                   i, h_mono[i], h_merge[i]);
      return 5;
    }
    if (i > 0 && h_merge[i] <= h_merge[i - 1]) {
      std::fprintf(stderr, "FAIL: CSA published IDs not strictly ascending at %u\n", i);
      return 6;
    }
  }

  // Check underfill results:
  if (h_comp[10] != 0) {
    std::fprintf(stderr, "FAIL: candidates=0 CSA expected count 0, got %u\n", h_comp[10]);
    return 7;
  }
  if (h_comp[12] != 1 || h_underfill[32] != 77u) {
    std::fprintf(stderr, "FAIL: candidates=0 M3 forced_id expected (1, 77), got (%u, %u)\n",
                 h_comp[12], h_underfill[32]);
    return 8;
  }
  if (h_comp[14] != 17) {
    std::fprintf(stderr, "FAIL: candidates=17 < k=32 expected count 17, got %u\n", h_comp[14]);
    return 9;
  }
  for (unsigned i = 0; i < 17; ++i) {
    if (h_underfill[64 + i] != 1000u + i) {
      std::fprintf(stderr, "FAIL: candidates=17 ascending ID mismatch at %u: got %u\n",
                   i, h_underfill[64 + i]);
      return 10;
    }
  }

  auto *refill_comp = device_copy(std::vector<uint32_t>(12, 0));
  test_refill<<<1, 1>>>(d_descs, d_qsa_q, d_qsa_keys, d_qsa_weights,
                          d_lock_ids, refill_comp);
  check(cudaDeviceSynchronize());
  uint32_t winners[6]{};
  check(cudaMemcpy(winners, d_lock_ids, sizeof(winners), cudaMemcpyDeviceToHost));
  for (unsigned i = 0; i < 6; ++i) {
    if (winners[i] != (i == 5 ? 30 : 31)) {
      std::fprintf(stderr, "FAIL: stale Key or lost command at %u: %u\n", i, winners[i]);
      return 11;
    }
  }
  std::puts("PASS ring MMIO, reader-counted slot lock, sharded select-merge, and underfill");
  return 0;
}
