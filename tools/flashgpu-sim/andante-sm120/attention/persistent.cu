// Simulator entry only. The two inline markers have no native CUDA semantics.
#include <flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh>

#include "../markers.cuh"
#include "panels.h"
#include "tile.h"

#ifndef ANDANTE_PANELS
#define ANDANTE_PANELS 2
#endif

namespace andante {
constexpr int panels = ANDANTE_PANELS;
namespace native {
#include "layout.inc"
}  // namespace native

using Layout = native::SmemLayoutMG<ModelType::DSV4, QkComputeMode::BF16>;
using Shared = native::SmemPtrsMG<ModelType::DSV4, QkComputeMode::BF16>;
using AddressReady = flashinfer::sparse_mla_sm120::pipeline::StoreHandoff<6, 7, 128, 256>;
using Free = Fp8PrefillSync::KvFree<128, 256>;
static_assert(BLOCK_THREADS == 384 && MATH_THREADS == 256 && IO_THREADS == 128 && BI == 64);
static_assert(Layout::TOTAL == 36480 + panels * 30728);
static_assert(MATH_THREADS * 216 + IO_THREADS * 72 == BLOCK_THREADS * 168);

__device__ __forceinline__ void proxy_fence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ int page_slot(const int32_t* pages, uint64_t x) {
  return pages[x / 64] * 64 + int(x % 64);
}

__device__ __forceinline__ Lists map_row(const Tile& tile, int row, int* counts) {
  const uint64_t q = tile.scan.position + row;
  const int local = q < 127 ? int(q + 1) : 128;
  const int t = threadIdx.x;
  int* slots = tile.mapped + 640 * row;
  if (t < MATH_THREADS) {
    const auto* ids = reinterpret_cast<const volatile int32_t*>(
        tile.scan.output + row * tile.scan.stride);
    int count = 0;
#pragma unroll
    for (int i = t; i < 512; i += MATH_THREADS) {
      const int id = ids[i];
      count += id >= 0;
      slots[128 + i] = id >= 0 ? page_slot(tile.compressed_pages, id) : -1;
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      count += __shfl_xor_sync(0xffffffff, count, delta);
    if (t % 32 == 0) counts[t / 32] = count;
  } else {
    const int i = t - MATH_THREADS;
    slots[i] = i < local ? page_slot(tile.local_pages, q - (local - 1) + i) : -1;
  }
  // Publish both lists before any other warp reads a slot. The exported
  // nonnegative IDs form a dense prefix, so no compaction is necessary.
  __syncthreads();
  int compressed = 0;
#pragma unroll
  for (int w = 0; w < N_MATH_WARPS; ++w) compressed += counts[w];
  return {local, compressed};
}

__device__ __forceinline__ void produce(const Tile& tile, int row, Lists lists,
                                        Cursor<panels> cursor, Shared sm) {
  using KV = KVCacheTraits<ModelType::DSV4>;
  static_assert(KV::KV_SMEM_COPY_BYTES == 448 && KV::KV_SMEM_STRIDE == 464);
  const int lane = threadIdx.x - MATH_THREADS;
  const volatile int* mapped = tile.mapped + row * 640;
  const uint64_t policy = create_l2_evict_first_policy();
  const auto addresses = reinterpret_cast<const uint8_t**>(sm.base + Layout::OFF_KV_ADDRESS);
#pragma unroll 1
  for (int t = 0; t < lists.tiles(); ++t) {
    const int slot = cursor.slot(t);
    const int m = lists.valid(t);
    if (t >= panels) Free::acquire(slot);
    const uint8_t* address = nullptr;
    if (lane < BI) {
      uint64_t scales = 0;
      if (lane < m) {
        const int x = mapped[lists.offset(t) + lane];
        const auto cache = t < lists.split() ? tile.local_kv : tile.compressed_kv;
        const auto page = cache + size_t(x / BI) * (BI * 584);
        address = page + (x % BI) * 576;
        scales = *reinterpret_cast<const uint64_t*>(page + BI * 576 + (x % BI) * 8);
      } else {
        // No fallback global row. Zero the masked B operands in the free panel.
        auto dst = reinterpret_cast<uint4*>(sm.kv_buf(slot) + lane * KV::KV_SMEM_STRIDE);
        // FlashGPU-Sim requires registers in vector store operands.
        unsigned zero;
        asm volatile("mov.u32 %0, 0;" : "=r"(zero));
#pragma unroll
        for (int i = 0; i < 448 / 16; ++i) dst[i] = make_uint4(zero, zero, zero, zero);
      }
      addresses[slot * BI + lane] = address;
      reinterpret_cast<uint64_t*>(sm.kv_scale_buf(slot))[lane] = scales;
    }
    proxy_fence();
    if (lane == 0) BulkReady::expect(sm.mbar_kv(slot), m * KV::KV_SMEM_COPY_BYTES);
    bar_sync_t<8, IO_THREADS>();
    if (lane < m)
      cp_async_bulk_g2s_l2hint(sm.kv_buf(slot) + lane * KV::KV_SMEM_STRIDE, address,
                               KV::KV_SMEM_COPY_BYTES, sm.mbar_kv(slot), policy);
    AddressReady::publish(slot);
  }
  // Acquire every outstanding release, including the last partial fill.
  for (int t = max(0, lists.tiles() - panels); t < lists.tiles(); ++t)
    Free::acquire(cursor.slot(t));
}

template <int N_HG>
__device__ __forceinline__ void rope_xv(float (&acc_rope)[N_HG][4], const float (&w_grp)[N_HG][4],
                                       int mwarp, int lane, bf16* weight_smem,
                                       const uint16_t* rotary) {
#include "rope_weights.inc"
  // Each of lanes 0..15 supplies one 16-byte row of the transposed B tile.
  // Both the weight and rotary matrices XOR the column block with row % 8.
  for (int ks = 0; ks < BI / 16; ++ks) {
    const int k_base = ks * 16;
    const int offset = (k_base + (lane & 15)) * 64 + (mwarp ^ (lane & 7)) * 8;
    const auto ptr = static_cast<uint32_t>(__cvta_generic_to_shared(rotary + offset));
    uint32_t b0, b1;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(ptr));
#include "rope_mma.inc"
  }
}

template <ModelType MT = ModelType::DSV4, QkComputeMode QkMode = QkComputeMode::BF16>
__device__ __forceinline__ void math(const Tile& tile, int s_i, int h_start,
                                     Lists lists, Cursor<panels> cursor, Shared sm) {
  using KV = KVCacheTraits<MT>;
  using CT = ComputeTraits<MT, QkComputeMode::FP8, BI, N_MATH_WARPS>;
  using SMG = Shared;
  constexpr int MG_N_HG = 2, NUM_HEADS = 64, VALID_HPB = HPB;
  constexpr bool USE_WFP8_ROW_XOR = false;
  const auto Q = reinterpret_cast<const bf16*>(tile.query);
  auto output = reinterpret_cast<bf16*>(tile.output);
  auto out_lse = tile.lse;
  PrefillColdParams cold{};
  cold.attn_sink = tile.sink;
  cold.out_lse_stride_elems = NUM_HEADS;
  cold.lse_scale = 1.f;
  const float sm_scale_log2e = 0x1.6a09e6p-5f * LOG2E;  // FP32 1 / sqrt(512)
  const int lane = threadIdx.x % 32, mwarp = threadIdx.x / 32;
  const int gid = lane / 4, tid = lane % 4;
  const auto addresses = reinterpret_cast<const uint8_t* const*>(sm.base + Layout::OFF_KV_ADDRESS);
  // Q is already rotated. Stage both 16-head groups before publishing them.
  // Each lane copies eight BF16 elements per iteration, including rotary.
  static_assert(MT == ModelType::DSV4 && QkMode == QkComputeMode::BF16);
  static_assert(HPB == 16 && KV::D_QK == 512 && KV::D_NOPE == 448 && KV::D_ROPE == 64);
  static_assert(KV::Q_NOPE_BF16_STRIDE == 456 && Layout::OFF_SCRATCH % 16 == 0);
  const bf16* src = Q + (size_t(s_i) * NUM_HEADS + h_start) * KV::D_QK;
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
#pragma unroll
    for (int g = 0; g < MG_N_HG; ++g) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = threadIdx.x + MATH_THREADS * i;
        const int h = idx / 64, d = idx % 64 * 8;
        auto* dst = d < KV::D_NOPE
                        ? sm.q_nope_bf16(g) + h * KV::Q_NOPE_BF16_STRIDE + d
                        : sm.q_rope() + (g * HPB + h) * KV::D_ROPE + (d - KV::D_NOPE);
        const auto* from = src + (g * HPB + h) * KV::D_QK + d;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(from);
      }
    }
    bar_sync_t<Fp8PrefillSync::MATH, MATH_THREADS>();
  } else {
#include "query_scalar.inc"
  }
#include "query.inc"
#pragma unroll 1
  for (int t = 0; t < lists.tiles(); ++t) {
    const int slot = cursor.slot(t);
    AddressReady::wait(slot);
    BulkReady::wait(sm.mbar_kv(slot), cursor.phase(t));
    asm volatile("" ::: "memory");
    uint8_t* kv_smem = sm.kv_buf(slot);
    const int qk_nb = mwarp * ENTRIES_PER_WARP;
    uint8_t* kv_warp_base = kv_smem + qk_nb * KV::KV_SMEM_STRIDE;
    const auto address = addresses[slot * BI + qk_nb + gid];
    KVRopePrefetch<MT> rope_pf{};
    if (address)
      rope_pf = prefetch_kv_rope<MT>(
          reinterpret_cast<const bf16*>(address + KV::KV_ROPE_GMEM_OFFSET), lane);
    const int e0 = qk_nb + tid * 2;
    const bool valid0 = e0 < lists.valid(t), valid1 = e0 + 1 < lists.valid(t);
    float scores_log2[MG_N_HG][4], vsc_cache[CT::N_V_CHUNKS][2];
#include "attention.inc"
    // Keep all eight QK rotary words per lane until FP8 XV has retired.
    // Reconstruct [entry, dimension] in the first 8 KiB of the dead panel.
    bar_sync_t<Fp8PrefillSync::MATH, MATH_THREADS>();
    auto words = reinterpret_cast<uint32_t*>(kv_smem) + (qk_nb + gid) * 32 + tid;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      words[(k * 8) ^ (gid << 2)] = rope_pf.b[k][0];
      words[(k * 8 + 4) ^ (gid << 2)] = rope_pf.b[k][1];
    }
    // The native weight barrier also publishes the transposed XV source.
    rope_xv(acc_rope, p, mwarp, lane, reinterpret_cast<bf16*>(sm.w_fp8()),
            reinterpret_cast<const uint16_t*>(kv_smem));
    proxy_fence();
    Free::release(slot);
  }
  // Join I/O after all Free::acquire calls, before aliasing panel zero.
  bar_sync_t<3, BLOCK_THREADS>();
#include "epilogue.inc"
}

__device__ __forceinline__ void consume(const Tile& tile, Shared sm, int* counts,
                                        Cursor<panels>& cursor) {
#pragma unroll 1
  for (int row = 0; row < tile.scan.valid_rows; ++row) {
    const Lists lists = map_row(tile, row, counts);
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      // Keep each allocation inside its warp-group branch. Reconverging
      // under the I/O cap spills live math accumulators and loop state.
      if (threadIdx.x < MATH_THREADS) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
        math(tile, row, pass * 32, lists, cursor, sm);
        asm volatile("setmaxnreg.dec.sync.aligned.u32 168;" ::: "memory");
      } else {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
        produce(tile, row, lists, cursor, sm);
        bar_sync_t<3, BLOCK_THREADS>();
        asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");
      }
      cursor.advance(lists.tiles());
      proxy_fence();
      __syncthreads();
    }
  }
}
}  // namespace andante

extern "C" __global__ void __launch_bounds__(384, 1) andante_attention(
    const andante::Tile* const* schedule, unsigned waves, unsigned scratch,
    unsigned long long first_generation, unsigned* status) {
  using namespace andante;
  extern __shared__ __align__(128) char storage[];
  auto sm = Shared::init(storage);
  auto descriptor = reinterpret_cast<Descriptor*>(storage + scratch);
  auto result = reinterpret_cast<volatile unsigned*>(descriptor);
  if (threadIdx.x == 256) {
    BulkReady::init_slots<panels>(sm.mbar_kv(0));
    proxy_fence();
  }
  __syncthreads();
  Cursor<panels> cursor;
  const Tile* previous = nullptr;
#pragma unroll 1
  for (unsigned w = 0; w < waves; ++w) {
    const Tile* current = schedule[size_t(w) * gridDim.x + blockIdx.x];
    unsigned admit = 0;
    if (current) {
      if (threadIdx.x == 256) *descriptor = current->scan;
      __syncthreads();
      if (threadIdx.x == 256) *result = submit(scratch);
      __syncthreads();
      admit = *result;
    }
    if (previous && admit == 0)
      consume(*previous, sm, reinterpret_cast<int*>(descriptor) + 1, cursor);
    const unsigned failed = andante::sync(first_generation + w);
    if (failed || w + 1 == waves) {
      if (threadIdx.x == 256) status[blockIdx.x] = failed;
      return;
    }
    previous = current;
  }
}
