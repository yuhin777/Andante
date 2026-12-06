// Standalone host adapter for the 64-head MXFP4 ragged prefill entry point.
// Compile separately from the attention kernel to preserve math flags.
#include "sm120_dsa_indexer.cuh"
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace flashinfer::sm120_dsa_indexer {
namespace {
bool simulating() { return std::getenv("GPGPUSIM_CONFIG") != nullptr; }

void check(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

int stream_sm_count(cudaStream_t) {
  if (simulating()) return 170;  // Unpartitioned RTX 5090 configuration only.
  int d, sms;
  check(cudaGetDevice(&d));
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d));
  return sms;
}

void require_empty_list(const int* counts) {
  int host[2];
  check(cudaMemcpy(host, counts, sizeof(host), cudaMemcpyDeviceToHost));
  std::printf("exact_list=%d overflow=%d\n", host[0], host[1]);
  if (host[0] || host[1]) throw std::runtime_error("cooperative exact replay unsupported");
}

// The generated binding only sees buffers constructed below. All scratch
// storage is in 32-bit words. External data and metadata are passed by address.
struct TensorView {
  void* data{};
  int64_t words{}, rows{};
  void* data_ptr() const { return data; }
  int64_t numel() const { return words; }
  int64_t size(int) const { return rows; }
  bool has_value() const { return data != nullptr; }
  const TensorView& value() const { return *this; }
};

struct Failure {
  std::ostringstream msg;
  explicit Failure(const char* what) { msg << what << " "; }
  template<class T> Failure& operator<<(T x) { msg << x; return *this; }
  ~Failure() noexcept(false) { throw std::runtime_error(msg.str()); }
};
#define TVM_FFI_ICHECK(cond) if (cond) {} else Failure(#cond)
#define TVM_FFI_ICHECK_EQ(a,b) TVM_FFI_ICHECK((a) == (b))
#define TVM_FFI_ICHECK_LE(a,b) TVM_FFI_ICHECK((a) <= (b))
#define TVM_FFI_ICHECK_GE(a,b) TVM_FFI_ICHECK((a) >= (b))
#define CHECK_INPUT_TYPE(view, type) TVM_FFI_ICHECK((view).has_value())
#include "helpers.inc"

template<Mode mode, int slots = kResSlots>
void dispatch_score(const ScoreParams& p, const ScoreInputs& in, int heads, bool fp4,
                    cudaStream_t stream, bool coop, int smem, bool pdl) {
  if (heads != 64 || !fp4) throw std::runtime_error("unexpected index format");
  launch_score<64, mode, true, slots>(p, in, stream, coop, smem, pdl);
}

__global__ void split_records(const uint32_t* src, uint32_t* dst, uint32_t* scales,
                              int records, int stride) {
  const int word = blockIdx.x * blockDim.x + threadIdx.x;
  if (word >= records * 17) return;
  const int row = blockIdx.y * stride + stride - records + word / 17;
  const int col = word % 17;
  const auto x = src[17 * row + col];
  if (col < 16) dst[16 * row + col] = x;
  else scales[row] = x;
}

struct Index {
  static constexpr int num_heads = 64, block_q = 2, row_bytes = 64;
  static constexpr int64_t ratio = 4, top_k = 512, capacity = 8192, target = 1024, res_cap = 16384;
  static constexpr bool fp4 = true, enable_pdl = true;
  int num_rows, num_segments, num_keys;
  int64_t res_bound, res_classes;
  bool run_scan, prepare;
  TensorView q, k, k_scale, w, cu_seqlens_q, cu_seqlens_k, q_causal_offsets;
  TensorView row_ks, row_ke, tau, count, sample, cand_score, cand_id, fallback_rows;
  TensorView fallback_count, indices, tile_prefix, exact_state, sample_slots, q_sf;
  TensorView res_scratch, row_classes;
  std::vector<void*> storage;

  TensorView alloc(int64_t words, int rows = 0) {
    void* p = nullptr;
    if (words) {
      check(cudaMalloc(&p, words * 4));
      storage.push_back(p);
    }
    return {p, words, rows};
  }

  template<class T> TensorView upload(const std::vector<T>& v) {
    TensorView dst = alloc(v.size() * sizeof(T) / 4);
    check(cudaMemcpy(dst.data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
  }

  // Fixtures serialize records interleaved. Load the pre-existing cache in
  // native TMA layout. Never stage the new entries of a full-input run here.
  void load(const uint8_t* src, TensorView data, TensorView scales, int n, int start) {
    std::vector<uint32_t> packed(n * 17), bytes(n * 16), sf(n);
    check(cudaMemcpy(packed.data(), src + start * 68, n * 68, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      std::copy_n(&packed[i * 17], 16, &bytes[i * 16]);
      sf[i] = packed[i * 17 + 16];
    }
    check(cudaMemcpy(ptr<uint32_t>(data) + start * 16, bytes.data(), n * 64, cudaMemcpyHostToDevice));
    check(cudaMemcpy(ptr<uint32_t>(scales) + start, sf.data(), n * 4, cudaMemcpyHostToDevice));
  }

  void init(int rows, int batch, int length, bool prep, const uint8_t* queries,
            const uint8_t* keys, float* weights, uint32_t* output) {
    if ((length != 131072 && length != 262144) || (batch != 1 && batch != 32))
      throw std::runtime_error("shipping expects B1/B32 and 128K/256K");
    num_rows = rows * batch;
    num_segments = batch;
    num_keys = length / 4 * batch;
    res_bound = length / 4;
    run_scan = length == 262144;
    res_classes = run_scan ? 7 : 3;
    prepare = prep;
    const int sms = stream_sm_count(nullptr);
    if (simulating() && run_scan && num_rows <= sms)
      throw std::runtime_error("fused scan needs cooperative grid barriers");
    q = alloc(num_rows * 64 * 16);
    q_sf = alloc(num_rows * 64);
    k = alloc(num_keys * 16);
    k_scale = alloc(num_keys);
    w = {weights};
    indices = {output};
    if (!prep) load(queries, q, q_sf, num_rows * 64, 0);
    std::vector<int> qb, kb;
    for (int i = 0; i <= batch; ++i) {
      qb.push_back(i * rows);
      kb.push_back(i * (length / 4));
      if (i < batch) load(keys, k, k_scale, length / 4 - (prep ? 256 : 0), kb.back());
    }
    cu_seqlens_q = upload(qb);
    cu_seqlens_k = upload(kb);
    q_causal_offsets = upload(std::vector<int64_t>(batch, length - 1024));
    row_ks = alloc(num_rows);
    row_ke = alloc(num_rows);
    row_classes = alloc((num_rows + 255) / 256);
    int64_t words = 0;
    for (int i = 0; res_classes >> i; ++i) {
      auto stride = std::min(res_bound, res_cap * res_class_cap(i));
      words = std::max<int64_t>(words, res_cta_words(block_q, stride, res_class_slots(i)));
    }
    res_scratch = alloc(words * std::min(sms, (num_rows + 1) / 2));
    const int sr = run_scan ? std::min(4096, num_rows) : 0;
    tau = alloc(sr);
    count = alloc(sr);
    sample_slots = alloc(sr);
    sample = alloc(sr * capacity);
    cand_score = alloc(sr * capacity, sr);
    cand_id = alloc(sr * capacity);
    fallback_rows = alloc(2 * sr);
    fallback_count = alloc(4);
    exact_state = alloc(8 * sr);
    tile_prefix = alloc((sr + 1) / 2);
  }

  void run(const uint8_t* queries, const uint8_t* keys) {
    cudaStream_t stream = nullptr;
    float* scores_p = nullptr;
    if (prepare) {
      auto split = [&](const uint8_t* src, TensorView d, TensorView sf, int n, int stride) {
        split_records<<<dim3((n * 17 + 255) / 256, num_segments), 256>>>(
            reinterpret_cast<const uint32_t*>(src), ptr<uint32_t>(d), ptr<uint32_t>(sf), n, stride);
        check(cudaGetLastError());
      };
      split(queries, q, q_sf, 1024 * 64, 1024 * 64);
      split(keys, k, k_scale, 256, num_keys / num_segments);
    }
#include "ragged.inc"
  }
  ~Index() { for (auto p : storage) cudaFree(p); }
};
}  // namespace
}  // namespace flashinfer::sm120_dsa_indexer

// One invocation per process, matching the standalone packed driver.
static flashinfer::sm120_dsa_indexer::Index& active_index() {
  static flashinfer::sm120_dsa_indexer::Index state;
  return state;
}
void init_shipping(int rows, int batch, int length, bool prep, const uint8_t* queries,
                   const uint8_t* keys, float* weights, uint32_t* output) {
  active_index().init(rows, batch, length, prep, queries, keys, weights, output);
}
void run_shipping(const uint8_t* queries, const uint8_t* keys) {
  active_index().run(queries, keys);
}
