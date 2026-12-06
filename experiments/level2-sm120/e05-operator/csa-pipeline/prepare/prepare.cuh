#pragma once

#include "kernels.cuh"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CSA_PROJECTION
#define CSA_PROJECTION 0
#endif
static_assert(CSA_PROJECTION >= 0 && CSA_PROJECTION <= 2);

namespace csa::prep {

inline void check(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

template <class T>
std::vector<T> read_exact(const std::string& file, size_t count) {
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != std::streamoff(count * sizeof(T)))
    throw std::runtime_error("Unexpected input length: " + file);
  std::vector<T> data(count);
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)))
    throw std::runtime_error("Failed to read " + file);
  return data;
}

inline std::string request_dir(const std::string& root, int b) {
  return root + "/request-" + std::to_string(1000 + b).substr(1) + "/";
}

struct Allocations {
  std::vector<void*> storage;
  Allocations() = default;
  Allocations(const Allocations&) = delete;
  Allocations& operator=(const Allocations&) = delete;
  ~Allocations() {
    for (auto p : storage) cudaFree(p);
  }

  template <class T>
  T* alloc(size_t count) {
    T* p;
    check(cudaMalloc(&p, count * sizeof(T)));
    storage.push_back(p);
    return p;
  }
};

class State {
  Allocations mem;
  const std::string root;
  const int batch, length, rows, nc;
  uint16_t *hidden, *q_a, *q_b, *kv, *q_index, *head_weights, *hadamard;
  uint16_t *latent, *local, *idx, *rotated, *grouped, *head;
  float *rope_cos, *rope_sin, *group_cos, *group_sin, *gain1024;
  float *projection, *partials;
  struct Compressor {
    uint16_t* w;
    float *previous, *bias, *gain;
  } c128, c512;

  template <class T>
  T* load(const std::string& name, size_t count) {
    const auto v = read_exact<T>(root + "/prep/" + name + ".bin", count);
    auto* p = mem.alloc<T>(count);
    check(cudaMemcpy(p, v.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }

  Compressor compressor(int d) {
    auto suffix = "_" + std::to_string(d);
    return {load<uint16_t>("compress" + suffix, 4 * d * 4096),
            load<float>("previous" + suffix, batch * 4 * 4 * d),
            load<float>("bias" + suffix, 4 * 2 * d), load<float>("gain" + suffix, d)};
  }

  // The export contains post-append pools. Discard every incoming page and
  // incoming index record before upload to exclude any read of prepared data.
  void load_history(int b, const std::string& key, int logical, int resident,
                    int incoming, int32_t* tables, uint8_t* pools) {
    auto dir = request_dir(root, b);
    auto table = read_exact<int32_t>(dir + "table_" + key + ".bin", logical);
    auto cache = read_exact<uint8_t>(dir + "pool_" + key + ".bin", resident * page_bytes);
    std::vector<bool> seen(resident);
    for (int i = 0; i < logical; ++i) {
      const int p = table[i];
      if (i < logical - resident && p == -1) continue;
      if (i < logical - resident || p < 0 || p >= resident || seen[p])
        throw std::runtime_error("Invalid request-local " + key + " page table");
      seen[p] = true;
      if (i >= logical - incoming) std::fill_n(cache.data() + p * page_bytes, page_bytes, 0xa5);
    }
    check(cudaMemcpy(tables + b * logical, table.data(), logical * sizeof(int32_t),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(pools + static_cast<size_t>(b) * resident * page_bytes,
                     cache.data(), cache.size(), cudaMemcpyHostToDevice));
  }

  template <class T>
  void mm(const uint16_t* x, const uint16_t* w, T* out, int m, int n, int k,
          int split, cudaStream_t stream) {
    auto* dst = split == 1 ? out : reinterpret_cast<T*>(partials);
    const dim3 grid(n/64, m/64, split);
    if (CSA_PROJECTION && k % (64 * split) == 0)
      project_matrix<CSA_PROJECTION == 2><<<grid, 128, 0, stream>>>(x, w, dst, n, k);
    else
      project<<<grid, 128, 0, stream>>>(x, w, dst, n, k);
    if (split > 1)
      reduce_parts<<<m*n/256, 256, 0, stream>>>(dst, out, m*n, split);
  }

  template <int D>
  void compress(const Compressor& p, cudaStream_t stream) {
    mm(hidden, p.w, projection, rows, 4*D, 4096, batch == 1 ? 2 : 1, stream);
    pool<D><<<rows/4, D, 0, stream>>>(projection, p.previous, p.bias, grouped);
    transform<D, true, true><<<rows/4, 128, 0, stream>>>(
        grouped, p.gain, group_cos, group_sin, 1, 256);
  }

 public:
  // Per-request page numbers index independent, contiguous pools.
  static constexpr int main_pages = 18;
  uint8_t *q_idx, *k_idx, *pool_main, *pool_extra;
  uint16_t* aq;
  int32_t *table_main, *table_extra;
  float *weights, *sink;

  State(const std::string& directory, int requests, int final_tokens)
      : root(directory), batch(requests), length(final_tokens), rows(requests * 1024),
        nc(final_tokens / 4) {
    if ((batch != 1 && batch != 32) || (length != 131072 && length != 262144))
      throw std::runtime_error("Expected E1 B1/B32 Q1024 with final length 128K or 256K");
    hidden = load<uint16_t>("hidden", rows * 4096);
    q_a = load<uint16_t>("q_a", 1024 * 4096);
    q_b = load<uint16_t>("q_b", 32768 * 1024);
    kv = load<uint16_t>("kv", 512 * 4096);
    q_index = load<uint16_t>("q_index", 8192 * 1024);
    head_weights = load<uint16_t>("head_weights", 64 * 4096);
    hadamard = load<uint16_t>("hadamard", 128 * 128);
    sink = load<float>("sink", 64);
    gain1024 = load<float>("gain_1024", 1024);
    rope_cos = load<float>("rope_cos", 1024 * 32);
    rope_sin = load<float>("rope_sin", 1024 * 32);
    group_cos = load<float>("group_rope_cos", 256 * 32);
    group_sin = load<float>("group_rope_sin", 256 * 32);
    c128 = compressor(128);
    c512 = compressor(512);
    latent = mem.alloc<uint16_t>(rows * 1024);
    local = mem.alloc<uint16_t>(rows * 512);
    idx = mem.alloc<uint16_t>(rows * 8192);
    rotated = mem.alloc<uint16_t>(rows * 8192);
    grouped = mem.alloc<uint16_t>(rows / 4 * 512);
    head = mem.alloc<uint16_t>(rows * 64);
    projection = mem.alloc<float>(rows * 2048);
    partials = batch == 1 ? mem.alloc<float>(2 * rows * 2048) : nullptr;
    q_idx = mem.alloc<uint8_t>(rows * 64 * 68);
    k_idx = mem.alloc<uint8_t>(batch * nc * 68);
    aq = mem.alloc<uint16_t>(rows * 32768);
    table_main = mem.alloc<int32_t>(batch * (length / 64));
    table_extra = mem.alloc<int32_t>(batch * (nc / 64));
    pool_main = mem.alloc<uint8_t>(batch * main_pages * page_bytes);
    pool_extra = mem.alloc<uint8_t>(batch * (nc / 64) * page_bytes);
    weights = mem.alloc<float>(rows * 64);
    for (int b = 0; b < batch; ++b) {
      load_history(b, "main", length/64, main_pages, 16, table_main, pool_main);
      load_history(b, "extra", nc/64, nc/64, 4, table_extra, pool_extra);
      auto keys = read_exact<uint8_t>(request_dir(root, b) + "k_idx.bin", nc * 68);
      std::fill_n(keys.end() - 256*68, 256*68, 0xa5);
      check(cudaMemcpy(k_idx + b * nc * 68, keys.data(), keys.size(), cudaMemcpyHostToDevice));
    }
  }

 private:
  void latent_query(cudaStream_t stream) {
    mm(hidden, q_a, latent, rows, 1024, 4096, 1, stream);
    transform<1024, true, false><<<rows, 128, 0, stream>>>(
        latent, gain1024, nullptr, nullptr, 1, 1024);
  }

  void attention_inputs(cudaStream_t stream) {
    mm(latent, q_b, aq, rows, 32768, 1024, 1, stream);
    transform<512, true, true><<<rows*64, 128, 0, stream>>>(
        aq, c512.gain, rope_cos, rope_sin, 64, 1024);
    mm(hidden, kv, local, rows, 512, 4096, batch == 1 ? 2 : 1, stream);
    transform<512, true, true><<<rows, 128, 0, stream>>>(
        local, c512.gain, rope_cos, rope_sin, 1, 1024);
  }

  void index_inputs(cudaStream_t stream) {
    mm(latent, q_index, rotated, rows, 8192, 1024, 1, stream);
    transform<128, false, true><<<rows*64, 128, 0, stream>>>(
        rotated, c128.gain, rope_cos, rope_sin, 64, 1024);
    // The normalized Sylvester Hadamard matrix equals its transpose.
    mm(rotated, hadamard, idx, rows*64, 128, 128, 1, stream);
    pack_index<<<rows*64, 128, 0, stream>>>(idx, q_idx, 1024*64, 1024*64);
    mm(hidden, head_weights, head, rows, 64, 4096, batch == 1 ? 8 : 1, stream);
    scale_heads<<<rows*64/256, 256, 0, stream>>>(head, weights);
  }

  void append_compressed(cudaStream_t stream) {
    compress<512>(c512, stream);
    append<<<rows/4, 256, 0, stream>>>(grouped, pool_extra, table_extra, 256, nc, nc/64);
  }

  void append_index(cudaStream_t stream) {
    compress<128>(c128, stream);
    mm(grouped, hadamard, idx, rows/4, 128, 128, 1, stream);
    pack_index<<<rows/4, 128, 0, stream>>>(idx, k_idx, 256, nc);
  }

  void append_local(cudaStream_t stream) {
    append<<<rows, 256, 0, stream>>>(local, pool_main, table_main, 1024, length, main_pages);
  }

 public:
  // Keep the original order as a control. The split path reuses grouped,
  // projection, partials and idx on one stream. Only q_idx, k_idx and weights
  // may be read by the independent scanner between the two calls.
  void launch(cudaStream_t stream) {
    latent_query(stream);
    attention_inputs(stream);
    index_inputs(stream);
    append_compressed(stream);
    append_index(stream);
    append_local(stream);
    check(cudaGetLastError());
  }

  void launch_index(cudaStream_t stream) {
    latent_query(stream);
    index_inputs(stream);
    append_index(stream);
    check(cudaGetLastError());
  }

  void launch_attention_inputs(cudaStream_t stream) {
    attention_inputs(stream);
    append_compressed(stream);
    append_local(stream);
    check(cudaGetLastError());
  }
};

}  // namespace csa::prep
