// Native-only entry points for CUDA graph capture on the caller's PyTorch streams.
#define CSA_PACKED_LIBRARY
#define CSA_WITH_PREP
#include "../packed.cu"

namespace {
struct Control {
  const int length, keys;
  Inputs in;
  Results result;
  csa::prep::Allocations mem;
  uint32_t *visible;
  csa::CsaNativeWorkspace scratch[2];
  uint8_t *q, *qs, *k, *ks;

  Control(const char *root, int tokens, void **p)
      : length(tokens), keys(tokens / 4), in(root, 1, tokens),
        result{static_cast<uint32_t *>(p[0]), nullptr, static_cast<int *>(p[1]),
               static_cast<int *>(p[2]), static_cast<int *>(p[3]), static_cast<int *>(p[4]),
               static_cast<uint16_t *>(p[5]), static_cast<float *>(p[6])},
        q(static_cast<uint8_t *>(p[7])), qs(static_cast<uint8_t *>(p[8])),
        k(static_cast<uint8_t *>(p[9])), ks(static_cast<uint8_t *>(p[10])) {
    // State still owns its original allocation. Write weights directly to the
    // caller's buffer, which lives until all graphs and this Control retire.
    in.weights = static_cast<float *>(p[11]);
    visible = mem.alloc<uint32_t>(chunk);
    std::vector<uint32_t> count(chunk);
    for (int r = 0; r < chunk; ++r) count[r] = (length - chunk + r + 1) / 4;
    csa::prep::check(cudaMemcpy(visible, count.data(), chunk * sizeof(uint32_t),
                                cudaMemcpyHostToDevice));
    for (auto &s : scratch)
      s = {mem.alloc<float>(size_t(chunk) * keys),
           mem.alloc<uint64_t>(8 * 32 * CSA_TOPK), mem.alloc<uint32_t>(8 * 32), keys};
    // The shipping selector stores resident historical keys and scales separately.
    split(in.k_idx, k, ks, keys - chunk / 4, nullptr);
    csa::prep::check(cudaDeviceSynchronize());
  }

  static void split(const uint8_t *src, uint8_t *data, uint8_t *scale,
                    int rows, cudaStream_t s) {
    csa::prep::check(cudaMemcpy2DAsync(data, 64, src, CSA_REC_B, 64, rows,
                                      cudaMemcpyDeviceToDevice, s));
    csa::prep::check(cudaMemcpy2DAsync(scale, 4, src + 64, CSA_REC_B, 4, rows,
                                      cudaMemcpyDeviceToDevice, s));
  }
};
}  // namespace

extern "C" void *open_control(const char *root, int length, void **buffers) try {
  return new Control(root, length, buffers);
} catch (const std::exception &e) {
  std::fprintf(stderr, "control setup: %s\n", e.what());
  return nullptr;
}

extern "C" void close_control(void *handle) { delete static_cast<Control *>(handle); }

extern "C" int prepare_control(void *handle, cudaStream_t s, int separate_scales) try {
  auto *c = static_cast<Control *>(handle);
  auto &in = c->in;
  in.launch(s);
  if (separate_scales) {
    const int first = c->keys - chunk / 4;
    Control::split(in.q_idx, c->q, c->qs, chunk * CSA_H_IDX, s);
    Control::split(in.k_idx + first * CSA_REC_B, c->k + first * 64, c->ks + first * 4,
                   chunk / 4, s);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "control preparation: %s\n", e.what());
  return -1;
}

extern "C" int select_control(void *handle, cudaStream_t s, int start, int rows, int lane) {
  auto *c = static_cast<Control *>(handle);
  auto &in = c->in;
  csa::csa_launch_native_producer(s, 0, rows, (c->length - chunk + start + rows) / 4, 0,
      in.q_idx + start * CSA_H_IDX * CSA_REC_B, in.k_idx, in.weights + start * CSA_H_IDX,
      c->visible + start, c->result.ids + start * CSA_TOPK, nullptr, 1, c->scratch[lane]);
  return cudaGetLastError();
}

extern "C" int map_control(void *handle, cudaStream_t s, int start, int rows) {
  auto *c = static_cast<Control *>(handle);
  map_ready<<<rows, 256, 0, s>>>(c->result, c->in.table_main, c->in.table_extra,
                                c->length, start, 0, 1, false);
  return cudaGetLastError();
}

extern "C" int attend_control(void *handle, cudaStream_t s, int start, int rows) {
  auto *c = static_cast<Control *>(handle);
  auto &in = c->in;
  auto &r = c->result;
  return launch_packed_attention(in.aq + start * head_elems, in.pool_main,
      r.local + start * CSA_WINDOW, in.pool_extra, r.extra + start * CSA_TOPK,
      r.lengths + start, r.counts + start, in.sink, r.out + start * head_elems,
      r.lse + start * CSA_H_Q, rows, s);
}
