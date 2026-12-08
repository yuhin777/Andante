// Simulator only. Two adjacent one-row scans, followed by the consumer drain.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "tile.h"

using andante::Tile;
extern "C" __global__ void andante_attention(const Tile* const*, unsigned, unsigned,
                                             unsigned long long, unsigned*);

namespace {
constexpr unsigned rows = 2, capacity = 1024, keys = 32768, first = 130048;
constexpr unsigned heads = 64, width = 512, elements = heads * width;
constexpr unsigned topk = 512, window = 128, slots = window + topk;
constexpr unsigned scratch = 98048, smem = 98304;
using std::string;
using std::vector;

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error("CUDA error " + std::to_string(int(e)));
}

// Check each full captured shape, even when only reading its first two rows.
template <class T>
vector<T> read(const string& dir, const char* name, size_t count, size_t prefix = 0) {
  const string file = dir + "/" + name + ".bin";
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != std::streamoff(count * sizeof(T)) || prefix > count)
    throw std::runtime_error("missing or wrong size: " + file);
  vector<T> data(prefix ? prefix : count);
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T)))
    throw std::runtime_error("read failed: " + file);
  return data;
}

template <class T>
T* upload(const vector<T>& data) {
  T* p;
  check(cudaMalloc(&p, data.size() * sizeof(T)));
  check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template <class T>
void save(const char* name, const T* device, vector<T>& data) {
  const string file = string("paired-") + name + ".bin";
  const size_t bytes = data.size() * sizeof(T);
  check(cudaMemcpy(data.data(), device, bytes, cudaMemcpyDeviceToHost));
  std::ofstream out(file, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()), bytes);
  out.close();
  if (!out) throw std::runtime_error("write failed: " + file);
}

uint8_t* pack_keys(const string& dir) {
  const auto k = read<uint8_t>(dir, "k", keys * 64);
  const auto ks = read<uint8_t>(dir, "ks", keys * 4);
  vector<uint8_t> packed(keys / 16 * 1088);
  for (unsigned g = 0; g < keys / 16; ++g) {
    auto* dst = packed.data() + g * 1088;
    std::memcpy(dst, k.data() + g * 1024, 1024);
    std::memcpy(dst + 1024, ks.data() + g * 64, 64);
  }
  return upload(packed);
}

bool exact(const string& dir, const char* name, const int32_t* actual,
           unsigned stride, unsigned n) {
  const auto ref = read<int32_t>(dir, name, capacity * n, rows * n);
  unsigned errors = 0;
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned i = 0; i < n; ++i) {
      const int x = actual[r * stride + i], y = ref[r * n + i];
      if (x != y && ++errors == 1)
        std::fprintf(stderr, "%s row=%u index=%u actual=%d expected=%d\n", name, r, i, x, y);
    }
  }
  std::printf("%s elements=%u mismatches=%u\n", name, rows * n, errors);
  return errors == 0;
}

float bf16_value(uint16_t word) {
  const uint32_t bits = uint32_t(word) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

bool numerical(const string& dir, const vector<uint16_t>& out, const vector<float>& lse) {
  const auto ref = read<uint16_t>(dir, "out", capacity * elements, rows * elements);
  size_t changed = 0, outside = 0, nonfinite = 0;
  double err2 = 0, ref2 = 0, max_abs = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double x = bf16_value(out[i]), y = bf16_value(ref[i]);
    changed += out[i] != ref[i];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      ++nonfinite;
      continue;
    }
    const double error = std::abs(x - y);
    outside += error > 0.005 + 0.03 * std::abs(y);
    err2 += error * error;
    ref2 += y * y;
    max_abs = std::max(max_abs, error);
  }
  const double rel = std::sqrt(ref2 ? err2 / ref2 : err2);
  std::printf("Attention BF16 elements=%zu unequal_bits=%zu max_abs=%.9g relative_rms=%.9g "
              "outside_tolerance=%zu nonfinite=%zu\n", out.size(), changed, max_abs, rel,
              outside, nonfinite);
  // The capture has no LSE reference. Preserve every base-two value for later comparison.
  const size_t bad_lse = std::count_if(lse.begin(), lse.end(), [](float x) {
    return !std::isfinite(x);
  });
  std::printf("LSE elements=%zu nonfinite=%zu\n", lse.size(), bad_lse);
  return !nonfinite && !bad_lse && !outside && rel < 0.05;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2 || !std::getenv("ANDANTE_MANIFEST"))
    throw std::runtime_error("usage under Andante: ANDANTE_MANIFEST=... paired CAPTURE_DIR");
  const string dir = argv[1];
  if (read<int64_t>(dir, "offset", 1)[0] != first ||
      read<int32_t>(dir, "qb", 2) != vector<int32_t>{0, capacity} ||
      read<int32_t>(dir, "kb", 2) != vector<int32_t>{0, keys})
    throw std::runtime_error("unexpected request extent or starting position");

  auto key = pack_keys(dir);
  auto index = upload(read<uint8_t>(dir, "q_index", capacity * 4096, rows * 4096));
  auto scales = upload(read<uint8_t>(dir, "qs", capacity * 256, rows * 256));
  auto weights = upload(read<float>(dir, "weights", capacity * heads, rows * heads));
  auto query = upload(read<uint16_t>(dir, "query", capacity * elements, rows * elements));
  auto local_pages = upload(read<int32_t>(dir, "table_main", 2048));
  auto extra_pages = upload(read<int32_t>(dir, "table_extra", 512));
  auto local_pool = upload(read<uint8_t>(dir, "pool_main", 18 * 64 * 584));
  auto extra_pool = upload(read<uint8_t>(dir, "pool_extra", 512 * 64 * 584));
  auto sink = upload(read<float>(dir, "sink", heads));

  vector<int32_t> ids(rows * topk, -2), mapped(rows * slots, -2);
  vector<uint16_t> output(rows * elements, 0xffff);
  vector<float> lse(rows * heads, std::numeric_limits<float>::quiet_NaN());
  vector<unsigned> status(rows, 2);
  auto winners = upload(ids), address = upload(mapped);
  auto out = upload(output);
  auto logsum = upload(lse);
  auto code = upload(status);

  vector<Tile> host(rows);
  for (unsigned r = 0; r < rows; ++r) {
    andante::Descriptor scan{1, 0, 0, 1, uint64_t(key), uint64_t(index + r * 4096),
                             uint64_t(scales + r * 256), uint64_t(weights + r * heads),
                             uint64_t(winners + r * topk), topk * sizeof(int32_t), first + r,
                             0, 1 - r, keys, 1, 4, 6, 0, 1 + r, 0};
    host[r] = {scan, query + r * elements, local_pages, extra_pages, local_pool, extra_pool,
               sink, address + r * slots, out + r * elements, logsum + r * heads};
  }
  auto tiles = upload(host);
  auto schedule = upload(vector<const Tile*>{tiles, tiles + 1, nullptr, nullptr});
  check(cudaFuncSetAttribute(andante_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  andante_attention<<<rows, 384, smem>>>(schedule, 2, scratch, 1, code);
  check(cudaDeviceSynchronize());

  // Never upload reference outputs. Save raw results even on validation failure.
  save("out", out, output);
  save("lse", logsum, lse);
  save("ids", winners, ids);
  save("mapped", address, mapped);
  save("status", code, status);
  std::printf("Andante status=%u,%u\n", status[0], status[1]);
  bool ok = !status[0] && !status[1];
  ok &= exact(dir, "ids", ids.data(), topk, topk);
  ok &= exact(dir, "local", mapped.data(), slots, window);
  ok &= exact(dir, "extra", mapped.data() + window, slots, topk);
  ok &= numerical(dir, output, lse);
  std::puts(ok ? "PASS Andante paired pilot" : "FAIL Andante paired pilot");
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL %s\n", e.what());
  return 1;
}
