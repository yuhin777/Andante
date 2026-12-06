// Small exact-valued control for checking the preparation PTX on FlashGPU-Sim.
#include "prepare.cuh"
#include <cmath>
#include <iostream>

using namespace csa::prep;

template <class T>
T* fill(Allocations& mem, size_t n, T value) {
  auto* p = mem.alloc<T>(n);
  const std::vector<T> v(n, value);
  check(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template <class T>
void expect(const T* p, size_t n, T value, const char* label) {
  std::vector<T> v(n);
  check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    if (v[i] != value) {
      std::cerr << label << "[" << i << "] expected " << +value << " got " << +v[i] << "\n";
      throw std::runtime_error("preparation control mismatch");
    }
  }
}

int main() {
  Allocations mem;
  auto* input = fill<uint16_t>(mem, 64*64, 0x3f80);
  auto* parts = mem.alloc<uint16_t>(2*64*64);
  auto* output = mem.alloc<uint16_t>(64*64);
  project<<<dim3(1,1,2), 128>>>(input, input, parts, 64, 64);
  reduce_parts<<<16, 256>>>(parts, output, 64*64, 2);
  expect<uint16_t>(output, 64*64, 0x4280, "split GEMM");
  auto* one = fill<float>(mem, 1024, 1.f);
  auto* zero = fill<float>(mem, 1024, 0.f);
  transform<1024, true, false><<<1, 128>>>(output, one, nullptr, nullptr, 1, 1024);
  transform<512, true, true><<<1, 128>>>(output, one, one, zero, 1, 1024);
  expect<uint16_t>(output, 1024, 0x3f80, "normalization");
  auto* pooled = mem.alloc<uint16_t>(128);
  auto* previous = fill<float>(mem, 4*512, 1.f);
  auto* bias = fill<float>(mem, 4*256, 0.f);
  pool<128><<<1, 128>>>(previous, previous, bias, pooled);
  expect<uint16_t>(pooled, 128, 0x3f80, "compression");
  auto* packed = mem.alloc<uint8_t>(68);
  pack_index<<<1, 128>>>(pooled, packed, 1, 1);
  expect<uint8_t>(packed, 64, 0x66, "E2M1");
  expect<uint8_t>(packed + 64, 4, 125, "E8M0");
  auto* cache = mem.alloc<uint8_t>(page_bytes);
  auto* table = fill<int32_t>(mem, 1, 0);
  append<<<1, 256>>>(output, cache, table, 64, 64, 1);
  expect<uint8_t>(cache, 448, 0x78, "E4M3");
  expect<uint16_t>(reinterpret_cast<uint16_t*>(cache + 448), 64, 0x3f80, "BF16 tail");
  expect<uint8_t>(cache + 64*576, 7, 119, "cache scale");
  expect<uint8_t>(cache + 64*576 + 7, 1, 0, "cache padding");
  // Vary every output row and column. A signed identity on the right
  // catches incorrect MMA fragment indexing and FP32 split accumulation.
  std::vector<uint16_t> matrix(64*64), identity(64*64);
  std::vector<float> expected(64*64);
  for (int i = 0; i < 64; ++i) {
    identity[i*64+i] = i % 2 ? 0xbf80 : 0x3f80;
    for (int j = 0; j < 64; ++j) {
      const int index = i*64+j;
      const uint16_t bits = 0x3e80 + ((i*31 + j*17) % 256);
      matrix[index] = bits;
      expected[index] = std::ldexp(1.f + (bits & 127) / 128.f, (bits >> 7) - 127)
                        * (j % 2 ? -1.f : 1.f);
    }
  }
  auto* right = mem.alloc<uint16_t>(64*64);
  check(cudaMemcpy(input, matrix.data(), matrix.size()*2, cudaMemcpyHostToDevice));
  check(cudaMemcpy(right, identity.data(), identity.size()*2, cudaMemcpyHostToDevice));
  auto* fp32 = mem.alloc<float>(2*64*64);
  auto* result = mem.alloc<float>(64*64);
  project<<<dim3(1,1,2), 128>>>(input, right, fp32, 64, 64);
  reduce_parts<<<16, 256>>>(fp32, result, 64*64, 2);
  std::vector<float> got(64*64);
  check(cudaMemcpy(got.data(), result, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
  if (got != expected) throw std::runtime_error("FP32 signed identity mismatch");

  auto* projected = fill<float>(mem, 4*2048, 3.f);
  auto* prior = fill<float>(mem, 4*2048, 1.f);
  auto* bias512 = fill<float>(mem, 4*1024, 0.f);
  // Equal logits guarantee a mean of two over four prior and four new rows.
  for (int t = 0; t < 4; ++t)
    check(cudaMemcpy(projected + t*2048 + 1024, one, 1024*sizeof(float), cudaMemcpyDeviceToDevice));
  pool<512><<<1, 512>>>(projected, prior, bias512, output);
  expect<uint16_t>(output, 512, 0x4000, "overlapping window");
  transform<128, false, true><<<1, 128>>>(output, one, zero, one, 1, 1024);
  std::vector<uint16_t> rotary(128);
  check(cudaMemcpy(rotary.data(), output, 128*2, cudaMemcpyDeviceToHost));
  for (int i = 0; i < 128; ++i) {
    const uint16_t target = (i >= 64 && !(i & 1)) ? 0xc000 : 0x4000;
    if (rotary[i] != target) throw std::runtime_error("RoPE lane mismatch");
  }
  transform<128, true, true><<<1, 128>>>(output, one, zero, one, 1, 256);
  expect<uint16_t>(output, 64, 0x3f80, "normalized prefix");
  expect<uint16_t>(output + 64, 64, 0xbf80, "double rotation");
  scale_heads<<<1, 256>>>(output, result);
  expect<float>(result, 64, 0.01104736328125f, "head weight");
  expect<float>(result + 64, 64, -0.01104736328125f, "negative head weight");
  check(cudaGetLastError());
  std::cout << "Preparation smoke PASS\n";
}
