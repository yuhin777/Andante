// An exact-valued input isolates matrix layout, stage reuse and split offsets.
// All FP32 products and partial sums are integers within the exact range.
#include "prepare.cuh"
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace csa::prep;

template<class T> T convert(float value) {
  if constexpr (std::is_same_v<T, float>) return value;
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template<class T> void run(int variant, int m, int n, int k, int splits) {
  Allocations mem;
  std::mt19937 rng(1234);
  std::vector<int> x(m*k), w(n*k);
  auto upload = [&](std::vector<int>& v) {
    std::vector<uint16_t> data;
    for (auto& a : v) {
      a = int(rng() % 9) - 4;
      data.push_back(convert<uint16_t>(a));
    }
    auto p = mem.alloc<uint16_t>(v.size());
    check(cudaMemcpy(p, data.data(), data.size()*2, cudaMemcpyHostToDevice));
    return p;
  };
  auto dx = upload(x);
  auto dw = upload(w);
  std::vector<T> result(m*n*splits);
  auto out = mem.alloc<T>(result.size());
  check(cudaMemset(out, 0xff, result.size()*sizeof(T)));
  const dim3 grid(n/64, m/64, splits);
  if (variant == 0) project<<<grid,128>>>(dx, dw, out, n, k);
  if (variant == 1) project_matrix<false><<<grid,128>>>(dx, dw, out, n, k);
  if (variant == 2) project_matrix<true><<<grid,128>>>(dx, dw, out, n, k);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(result.data(), out, result.size()*sizeof(T), cudaMemcpyDeviceToHost));
  const int part = k/splits;
  for (int s = 0; s < splits; ++s)
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        int expected = 0;
        for (int t = s*part; t < (s+1)*part; ++t)
          expected += x[i*k+t] * w[j*k+t];
        if (result[(s*m+i)*n+j] != convert<T>(expected))
          throw std::runtime_error("projection mismatch at split " + std::to_string(s) +
                                   " row " + std::to_string(i) + " column " + std::to_string(j));
      }
  std::cout << "PASS variant=" << variant << " m=" << m << " n=" << n << " k=" << k
            << " splits=" << splits << " bytes=" << sizeof(T) << "\n";
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 7) throw std::runtime_error("usage: projection VARIANT M N K SPLITS bf16|fp32");
  const int variant = std::stoi(argv[1]), m = std::stoi(argv[2]), n = std::stoi(argv[3]);
  const int k = std::stoi(argv[4]), splits = std::stoi(argv[5]);
  if (variant < 0 || variant > 2 || m < 64 || m > 1024 || n < 64 || n > 1024 ||
      m%64 || n%64 || splits < 1 || splits > 8 || k < 64 || k > 4096 || k%(64*splits))
    throw std::runtime_error("unsupported test shape");
  const std::string dtype(argv[6]);
  if (dtype == "bf16") run<uint16_t>(variant, m, n, k, splits);
  else if (dtype == "fp32") run<float>(variant, m, n, k, splits);
  else throw std::runtime_error("invalid output type");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
