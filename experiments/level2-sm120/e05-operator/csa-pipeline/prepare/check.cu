// Build with nvcc -O3 -std=c++17 -arch=sm_120 check.cu -o check.
// Usage: ./check SHAPE_DIR BATCH FINAL_TOKENS [DUMP_DIR]
#include "prepare.cuh"
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {

template <class T>
double decode(T x) {
  if constexpr (std::is_same_v<T, uint16_t>) {
    float v;
    uint32_t u = static_cast<uint32_t>(x) << 16;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }
  return x;
}

template <class T>
size_t compare(const std::string& request, const std::string& dump, const char* label,
               const T* device, size_t n) {
  const auto ref = csa::prep::read_exact<T>(request + label + ".bin", n);
  std::vector<T> actual(n);
  csa::prep::check(cudaMemcpy(actual.data(), device, n*sizeof(T), cudaMemcpyDeviceToHost));
  if (!dump.empty()) {
    std::ofstream file(dump + "/" + label + ".bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(actual.data()), n*sizeof(T));
    if (!file) throw std::runtime_error("Cannot write " + dump);
  }
  size_t different = 0;
  double max_abs = 0, err = 0, denom = 0;
  for (size_t i = 0; i < n; ++i) {
    if (std::memcmp(&ref[i], &actual[i], sizeof(T)) == 0) continue;
    if (different < 3)
      std::cerr << label << "[" << i << "] expected " << decode(ref[i]) << " got "
                << decode(actual[i]) << "\n";
    ++different;
    const double diff = std::abs(decode(ref[i]) - decode(actual[i]));
    max_abs = std::max(max_abs, diff);
    err += diff * diff;
  }
  std::cout << label << " mismatches=" << different << "/" << n;
  if constexpr (!std::is_same_v<T, uint8_t>) {
    for (auto v : ref) denom += decode(v) * decode(v);
    std::cout << " max_abs=" << max_abs << " relative_l2=" << std::sqrt(err / denom);
  }
  std::cout << "\n";
  return different;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 2;
  const std::string dir = argv[1];
  const int batch = std::stoi(argv[2]), length = std::stoi(argv[3]);
  if (batch != 1 && argc == 5) return 2;
  const std::string dump = argc == 5 ? argv[4] : "";
  csa::prep::State state(dir, batch, length);
  cudaStream_t s;
  csa::prep::check(cudaStreamCreate(&s));
  if (std::getenv("CSA_CHECK_INDEX_FIRST")) {
    state.launch_index(s);
    state.launch_attention_inputs(s);
  } else {
    state.launch(s);
  }
  csa::prep::check(cudaStreamSynchronize(s));
  csa::prep::check(cudaStreamDestroy(s));
  size_t bad = 0;
  for (int b = 0; b < batch; ++b) {
    std::cout << "request=" << b << "\n";
    auto request = csa::prep::request_dir(dir, b);
    auto tensor = [&](const char* label, auto* ptr, size_t n) {
      bad += compare(request, dump, label, ptr + b*n, n);
    };
    tensor("q_idx", state.q_idx, 1024*64*68);
    tensor("k_idx", state.k_idx, length/4*68);
    tensor("weights", state.weights, 1024*64);
    tensor("aq", state.aq, 1024*64*512);
    tensor("pool_main", state.pool_main, state.main_pages*csa::prep::page_bytes);
    tensor("pool_extra", state.pool_extra, length/256*csa::prep::page_bytes);
  }
  std::cout << "strict_parity=" << (bad == 0 ? "PASS" : "FAIL") << "\n";
  return bad == 0 ? 0 : 1;
}
