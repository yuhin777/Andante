// Pointer-chasing L1, L2, and DRAM latency calibration probe for SM120 boards.
// Compile with: nvcc -O3 -arch=sm_120a mem-latency-probe.cu -o mem_latency_probe
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void ck(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

__global__ void chase_l1(const uint32_t* __restrict__ next, int hops, uint64_t* out) {
  if (threadIdx.x != 0) return;
  uint32_t idx = 0;
  #pragma unroll 1
  for (int i = 0; i < hops; ++i) {
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(next + idx));
  }
  uint64_t t0, t1;
  asm volatile("bar.sync 0; mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
  #pragma unroll 1
  for (int i = 0; i < hops; ++i) {
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(idx) : "l"(next + idx));
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) : "r"(idx) : "memory");
  out[0] = t1 - t0;
  out[1] = idx;
}

__global__ void chase_l2(const uint32_t* __restrict__ next, int hops, uint64_t* out) {
  if (threadIdx.x != 0) return;
  uint32_t idx = 0;
  #pragma unroll 1
  for (int i = 0; i < hops; ++i) {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(next + idx));
  }
  uint64_t t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) : "r"(idx) : "memory");
  #pragma unroll 1
  for (int i = 0; i < hops; ++i) {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(next + idx));
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) : "r"(idx) : "memory");
  out[0] = t1 - t0;
  out[1] = idx;
}

__global__ void chase_dram(const uint32_t* __restrict__ next, int tlb_touch_stride, int tlb_count, int hops, uint64_t* out) {
  if (threadIdx.x != 0) return;
  uint32_t sink = 0;
  if (tlb_touch_stride > 0) {
    #pragma unroll 1
    for (int i = 0; i < tlb_count; ++i) {
      uint32_t v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(next + static_cast<size_t>(i) * tlb_touch_stride + 512));
      sink ^= v;
    }
  }
  uint32_t idx = (sink & 0);
  uint64_t t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) : "r"(idx) : "memory");
  #pragma unroll 1
  for (int i = 0; i < hops; ++i) {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(next + idx));
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) : "r"(idx) : "memory");
  out[0] = t1 - t0;
  out[1] = idx ^ sink;
}

static void build_cycle(std::vector<uint32_t>& buf, size_t stride_words, size_t count) {
  std::vector<uint32_t> perm(count);
  for (size_t i = 0; i < count; ++i) perm[i] = static_cast<uint32_t>(i);
  uint64_t rng = 0x5080cafe12345678ULL;
  for (size_t i = count - 1; i > 0; --i) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    size_t j = static_cast<size_t>((rng >> 32) % (i + 1));
    uint32_t tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  for (size_t i = 0; i < count; ++i) {
    uint32_t cur = perm[i];
    uint32_t nxt = perm[(i + 1) % count];
    buf[static_cast<size_t>(cur) * stride_words] = static_cast<uint32_t>(static_cast<size_t>(nxt) * stride_words);
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s {l1|l2|dram|dram_notlb} REPEATS\n", argv[0]);
    return 2;
  }
  const char* mode = argv[1];
  int reps = std::atoi(argv[2]);
  size_t bytes = 0, stride_words = 0, count = 0;
  int hops = 512;
  if (std::strcmp(mode, "l1") == 0) {
    bytes = 8 * 1024;
    stride_words = 8;
    count = 256;
  } else if (std::strcmp(mode, "l2") == 0) {
    bytes = 4 * 1024 * 1024;
    stride_words = 2048;
    count = 512;
  } else {
    bytes = 128ULL * 1024 * 1024;
    stride_words = 65536;
    count = 512;
  }
  std::vector<uint32_t> host(bytes / sizeof(uint32_t), 0);
  build_cycle(host, stride_words, count);
  uint32_t* d_next = nullptr;
  uint64_t* d_out = nullptr;
  ck(cudaMalloc(&d_next, bytes));
  ck(cudaMalloc(&d_out, 2 * sizeof(uint64_t)));
  ck(cudaMemcpy(d_next, host.data(), bytes, cudaMemcpyHostToDevice));
  for (int r = 0; r < reps; ++r) {
    if (std::strcmp(mode, "l1") == 0) {
      chase_l1<<<1, 32>>>(d_next, hops, d_out);
    } else if (std::strcmp(mode, "l2") == 0) {
      chase_l2<<<1, 32>>>(d_next, hops, d_out);
    } else if (std::strcmp(mode, "dram") == 0) {
      chase_dram<<<1, 32>>>(d_next, static_cast<int>(stride_words), static_cast<int>(count), hops, d_out);
    } else {
      chase_dram<<<1, 32>>>(d_next, 0, 0, hops, d_out);
    }
    ck(cudaDeviceSynchronize());
    uint64_t h_out[2];
    ck(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    std::printf("PROBE %s %d hops=%d total_cyc=%llu cyc_per_load=%.3f sink=%llu\n",
                mode, r, hops, static_cast<unsigned long long>(h_out[0]),
                static_cast<double>(h_out[0]) / hops,
                static_cast<unsigned long long>(h_out[1]));
  }
  ck(cudaFree(d_next));
  ck(cudaFree(d_out));
  return 0;
}
