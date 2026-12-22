// A separate 84-CTA address replay on both devices. Each warp interprets
// one ordered logical ID at a time, before backend-specific mapping.
__device__ __constant__ const uint4 *records;
__device__ __constant__ const unsigned *ids;
__device__ __constant__ unsigned words;

__device__ unsigned gather_winners(int split) {
  constexpr unsigned warps = threads / 32;
  unsigned first = (blockIdx.x - split) * warps * unroll + threadIdx.x/32;
  unsigned stride = (sms - split) * warps * unroll;
  unsigned sum = 0;
  for (unsigned j = first; j < words; j += stride) {
    #pragma unroll
    for (int k = 0; k < unroll; ++k) {
      unsigned idx = j + k * warps;
      if (idx < words) {
        unsigned r = ids[idx];
        sum += read4(records + r*32 + threadIdx.x%32) ^ (k*65537u);
      }
    }
  }
  return sum;
}

struct Winners {
  FILE *file = fopen("ids.bin", "rb");
  uint4 *kv;
  unsigned *index;
  Winners() {
    check(file != nullptr, "missing ordered winners");
    CHECK(cudaMalloc(&kv, sms*cold));
    CHECK(cudaMalloc(&index, 2048*1024*sizeof(unsigned)));
    init<<<1024, threads>>>(kv);
    CHECK(cudaMemcpyToSymbol(records, &kv, sizeof(kv)));
    CHECK(cudaMemcpyToSymbol(ids, &index, sizeof(index)));
  }
  void load(std::istringstream& line) {
    unsigned count;
    check(bool(line >> count) && (count == 524288 || count == 2097152), "ID shape");
    std::vector<unsigned> host(count);
    check(fread(host.data(), sizeof(unsigned), count, file) == count, "incomplete list");
    check(*std::max_element(host.begin(), host.end()) < 1048576, "ID outside history");
    CHECK(cudaMemcpy(index, host.data(), count*sizeof(unsigned), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(words, &count, sizeof(count)));
  }
  ~Winners() {
    check(fgetc(file) == EOF && !ferror(file), "trailing data or read error");
    fclose(file);
    CHECK(cudaFree(kv));
    CHECK(cudaFree(index));
  }
};
