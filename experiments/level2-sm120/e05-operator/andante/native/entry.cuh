// Unmarked consumer. All IDs are ready before the native control starts.
// Only the simulator implements submit and wave status. Never run markers on a GPU.
#include <cooperative_groups.h>

using Tick = unsigned long long;
struct Input {
  const int* ids;
  const uint16_t* q;
  const int* local_pages;
  const int* extra_pages;
  const uint8_t* local_kv;
  const uint8_t* extra_kv;
  const float* sink;
  int* mapped;
  uint16_t* out;
  float* lse;
  Tick* times;
  int length;
};

constexpr int tiles = 4096, sms = 170;
constexpr int scratch = (andante::Layout::TOTAL + 127) / 128 * 128;
constexpr int shared = (scratch + sizeof(andante::Descriptor) + 255) / 256 * 256;
static_assert(sizeof(andante::Tile) <= 256 && shared <= 101376);
#if WITH_SCHEDULE
constexpr int entries = 26 * sms;
static_assert(tiles * sizeof(andante::Tile) + entries * sizeof(andante::Tile*) <= tiles * 256);
#endif

__global__ void build(Input a, andante::Tile* table) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if WITH_SCHEDULE
  if (i < entries) {
    auto schedule = reinterpret_cast<const andante::Tile**>(table + tiles);
    schedule[i] = i < tiles ? table + i : nullptr;
  }
#endif
  if (i >= tiles) return;
  const int pair = i / 2, req = pair % 32;
  const int row = pair / 32 * 16 + (i % 2) * 8;
  const int pos = req * 1024 + row;
  andante::Tile tile{};
  tile.scan.position = a.length - 1024 + row;
  tile.scan.output = reinterpret_cast<uint64_t>(a.ids + size_t(pos) * 512);
  tile.scan.stride = 2048;
  tile.scan.valid_rows = 8;
  tile.query = a.q + size_t(pos) * 32768;
  tile.local_pages = a.local_pages + req * (a.length / 64);
  tile.compressed_pages = a.extra_pages + req * (a.length / 256);
  tile.local_kv = a.local_kv;
  tile.compressed_kv = a.extra_kv;
  tile.sink = a.sink;
  tile.mapped = a.mapped + size_t(pos) * 640;
  tile.output = a.out + size_t(pos) * 32768;
  tile.lse = a.lse + size_t(pos) * 64;
  table[i] = tile;
}

__global__ void __launch_bounds__(384, 1) control(Input a, const andante::Tile* table) {
  using namespace andante;
  extern __shared__ __align__(128) char storage[];
  auto sm = Shared::init(storage);
  if (threadIdx.x == 256) {
    BulkReady::init_slots<panels>(sm.mbar_kv(0));
    proxy_fence();
  }
  __syncthreads();
#if EARLY_CAP
  if (threadIdx.x < MATH_THREADS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  else
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
#endif
  Cursor<panels> cursor;
  auto* counts = reinterpret_cast<int*>(storage + scratch) + 1;
#if WITH_SCHEDULE
  // Diagnostic control for descriptor traffic and loop-carried pointers.
  // All IDs exist already. A local row check replaces simulated admission.
  auto grid = cooperative_groups::this_grid();
  auto schedule = reinterpret_cast<const Tile* const*>(table + tiles);
  auto descriptor = reinterpret_cast<Descriptor*>(storage + scratch);
  auto result = reinterpret_cast<volatile unsigned*>(descriptor);
  const Tile* previous = nullptr;
#pragma unroll 1
  for (unsigned w = 0; w < 26; ++w) {
    const Tile* current = schedule[w * sms + blockIdx.x];
    unsigned admit = 0;
    if (current) {
      if (threadIdx.x == 256) *descriptor = current->scan;
      __syncthreads();
      if (threadIdx.x == 256) *result = descriptor->valid_rows != 8;
      __syncthreads();
      admit = *result;
    }
    if (previous && admit == 0) consume(*previous, sm, counts, cursor);
    grid.sync();
    previous = current;
  }
#elif CTA_PER_TILE
  const int i = blockIdx.x / CTA_PER_TILE;
  consume(table[i], sm, counts, cursor);
#else
  auto grid = cooperative_groups::this_grid();
  const int j = blockIdx.x;
  grid.sync();
#pragma unroll 1
  for (int wave = 0; wave < 25; ++wave) {
    const int i = wave * sms + j;
#if RECORD
    Tick* log = a.times + i * 36;
    if (!threadIdx.x) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      log[0] = smid;
      log[1] = clock64();
    }
    if (i < tiles) consume(table[i], sm, counts, cursor, log + 2);
    if (!threadIdx.x) log[34] = clock64();
#else
    if (i < tiles) consume(table[i], sm, counts, cursor);
#endif
#if LOCAL_ONLY
    __syncthreads();
#else
    grid.sync();
#endif
#if RECORD
    if (!threadIdx.x) log[35] = clock64();
#endif
  }
#endif
}

extern "C" int launch(void** args, int length, cudaStream_t stream, int* info) {
  Input input{static_cast<const int*>(args[0]), static_cast<const uint16_t*>(args[1]),
              static_cast<const int*>(args[2]), static_cast<const int*>(args[3]),
              static_cast<const uint8_t*>(args[4]), static_cast<const uint8_t*>(args[5]),
              static_cast<const float*>(args[6]), static_cast<int*>(args[7]),
              static_cast<uint16_t*>(args[8]), static_cast<float*>(args[9]),
              static_cast<Tick*>(args[10]), length};
  auto* table = static_cast<andante::Tile*>(args[11]);
  auto err = cudaFuncSetAttribute(control, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (err != cudaSuccess) return int(err);
  cudaFuncAttributes attr;
  err = cudaFuncGetAttributes(&attr, control);
  if (err != cudaSuccess) return int(err);
  info[0] = attr.numRegs;
  info[1] = attr.localSizeBytes;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(info + 2, control, 384, shared);
  if (err != cudaSuccess || info[2] != 1) return err == cudaSuccess ? -1 : int(err);
#if WITH_SCHEDULE
  build<<<(entries + 127) / 128, 128, 0, stream>>>(input, table);
#else
  build<<<32, 128, 0, stream>>>(input, table);
#endif
  if ((err = cudaGetLastError()) != cudaSuccess) return int(err);
  void* argv[] = {&input, &table};
#if CTA_PER_TILE
  return int(cudaLaunchKernel(reinterpret_cast<const void*>(control), tiles * CTA_PER_TILE,
                              384, argv, shared, stream));
#else
  return int(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(control), dim3(sms),
                                         dim3(384), argv, shared, stream));
#endif
}
