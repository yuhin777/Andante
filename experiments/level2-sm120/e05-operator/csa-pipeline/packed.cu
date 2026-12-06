// Execution-driven CSA with the E1 dual-cache layout. References are host-only
// and read after the last output. Only the Native modes may run on a real GPU.
#include "fixture_io.hpp"
#include "group_plan.hpp"
#include "native_csa.cuh"
#ifdef CSA_WITH_PREP
#include "prepare/prepare.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <iomanip>

cudaError_t launch_packed_attention(uint16_t *, uint8_t *, int32_t *, uint8_t *,
                                    int32_t *, int32_t *, int32_t *, float *,
                                    uint16_t *, float *, int, cudaStream_t);

#ifdef CSA_SHIPPING
void init_shipping(int, int, int, bool, const uint8_t*, const uint8_t*, float*, uint32_t*);
void run_shipping(const uint8_t*, const uint8_t*);
#endif

namespace {
constexpr int chunk = 1024;
constexpr int local_pages = (chunk + CSA_WINDOW) / 64;
constexpr int head_elems = CSA_H_Q * CSA_D_QK;

template <class T>
T *allocate(size_t count) {
  T *p = nullptr;
  check_cuda(cudaMalloc(&p, count * sizeof(T)), "allocate");
  return p;
}

std::string request_dir(const std::string &root, int request) {
  std::ostringstream path;
  path << root << "/request-" << std::setfill('0') << std::setw(3) << request;
  return path.str();
}

#ifndef CSA_WITH_PREP
template <class T>
T *load_requests(const std::string &root, int batch, const char *name, size_t count) {
  T *p = allocate<T>(count * batch);
  for (int b = 0; b < batch; ++b) {
    auto host = read_bin_file<T>(request_dir(root, b) + "/" + name + ".bin", count);
    check_cuda(cudaMemcpy(p + b * count, host.data(), count * sizeof(T),
                          cudaMemcpyHostToDevice), name);
  }
  return p;
}

struct Inputs {
  uint8_t *q_idx, *k_idx, *pool_main, *pool_extra;
  uint16_t *aq;
  int32_t *table_main, *table_extra;
  float *weights, *sink;

  Inputs(const std::string &root, int batch, int length) {
    q_idx = load_requests<uint8_t>(root, batch, "q_idx", chunk * CSA_H_IDX * CSA_REC_B);
    k_idx = load_requests<uint8_t>(root, batch, "k_idx", length / 4 * CSA_REC_B);
    weights = load_requests<float>(root, batch, "weights", chunk * CSA_H_IDX);
    aq = load_requests<uint16_t>(root, batch, "aq", chunk * head_elems);
    pool_main = load_requests<uint8_t>(root, batch, "pool_main", local_pages * 64 * 584);
    pool_extra = load_requests<uint8_t>(root, batch, "pool_extra", length / 4 * 584);
    table_main = load_requests<int32_t>(root, batch, "table_main", length / 64);
    table_extra = load_requests<int32_t>(root, batch, "table_extra", length / 256);
    sink = load_requests<float>(root, 1, "sink", CSA_H_Q);
  }
};
#else
using Inputs = csa::prep::State;
#endif

struct Results {
  uint32_t *ids;
  uint64_t *completion;
  int32_t *local, *extra, *lengths, *counts;
  uint16_t *out;
  float *lse;
  unsigned banks = 2;
};

// A four-row domain has two pairs, each with two independently released tags.
// The two-row mapping uses the primary slot of each pair for the current group.
__device__ unsigned slot_for(unsigned row, unsigned packing) {
  unsigned sub = row % packing;
  if (packing == 2) sub *= 2;
  return (row / packing) * 4 + sub;
}

__device__ __forceinline__ void push_row(andante_b_command_v2 *descs, const uint8_t *q,
                                         const uint8_t *keys, const float *weights,
                                         const uint32_t *visible, Results results, int row,
                                         int i, int group, int packing, int key_count) {
  auto *desc = descs + csa::descriptor_index(i, packing);
  const unsigned slot = slot_for(i, packing);
  const unsigned tag = packing == 4 ? slot % 2 : group % results.banks;
  andante_b_command_v2 cmd{};
  cmd.version = ANDANTE_B_ABI_V2;
  cmd.family = ANDANTE_B_CSA;
  cmd.candidates = visible[row];
  cmd.heads = CSA_H_IDX;
  cmd.k = CSA_TOPK;
  cmd.group = 1;
  cmd.forced_id = -1;
  cmd.generation = row + 1;
  cmd.q = reinterpret_cast<uint64_t>(q + size_t(row) * CSA_H_IDX * CSA_REC_B);
  cmd.keys = reinterpret_cast<uint64_t>(keys + size_t(row / chunk) * key_count * CSA_REC_B);
  cmd.weights = reinterpret_cast<uint64_t>(weights + row * CSA_H_IDX);
  cmd.ids = reinterpret_cast<uint64_t>(results.ids + row * CSA_TOPK);
  cmd.completion = reinterpret_cast<uint64_t>(results.completion + row);
  cmd.expected_readers = 1;
  cmd.slot_tag = ANDANTE_B_SLOT_TAG(group, i, tag);
  csa::csa_write_cmd_v2_cg(desc, cmd);
  csa_membar_gl();
  csa_mmio_ring_push(slot, reinterpret_cast<uint64_t>(desc), true);
}

__global__ void submit(andante_b_command_v2 *descs, const uint8_t *q,
                       const uint8_t *keys, const float *weights,
                       const uint32_t *visible, Results results, int start,
                       int rows, int group, int packing, int key_count,
                       int total, int group_size) {
  const unsigned i = threadIdx.x;
  if (i >= rows) return;
  const int row = start + i;
  if (row == 0) {
    const uint64_t base = reinterpret_cast<uint64_t>(results.out);
    const uint64_t stride = head_elems * sizeof(uint16_t);
    csa_st_cg_u64(reinterpret_cast<uint64_t *>(ANDANTE_B_TRACE_OUT_BEGIN), base);
    csa_st_cg_u64(reinterpret_cast<uint64_t *>(ANDANTE_B_TRACE_OUT_END), base + total * stride);
    const uint64_t group_bytes = group_size ? group_size * stride : ANDANTE_B_TRACE_BY_GENERATION;
    csa_st_cg_u64(reinterpret_cast<uint64_t *>(ANDANTE_B_TRACE_GROUP_BYTES), group_bytes);
    csa_st_cg_u64(reinterpret_cast<uint64_t *>(ANDANTE_B_TRACE_ROW_BYTES), stride);
  }
  push_row(descs, q, keys, weights, visible, results, row, i, group, packing, key_count);
}

__device__ __forceinline__ void map_row(Results result, const int32_t *main_table,
                                        const int32_t *extra_table, int length, int start,
                                        int group, int packing, bool offload) {
  const int row = start + blockIdx.x;
  const int request = row / chunk;
  const int end = length - chunk + row % chunk + 1;
  const int key_count = length / 4;
  const int lane = threadIdx.x;
  __shared__ int valid;
  if (lane == 0) {
    if (offload) {
      uint64_t completion;
      do {
        completion = csa_ld_cg_u64(result.completion + row);
      } while (uint32_t(completion >> 32) != uint32_t(row + 1));
      valid = int(uint32_t(completion));
    } else {
      valid = min(CSA_TOPK, end / 4);
    }
    result.lengths[row] = CSA_WINDOW;
    result.counts[row] = valid;
  }
  if (lane < CSA_WINDOW) {
    const int pos = end - CSA_WINDOW + lane;
    const int page = main_table[request * (length / 64) + pos / 64];
    result.local[row * CSA_WINDOW + lane] = (request * local_pages + page) * 64 + pos % 64;
  }
  __syncthreads();
  for (int i = lane; i < CSA_TOPK; i += blockDim.x) {
    const int index = row * CSA_TOPK + i;
    const uint32_t id = csa_ld_cg_u32(result.ids + index);
    int physical = -1;
    if (i < valid && id < unsigned(end / 4)) {
      int page = extra_table[request * (key_count / 64) + id / 64];
      physical = request * key_count + page * 64 + id % 64;
    }
    result.extra[index] = physical;
  }
  // Only this CTA reads the IDs. Attention subsequently owns the mapped slots.
  __syncthreads();
  if (offload && lane == 0) {
    unsigned slot = slot_for(blockIdx.x, packing);
    unsigned tag = packing == 4 ? slot % 2 : group % result.banks;
    csa_mmio_release(slot / 4, (slot / 2) % 2, tag, row + 1, true);
  }
}

__global__ void map_ready(Results result, const int32_t *main_table,
                          const int32_t *extra_table, int length, int start,
                          int group, int packing, bool offload) {
  map_row(result, main_table, extra_table, length, start, group, packing, offload);
}

__global__ void map_ready_refill(Results result, const int32_t *main_table,
                                 const int32_t *extra_table, int length, int start,
                                 int group, int packing, andante_b_command_v2 *descs,
                                 const uint8_t *q, const uint8_t *keys, const float *weights,
                                 const uint32_t *visible, int next_start, int next_rows,
                                 int next_group, int next_packing) {
  map_row(result, main_table, extra_table, length, start, group, packing, true);
  // Complete lane zero's MMIO release before any warp reuses this pair.
  if (threadIdx.x == 0) csa_membar_gl();
  __syncthreads();
  const int j = threadIdx.x;
  if (j >= next_rows || csa::refill_owner(j, next_packing, gridDim.x, packing) != blockIdx.x)
    return;
  push_row(descs, q, keys, weights, visible, result, next_start + j, j, next_group,
           next_packing, length / 4);
}

template <class T>
std::vector<T> download(const T *p, size_t n) {
  std::vector<T> result(n);
  check_cuda(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return result;
}

void validate(const std::string &root, const std::string &output, int b, int rows,
              int key_count, Results r) {
  const std::string path = request_dir(root, b);
  const std::string dest = request_dir(output, b);
  mkdir_p(dest);
  const size_t first = b * chunk;
  const auto ids = download(r.ids + first * CSA_TOPK, rows * CSA_TOPK);
  const auto local = download(r.local + first * CSA_WINDOW, rows * CSA_WINDOW);
  const auto extra = download(r.extra + first * CSA_TOPK, rows * CSA_TOPK);
  const auto out = download(r.out + first * head_elems, rows * head_elems);
  write_bin_file(dest + "/ids.bin", ids);
  write_bin_file(dest + "/extra.bin", extra);
  write_bin_file(dest + "/local.bin", local);
  write_bin_file(dest + "/out.bin", out);
  auto gold_ids = read_bin_file<uint32_t>(path + "/ref_ids.bin", chunk * CSA_TOPK);
  auto gold_extra = read_bin_file<int32_t>(path + "/ref_extra.bin", chunk * CSA_TOPK);
  auto gold_local = read_bin_file<int32_t>(path + "/ref_local.bin", chunk * CSA_WINDOW);
  auto gold_out = read_bin_file<uint16_t>(path + "/native_out.bin", chunk * head_elems);
  size_t bad_ids = 0, bad_slots = 0, bad_out = 0;
  double max_rel = 0, max_abs = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    bad_ids += ids[i] != gold_ids[i];
    bad_slots += extra[i] != b * key_count + gold_extra[i];
  }
  for (size_t i = 0; i < local.size(); ++i)
    bad_slots += local[i] != b * local_pages * 64 + gold_local[i];
  for (int row = 0; row < rows; ++row) {
    double diff = 0, norm = 0;
    for (int j = 0; j < head_elems; ++j) {
      const int i = row * head_elems + j;
      const double value = bf16_bits_to_f32_host(out[i]);
      const double ref = bf16_bits_to_f32_host(gold_out[i]);
      if (!std::isfinite(value) || !std::isfinite(ref)) throw std::runtime_error("nonfinite output");
      bad_out += out[i] != gold_out[i];
      max_abs = std::max(max_abs, std::abs(value - ref));
      diff += (value - ref) * (value - ref);
      norm += ref * ref;
    }
    max_rel = std::max(max_rel, std::sqrt(diff / std::max(1.e-30, norm)));
  }
  std::ofstream log(dest + "/validation.json");
  log << "{\"rows\":" << rows << ",\"id_mismatches\":" << bad_ids
      << ",\"slot_mismatches\":" << bad_slots << ",\"bf16_bit_mismatches\":" << bad_out
      << ",\"max_row_rel_l2\":" << max_rel << ",\"max_abs\":" << max_abs << "}\n";
  if (!log || bad_ids || bad_slots || max_rel > 0.01 || max_abs > 0.05)
    throw std::runtime_error("packed validation failed for request " + std::to_string(b));
}
}  // namespace

#ifndef CSA_PACKED_LIBRARY
int main(int argc, char **argv) try {
  if (argc != 7 && argc != 8)
    throw std::runtime_error("usage: packed INPUT OUTPUT native|dual|serial|pipeline|pipeline2|pipeline4|shipping GROUP PACKING ROWS [original|index-first|early]");
  const std::string root = argv[1], output = argv[2], mode = argv[3];
  const int group_size = std::stoi(argv[4]), packing = std::stoi(argv[5]), rows = std::stoi(argv[6]);
  const auto meta = read_text_file(root + "/manifest.json");
  const int length = json_int(meta, "length"), batch = json_int(meta, "batch");
  const int depth = mode == "pipeline4" ? 4 : mode == "pipeline2" ? 2 : mode == "pipeline" ? 1 : 0;
  const bool offload = mode == "serial" || depth > 0;
  const std::string order = argc == 8 ? argv[7] : "original";
  const bool early = order == "early";
#ifdef CSA_WITH_PREP
  const int prep = early ? 3 : order == "index-first" ? 2 : 1;
  if ((prep == 1 && order != "original") || (early && !depth))
    throw std::runtime_error("invalid preparation schedule");
#else
  const int prep = 0;
  if (argc != 7) throw std::runtime_error("preparation order requires a full-input build");
#endif
  if (depth > 1 && packing == 4)
    throw std::runtime_error("several in-flight groups require a free alternate tag");
  if (depth == 4) {
    const char *tags = std::getenv("ANDANTE_HW_OUT_SLOTS");
    const char *fifo = std::getenv("ANDANTE_HW_CMD_FIFO_DEPTH");
    if (!tags || std::string(tags) != "4" || (fifo && std::stoi(fifo) < 3))
      throw std::runtime_error("pipeline4 requires four output tags and at least three queued commands");
  }
  bool shipping = false;
#ifdef CSA_SHIPPING
  shipping = mode == "shipping";
  if (shipping && group_size != rows) throw std::runtime_error("shipping expects GROUP = ROWS");
#endif
  if ((!shipping && !offload && mode != "native" && mode != "dual") ||
      (packing != 1 && packing != 2 && packing != 4) || batch < 1 || batch > 32 ||
      length < 4096 || length > 1048576 || length % 256 || rows < 1 || rows > chunk ||
      (batch > 1 && rows != chunk) || group_size < 1 || group_size > chunk ||
      (offload && group_size > 42 * packing))
    throw std::runtime_error("invalid schedule or shape");
  if (offload && !std::getenv("GPGPUSIM_CONFIG"))
    throw std::runtime_error("MMIO requires the Andante simulator environment");
  mkdir_p(output);
  const int key_count = length / 4;
  const int total = rows * batch;
  const char *refill = std::getenv("CSA_FUSED_REFILL");
  const bool fused = refill && std::string(refill) == "1";
  if ((refill && !fused && std::string(refill) != "0") || (fused && (!depth || packing == 4)))
    throw std::runtime_error("fused refill requires pipeline, pipeline2 or pipeline4 with packing 1 or 2");
  const char *plan = std::getenv("CSA_GROUP_PLAN");
  if (shipping && plan) throw std::runtime_error("shipping uses one whole batch");
  const auto schedule = shipping ? std::vector<csa::Group>{{0, total, packing}}
                                 : csa::group_plan(total, group_size, packing, plan);
  Inputs inputs(root, batch, length);
  std::vector<uint32_t> visibility(total);
  for (int r = 0; r < total; ++r) visibility[r] = (length - chunk + r % chunk + 1) / 4;
  auto visible = alloc_and_upload(visibility, "visibility");
  Results result{allocate<uint32_t>(total * CSA_TOPK), allocate<uint64_t>(total),
                 allocate<int32_t>(total * CSA_WINDOW), allocate<int32_t>(total * CSA_TOPK),
                 allocate<int32_t>(total), allocate<int32_t>(total),
                 allocate<uint16_t>(size_t(total) * head_elems), allocate<float>(total * CSA_H_Q)};
  check_cuda(cudaMemset(result.ids, 0xff, total * CSA_TOPK * sizeof(uint32_t)), "poison IDs");
  check_cuda(cudaMemset(result.completion, 0, total * sizeof(uint64_t)), "reset generations");
  check_cuda(cudaMemset(result.out, 0xff, size_t(total) * head_elems * sizeof(uint16_t)), "poison output");
  if (depth == 4) result.banks = 4;
  const int stride = offload ? csa::bank_stride(schedule) : 0;
  auto descs = offload ? allocate<andante_b_command_v2>(result.banks * stride) : nullptr;
  csa::CsaNativeWorkspace scratch[2]{};
  cudaStream_t streams[2]{};
  for (int i = 0; i < (mode == "dual" ? 2 : 1); ++i) {
    if (mode == "dual") check_cuda(cudaStreamCreate(&streams[i]), "native stream");
    if (!offload && !shipping) {
      // This caller rebases each segment to row zero. Only segments of up
      // to eight rows take the selector's split path.
      const int shard_rows = std::min(group_size, 8);
      scratch[i] = {allocate<float>(size_t(group_size) * key_count),
                    allocate<uint64_t>(shard_rows * 32 * CSA_TOPK),
                    allocate<uint32_t>(shard_rows * 32), key_count};
    }
  }
#ifdef CSA_SHIPPING
#ifdef CSA_WITH_PREP
  constexpr bool prepare = true;
#else
  constexpr bool prepare = false;
#endif
  if (shipping) init_shipping(rows, batch, length, prepare, inputs.q_idx, inputs.k_idx,
                              inputs.weights, result.ids);
#endif
  check_cuda(cudaDeviceSynchronize(), "initialize");
  const int groups = int(schedule.size());
  auto enqueue = [&](int g) {
    const auto &part = schedule[g];
    submit<<<1, 192>>>(descs + (g % result.banks) * stride, inputs.q_idx, inputs.k_idx, inputs.weights,
                       visible, result, part.start, part.rows, g, part.packing, key_count,
                       total, plan ? 0 : group_size);
    check_cuda(cudaGetLastError(), "submit");
  };
  auto prime = [&]() {
    for (int g = 0; g < std::min(groups, depth); ++g) enqueue(g);
  };
#ifdef CSA_WITH_PREP
  if (prep == 1) {
    inputs.launch(nullptr);
  } else {
    inputs.launch_index(nullptr);
    if (early) prime();
    inputs.launch_attention_inputs(nullptr);
  }
  if (mode == "dual") check_cuda(cudaDeviceSynchronize(), "prepare before dual streams");
#endif
#ifdef CSA_SHIPPING
  if (shipping) run_shipping(inputs.q_idx, inputs.k_idx);
#endif
  if (!early) prime();
  for (int g = 0; g < groups; ++g) {
    const int start = schedule[g].start, count = schedule[g].rows;
    const int lane = mode == "dual" ? g % 2 : 0;
    auto stream = streams[lane];
    if (mode == "serial") enqueue(g);
    if (!offload && !shipping) {
      // Each scorer tile shares keys only inside one request.
      for (int pos = start; pos < start + count;) {
        const int n = std::min(chunk - pos % chunk, start + count - pos);
        csa::csa_launch_native_producer(stream, 0, n, visibility[pos + n - 1], 0,
            inputs.q_idx + size_t(pos) * CSA_H_IDX * CSA_REC_B,
            inputs.k_idx + size_t(pos / chunk) * key_count * CSA_REC_B,
            inputs.weights + pos * CSA_H_IDX, visible + pos, result.ids + pos * CSA_TOPK,
            nullptr, 1, scratch[lane]);
        check_cuda(cudaGetLastError(), "native producer");
        pos += n;
      }
    }
    const int next = g + depth;
    if (fused && next < groups) {
      const auto &part = schedule[next];
      map_ready_refill<<<count, 256, 0, stream>>>(
          result, inputs.table_main, inputs.table_extra, length, start, g, schedule[g].packing,
          descs + (next % result.banks) * stride, inputs.q_idx, inputs.k_idx, inputs.weights, visible,
          part.start, part.rows, next, part.packing);
      check_cuda(cudaGetLastError(), "map and refill");
    } else {
      map_ready<<<count, 256, 0, stream>>>(result, inputs.table_main, inputs.table_extra,
                                          length, start, g, schedule[g].packing, offload);
      check_cuda(cudaGetLastError(), "map");
      if (depth && next < groups) enqueue(next);
    }
    check_cuda(launch_packed_attention(
        inputs.aq + size_t(start) * head_elems, inputs.pool_main, result.local + start * CSA_WINDOW,
        inputs.pool_extra, result.extra + start * CSA_TOPK, result.lengths + start,
        result.counts + start, inputs.sink, result.out + size_t(start) * head_elems,
        result.lse + start * CSA_H_Q, count, stream), "attention");
  }
  check_cuda(cudaDeviceSynchronize(), "last attention output");
  for (int b = 0; b < batch; ++b) validate(root, output, b, rows, key_count, result);
  if (plan) std::printf("group_plan=%s\n", plan);
  std::printf("PASS mode=%s batch=%d rows=%d length=%d group=%d packing=%d prep=%d fused=%d\n",
              mode.c_str(), batch, rows, length, group_size, packing, prep, int(fused));
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
#endif  // CSA_PACKED_LIBRARY
