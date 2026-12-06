// Unified CLI driver for DeepSeek-V4-Flash CSA on SM120 (RTX 5090 sim & RTX 5080 real GPU).
// Supports:
//   --mode {native, native-dualstream, oracle-consumer, andante, serial, pipeline}
//   --schedule {multilaunch-serial, multilaunch-pipeline, persistent-serial, persistent-pipeline}
//   --group-size G --rows-per-domain R --shards S --splits K
//   --per-row-ready {0,1} --local-first {0,1} --real-gpu
#include <cuda_runtime.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "andante_csa.cuh"
#include "consumer_mla.cuh"
#include "csa_abi.h"
#include "native_csa.cuh"

#include "fixture_io.hpp"

namespace {

struct DriverConfig {
  std::string fixture_dir;
  std::string out_dir;
  std::string mode = "andante";
  std::string schedule = "persistent-pipeline";
  int group_size = 8;
  int rows_per_domain = 2;
  int shards = 1;
  int splits = 1;
  int per_row_ready = 1;
  int local_first = 1;
  bool real_gpu = false;
  int warmup = 0;
  int repeats = 1;
  double rel_l2_tol = 0.01;
  double max_abs_tol = 0.05;
};

void print_help(const char* prog) {
  std::printf(
      "Usage: %s --fixture-dir DIR --out-dir DIR [options]\n"
      "Options:\n"
      "  --mode {native,native-dualstream,oracle-consumer,andante,serial,pipeline}\n"
      "  --schedule {multilaunch-serial,multilaunch-pipeline,persistent-serial,persistent-pipeline}\n"
      "  --group-size G          Rows per group (1..32, default: 8)\n"
      "  --rows-per-domain R     Rows packed per 4-SM domain (1, 2, or 4, default: 2)\n"
      "  --shards S              Candidate shards per row for Andante (1..16, default: 1)\n"
      "  --splits K              Consumer Split-KV factor (1..5, default: 1)\n"
      "  --per-row-ready {0,1}   Consume rows individually (1) vs group barrier (0) (default: 1)\n"
      "  --local-first {0,1}     Execute local window before polling completion (default: 1)\n"
      "  --real-gpu              Guard simulated MMIO addresses and use hardware CUDA events\n"
      "  --warmup W              Untimed warmup iterations (--real-gpu only, default: 0)\n"
      "  --repeats N             Timed repetitions (--real-gpu only, default: 1)\n"
      "  --rel-l2-tol TOL        Relative L2 error tolerance (default: 0.01)\n"
      "  --max-abs-tol TOL       Maximum absolute error tolerance (default: 0.05)\n",
      prog);
}

DriverConfig parse_cli(int argc, char** argv) {
  DriverConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for option " + arg);
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      print_help(argv[0]);
      std::exit(0);
    } else if (arg == "--fixture-dir") {
      cfg.fixture_dir = next_val();
    } else if (arg == "--out-dir") {
      cfg.out_dir = next_val();
    } else if (arg == "--mode") {
      cfg.mode = next_val();
    } else if (arg == "--schedule") {
      cfg.schedule = next_val();
    } else if (arg == "--group-size") {
      cfg.group_size = std::stoi(next_val());
    } else if (arg == "--rows-per-domain") {
      cfg.rows_per_domain = std::stoi(next_val());
    } else if (arg == "--shards") {
      cfg.shards = std::stoi(next_val());
    } else if (arg == "--splits") {
      cfg.splits = std::stoi(next_val());
    } else if (arg == "--per-row-ready") {
      cfg.per_row_ready = std::stoi(next_val());
    } else if (arg == "--local-first") {
      cfg.local_first = std::stoi(next_val());
    } else if (arg == "--real-gpu") {
      cfg.real_gpu = true;
    } else if (arg == "--warmup") {
      cfg.warmup = std::stoi(next_val());
    } else if (arg == "--repeats") {
      cfg.repeats = std::stoi(next_val());
    } else if (arg == "--rel-l2-tol") {
      cfg.rel_l2_tol = std::stod(next_val());
    } else if (arg == "--max-abs-tol") {
      cfg.max_abs_tol = std::stod(next_val());
    } else {
      throw std::runtime_error("Unknown CLI argument: " + arg);
    }
  }

  // Normalize convenient mode shorthands
  if (cfg.mode == "serial") {
    cfg.mode = "andante";
    cfg.schedule = "persistent-serial";
  } else if (cfg.mode == "pipeline") {
    cfg.mode = "andante";
    cfg.schedule = "persistent-pipeline";
  }

  if (cfg.fixture_dir.empty() || cfg.out_dir.empty()) {
    throw std::runtime_error("Both --fixture-dir and --out-dir are required.");
  }
  if (cfg.mode != "native" && cfg.mode != "native-dualstream" &&
      cfg.mode != "oracle-consumer" && cfg.mode != "andante") {
    throw std::runtime_error("Unsupported --mode: " + cfg.mode);
  }
  if (cfg.real_gpu && cfg.mode == "andante") {
    throw std::runtime_error(
        "--real-gpu forbids Andante simulated MMIO mode (0x60008000..); "
        "allowed --real-gpu modes: native, native-dualstream, oracle-consumer.");
  }
  if (cfg.group_size < 1 || cfg.group_size > csa::ANDANTE_MAX_G) {
    throw std::runtime_error("--group-size must be in 1..32");
  }
  if (cfg.rows_per_domain != 1 && cfg.rows_per_domain != 2 && cfg.rows_per_domain != 4) {
    throw std::runtime_error("--rows-per-domain must be 1, 2, or 4");
  }
  if (cfg.shards < 1 || cfg.shards > csa::ANDANTE_MAX_SHARDS) {
    throw std::runtime_error("--shards must be in 1..16");
  }
  if (cfg.splits < 1 || cfg.splits > csa::MLA_MAX_SPLITS) {
    throw std::runtime_error("--splits must be in 1..5");
  }
  if (cfg.per_row_ready != 0 && cfg.per_row_ready != 1) {
    throw std::runtime_error("--per-row-ready must be 0 or 1");
  }
  if (cfg.local_first != 0 && cfg.local_first != 1) {
    throw std::runtime_error("--local-first must be 0 or 1");
  }
  if (!cfg.real_gpu) {
    cfg.warmup = 0;
    cfg.repeats = 1;
  } else if (cfg.repeats < 1) {
    cfg.repeats = 1;
  }
  return cfg;
}

}  // namespace

int main(int argc, char** argv) try {
  const DriverConfig cfg = parse_cli(argc, argv);
  mkdir_p(cfg.out_dir);

  // 1. Parse fixture metadata and load inputs (excluding ref_ids / ref_out_fp32 until post-run,
  //    except oracle-consumer which uploads ref_ids as its oracle index input).
  const std::string meta_txt = read_text_file(cfg.fixture_dir + "/meta.json");
  const std::string fixture_name  = json_str(meta_txt, "name", "unknown");
  const std::string fixture_suite = json_str(meta_txt, "suite", "unknown");
  const std::string fixture_split = json_str(meta_txt, "split", "unknown");
  const int Q               = json_int(meta_txt, "Q");
  const int N_c             = json_int(meta_txt, "N_c");
  const int K               = json_int(meta_txt, "K");
  const int kv_rows         = json_int(meta_txt, "kv_rows");
  const int key_stride_rows = json_int(meta_txt, "key_stride_rows", 0, false);
  const int kv_stride_rows  = json_int(meta_txt, "kv_stride_rows", 0, false);
  const float sm_scale      = json_float(meta_txt, "sm_scale");

  if (K != CSA_TOPK) {
    throw std::runtime_error("Expected K=512 in meta.json, got " + std::to_string(K));
  }
  if (Q < 1) {
    throw std::runtime_error("Expected Q >= 1 in meta.json");
  }

  const size_t k_idx_rows = (key_stride_rows > 0) ? (static_cast<size_t>(Q) * N_c) : static_cast<size_t>(N_c);
  const size_t ak_rows    = (kv_stride_rows > 0) ? (static_cast<size_t>(Q) * kv_rows) : static_cast<size_t>(kv_rows);
  const size_t tmap_elems = (kv_stride_rows > 0) ? (static_cast<size_t>(Q) * N_c) : static_cast<size_t>(N_c);

  const auto h_q_idx     = read_bin_file<uint8_t>(cfg.fixture_dir + "/q_idx.bin", static_cast<size_t>(Q) * CSA_H_IDX * CSA_REC_B);
  const auto h_k_idx     = read_bin_file<uint8_t>(cfg.fixture_dir + "/k_idx.bin", k_idx_rows * CSA_REC_B);
  const auto h_weights   = read_bin_file<float>(cfg.fixture_dir + "/weights.bin", static_cast<size_t>(Q) * CSA_H_IDX);
  const auto h_n_visible = read_bin_file<uint32_t>(cfg.fixture_dir + "/n_visible.bin", static_cast<size_t>(Q));
  const auto h_local_cnt = read_bin_file<uint32_t>(cfg.fixture_dir + "/local_cnt.bin", static_cast<size_t>(Q));
  const auto h_aq        = read_bin_file<uint16_t>(cfg.fixture_dir + "/aq.bin", static_cast<size_t>(Q) * CSA_H_Q * CSA_D_QK);
  const auto h_ak        = read_bin_file<uint16_t>(cfg.fixture_dir + "/ak.bin", ak_rows * CSA_D_QK);
  const auto h_token_map = read_bin_file<int32_t>(cfg.fixture_dir + "/token_map.bin", tmap_elems);
  const auto h_local_map = read_bin_file<int32_t>(cfg.fixture_dir + "/local_map.bin", static_cast<size_t>(Q) * CSA_WINDOW);
  const auto h_sink      = read_bin_file<float>(cfg.fixture_dir + "/sink.bin", CSA_H_Q);

  std::vector<uint32_t> h_oracle_ids;
  if (cfg.mode == "oracle-consumer") {
    h_oracle_ids = read_bin_file<uint32_t>(cfg.fixture_dir + "/ref_ids.bin", static_cast<size_t>(Q) * CSA_TOPK);
  }

  // Upload device inputs
  uint8_t*  d_q_idx     = alloc_and_upload(h_q_idx, "d_q_idx");
  uint8_t*  d_k_idx     = alloc_and_upload(h_k_idx, "d_k_idx");
  float*    d_weights   = alloc_and_upload(h_weights, "d_weights");
  uint32_t* d_n_visible = alloc_and_upload(h_n_visible, "d_n_visible");
  uint32_t* d_local_cnt = alloc_and_upload(h_local_cnt, "d_local_cnt");
  uint16_t* d_aq        = alloc_and_upload(h_aq, "d_aq");
  uint16_t* d_ak        = alloc_and_upload(h_ak, "d_ak");
  int32_t*  d_token_map = alloc_and_upload(h_token_map, "d_token_map");
  int32_t*  d_local_map = alloc_and_upload(h_local_map, "d_local_map");
  float*    d_sink      = alloc_and_upload(h_sink, "d_sink");
  uint32_t* d_oracle_ids = (cfg.mode == "oracle-consumer")
                               ? alloc_and_upload(h_oracle_ids, "d_oracle_ids")
                               : nullptr;

  // Allocate outputs & workspaces
  const size_t ids_elems = static_cast<size_t>(Q) * CSA_TOPK;
  const size_t out_elems = static_cast<size_t>(Q) * CSA_H_Q * CSA_D_QK;
  uint32_t* d_ids = nullptr;
  uint64_t* d_completion = nullptr;
  uint16_t* d_out = nullptr;
  check_cuda(cudaMalloc(&d_ids, ids_elems * sizeof(uint32_t)), "d_ids");
  check_cuda(cudaMalloc(&d_completion, static_cast<size_t>(Q) * sizeof(uint64_t)), "d_completion");
  check_cuda(cudaMalloc(&d_out, out_elems * sizeof(uint16_t)), "d_out");

  // Split-KV workspace (allocated whenever splits > 1)
  csa::CsaSplitWorkspace split_ws{nullptr, nullptr, nullptr, nullptr};
  const size_t ws_slot_hgs = static_cast<size_t>(Q) * csa::MLA_HEAD_GROUPS;
  if (cfg.splits > 1) {
    check_cuda(cudaMalloc(&split_ws.ws_O,
                          ws_slot_hgs * csa::MLA_MAX_SPLITS * (csa::MLA_HG_HEADS * CSA_D_QK) * sizeof(float)),
               "ws_O");
    check_cuda(cudaMalloc(&split_ws.ws_m,
                          ws_slot_hgs * csa::MLA_MAX_SPLITS * csa::MLA_HG_HEADS * sizeof(float)),
               "ws_m");
    check_cuda(cudaMalloc(&split_ws.ws_d,
                          ws_slot_hgs * csa::MLA_MAX_SPLITS * csa::MLA_HG_HEADS * sizeof(float)),
               "ws_d");
    check_cuda(cudaMalloc(&split_ws.ws_arrive, ws_slot_hgs * sizeof(uint32_t)), "ws_arrive");
  }

  // Native workspace (allocated for native / native-dualstream)
  csa::CsaNativeWorkspace nws{};
  if (cfg.mode == "native" || cfg.mode == "native-dualstream") {
    nws.score_stride = std::max(16, (N_c + 15) & ~15);
    check_cuda(cudaMalloc(&nws.d_scores, static_cast<size_t>(Q) * nws.score_stride * sizeof(float)), "d_scores");
    check_cuda(cudaMalloc(&nws.d_shard_pairs, static_cast<size_t>(Q) * 32 * CSA_TOPK * sizeof(uint64_t)),
               "d_shard_pairs");
    check_cuda(cudaMalloc(&nws.d_shard_counts, static_cast<size_t>(Q) * 32 * sizeof(uint32_t)),
               "d_shard_counts");
  }

  // Andante workspace (allocated for andante mode)
  const int eff_G      = std::min(cfg.group_size, Q);
  const int num_groups = (Q + eff_G - 1) / eff_G;
  if (cfg.mode == "andante" &&
      (cfg.schedule == "persistent-serial" || cfg.schedule == "persistent-pipeline")) {
    const int total_persistent_ctas = 1 + eff_G * csa::MLA_HEAD_GROUPS * cfg.splits;
    if (total_persistent_ctas > 170) {
      throw std::runtime_error(
          "Persistent co-resident grid (1 + G*4*splits = " +
          std::to_string(total_persistent_ctas) +
          ") exceeds 170-SM single-wave capacity on sparse-5090.");
    }
  }
  csa::CsaAndanteWorkspace aws{};
  if (cfg.mode == "andante") {
    check_cuda(cudaMalloc(&aws.d_row_descs, 2 * csa::ANDANTE_MAX_G * sizeof(andante_b_command_v2)), "d_row_descs");
    check_cuda(cudaMalloc(&aws.d_shard_descs,
                          2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * sizeof(andante_b_command_v2)),
               "d_shard_descs");
    check_cuda(cudaMalloc(&aws.d_ring_ids, 2 * csa::ANDANTE_MAX_G * CSA_TOPK * sizeof(uint32_t)), "d_ring_ids");
    check_cuda(cudaMalloc(&aws.d_ring_comp, 2 * csa::ANDANTE_MAX_G * sizeof(uint64_t)), "d_ring_comp");
    check_cuda(cudaMalloc(&aws.d_shard_tuples,
                          2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * CSA_TOPK * sizeof(andante_b_tuple)),
               "d_shard_tuples");
    check_cuda(cudaMalloc(&aws.d_shard_comp,
                          2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * sizeof(uint64_t)),
               "d_shard_comp");
    check_cuda(cudaMalloc(&aws.d_group_done, static_cast<size_t>(num_groups) * sizeof(uint32_t)), "d_group_done");
    check_cuda(cudaMalloc(&aws.d_ring_released, static_cast<size_t>(num_groups) * sizeof(uint32_t)), "d_ring_released");
    check_cuda(cudaMalloc(&aws.d_group_timings, static_cast<size_t>(num_groups) * sizeof(csa::CsaGroupTiming)),
               "d_group_timings");
  }

  // Configure dynamic SMEM opt-in before timed region
  check_cuda(csa::csa_configure_consumer_smem(), "csa_configure_consumer_smem");
  if (cfg.mode == "andante" &&
      (cfg.schedule == "persistent-serial" || cfg.schedule == "persistent-pipeline")) {
    check_cuda(csa::csa_configure_andante_smem(), "csa_configure_andante_smem");
  }

  cudaStream_t stream0 = nullptr, stream1 = nullptr;
  std::vector<cudaEvent_t> cons_done_ev;
  if (cfg.mode == "native-dualstream" ||
      (cfg.mode == "andante" && cfg.schedule == "multilaunch-pipeline")) {
    check_cuda(cudaStreamCreateWithFlags(&stream0, cudaStreamNonBlocking), "stream0");
    check_cuda(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking), "stream1");
    if (cfg.mode == "andante" && cfg.schedule == "multilaunch-pipeline") {
      cons_done_ev.resize(num_groups, nullptr);
      for (int g = 0; g < num_groups; ++g) {
        check_cuda(cudaEventCreateWithFlags(&cons_done_ev[g], cudaEventDisableTiming), "ev");
      }
    }
  }

  // Precompute per-group max n_visible on host for Native fast-path grid sizing
  int batch_max_n_vis = 0;
  for (int r = 0; r < Q; ++r) {
    batch_max_n_vis = std::max(batch_max_n_vis, static_cast<int>(h_n_visible[r]));
  }
  std::vector<int> group_max_n_vis(num_groups, 0);
  for (int g = 0; g < num_groups; ++g) {
    const int lo = g * eff_G;
    const int hi = std::min(Q, lo + eff_G);
    for (int r = lo; r < hi; ++r) {
      group_max_n_vis[g] = std::max(group_max_n_vis[g], static_cast<int>(h_n_visible[r]));
    }
  }

  auto poison_all_buffers = [&]() {
    check_cuda(cudaMemset(d_ids, 0xfd, ids_elems * sizeof(uint32_t)), "poison d_ids");
    check_cuda(cudaMemset(d_completion, 0x00, static_cast<size_t>(Q) * sizeof(uint64_t)), "zero d_completion");
    check_cuda(cudaMemset(d_out, 0x7f, out_elems * sizeof(uint16_t)), "poison d_out");
    if (cfg.splits > 1) {
      check_cuda(cudaMemset(split_ws.ws_O, 0x7f,
                            ws_slot_hgs * csa::MLA_MAX_SPLITS * (csa::MLA_HG_HEADS * CSA_D_QK) * sizeof(float)),
                 "poison ws_O");
      check_cuda(cudaMemset(split_ws.ws_m, 0x7f,
                            ws_slot_hgs * csa::MLA_MAX_SPLITS * csa::MLA_HG_HEADS * sizeof(float)),
                 "poison ws_m");
      check_cuda(cudaMemset(split_ws.ws_d, 0x7f,
                            ws_slot_hgs * csa::MLA_MAX_SPLITS * csa::MLA_HG_HEADS * sizeof(float)),
                 "poison ws_d");
      check_cuda(cudaMemset(split_ws.ws_arrive, 0x00, ws_slot_hgs * sizeof(uint32_t)), "zero ws_arrive");
    }
    if (cfg.mode == "native" || cfg.mode == "native-dualstream") {
      check_cuda(cudaMemset(nws.d_scores, 0x7f, static_cast<size_t>(Q) * nws.score_stride * sizeof(float)),
                 "poison d_scores");
      check_cuda(cudaMemset(nws.d_shard_pairs, 0xff,
                            static_cast<size_t>(Q) * 32 * CSA_TOPK * sizeof(uint64_t)),
                 "poison d_shard_pairs");
      check_cuda(cudaMemset(nws.d_shard_counts, 0x00, static_cast<size_t>(Q) * 32 * sizeof(uint32_t)),
                 "zero d_shard_counts");
    }
    if (cfg.mode == "andante") {
      check_cuda(cudaMemset(aws.d_row_descs, 0x00, 2 * csa::ANDANTE_MAX_G * sizeof(andante_b_command_v2)),
                 "zero d_row_descs");
      check_cuda(cudaMemset(aws.d_shard_descs, 0x00,
                            2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * sizeof(andante_b_command_v2)),
                 "zero d_shard_descs");
      check_cuda(cudaMemset(aws.d_ring_ids, 0xfd, 2 * csa::ANDANTE_MAX_G * CSA_TOPK * sizeof(uint32_t)),
                 "poison d_ring_ids");
      check_cuda(cudaMemset(aws.d_ring_comp, 0x00, 2 * csa::ANDANTE_MAX_G * sizeof(uint64_t)), "zero d_ring_comp");
      check_cuda(cudaMemset(aws.d_shard_tuples, 0xff,
                            2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * CSA_TOPK * sizeof(andante_b_tuple)),
                 "poison d_shard_tuples");
      check_cuda(cudaMemset(aws.d_shard_comp, 0x00,
                            2 * csa::ANDANTE_MAX_G * csa::ANDANTE_MAX_SHARDS * sizeof(uint64_t)),
                 "zero d_shard_comp");
      check_cuda(cudaMemset(aws.d_group_done, 0x00, static_cast<size_t>(num_groups) * sizeof(uint32_t)),
                 "zero d_group_done");
      check_cuda(cudaMemset(aws.d_ring_released, 0x00, static_cast<size_t>(num_groups) * sizeof(uint32_t)),
                 "zero d_ring_released");
      check_cuda(cudaMemset(aws.d_group_timings, 0x00, static_cast<size_t>(num_groups) * sizeof(csa::CsaGroupTiming)),
                 "zero d_group_timings");
    }
    check_cuda(cudaDeviceSynchronize(), "post-poison sync");
  };

  const int allow_mmio = cfg.real_gpu ? 0 : 1;

  auto run_once = [&](uint32_t iter_seed_gen) {
    if (cfg.mode == "oracle-consumer") {
      const int ctas = Q * csa::MLA_HEAD_GROUPS * cfg.splits;
      csa::csa_consumer_mla_kernel<<<ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes>>>(
          0, Q, cfg.splits, cfg.local_first,
          d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
          N_c, kv_rows, kv_stride_rows, sm_scale,
          0, 1, 0u, 0, nullptr, d_oracle_ids, CSA_TOPK, d_ids,
          0, cfg.rows_per_domain, 0u, 0, 0,
          split_ws, 0);
    } else if (cfg.mode == "native") {
      csa::csa_launch_native_producer(
          nullptr, 0, Q, batch_max_n_vis, key_stride_rows,
          d_q_idx, d_k_idx, d_weights, d_n_visible, d_ids, nullptr, iter_seed_gen, nws);

      const int ctas = Q * csa::MLA_HEAD_GROUPS * cfg.splits;
      csa::csa_consumer_mla_kernel<<<ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes>>>(
          0, Q, cfg.splits, cfg.local_first,
          d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
          N_c, kv_rows, kv_stride_rows, sm_scale,
          0, 1, 0u, 0, nullptr, d_ids, CSA_TOPK, nullptr,
          0, cfg.rows_per_domain, 0u, 0, 0,
          split_ws, 0);
    } else if (cfg.mode == "native-dualstream") {
      cudaStream_t streams[2] = {stream0, stream1};
      for (int g = 0; g < num_groups; ++g) {
        const int row_start = g * eff_G;
        const int g_rows    = std::min(eff_G, Q - row_start);
        cudaStream_t st     = streams[g & 1];
        const uint32_t bgen = iter_seed_gen + static_cast<uint32_t>(g * 64 + 1);

        csa::csa_launch_native_producer(
            st, row_start, g_rows, group_max_n_vis[g], key_stride_rows,
            d_q_idx, d_k_idx, d_weights, d_n_visible, d_ids, nullptr, bgen, nws);

        const int ctas = g_rows * csa::MLA_HEAD_GROUPS * cfg.splits;
        csa::csa_consumer_mla_kernel<<<ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes, st>>>(
            row_start, g_rows, cfg.splits, cfg.local_first,
            d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
            N_c, kv_rows, kv_stride_rows, sm_scale,
            0, 1, 0u, 0, nullptr,
            d_ids + static_cast<size_t>(row_start) * CSA_TOPK, CSA_TOPK, nullptr,
            0, cfg.rows_per_domain, 0u, 0, 0,
            split_ws, row_start);
      }
    } else if (cfg.mode == "andante") {
      if (cfg.schedule == "persistent-serial" || cfg.schedule == "persistent-pipeline") {
        const int is_pipe   = (cfg.schedule == "persistent-pipeline") ? 1 : 0;
        const int cons_ctas = eff_G * csa::MLA_HEAD_GROUPS * cfg.splits;
        csa::csa_andante_persistent_kernel<<<1 + cons_ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes>>>(
            Q, eff_G, cfg.rows_per_domain, cfg.shards, cfg.splits,
            cfg.per_row_ready, cfg.local_first, is_pipe,
            N_c, kv_rows, key_stride_rows, kv_stride_rows, sm_scale,
            d_q_idx, d_k_idx, d_weights, d_n_visible, d_local_cnt,
            d_aq, d_ak, d_token_map, d_local_map, d_sink,
            d_ids, d_out, aws, split_ws, allow_mmio);
      } else if (cfg.schedule == "multilaunch-serial") {
        for (int g = 0; g < num_groups; ++g) {
          const int row_start = g * eff_G;
          const int g_rows    = std::min(eff_G, Q - row_start);
          const int buf_idx   = g & 1;
          const uint32_t bgen = static_cast<uint32_t>(g * 64 + 1);

          csa::csa_andante_producer_group_kernel<<<1, csa::MLA_THREADS>>>(
              g, row_start, g_rows, eff_G, Q, cfg.rows_per_domain, cfg.shards, cfg.splits, cfg.local_first,
              N_c, key_stride_rows, d_q_idx, d_k_idx, d_weights, d_n_visible, d_out,
              aws, 1 /*wait_group_completions*/, (g == 0) ? 1 : 0, allow_mmio);

          const int ctas = g_rows * csa::MLA_HEAD_GROUPS * cfg.splits;
          csa::csa_consumer_mla_kernel<<<ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes>>>(
              row_start, g_rows, cfg.splits, cfg.local_first,
              d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
              N_c, kv_rows, kv_stride_rows, sm_scale,
              1, 0 /*per_row_ready=0 in serial*/, bgen, 1,
              aws.d_ring_comp + buf_idx * csa::ANDANTE_MAX_G,
              aws.d_ring_ids + static_cast<size_t>(buf_idx) * csa::ANDANTE_MAX_G * CSA_TOPK,
              CSA_TOPK, d_ids,
              1, cfg.rows_per_domain, static_cast<uint32_t>(buf_idx),
              (cfg.rows_per_domain == 4) ? 1 : 0, allow_mmio,
              split_ws, row_start);
        }
      } else if (cfg.schedule == "multilaunch-pipeline") {
        // Two-stream software-launched wave overlap: stream0 (producer) + stream1 (consumer)
        // Producer of g=0,1 launches immediately; for g>=2 stream0 waits on consumer of g-2.
        for (int g = 0; g < num_groups; ++g) {
          if (g >= 2) {
            check_cuda(cudaStreamWaitEvent(stream0, cons_done_ev[g - 2], 0), "wait prev cons");
          }
          const int row_start = g * eff_G;
          const int g_rows    = std::min(eff_G, Q - row_start);
          const int buf_idx   = g & 1;
          const uint32_t bgen = static_cast<uint32_t>(g * 64 + 1);

          csa::csa_andante_producer_group_kernel<<<1, csa::MLA_THREADS, 0, stream0>>>(
              g, row_start, g_rows, eff_G, Q, cfg.rows_per_domain, cfg.shards, cfg.splits, cfg.local_first,
              N_c, key_stride_rows, d_q_idx, d_k_idx, d_weights, d_n_visible, d_out,
              aws, 0 /*async ring push*/, (g == 0) ? 1 : 0, allow_mmio);

          const int ctas = g_rows * csa::MLA_HEAD_GROUPS * cfg.splits;
          csa::csa_consumer_mla_kernel<<<ctas, csa::MLA_THREADS, csa::kCsaConsumerSmemBytes, stream1>>>(
              row_start, g_rows, cfg.splits, cfg.local_first,
              d_aq, d_ak, d_token_map, d_local_map, d_n_visible, d_local_cnt, d_sink, d_out,
              N_c, kv_rows, kv_stride_rows, sm_scale,
              1, cfg.per_row_ready, bgen, 1,
              aws.d_ring_comp + buf_idx * csa::ANDANTE_MAX_G,
              aws.d_ring_ids + static_cast<size_t>(buf_idx) * csa::ANDANTE_MAX_G * CSA_TOPK,
              CSA_TOPK, d_ids,
              1, cfg.rows_per_domain, static_cast<uint32_t>(buf_idx),
              (cfg.rows_per_domain == 4) ? 1 : 0, allow_mmio,
              split_ws, row_start);
          check_cuda(cudaEventRecord(cons_done_ev[g], stream1), "rec cons");
        }
      } else {
        throw std::runtime_error("Unsupported --schedule: " + cfg.schedule);
      }
    }
  };

  // Optional warmup on real GPU (followed by full buffer re-poisoning before timed boundary!)
  if (cfg.real_gpu && cfg.warmup > 0) {
    poison_all_buffers();
    for (int w = 0; w < cfg.warmup; ++w) {
      run_once(static_cast<uint32_t>(1000 * (w + 1)));
    }
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
  }

  // Poison d_ids (0xfd), d_completion (0), scratchpads, and d_out (0x7f) BEFORE timed boundary!
  poison_all_buffers();

  double elapsed_ms = 0.0;
  std::vector<double> sample_us;
  if (cfg.real_gpu) {
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    check_cuda(cudaEventCreate(&ev_start), "ev_start");
    check_cuda(cudaEventCreate(&ev_stop), "ev_stop");

    for (int rep = 0; rep < cfg.repeats; ++rep) {
      if (rep > 0) poison_all_buffers();
      if (stream0 != nullptr) {
        // Synchronize both streams via default stream / explicit barrier around timed region
        check_cuda(cudaDeviceSynchronize(), "pre-rep sync");
      }
      const auto t0 = std::chrono::steady_clock::now();
      if (stream0 == nullptr) {
        check_cuda(cudaEventRecord(ev_start, nullptr), "record start");
      }
      run_once(static_cast<uint32_t>(10000 * (rep + 1)));
      check_cuda(cudaGetLastError(), "kernel launch");
      if (stream0 == nullptr) {
        check_cuda(cudaEventRecord(ev_stop, nullptr), "record stop");
        check_cuda(cudaEventSynchronize(ev_stop), "sync stop");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev_start, ev_stop), "elapsed");
        sample_us.push_back(static_cast<double>(ms) * 1000.0);
      } else {
        check_cuda(cudaDeviceSynchronize(), "dualstream sync");
        const auto t1 = std::chrono::steady_clock::now();
        sample_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
    }
    check_cuda(cudaEventDestroy(ev_start), "destroy start");
    check_cuda(cudaEventDestroy(ev_stop), "destroy stop");

    std::vector<double> sorted_us = sample_us;
    std::sort(sorted_us.begin(), sorted_us.end());
    elapsed_ms = sorted_us[sorted_us.size() / 2] / 1000.0;
  } else {
    // Simulator timed boundary: zero extra API calls around the single timed execution
    const auto t0 = std::chrono::steady_clock::now();
    run_once(1u);
    check_cuda(cudaGetLastError(), "sim kernel launch");
    check_cuda(cudaDeviceSynchronize(), "sim kernel sync");
    const auto t1 = std::chrono::steady_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    sample_us.push_back(elapsed_ms * 1000.0);
  }

  // 3. Download observed outputs and write {ids.bin, out.bin} BEFORE loading host references
  std::vector<uint32_t> obs_ids(ids_elems);
  std::vector<uint16_t> obs_out(out_elems);
  check_cuda(cudaMemcpy(obs_ids.data(), d_ids, ids_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost),
             "download d_ids");
  check_cuda(cudaMemcpy(obs_out.data(), d_out, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
             "download d_out");

  write_bin_file(cfg.out_dir + "/ids.bin", obs_ids);
  write_bin_file(cfg.out_dir + "/out.bin", obs_out);

  std::vector<csa::CsaGroupTiming> group_timings;
  if (cfg.mode == "andante" && cfg.schedule == "persistent-serial") {
    group_timings.resize(num_groups);
    check_cuda(cudaMemcpy(group_timings.data(), aws.d_group_timings,
                          static_cast<size_t>(num_groups) * sizeof(csa::CsaGroupTiming),
                          cudaMemcpyDeviceToHost),
               "download d_group_timings");
  }

  // 4. Post-run verification against ref_ids.bin and ref_out_fp32.bin
  const auto ref_ids = read_bin_file<uint32_t>(cfg.fixture_dir + "/ref_ids.bin", ids_elems);
  const auto ref_out = read_bin_file<float>(cfg.fixture_dir + "/ref_out_fp32.bin", out_elems);

  size_t ids_matched = 0;
  size_t valid_ids_total = 0, valid_ids_matched = 0;
  size_t underfill_slots = 0, underfill_matched = 0;
  bool ascending_ok = true;
  int first_bad_row = -1, first_bad_col = -1;
  uint32_t first_bad_got = 0, first_bad_exp = 0;

  for (int r = 0; r < Q; ++r) {
    const uint32_t nv = h_n_visible[r];
    const uint32_t vk = std::min<uint32_t>(CSA_TOPK, nv);
    valid_ids_total += vk;
    for (int c = 0; c < CSA_TOPK; ++c) {
      const size_t idx = static_cast<size_t>(r) * CSA_TOPK + c;
      const bool eq = (obs_ids[idx] == ref_ids[idx]);
      if (eq) ++ids_matched;
      else if (first_bad_row < 0) {
        first_bad_row = r;
        first_bad_col = c;
        first_bad_got = obs_ids[idx];
        first_bad_exp = ref_ids[idx];
      }
      if (static_cast<uint32_t>(c) < vk) {
        if (eq) ++valid_ids_matched;
        if (obs_ids[idx] >= nv || (c > 0 && obs_ids[idx] <= obs_ids[idx - 1])) {
          ascending_ok = false;
        }
      } else {
        ++underfill_slots;
        if (obs_ids[idx] == CSA_PAD_ID) ++underfill_matched;
      }
    }
  }

  const bool ids_exact_ok = (ids_matched == ids_elems);
  const bool underfill_ok = (underfill_matched == underfill_slots);

  bool all_finite = true;
  double sum_diff2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
  double max_row_rel_l2 = 0.0, sum_row_rel_l2 = 0.0;
  const size_t elems_per_row = static_cast<size_t>(CSA_H_Q) * CSA_D_QK;

  for (int r = 0; r < Q; ++r) {
    double row_diff2 = 0.0, row_ref2 = 0.0;
    for (size_t i = 0; i < elems_per_row; ++i) {
      const size_t idx = static_cast<size_t>(r) * elems_per_row + i;
      const double got = static_cast<double>(bf16_bits_to_f32_host(obs_out[idx]));
      const double exp = static_cast<double>(ref_out[idx]);
      if (!std::isfinite(got) || !std::isfinite(exp)) {
        all_finite = false;
      } else {
        const double d = std::abs(got - exp);
        max_abs = std::max(max_abs, d);
        row_diff2 += d * d;
        row_ref2 += exp * exp;
      }
    }
    sum_diff2 += row_diff2;
    sum_ref2 += row_ref2;
    const double r_rel = std::sqrt(row_diff2) / ((row_ref2 > 0.0) ? std::sqrt(row_ref2) : 1.0);
    max_row_rel_l2 = std::max(max_row_rel_l2, r_rel);
    sum_row_rel_l2 += r_rel;
  }

  const double rel_l2 = all_finite
                            ? (std::sqrt(sum_diff2) / ((sum_ref2 > 0.0) ? std::sqrt(sum_ref2) : 1.0))
                            : INFINITY;
  const double mean_row_rel_l2 = all_finite ? (sum_row_rel_l2 / Q) : INFINITY;
  const double rms = all_finite ? std::sqrt(sum_diff2 / static_cast<double>(out_elems)) : INFINITY;

  const bool out_ok = all_finite &&
                      (rel_l2 <= cfg.rel_l2_tol) &&
                      (max_row_rel_l2 <= cfg.rel_l2_tol) &&
                      (max_abs <= cfg.max_abs_tol);
  const bool passed = ids_exact_ok && underfill_ok && ascending_ok && out_ok;

  // Compute persistent-serial ideal pipeline lower bound from recorded per-group SM clocks
  uint64_t sum_P_clk = 0, sum_C_clk = 0, ideal_pipe_clk = 0;
  if (!group_timings.empty()) {
    for (int g = 0; g < num_groups; ++g) {
      sum_P_clk += group_timings[g].prod_cycles;
      sum_C_clk += group_timings[g].cons_cycles;
    }
    ideal_pipe_clk = group_timings[0].prod_cycles + group_timings[num_groups - 1].cons_cycles;
    for (int g = 0; g + 1 < num_groups; ++g) {
      ideal_pipe_clk += std::max(group_timings[g + 1].prod_cycles, group_timings[g].cons_cycles);
    }
  }

  // Write metrics.json
  {
    FILE* fp = std::fopen((cfg.out_dir + "/metrics.json").c_str(), "w");
    if (!fp) throw std::runtime_error("Cannot open metrics.json for writing");
    std::fprintf(
        fp,
        "{\n"
        "  \"status\": \"%s\",\n"
        "  \"passed\": %s,\n"
        "  \"fixture\": \"%s\",\n"
        "  \"suite\": \"%s\",\n"
        "  \"split\": \"%s\",\n"
        "  \"mode\": \"%s\",\n"
        "  \"schedule\": \"%s\",\n"
        "  \"real_gpu\": %s,\n"
        "  \"Q\": %d,\n"
        "  \"N_c\": %d,\n"
        "  \"requested_group_size\": %d,\n"
        "  \"effective_group_size\": %d,\n"
        "  \"num_groups\": %d,\n"
        "  \"rows_per_domain\": %d,\n"
        "  \"shards\": %d,\n"
        "  \"splits\": %d,\n"
        "  \"per_row_ready\": %d,\n"
        "  \"local_first\": %d,\n"
        "  \"consumer_smem_bytes\": %zu,\n"
        "  \"elapsed_ms\": %.6f,\n"
        "  \"median_us\": %.3f,\n"
        "  \"ids\": {\n"
        "    \"exact_ok\": %s,\n"
        "    \"matched\": %zu,\n"
        "    \"total\": %zu,\n"
        "    \"valid_matched\": %zu,\n"
        "    \"valid_total\": %zu,\n"
        "    \"underfill_padding_ok\": %s,\n"
        "    \"underfill_padding_matched\": %zu,\n"
        "    \"underfill_padding_slots\": %zu,\n"
        "    \"ascending_order_ok\": %s,\n"
        "    \"first_bad_row\": %d,\n"
        "    \"first_bad_col\": %d,\n"
        "    \"first_bad_actual\": %u,\n"
        "    \"first_bad_expected\": %u\n"
        "  },\n"
        "  \"output\": {\n"
        "    \"ok\": %s,\n"
        "    \"all_finite\": %s,\n"
        "    \"rel_l2\": %.9g,\n"
        "    \"max_row_rel_l2\": %.9g,\n"
        "    \"mean_row_rel_l2\": %.9g,\n"
        "    \"max_abs\": %.9g,\n"
        "    \"rms\": %.9g\n"
        "  }",
        passed ? "PASS" : "FAIL",
        passed ? "true" : "false",
        fixture_name.c_str(),
        fixture_suite.c_str(),
        fixture_split.c_str(),
        cfg.mode.c_str(),
        cfg.schedule.c_str(),
        cfg.real_gpu ? "true" : "false",
        Q, N_c,
        cfg.group_size, eff_G, num_groups,
        cfg.rows_per_domain, cfg.shards, cfg.splits,
        cfg.per_row_ready, cfg.local_first,
        csa::kCsaConsumerSmemBytes,
        elapsed_ms, elapsed_ms * 1000.0,
        ids_exact_ok ? "true" : "false",
        ids_matched, ids_elems,
        valid_ids_matched, valid_ids_total,
        underfill_ok ? "true" : "false",
        underfill_matched, underfill_slots,
        ascending_ok ? "true" : "false",
        first_bad_row, first_bad_col, first_bad_got, first_bad_exp,
        out_ok ? "true" : "false",
        all_finite ? "true" : "false",
        rel_l2, max_row_rel_l2, mean_row_rel_l2, max_abs, rms);

    if (!group_timings.empty()) {
      std::fprintf(
          fp,
          ",\n  \"serial_group_clocks\": {\n"
          "    \"sum_prod_clocks\": %llu,\n"
          "    \"sum_cons_clocks\": %llu,\n"
          "    \"serial_sum_clocks\": %llu,\n"
          "    \"ideal_pipeline_clocks\": %llu\n"
          "  }\n}\n",
          static_cast<unsigned long long>(sum_P_clk),
          static_cast<unsigned long long>(sum_C_clk),
          static_cast<unsigned long long>(sum_P_clk + sum_C_clk),
          static_cast<unsigned long long>(ideal_pipe_clk));
    } else {
      std::fprintf(fp, "\n}\n");
    }
    std::fclose(fp);
  }

  std::printf(
      "[%s] fixture=%s mode=%s sched=%s Q=%d N_c=%d G=%d R=%d S=%d splits=%d local_first=%d "
      "ids=%zu/%zu rel_l2=%.6f max_abs=%.6f time=%.3f us\n",
      passed ? "PASS" : "FAIL",
      fixture_name.c_str(), cfg.mode.c_str(), cfg.schedule.c_str(),
      Q, N_c, eff_G, cfg.rows_per_domain, cfg.shards, cfg.splits, cfg.local_first,
      ids_matched, ids_elems, rel_l2, max_abs, elapsed_ms * 1000.0);

  for (cudaEvent_t ev : cons_done_ev) {
    if (ev) cudaEventDestroy(ev);
  }
  if (stream0) cudaStreamDestroy(stream0);
  if (stream1) cudaStreamDestroy(stream1);
  if (aws.d_row_descs) {
    cudaFree(aws.d_row_descs);
    cudaFree(aws.d_shard_descs);
    cudaFree(aws.d_ring_ids);
    cudaFree(aws.d_ring_comp);
    cudaFree(aws.d_shard_tuples);
    cudaFree(aws.d_shard_comp);
    cudaFree(aws.d_group_done);
    cudaFree(aws.d_ring_released);
    cudaFree(aws.d_group_timings);
  }
  if (nws.d_scores) {
    cudaFree(nws.d_scores);
    cudaFree(nws.d_shard_pairs);
    cudaFree(nws.d_shard_counts);
  }
  if (split_ws.ws_O) {
    cudaFree(split_ws.ws_O);
    cudaFree(split_ws.ws_m);
    cudaFree(split_ws.ws_d);
    cudaFree(split_ws.ws_arrive);
  }
  if (d_oracle_ids) cudaFree(d_oracle_ids);
  cudaFree(d_out);
  cudaFree(d_completion);
  cudaFree(d_ids);
  cudaFree(d_sink);
  cudaFree(d_local_map);
  cudaFree(d_token_map);
  cudaFree(d_ak);
  cudaFree(d_aq);
  cudaFree(d_local_cnt);
  cudaFree(d_n_visible);
  cudaFree(d_weights);
  cudaFree(d_k_idx);
  cudaFree(d_q_idx);

  return passed ? 0 : 1;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "FATAL: %s\n", ex.what());
  return 2;
}
