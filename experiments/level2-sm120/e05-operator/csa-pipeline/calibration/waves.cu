// Physical-device group service probe. Never run MMIO on hardware.
// Reuse the portable exact Native kernels from the calibration bridge.
#include "bridge.cu"
#include <chrono>

namespace {
using csa::prep::check;

struct Replay {
  cudaGraphExec_t graph{};
  std::vector<cudaEvent_t> events;
  cudaStream_t stream;
  bool marked;

  Replay(Control &c, const std::vector<csa::Group> &groups, cudaStream_t s, bool marks)
      : stream(s), marked(marks) {
    if (marked) {
      events.resize(2 + 3 * groups.size());
      for (auto &e : events) check(cudaEventCreate(&e));
    }
    size_t pos = 0;
    auto stamp = [&]() {
      if (marked) check(cudaEventRecordWithFlags(events.at(pos++), stream, cudaEventRecordExternal));
    };
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    stamp();
    c.in.launch_index(stream);
    c.in.launch_attention_inputs(stream);
    stamp();
    for (const auto &g : groups) {
      check(cudaError_t(select_control(&c, stream, g.start, g.rows, 0)));
      stamp();
      check(cudaError_t(map_control(&c, stream, g.start, g.rows)));
      stamp();
      check(cudaError_t(attend_control(&c, stream, g.start, g.rows)));
      stamp();
    }
    cudaGraph_t captured;
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphInstantiate(&graph, captured, 0));
    check(cudaGraphDestroy(captured));
  }

  void launch() { check(cudaGraphLaunch(graph, stream)); }

  ~Replay() {
    cudaGraphExecDestroy(graph);
    for (auto e : events) cudaEventDestroy(e);
  }
};

float us(cudaEvent_t a, cudaEvent_t b) {
  float ms;
  check(cudaEventElapsedTime(&ms, a, b));
  return ms * 1000;
}
}  // namespace

int main(int argc, char **argv) try {
  if (argc != 4 || std::getenv("GPGPUSIM_CONFIG"))
    throw std::runtime_error("usage on hardware: waves B1_INPUT OUTPUT GROUP_CAP");
  const std::string root = argv[1], out = argv[2];
  const auto meta = read_text_file(root + "/manifest.json");
  if (json_int(meta, "batch") != 1 || json_int(meta, "rows") != chunk)
    throw std::runtime_error("requires one 1024-query request");
  const int length = json_int(meta, "length"), keys = length / 4;
  const auto plan = csa::group_plan(chunk, std::stoi(argv[3]), 2, std::getenv("CSA_GROUP_PLAN"));
  mkdir_p(out);
  csa::prep::Allocations mem;
  void *buffers[] = {
      mem.alloc<uint32_t>(chunk * CSA_TOPK), mem.alloc<int32_t>(chunk * CSA_WINDOW),
      mem.alloc<int32_t>(chunk * CSA_TOPK), mem.alloc<int32_t>(chunk), mem.alloc<int32_t>(chunk),
      mem.alloc<uint16_t>(chunk * head_elems), mem.alloc<float>(chunk * CSA_H_Q),
      mem.alloc<uint8_t>(chunk * CSA_H_IDX * 64), mem.alloc<uint32_t>(chunk * CSA_H_IDX),
      mem.alloc<uint8_t>(keys * 64), mem.alloc<uint32_t>(keys), mem.alloc<float>(chunk * CSA_H_IDX)};
  Control c(root.c_str(), length, buffers);
  cudaStream_t s;
  check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t a, b;
  check(cudaEventCreate(&a));
  check(cudaEventCreate(&b));
  int sms;
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("length=%d sms=%d projection=%d\n", length, sms, CSA_PROJECTION);
  // Initialize the exact launch shapes, including dynamic shared memory.
  c.in.launch_index(s);
  c.in.launch_attention_inputs(s);
  for (const auto &g : plan) {
    check(cudaError_t(select_control(&c, s, g.start, g.rows, 0)));
    check(cudaError_t(map_control(&c, s, g.start, g.rows)));
    check(cudaError_t(attend_control(&c, s, g.start, g.rows)));
  }
  check(cudaStreamSynchronize(s));
  Replay plain(c, plan, s, false), marked(c, plan, s, true);
  auto &e = marked.events;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  do {
    plain.launch();
    marked.launch();
    check(cudaStreamSynchronize(s));
  } while (std::chrono::steady_clock::now() < until);
  std::ofstream samples(out + "/samples.csv");
  samples << "sample,group,start,rows,full_us,marked_us,prep_us,index_us,map_us,attention_us\n";
  for (int i = 0; i < 21; ++i) {
    check(cudaEventRecord(a, s));
    plain.launch();
    check(cudaEventRecord(b, s));
    marked.launch();
    check(cudaStreamSynchronize(s));
    for (size_t g = 0; g < plan.size(); ++g) {
      const int p = 1 + 3 * g;
      samples << i << ',' << g << ',' << plan[g].start << ',' << plan[g].rows << ','
              << us(a, b) << ',' << us(e.front(), e.back()) << ',' << us(e[0], e[1]) << ','
              << us(e[p], e[p+1]) << ',' << us(e[p+1], e[p+2]) << ',' << us(e[p+2], e[p+3]) << '\n';
    }
  }
  samples.close();
  if (!samples) throw std::runtime_error("cannot save wave samples");
  for (auto *r : {&plain, &marked}) {
    const auto &v = c.result;
    check(cudaMemsetAsync(v.ids, 0xff, chunk * CSA_TOPK * 4, s));
    check(cudaMemsetAsync(v.local, 0xff, chunk * CSA_WINDOW * 4, s));
    check(cudaMemsetAsync(v.extra, 0xff, chunk * CSA_TOPK * 4, s));
    check(cudaMemsetAsync(v.out, 0xff, chunk * head_elems * 2, s));
    r->launch();
    check(cudaStreamSynchronize(s));
    const auto dest = out + (r->marked ? "/marked" : "/plain");
    mkdir_p(dest);
    validate(root, dest, 0, chunk, keys, v);
  }
  check(cudaEventDestroy(a));
  check(cudaEventDestroy(b));
  check(cudaStreamDestroy(s));
  std::puts("PASS unmarked and marked full replays");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
