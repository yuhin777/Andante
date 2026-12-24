// Reuse the V10 input format, heap frontend, dependency scheduler and grants.
#include "feedback.hpp"
#include <iostream>
#include <sstream>
#include <chrono>
using namespace andante::v11;

static double number(const std::string &text) {
  size_t n = 0;
  const double value = std::stod(text, &n);
  check(n == text.size() && std::isfinite(value), "expected a finite number");
  return value;
}

static int execute(int argc, char **argv) {
  std::cout << std::setprecision(16);
  const auto start = std::chrono::steady_clock::now();
  const std::string cmd = argc > 1 ? argv[1] : "";
  const int map_count = argc - 6;
  check((cmd == "prefill" && map_count >= 1 && map_count <= 16) || (cmd == "solo" && map_count == 1),
        "prefill MAP READ WRITE WB COLD [MAP1 ...] or solo MAP READ WRITE WB COLD");
  // The isolated 5080 counter check and the target projection share the
  // same trace model. Only their physical geometry and sampling differ.
  const bool solo = cmd == "solo";
  Config c;
  c.mib = solo ? 64 : 96;
  c.stride = solo ? 64 : 256;
  constexpr int passes = 3;
  Footprint aux{number(argv[3]), number(argv[4]), number(argv[5]), number(argv[6])};
  check(aux.read >= aux.cold && aux.cold >= 0 && aux.write >= aux.external &&
        aux.external >= 0 && aux.read < 4*(1ull<<30) && aux.write < 4*(1ull<<30),
        "invalid auxiliary traffic");
  Layout layout(c);
  std::vector<MainTemplate> maps;
  maps.reserve(map_count);
  maps.emplace_back(layout, argv[2], solo ? 84 : 170);
  const auto &m = maps.front();
  Stats kv;
  if (solo) {
    // Only the timing of arrivals at the pending table uses this duration.
    // Tag reuse and the DRAM byte target are never taken from a counter.
    double duration=0;
    check(bool(std::cin>>duration) && duration>=1 && duration<1e9,"solo duration");
    Trace tr(duration);
    emit_main(layout,m,tr,0,aux,[&](double f){return f*duration;});
    Cache cache(c);
    Stats other;
    tr.replay([&](Access e){
      cache.access(e.time,e.line,e.mask,e.kind==Write,e.kind==Kv?kv:other);
    });
    std::cout<<"{\"blocked\":"<<cache.blocked;
  } else {
    std::ostringstream data;
    data<<std::cin.rdbuf();
    std::istringstream header(data.str());
    int sms=0,batch=0;
    check(pf::read_version(header)==10 && bool(header>>sms>>batch) && sms==170 &&
          batch>=1 && batch<=16,"heap scheduler shape");
    check(map_count == 1 || map_count == batch, "expected one map or one map per request");
    for (int i = 7; i < argc; ++i) {
      maps.emplace_back(layout, argv[i], 170);
      const auto &other = maps.back();
      // The grid service uses a single set of per-bin offers for the batch.
      check(other.geometry == m.geometry && other.visits == m.visits && other.bytes == m.bytes,
            "incompatible request maps");
    }
    Feedback feedback(batch);
    Result stats;
    double last=0;
    std::ostringstream history;
    for (int pass=0;pass<=passes;pass++) {
      Coupled w(feedback,m,aux);
      std::istringstream in(data.str());
      std::ostringstream out;
      pf::run(in,out,w);
      check(std::abs(w.main_l2/aux.total(m)/batch-1)<1e-8 &&
            w.id_bytes*tiles==m.ids && std::abs(w.stores/m.ids/batch-1)<1.e-8,
            "Main or ID traffic conservation");
      if (pass)
        check(std::abs(w.scan_dram/stats.expected_scan-1)<1.e-7 &&
              std::abs(w.main_dram/stats.expected_main-1)<1.e-7,"DRAM phase conservation");
      if (pass) history<<',';
      history<<std::setprecision(16)<<w.now;
      if (pass==passes) {
        std::string raw=out.str();
        check(stats.key.reads==stats.key.fills+stats.key.hits+stats.key.joined+stats.key.retries,
              "K sector accounting");
        std::cout<<raw.substr(0,raw.rfind('}'))<<",\"k_reads\":"<<stats.key.reads
                 <<",\"k_fills\":"<<stats.key.fills<<",\"k_hits\":"<<stats.key.hits
                 <<",\"k_joined\":"<<stats.key.joined<<",\"k_retries\":"<<stats.key.retries
                 <<",\"evicted\":"<<stats.key.evicted+stats.kv.evicted
                 <<",\"evicted_all\":"<<stats.evicted
                 <<",\"dirty\":"<<stats.dirty<<",\"blocked\":"<<stats.blocked
                 <<",\"effective_kv_fraction\":"<<stats.kv_dram/(m.rounded*batch)
                 <<",\"id_fraction\":"<<stats.id.miss()<<",\"sampled_events\":"<<stats.touched
                 <<",\"max_bin_residual\":"<<stats.residual
                 <<",\"relative_change\":"<<std::abs(w.now/last-1)
                 <<",\"wall_cycles\":["<<history.str()<<"]";
        kv=stats.kv;
        break;
      }
      last=w.now;
      Feedback next(batch);
      stats=replay(w,layout,maps,aux,next);
      feedback=std::move(next);
    }
  }
  check(kv.reads && kv.reads==kv.fills+kv.hits+kv.joined+kv.retries,"sector accounting");
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  std::cout<<",\"kv_logical\":"<<m.logical<<",\"kv_rounded\":"<<m.rounded
           <<",\"id_bytes\":"<<m.ids<<",\"visits\":"<<m.visits
           <<",\"kv_reads\":"<<kv.reads<<",\"kv_hits\":"<<kv.hits
           <<",\"kv_fills\":"<<kv.fills<<",\"kv_joined\":"<<kv.joined
           <<",\"kv_retries\":"<<kv.retries<<",\"kv_fraction\":"<<kv.miss()
           <<",\"seconds\":"<<seconds<<"}\n";
  return 0;
}
int main(int argc,char **argv) {
  try {return execute(argc,argv);}
  catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
  }
}
