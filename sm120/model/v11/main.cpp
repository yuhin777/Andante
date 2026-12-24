// Reuse the V10 input format, heap frontend, dependency scheduler and grants.
#include "feedback.hpp"
#include <iostream>
#include <sstream>
#include <chrono>
using namespace andante::v11;

static int execute(int argc,char **argv) {
  std::cout<<std::setprecision(16);
  auto start=std::chrono::steady_clock::now();
  std::string cmd=argc>1?argv[1]:"";
  if (cmd=="prefill" && argc==2) {
    pf::run(std::cin,std::cout);
    return 0;
  }
  check((cmd=="solo" || cmd=="prefill") && argc==18,
        "solo|prefill map policy MiB ways stride seed merge slots fill_cycles lanes variant passes read write wb cold");
  Config c;
  c.policy=argv[3]; c.mib=std::stoul(argv[4]); c.ways=std::stoul(argv[5]);
  c.stride=std::stoul(argv[6]); c.seed=std::stoul(argv[7]); c.merge=std::stoul(argv[8]);
  c.mshrs=std::stoul(argv[9]); c.latency=std::stod(argv[10]);
  int lanes=std::stoi(argv[11]);
  std::string variant=argv[12];
  int passes=std::stoi(argv[13]);
  Footprint aux{std::stod(argv[14]),std::stod(argv[15]),std::stod(argv[16]),std::stod(argv[17])};
  check(lanes>=1 && lanes<=512 && passes>0 && passes<=20 &&
        aux.read>=aux.cold && aux.cold>=0 && aux.write>=aux.external && aux.external>=0 &&
        aux.read<4*(1ull<<30) && aux.write<4*(1ull<<30),"simulation config");
  check(variant=="base" || variant=="private" || variant=="sequential" || variant=="skew",
        "unknown replay");
  Layout layout(c);
  check(5632%c.stride==0 && uint64_t(arena)%(layout.sets*128)==0,"sampling geometry");
  MainTemplate m(layout,argv[2],lanes,variant=="sequential");
  Stats kv;
  if (cmd=="solo") {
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
          batch>=1 && batch<=16,"V10 scheduler shape");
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
      stats=replay(w,layout,m,aux,next,variant=="private",variant=="skew");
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
