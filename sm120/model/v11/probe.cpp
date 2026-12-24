// Replay the cooperative 5080 probes. Only solo times and programmed offsets
// are timing inputs. Deliberately no reader for observed concurrent counters.
#include "cache.hpp"
#include "../runtime/prefill.hpp"
#include <chrono>
#include <iostream>

using namespace andante::v11;
using Grid = andante::sm120::prefill::GridService;
struct Input {
  int ni,na,k,fan,a,laps,stride;
  double lag,ti,ta,l2,dram;
  std::string mode;
};
struct Burst {
  double frac;
  u64 line;
};
using Stream = std::vector<Burst>;
struct Clock {
  double start,finish,cut,progress,lead=0,duration=0;
  double wall(double fraction) const {
    if (fraction<lead) return start+fraction*duration;
    double join=start+lead*duration;
    return fraction<progress ? join+(cut-join)*(fraction-lead)/(progress-lead) :
           progress>=1 ? finish : cut+(finish-cut)*(fraction-progress)/(1-progress);
  }
};
using Pair = std::array<Clock,2>;
Pair schedule(Input p, double ki, double ka) {
  // Max, never sum, the measured duration and the two traffic floors.
  double x=p.ni*p.k*double(MiB), y=p.a*p.laps*double(MiB);
  double di=std::max({p.ti,x/p.l2,x*ki/p.dram});
  double da=std::max({p.ta,y/p.l2,y*ka/p.dram});
  if (p.mode=="I") da=0;
  if (p.mode=="A") di=0;
  double si=p.mode=="AI"?da:std::max(0.,-p.lag);
  double sa=p.mode=="IA"?di:std::max(0.,p.lag);
  Pair out{{{si,si+di,si,0},{sa,sa+da,sa,0}}};
  double begin=std::max(si,sa);
  if (begin >= std::min(si+di,sa+da)) return out;
  auto [f,g]=Grid::grants(x/di/p.l2,x*ki/di/p.dram,y/da/p.l2,y*ka/da/p.dram,0,p.ni,p.na);
  double both=std::min((di+si-begin)/f,(da+sa-begin)/g);
  // Split at both release and finish in the trace code below.
  for (int j=0;j<2;j++) {
    auto &c=out[j];
    double d=j?da:di, grant=j?g:f;
    c.cut=begin+both;
    c.duration=d;
    c.lead=(begin-c.start)/d;
    c.progress=std::min(1.,(begin-c.start+grant*both)/d);
    c.finish=c.cut+(1-c.progress)*d;
  }
  return out;
}
void run(Input p,Config cfg) {
  auto start=std::chrono::steady_clock::now();
  bool separate=cfg.policy=="private", half=cfg.policy=="half";
  if (separate || half) cfg.policy="lru";
  Layout map(cfg);
  Stream i,a;
  int records=p.a*2048;
  if (p.mode!="A") {
    // Warp t consumes 512 contiguous bytes. The same offset across
    // scan CTAs is logically simultaneous; each copy gets its own address.
    for (int r=0;r<p.k*2048;r++) for (int copy=0;copy<p.ni/p.fan;copy++) {
      map.span(u64(copy)*p.k*MiB+512*r,512,[&](u64 line,u32 mask){
        check(mask==15,"unaligned I");
        for (int lane=0;lane<p.fan;lane++) i.push_back({double(r)/(p.k*2048),line});
      });
    }
  }
  if (p.mode!="I") {
    for (int lap=0;lap<p.laps;lap++) for (int t=0;t<records;t++) {
      u64 addr=1024*MiB+512*(u64(t)*p.stride%records);
      map.span(addr,512,[&](u64 line,u32 mask) {
        check(mask==15,"unaligned A");
        a.push_back({(lap+double(t)/records)/p.laps,line});
      });
    }
  }
  double ki=0,ka=0,residual=0;
  Pair clocks{};
  Stats s[2];
  u64 blocked=0;
  for (int pass=0;pass<4;pass++) {
    clocks=schedule(p,ki,ka);
    Cache cache(cfg),second(cfg);
    s[0]=s[1]=Stats{};
    size_t m=0,n=0;
    while (m<i.size() || n<a.size()) {
      double ii=m==i.size()?INFINITY:clocks[0].wall(i[m].frac);
      double aa=n==a.size()?INFINITY:clocks[1].wall(a[n].frac);
      if (ii<=aa) cache.access(ii,i[m++].line,15,false,s[0]);
      else (separate?second:cache).access(aa,a[n++].line,15,false,s[1]);
    }
    blocked=cache.blocked+second.blocked;
    residual=std::max(std::abs(ki-s[0].miss()),std::abs(ka-s[1].miss()));
    ki=s[0].miss(); ka=s[1].miss();
  }
  if (half && p.mode!="A") ki=0.5;
  auto t=schedule(p,ki,ka);
  double il=p.mode=="A"?0:p.ni*p.k*double(MiB), al=p.mode=="I"?0:p.a*p.laps*double(MiB);
  check((!il || s[0].reads) && (!al || s[1].reads), "empty sampled stream");
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  std::cout << std::setprecision(14) << il+al << ' ' << il*ki+al*ka << ' '
            << ki << ' ' << ka << ' ' << t[0].finish-t[0].start << ' '
            << t[1].finish-t[1].start << ' ' << std::max(t[0].finish,t[1].finish)
            << ' ' << residual << ' ' << s[0].joined+s[1].joined << ' '
            << s[0].retries+s[1].retries << ' ' << blocked << ' ' << seconds << '\n';
}
int main() {
  Input p;
  Config c;
  c.mib=64;
  c.latency=312; // ns, prior service assumption
  while (std::cin >> p.mode >> p.ni >> p.na >> p.k >> p.fan >> p.a >> p.laps
         >> p.stride >> p.lag >> p.ti >> p.ta >> p.l2 >> p.dram
         >> c.policy >> c.stride >> c.ways >> c.merge >> c.seed) {
    check(p.ti>0 && p.ta>0 && p.l2>0 && p.dram>0 && p.fan>0 && p.ni%p.fan==0,"probe input");
    run(p,c);
  }
  return std::cin.eof()?0:2;
}
