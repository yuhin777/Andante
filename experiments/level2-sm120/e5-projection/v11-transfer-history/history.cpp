// Adapter for the archived 8-CTA grid. The interface excludes concurrent observations.
#include "../../../../sm120/model/v11/trace.hpp"
#include "../../../../sm120/model/runtime/prefill.hpp"
#include "../v11-contention/coincidence.hpp"
#include <iomanip>
#include <iostream>

using namespace andante::v11;
using Grid = andante::sm120::prefill::GridService;

namespace {
struct Tile {
  u64 span, walk_ns, retire_ns;
};

struct Arm {
  double start, solo;
  double first = 1., mixed = 0., duration = 0.;
  double time(double f) const {
    if (f <= first) return start + solo*f;
    if (f < first + mixed) return start + solo*first + duration*(f-first)/mixed;
    return start + solo*(f-mixed) + duration;
  }
  double end() const { return time(1.); }
};

struct Group {
  std::string key;
  u64 q, k, output, q_ns, spacing=0;
  double l2, dram;
  Footprint aux;
  std::array<Tile,128> tiles;

  void input() {
    check(bool(std::cin >> key >> q >> k >> output >> q_ns >> l2 >> dram >>
               aux.read >> aux.write >> aux.external >> aux.cold), "header");
    u64 sum=0;
    for (auto &t:tiles) {
      check(bool(std::cin >> t.span >> t.walk_ns >> t.retire_ns),"tile");
      sum+=t.span;
      spacing=std::max(spacing,t.span);
    }
    check(k==sum && q%128==0 && output%128==0 && spacing*64 < Q,"scanner geometry");
  }

  // The measured program walks 512 uint4 vectors per absolute time gate.
  // Use line order inside a gate. The observed solo scales the prior uniformly.
  std::vector<Access> scanner(const Layout &map, bool common) const {
    std::vector<Access> data;
    u64 pub=output/128;
    double store_ns=double(pub/4)*2000/2730;
    u64 pre=43+q_ns, tail=312;
    u64 last=0;
    for(auto &t:tiles) last=std::max(last,pre+t.walk_ns+t.retire_ns);
    const double period=last+store_ns+tail;
    for(unsigned w=0; w<128; ++w) {
      const Tile &t=tiles[w];
      auto seq=[&](Kind kind,u64 base,u64 size,double begin,double span) {
        map.span(base,size,[&](u64 line,u32 mask) {
          u64 pos=std::max(base,line*128)-base;
          // The barrier after each gate precedes the next group of loads.
          u64 batch=kind==Publish?1024:8192;
          double at=begin+span*double(pos/batch*batch)/size;
          check(line<=UINT32_MAX && at<period, "scanner address or clock");
          data.push_back({at/period,u32(line),uint8_t(mask),kind,uint16_t(w),1,0});
        });
      };
      seq(Query,arena+Q+w*(q/128),q/128,43,q_ns);
      seq(Key,arena+(common?0:w/2)*spacing,t.span,pre,t.walk_ns);
      seq(Publish,arena+IDs+w*pub,pub,pre+t.walk_ns+t.retire_ns,store_ns);
    }
    std::sort(data.begin(),data.end());
    return data;
  }

  std::array<Arm,2> schedule(double si,double sa,double ti,double ta,double a_l2,
                              double i_dr,double a_dr,bool dual) const {
    double i_l2=q+k+output;
    double di=std::max({ti,i_l2/l2,i_dr/dram});
    double da=std::max({ta,a_l2/l2,a_dr/dram});
    Arm i{si,di}, a{sa,da};
    double t=std::max(si,sa);
    if (t>=std::min(i.end(),a.end())) return {i,a};
    double x=i_l2/di/l2,y=i_dr/di/dram,u=a_l2/da/l2,v=a_dr/da/dram;
    auto hard=Grid::grants(x,y,u,v,0,8,170);
    auto [f,g]=Coincidence::bound(hard,x,y,u,v,dual?.5:0.);
    check(f>=0 && g>=0 && f+g>0, "grants");
    double dt=std::min(f ? (si+di-t)/f : INFINITY,g ? (sa+da-t)/g : INFINITY);
    i.first=(t-si)/di;
    a.first=(t-sa)/da;
    i.duration=a.duration=dt;
    i.mixed=std::min(1.-i.first,dt*f/di);
    a.mixed=std::min(1.-a.first,dt*g/da);
    return {i,a};
  }

  void replay(const char *path,unsigned stride) {
    Config cfg;
    cfg.mib=96;
    cfg.latency=312;
    cfg.stride=stride;
    Layout map(cfg);
    auto paired=scanner(map,false);
    auto common=scanner(map,true);
    MainTemplate m(map,path,170,false);
    check(output==m.ids,"ID size");
    Trace trace(1);
    emit_main(map,m,trace,0,aux,[](double f){return f;});
    auto &main=trace.bucket[0];
    std::sort(main.begin(),main.end());
    for (int set=0;set<6;set++) {
      std::string phase,setup;
      double ti,ta,plus,minus;
      check(bool(std::cin>>phase>>setup>>ti>>ta>>plus>>minus),"solo clocks");
      check(ti>0 && ta>0 && plus>0 && minus<0,"clock sign");
      auto &index=setup=="warm_common"?common:paired;
      Cache initial(cfg);
      if (setup!="cold_pair") {
        Stats dummy;
        for(auto &r:main) initial.access(ta*r.time,r.line,r.mask,r.kind==Write,dummy);
      }
      const double origin=initial.now+5000.;
      for (auto mode:{"joint","plus","minus"}) {
        double lag=std::string(mode)=="plus"?plus:std::string(mode)=="minus"?minus:0;
        double si=std::max(-lag,0.),sa=std::max(lag,0.);
        auto line=[&](const char *variant,double i,double a,double wall) {
          std::cout<<std::setprecision(16)<<key<<','<<phase<<','<<setup<<','<<mode<<','
                   <<variant<<','<<lag<<','<<ti<<','<<ta<<','<<i<<','<<a<<','<<wall;
        };
        line("independent",ti,ta,std::max(si+ti,sa+ta));
        std::cout<<",,,,,,,,,\n";
        for(bool dual:{false,true}) {
          double il=q+k+output,al=aux.total(m),id=0,ad=0,k_dr=0,residual=0;
          int passes=0;
          for(int pass=0;pass<4;pass++) {
            auto [i,a]=schedule(si,sa,ti,ta,al,id,ad,dual);
            Cache cache=initial;
            Stats ks,qs,pub,lookup,scratch;
            std::array<Stats,bins> kv{};
            size_t x=0,y=0;
            while(x<index.size() || y<main.size()) {
              double ix=x<index.size()?i.time(index[x].time):INFINITY;
              double ay=y<main.size()?a.time(main[y].time):INFINITY;
              if (ix<=ay) {
                const auto &e=index[x++];
                auto &stats=e.kind==Key?ks:e.kind==Query?qs:pub;
                cache.access(origin+ix,e.line,e.mask,e.kind==Publish,stats);
              } else {
                const auto &e=main[y++];
                auto &stats=e.kind==Kv?kv[e.bin]:e.kind==Index?lookup:scratch;
                cache.access(origin+ay,e.line,e.mask,e.kind==Write,stats);
              }
            }
            // Q is a private one-touch stream. The ID store is charged once
            // on both links according to the V11 published-output convention.
            check(ks.reads && qs.reads && pub.writes,"empty sampled stream");
            k_dr=k*ks.miss();
            double next_i=q+k_dr+output;
            double next_a=m.ids*lookup.miss()+aux.cold+aux.external;
            for(unsigned j=0;j<bins;j++) next_a+=kv[j].miss()*m.bytes[j];
            residual=std::max(std::abs(id-next_i)/il,std::abs(ad-next_a)/al);
            id=next_i; ad=next_a;
            ++passes;
            if (residual==0) break;
          }
          auto [i,a]=schedule(si,sa,ti,ta,al,id,ad,dual);
          line(dual?"dual":"M5",i.end()-si,a.end()-sa,std::max(i.end(),a.end()));
          std::cout<<','<<il<<','<<al<<','<<id<<','<<ad<<','<<k_dr/k
                   <<','<<i.solo<<','<<a.solo<<','<<passes<<','<<residual<<'\n';
        }
      }
    }
  }
};
}  // namespace

int main(int argc,char **argv) {
  check(argc==3,"expected map path and sample stride");
  Group g;
  g.input();
  g.replay(argv[1],std::stoul(argv[2]));
}
