// Replay real mappings with the proxy geometry. Read only geometry and solo
// durations. Projection of the frozen V11 pair model, with times in ns.
#include "../../../../sm120/model/v11/trace.hpp"
#include "../../../../sm120/model/runtime/prefill.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>

using namespace andante::v11;
using Grid = andante::sm120::prefill::GridService;
using Timer = std::chrono::steady_clock;
double elapsed(Timer::time_point start) {
  return std::chrono::duration<double>(Timer::now()-start).count();
}
struct Clock {
  double start,finish,cut=0,progress=0,lead=0,duration=0;
  double wall(double q) const {
    if (!duration) return start+(finish-start)*q;
    if (q<lead) return start+q*duration;
    double begin=start+lead*duration;
    if (q<progress) return begin+(cut-begin)*(q-lead)/(progress-lead);
    return progress>=1 ? finish : cut+(finish-cut)*(q-progress)/(1-progress);
  }
  double span() const {return finish-start;}
};
using Pair=std::array<Clock,2>;
struct Run {
  std::string name,variant,path;
  int length,fan,local,ratio,p,ni,na,warm,n;
  u64 stride,logical,unique=0;
  double ti,ta,tc,l2,dram;
  Footprint aux;
  Config c;
  bool simple=false,split=false;
  void config() {
    c.mib=64; c.latency=312; c.stride=32;
    auto v=variant;
    simple=(v=="M0"||v=="M1"||v=="M2"||v=="M3");
    split=(simple||v=="private");
    if (v=="M4") c.policy="rd";
    if (v=="fifo") c.policy="fifo";
    if (v=="no_merge") c.merge=0;
    if (v=="ways8") c.ways=8;
    if (v=="ways32") c.ways=32;
    if (v=="cap48") c.mib=48;
    if (v=="cap80") c.mib=80;
    if (v=="sample128") c.stride=128;
    if (v=="sample8") c.stride=8;
    check(n>0 && ti>0 && ta>0 && tc>0 && ni==8 && na==84 && 128%fan==0 &&
          l2>0 && dram>0 && stride==u64(length/ratio/16)*1088,"geometry");
  }
  Pair schedule(const std::string &mode,double lag,bool ctrl,double il,double al,
                double id,double ad) const {
    double di=mode=="A"?0:std::max({ctrl?tc:ti,il/l2,id/dram});
    double da=mode=="I"?0:std::max({ta,al/l2,ad/dram});
    double si=mode=="AI"?da:std::max(0.,-lag);
    double sa=mode=="IA"?di:std::max(0.,lag);
    Pair clocks{{{si,si+di},{sa,sa+da}}};
    double begin=std::max(si,sa);
    if (begin >= std::min(si+di,sa+da)) return clocks;
    int order=variant=="I_first"?1:variant=="A_first"?2:0;
    int sources=variant=="dominant"?0:variant=="equal"?na:variant=="warp"?128:ni;
    auto [f,g]=Grid::grants(il/di/l2,id/di/dram,al/da/l2,ad/da/dram,order,sources,na);
    check(f>=0 && g>=0 && f+g>0,"grants");
    double both=std::min(f?(di+si-begin)/f:INFINITY,g?(da+sa-begin)/g:INFINITY);
    for(int j=0;j<2;j++) {
      auto &clock=clocks[j];
      double d=j?da:di, grant=j?g:f;
      clock.cut=begin+both;
      clock.duration=d;
      clock.lead=(begin-clock.start)/d;
      clock.progress=std::min(1.,clock.lead+grant*both/d);
      clock.finish=clock.cut+(1-clock.progress)*d;
    }
    return clocks;
  }
  std::vector<Access> keys(const Layout &map) {
    std::vector<Access> result;
    u64 total=0;
    double duration=issue(stride/32-1,p,852);
    // Prefix length varies even when readers use the same history.
    for (int start=0;start<128;start+=fan) {
      std::array<u64,128> end{};
      for (int j=0;j<fan;j++) {
        end[j]=1088ull*(((length-1024+8*(start+j+1)-local)/ratio+15)/16);
        total+=end[j];
      }
      unique+=end[fan-1];
      if (simple) continue;
      u64 base=arena+stride*(start/fan);
      map.span(base,end[fan-1],[&](u64 line,u32 mask){
        for(int bit=0;bit<4;bit++) if (mask&(1u<<bit)) {
          u64 pos=128*line+32*bit-base;
          int lo=std::upper_bound(end.begin(),end.begin()+fan,pos)-end.begin();
          double q=(issue(pos/32,p,852)-1)/duration;
          auto push=[&](double t,int copies) {
            if(copies) result.push_back({t,u32(line),uint8_t(1u<<bit),Key,0,uint8_t(copies),0});
          };
          if (variant=="skew") {
            int first=std::max(0,fan/2-lo);
            push(q/1.25,first); push((q+.25)/1.25,fan-lo-first);
          } else push(q,fan-lo);
        }
      });
    }
    check(total==logical && unique<=logical,"K byte mismatch");
    std::sort(result.begin(),result.end());
    return result;
  }
  void run() {
    auto setup=Timer::now();
    config();
    Layout map(c);
    MainTemplate m(map,path.c_str(),na,false);
    Trace trace(1);
    emit_main(map,m,trace,0,aux,[](double q){return q;});
    auto &a=trace.bucket[0];
    std::sort(a.begin(),a.end());
    auto k=keys(map);
    double prep=elapsed(setup);
    Cache initial(c);
    Stats dummy;
    if (warm) for(auto &e:a) initial.access(ta*e.time,e.line,e.mask,e.kind==Write,dummy);
    double origin=warm ? std::max(ta,initial.now)+5000 : 0;
    double preheat=elapsed(setup)-prep;
    for (int job=0;job<n;job++) {
      auto begin=Timer::now();
      std::string label;
      double lag;
      check(bool(std::cin>>label>>lag),"mode");
      bool ctrl=label.find("control_")==0;
      std::string mode=ctrl?label.substr(8):label;
      bool use_k=!ctrl && mode!="A", use_a=mode!="I";
      double il=use_k?logical:0, al=use_a?aux.total(m):0;
      double id=0,ad=0,residual=0,kv=0;
      u64 joined=0,retries=0,blocked=0;
      int passes=0;
      Pair clocks{};
      for (int pass=0;pass<4;pass++) {
        clocks=schedule(mode,lag,ctrl,il,al,id,ad);
        Cache shared=initial,other(c);
        Cache &idx=split?other:shared;
        Stats ks,ids,scratch;
        std::array<Stats,bins> bybin{};
        size_t x=use_k?0:k.size(),y=use_a?0:a.size();
        while(x<k.size()||y<a.size()) {
          double it=x==k.size()?INFINITY:clocks[0].wall(k[x].time);
          double at=y==a.size()?INFINITY:clocks[1].wall(a[y].time);
          if(it<=at) {
            auto &e=k[x++];
            for(int j=0;j<e.copies;j++) idx.access(origin+it,e.line,e.mask,false,ks);
          } else {
            auto &e=a[y++];
            Stats &s=e.kind==Kv?bybin[e.bin]:e.kind==Index?ids:scratch;
            shared.access(origin+at,e.line,e.mask,e.kind==Write,s);
          }
        }
        kv=0;
        for(int j=0;j<bins;j++) kv+=bybin[j].miss()*m.bytes[j];
        double next_a=use_a?kv+m.ids*ids.miss()+aux.cold+aux.external:0;
        // Each history has a single launch cohort in the real panel.
        double next_i=!use_k?0:simple?(variant=="M1"?il:variant=="M2"?il*.5:unique):il*ks.miss();
        check(!use_k||simple||ks.reads,"empty K");
        residual=std::max(std::abs(id-next_i)/std::max(1.,il),std::abs(ad-next_a)/std::max(1.,al));
        id=next_i; ad=next_a; joined=ks.joined; retries=ks.retries;
        blocked=shared.blocked+other.blocked;
        ++passes;
        if(residual==0) break;
      }
      auto t=schedule(mode,lag,ctrl,il,al,id,ad);
      double ov=std::max(0.,std::min(t[0].finish,t[1].finish)-std::max(t[0].start,t[1].start));
      double w=use_a?aux.write:0,wb=use_a?aux.external:0;
      std::cout<<std::setprecision(15)<<name<<','<<label<<','<<variant<<','<<lag<<','
        <<il+al-w<<','<<w<<','<<id+ad-wb<<','<<wb<<','<<il<<','<<id<<','<<unique<<','<<kv<<','
        <<t[0].span()<<','<<t[1].span()<<','<<std::max(t[0].finish,t[1].finish)<<','<<ov<<','
        <<joined<<','<<retries<<','<<blocked<<','<<passes<<','<<residual<<','
        <<prep/n<<','<<preheat/n<<','<<elapsed(begin)<<'\n';
    }
  }
};
int main() {
  for (;;) {
    Run p;
    if(!(std::cin>>p.name)) return std::cin.eof()?0:2;
    auto &f=p.aux;
    check(bool(std::cin>>p.variant>>p.path>>p.length>>p.fan>>p.local>>p.ratio>>p.p>>p.ni>>p.na
       >>p.warm>>p.stride>>p.logical>>p.ti>>p.ta>>p.tc>>p.l2>>p.dram
       >>f.read>>f.write>>f.external>>f.cold>>p.n),"input");
    p.run();
  }
}
