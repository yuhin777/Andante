#pragma once
#include "../runtime/prefill.hpp"
#include "trace.hpp"
#include "ports.hpp"
#include <map>

namespace andante::v11 {
namespace pf = andante::sm120::prefill;
constexpr int tiles=128;
struct Clocks {
  struct Point { double work,edge; };
  std::vector<Point> x{{0,0}};
  void save(double w,double t) {
    check(w>x.back().work && t>x.back().edge,"clock progress");
    x.push_back({w,t});
  }
  template<bool inverse=false> double lookup(double t) const {
    auto source=[](Point p){return inverse?p.edge:p.work;};
    auto target=[](Point p){return inverse?p.work:p.edge;};
    auto it=std::lower_bound(x.begin()+1,x.end(),t,
        [&](Point p,double v){ return source(p)<v; });
    if (it==x.end()) {
      check(t<=source(x.back())+1.e-4,"clock overrun");
      return target(x.back());
    }
    auto a=it[-1],b=*it;
    return target(a)+(target(b)-target(a))*(t-source(a))/(source(b)-source(a));
  }
};

struct Feedback {
  // The bootstrap has no assumed hit fraction. Charge all distinct offers,
  // then replace both vectors on each coupled pass.
  std::vector<double> key,attention;
  explicit Feedback(int batch) : key(batch*tiles,1.),attention(batch*bins,1.) {}
};

struct TileState { double qwall=0,kwork=0,write=0,rate=0; u64 bytes=0; };
struct GridState { double start=0,cycles=0; };
enum class Model { Base, Ports };

struct Coupled : pf::GridService {
  const Model model;
  const MainTemplate &mapping;
  const double main_bytes;
  double mixed_cycles = 0;
  const Feedback &prev;
  std::array<double,bins> rate{};
  std::vector<TileState> events;
  std::vector<GridState> grids;
  Clocks scan_clock,main_clock;
  int current=0;
  double demand=0,full=0,overlap=0;
  Coupled(const Feedback &p, const MainTemplate &m, Footprint aux, Model mode = Model::Base)
      : model(mode), mapping(m), main_bytes(aux.total(m)), prev(p),events(p.key.size()),grids(events.size()/tiles) {
    for (int b=0;b<bins;b++)
      rate[b]=(m.bytes[b]*bins+aux.read+aux.write+m.ids)/aux.total(m);
  }
  void setup(std::vector<pf::Tile> &records, int batch) {
    check(!priority && !private_ports && !extra_reads && !persist,
          "V11 requires the shared, non-priority grid without V9 sensitivity flags");
    check(records.size() == tiles && batch * tiles == int(events.size()), "V11 grid shape");
    // The legacy positional interface precomputed exactly these bytes.
    // A new trace record leaves this field empty instead of using a counter.
    check(mapping.ids == tiles * id_bytes && (query == 8*32*72 || query == 8*64*72) &&
          (!mapping.index_heads || query == 8*mapping.index_heads*72), "mapping and heap geometry");
    unsigned bound = mapping.context - 1024 - mapping.window;
    for (auto &tile : records) {
      bound += 8;
      const unsigned keys = mapping.ids == 1024*512*4 ? bound / 4 : bound;
      check(tile.ingress_bytes == query + 1088*((keys + 15) / 16), "mapping and scan length");
      check(tile.consumer_bytes == 0 ||
            std::abs(tile.consumer_bytes * tiles / main_bytes - 1) < 1e-8,
            "Main traffic disagrees with the supplied map");
      tile.consumer_bytes = main_bytes / tiles;
    }
    GridService::setup(records, batch);
  }
  void begin(const pf::Tile &t,int slot,int generation,double &reads) {
    events[slot].qwall=now+launch;
    GridService::begin(t,slot,generation,reads);
  }
  void begin_keys(const pf::Tile &t,const pf::Event &e,double &reads) {
    auto count=scan.tasks.size();
    GridService::begin_keys(t,e,reads);
    if (count==scan.tasks.size()) return;
    auto &s=events[e.slot];
    s.kwork=scan.now;
    s.bytes=t.ingress_bytes-query;
    s.rate=key_rate(t)*prev.key[e.slot];
    demand+=s.rate;
    check(s.bytes%1088==0 && s.bytes,"key layout");
  }
  void publish(const pf::Event &e,double duration) {
    auto &s=events[e.slot];
    demand-=s.rate;
    s.write=now+duration-(ack+id_bytes/2+(windows-1)*row_gap);
    GridService::publish(e,duration);
  }
  void push(pf::Event e) {
    check(e.count>0 && e.slot>=0,"unexpected preparation");
    current=e.slot/tiles;
    grids[current]={main.now,e.due};
    GridService::push(e);
  }
  pf::Step step(pf::Load load,double to_ack) {
    load.spill=load.reads>0?std::clamp(demand/load.reads,0.,1.):0.;
    double budget=INFINITY;
    if (load.computing) {
      auto [start,duration]=grids[current];
      double phase=(main.now-start)*bins/duration;
      int bin=std::clamp(int(phase+1.e-8),0,bins-1);
      if (bin<bins-1) budget=start+(bin+1)*duration/bins-main.now;
      load.consumer_spill=prev.attention[current*bins+bin];
      load.gathers*=rate[bin];
    }
    auto s = GridService::step(load, to_ack, budget, model == Model::Ports ? ports : nullptr);
    if ((load.reads > 0 || loading) && load.gathers > 0) mixed_cycles += s.dt;
    if (s.dt>0) {
      if (load.computing && load.reads>0) {
        overlap+=s.dt;
        if (load.active-pending-loading==load.sms) full+=s.dt;
      }
      scan_clock.save(scan.now,now+s.dt);
      main_clock.save(main.now,now+s.dt);
    }
    return s;
  }
  void report(std::ostream &out) const {
    GridService::report(out);
    out<<",\"full\":"<<full<<",\"overlap\":"<<overlap
       <<",\"mixed_cycles\":"<<mixed_cycles;
  }
};

struct Result {
  Stats key,kv,id;
  u64 blocked=0,dirty=0,evicted=0,touched=0;
  double residual=0,expected_scan=0,expected_main=0,kv_dram=0;
};

inline void accumulate(Stats &a,Stats b) {
  a.reads+=b.reads; a.fills+=b.fills; a.hits+=b.hits; a.joined+=b.joined;
  a.retries+=b.retries; a.evicted+=b.evicted; a.dirty+=b.dirty;
}

// One cache lasts through drain. A new pass starts cold at the SAME batch
// boundary. Equal-time K cohorts are stored once, then expanded at tag lookup.
inline Result replay(Coupled &w, const Layout &map, const MainTemplate &m,
                     Footprint aux,Feedback &next,bool separate,bool split) {
  Trace tr(w.now);
  int reply=int(w.ack),period=int(w.query/8/72/2);
  check(period==16 || period==32,"heap step");
  std::map<std::tuple<int,double,int>,std::vector<int>> groups;
  for (int slot=0;slot<int(w.events.size());slot++) {
    auto s=w.events[slot];
    int r=slot/tiles,tile=slot%tiles;
    u64 base=arena*r;
    // Optional four independent issue cohorts test the impact of imperfect
    // synchronization. A relative shift applies only inside the K issue train.
    groups[{r,s.kwork,split?tile%4:0}].push_back(slot);
    double q=w.scan_clock.lookup<true>(s.qwall);
    u64 addr=base+Q+tile*u64(w.query);
    map.span(addr,w.query,[&](u64 line,u32 mask) {
      for (int j=0;j<4;j++) if (mask&(1<<j)) {
        double t=q+qissue(4*line+j-addr/32,reply);
        tr.add(w.scan_clock.lookup(t),line,1u<<j,Query,r);
      }
    });
    addr=base+IDs+tile*u64(w.id_bytes);
    u64 width=w.id_bytes/w.windows;
    map.span(addr,w.id_bytes,[&](u64 line,u32 mask){
      for (int j=0;j<4;j++) if (mask&(1<<j)) {
        auto offset=128*line+32*j-addr;
        double t=s.write+offset/2+offset/width*w.row_gap+15;
        tr.add(t,line,1u<<j,Publish,r);
      }
    });
  }
  std::vector<Stats> key(groups.size()),kv(next.attention.size()),ids(w.grids.size());
  int group=0;
  for (const auto &[spec,members]:groups) {
    int r=std::get<0>(spec),phase=std::get<2>(spec); double begin=std::get<1>(spec);
    std::vector<u64> counts;
    for (int s:members) counts.push_back(w.events[s].bytes/32);
    std::sort(counts.begin(),counts.end());
    u64 base=r*arena+K;
    map.span(base,counts.back()*32,[&](u64 line,u32 mask){
      for (int j=0;j<4;j++) if (mask&(1<<j)) {
        auto sector=4*line+j-base/32;
        int count=counts.end()-std::upper_bound(counts.begin(),counts.end(),sector);
        double t=begin+issue(sector,period,reply)+phase*period;
        tr.add(w.scan_clock.lookup(t),line,1u<<j,Key,group,count);
      }
    });
    ++group;
  }
  for (int r=0;r<int(w.grids.size());r++) {
    double start=w.grids[r].start,duration=w.grids[r].cycles;
    emit_main(map,m,tr,r,aux,[&](double f){return w.main_clock.lookup(start+f*duration);});
  }
  Cache shared(map.c),other(map.c);
  Stats background;
  Result result;
  tr.replay([&](Access e){
    Cache &cache=separate && e.kind>=Kv?other:shared;
    Stats *s=&background;
    if (e.kind==Key) s=&key[e.owner];
    if (e.kind==Index) s=&ids[e.owner];
    if (e.kind==Kv) s=&kv[e.owner*bins+e.bin];
    for (int copy=0;copy<e.copies;copy++)
      cache.access(e.time,e.line,e.mask,e.kind==Publish || e.kind==Write,*s);
    result.touched+=e.copies;
  });
  result.blocked=shared.blocked+other.blocked;
  group=0;
  for (const auto &g:groups) {
    auto s=key[group++];
    check(s.reads>0,"no K sample");
    for (int slot:g.second) {
      next.key[slot]=s.miss();
      result.expected_scan+=w.query+w.events[slot].bytes*s.miss();
    }
    accumulate(result.key,s);
  }
  for (int r=0;r<int(ids.size());r++) {
    accumulate(result.id,ids[r]);
    for (int b=r*bins;b<(r+1)*bins;b++) {
      auto s=kv[b];
      check(s.reads>0,"no KV sample");
      double slices=m.bytes[b%bins]*bins;
      double external=s.miss()*slices + aux.cold + aux.external + m.ids*ids[r].miss();
      result.kv_dram+=s.miss()*slices/bins;
      result.expected_main+=external/bins;
      next.attention[b]=external/(slices+aux.read+aux.write+m.ids);
      check(next.attention[b]>=0 && next.attention[b]<=1.000001,"external range");
      accumulate(result.kv,s);
    }
  }
  result.evicted=background.evicted+result.key.evicted+result.kv.evicted+result.id.evicted;
  result.dirty=background.dirty+result.key.dirty+result.kv.dirty+result.id.dirty;
  check(result.dirty <= result.evicted, "dirty eviction accounting");
  for (size_t j=0;j<next.key.size();++j)
    result.residual=std::max(result.residual,std::abs(w.prev.key[j]-next.key[j]));
  for (size_t j=0;j<next.attention.size();++j)
    result.residual=std::max(result.residual,std::abs(w.prev.attention[j]-next.attention[j]));
  return result;
}
} // namespace andante::v11
