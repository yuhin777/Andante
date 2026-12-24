// Validation adapter. The predictor itself is the unmodified V11 cache.
#include "../../../../sm120/model/v11/trace.hpp"
#include <map>
#include <set>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <memory>

using namespace andante::v11;
using Clock = std::chrono::steady_clock;
struct Source {
  u64 bytes,base;
  double at,period;
  int request,cohort,bg;
};

void predict(std::string name,std::string mode,std::vector<Source> rows) {
  auto clock=Clock::now();
  Config c;
  c.mib=64; c.stride=32;
  if (mode=="M4") c.policy="rd";
  if (mode=="no_merge") c.merge=0;
  if (mode=="fifo") c.policy="fifo";
  if (mode=="ways8") c.ways=8;
  if (mode=="ways32") c.ways=32;
  if (mode=="cap48") c.mib=48;
  if (mode=="cap80") c.mib=80;
  if (mode=="sample8") c.stride=8;
  if (mode=="sample128") c.stride=128;
  if (mode=="full") c.stride=1;
  u64 total=0,unique=0,cohort=0;
  std::map<u64,u64> once;
  std::set<std::pair<u64,int>> groups;
  double end=0;
  for(auto &r:rows) {
    check(r.bytes && !(r.bytes%1088) && r.base%32==0 && r.period>0,"layout");
    if(mode=="aligned" && !r.bg) { r.at=0; r.period=rows.front().period; }
    end=std::max(end,r.at+(r.bytes/544)*r.period+32);
    if(groups.emplace(r.base,r.cohort).second) cohort+=r.bytes;
    total+=r.bytes;
    if(once.emplace(r.base,r.bytes).second) unique+=r.bytes;
    check(once[r.base]==r.bytes,"different shared prefixes");
  }
  for(auto it=once.begin();it!=once.end();++it) {
    auto next=std::next(it);
    if(next!=once.end()) check(it->first+it->second<=next->first,"overlapping histories");
  }
  check(total>0,"missing reads");
  Stats key{},bg{};
  u64 blocked=0;
  double dram=-1;
  if(mode=="M0") dram=unique;
  if(mode=="M1") dram=total;
  if(mode=="M2") dram=.5*total;
  if(mode=="M3") dram=unique<=64*MiB?unique:cohort;
  if (dram<0) {
    Layout layout(c);
    Trace tr(end);
    // Same physical sector order as the frozen V11 scanner. Collapse exact
    // coincidences only. Replay each pending lookup including its waiters.
    std::map<std::tuple<u64,double,double>,std::vector<int>> batches;
    for(size_t j=0;j<rows.size();j++) {
      auto r=rows[j]; batches[{r.base,r.at,r.period}].push_back(j);
    }
    for(auto &pair:batches) {
      int first=pair.second.front(),copies=pair.second.size();
      Source r=rows[first];
      layout.span(r.base,r.bytes,[&](u64 line,u32 mask) {
        for(int j=0;j<4;j++) if(mask&(1u<<j)) {
          u64 physical=line*4+j-r.base/32;
          u64 ordinal=issue(physical,16,852)-1;
          double time=r.at+(ordinal/128)*r.period+ordinal%128;
          tr.add(time,line,1u<<j,r.bg?Scratch:Key,first,copies);
        }
      });
    }
    Cache shared(c);
    std::map<u64,std::unique_ptr<Cache>> isolated;
    if (mode=="private") for(auto &kv:once) isolated[kv.first]=std::make_unique<Cache>(c);
    tr.replay([&](Access e) {
      Cache &cache=mode=="private"?*isolated.at(rows[e.owner].base):shared;
      Stats &s=e.kind==Key?key:bg;
      // Consecutive duplicates of a single sector have stack distance zero.
      if(mode=="M4") {
        cache.access(e.time,e.line,e.mask,false,s);
        s.hits+=e.copies-1; s.reads+=e.copies-1;
      } else for(int n=0;n<e.copies;n++) cache.access(e.time,e.line,e.mask,false,s);
    });
    blocked=shared.blocked;
    for(auto &kv:isolated) blocked+=kv.second->blocked;
    auto &s=key;
    check(s.reads>0 && s.reads==s.hits+s.fills+s.joined+s.retries,"conservation");
    dram=total*double(key.fills+bg.fills)/(key.reads+bg.reads);
  }
  double seconds=std::chrono::duration<double>(Clock::now()-clock).count();
  std::cout<<std::setprecision(16)<<name<<','<<mode<<','<<total<<','<<dram<<','<<unique
           <<','<<key.reads<<','<<key.fills<<','<<key.hits<<','<<key.joined<<','<<key.retries
           <<','<<bg.reads<<','<<bg.fills<<','<<blocked<<','<<seconds<<'\n';
}
int main(){
  std::string name,mode;
  int n;
  while(std::cin>>name>>mode>>n){
    check(n>=1 && n<=84,"scan size");
    std::vector<Source> rows(n);
    for (auto &s:rows) {
      check(bool(std::cin>>s.bytes>>s.base>>s.at>>s.period>>s.request>>s.cohort>>s.bg),"source");
      check(s.at>=0 && std::isfinite(s.at),"source clock");
    }
    predict(name,mode,rows);
  }
  return std::cin.eof()?0:1;
}
