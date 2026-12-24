// Prediction-only input. See the independent scanner registration.
#include "trace.hpp"
#include <iostream>
#include <iomanip>

using namespace andante::v11;
int main() {
  std::cout<<"variant,keys,p,lag_quarters,lag_cycles,lr,dr,reads,fills,hits,joined,retries,blocked\n";
  for (auto variant:{"primary","half_burst","no_merge","dense"}) {
    Config c;
    c.mib=64;
    std::string mode=variant;
    c.stride=mode=="dense"?8:32;
    if (mode=="no_merge") c.merge=0;
    Layout map(c);
    for (u64 keys:{524288,1048576}) for (int p:{16,32}) for (int shift:{0,1,2,3,5}) {
      u64 lag=shift*keys*p/4,bytes=68*keys;
      Trace trace(keys*p+lag+1);
      map.span(0,bytes,[&](u64 line,u32 mask){
        for (int i=0;i<4;i++) if (mask&(1u<<i)) {
          u64 cycle=issue(4*line+i,p,852)-1;
          if (mode=="half_burst") cycle=cycle/(8*p)*(8*p);
          for (int cohort:{0,1})
            trace.add(cycle+lag*cohort,line,1u<<i,Key,cohort,42);
        }
      });
      Cache cache(c);
      Stats stats;
      trace.replay([&](Access e) {
        for (int i=0;i<e.copies;i++) cache.access(e.time,e.line,e.mask,false,stats);
      });
      check(stats.reads==stats.fills+stats.joined+stats.hits+stats.retries,"scan accounting");
      std::cout<<std::setprecision(16)<<mode<<','<<keys<<','<<p<<','<<shift<<','<<lag<<','
               <<84*bytes<<','<<84*bytes*stats.miss()<<','<<stats.reads<<','<<stats.fills<<','
               <<stats.hits<<','<<stats.joined<<','<<stats.retries<<','<<cache.blocked<<'\n';
    }
  }
}
