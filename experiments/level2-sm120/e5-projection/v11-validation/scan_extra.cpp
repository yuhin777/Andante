// A preregistered, second-panel mechanism test. Keep scan.cpp and cache.hpp
// byte-identical. Build this entry point separately and request M5 to select
// binary tree PLRU instead of recency timestamps.
#include "../../../../sm120/model/v11/trace.hpp"
namespace andante::v11 {
struct TreePolicy : Cache {
  std::vector<u32> bits;
  explicit TreePolicy(Config c) : Cache(c),bits(map.sets/c.stride) {
    check(c.ways==16 && c.policy=="lru","only the 16-way primary geometry");
  }
  void access(double t,u64 address,u32 sectors,bool store,Stats &s) {
    const u32 b=map.bucket(address);
    auto *set=&lines[b*16];
    u32 touched=0;
    while(touched<16 && set[touched].tag!=address &&
          set[touched].tag!=UINT64_MAX) ++touched;
    if(touched==16) {
      u32 node=1;
      while(node<16) node=2*node+((bits[b]>>node)&1u);
      touched=node-16;
      // Keep pending lines pinned. Force the ordinary victim search to
      // use the PLRU way if it is reusable. Fall back to LRU if pinned.
      if(set[touched].reusable()<=std::max(now,t)) set[touched].stamp=0;
    }
    Cache::access(t,address,sectors,store,s);
    if(set[touched].tag!=address) {
      touched=0;
      while(touched<16 && set[touched].tag!=address) ++touched;
      check(touched<16,"missing filled way");
    }
    for(u32 node=touched+16;node>1;node/=2) {
      u32 bit=1u<<(node/2);
      if(node&1u) bits[b]&=~bit;
      else bits[b]|=bit;
    }
  }
};
}
#define Cache TreePolicy
#include "scan.cpp"
#undef Cache
