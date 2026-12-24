#include "feedback.hpp"
#include <iostream>
#include <random>
using namespace andante::v11;

void dma() {
  // Independent forward mapper from the RTL issue rule.
  for (int p:{16,32}) for (int delay:{852,1200}) {
    for (int h=0;h<40;++h) for (int beat=0;beat<17;beat++) {
      int addr=34*(h/2)+(beat==16 ? 32+h%2 : 16*(h%2)+beat);
      int stall=(h/8)*std::max(0,delay+21-57*p);
      check(issue(addr,p,delay)==u64(1+h*8*p+beat+stall),"burst order");
    }
  }
  check(qissue(135,852)==135 && qissue(136,852)==853,"Q credit");
}

void cache_test() {
  Config c;
  c.mib=1; c.ways=2; c.stride=1; c.latency=10; c.merge=2;
  Cache l(c);
  Stats s;
  l.access(0,0,1,false,s);
  l.access(0,0,3,false,s);
  l.access(1,0,1,false,s);
  l.access(10,0,3,false,s);
  check(s.reads==6 && s.fills==2 && s.joined==1 && s.retries==1 && s.hits==2,"sector states");
  l.access(11,0,4,true,s);
  l.access(12,0,4,false,s);
  check(s.writes==1 && s.hits==3 && s.fills==2,"store forward");
  c.mshrs=1;
  Cache limited(c);
  Stats t;
  limited.access(0,0,3,false,t);
  check(limited.blocked==1 && limited.now==10 && t.fills==2,"MSHR capacity");
  c.mshrs=64;
  std::vector<u64> line;
  for (u64 j=0;line.size()<3;j++) if (l.map.bucket(j)==0) line.push_back(j);
  for (std::string policy:{"lru","fifo"}) {
    c.policy=policy;
    Cache a(c);
    Stats r;
    a.access(0,line[0],15,true,r);
    a.access(1,line[1],1,false,r);
    a.access(20,line[0],1,false,r);
    a.access(21,line[2],1,false,r);
    check(r.dirty==(policy=="lru"?0u:4u),"replacement and writeback");
  }
  Cache pinned(c);
  Stats b;
  for (auto x:line) pinned.access(1,x,1,false,b);
  check(pinned.blocked==1 && pinned.now==11 && b.evicted==1,"all ways reserved");
  c.merge=0;
  Cache off(c);
  Stats o;
  off.access(0,1,1,false,o);
  off.access(1,1,1,false,o);
  check(o.fills==2 && o.joined==0,"no merge control");
}

void reference() {
  std::mt19937 random(418);
  Distance d;
  std::vector<u64> stack;
  for (int i=0;i<32768;i++) {
    u32 k=random()%74,capacity=1+random()%100;
    auto found=std::find(stack.begin(),stack.end(),k);
    bool hit=found!=stack.end() && found-stack.begin()<capacity;
    check(d.touch(k,capacity)==hit,"stack distance");
    if (found!=stack.end()) stack.erase(found);
    stack.insert(stack.begin(),k);
  }
  for (u32 stride:{1,32,64,256}) {
    Config c;
    c.stride=stride;
    Layout map(c);
    for (int i=0;i<1500;++i) {
      u64 addr=6*MiB-512+random()%1024, size=1+random()%4096;
      std::map<u64,u32> ref,got;
      for (u64 j=addr/32;j<=(addr+size-1)/32;j++) {
        u64 l=j/4;
        if ((l+map.rotation(l/map.sets))%stride==0) ref[l]|=1u<<(j%4);
      }
      map.span(addr,size,[&](u64 line,u32 mask) {
        got[line]=mask;
        for (int r=0;r<8;r++)
          check(map.bucket(line+r*arena/128)<map.sets/stride,"translated sample");
      });
      check(got==ref,"sector edges and stripe transitions");
    }
  }
  Clocks clk;
  clk.save(3,6); clk.save(15,18); clk.save(19,34);
  for (int i=0;i<=34;i++)
    check(std::abs(clk.lookup(clk.lookup<true>(i))-i)<1.e-10,"virtual clocks");
}

int main() {
  dma(); cache_test(); reference();
  std::cout<<"V11 address, counter, clock and cache checks passed\n";
}
