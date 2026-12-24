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
  // Two clean conflicting lines evict a once-hot sector. The same line
  // must miss again after replacement, even with merging enabled.
  c.policy="lru";
  Cache reuse(c);
  Stats seen;
  for (int j : {0,0,1,2,0}) reuse.access(11*(seen.reads+1),line[j],1,false,seen);
  check(seen.hits==1 && seen.fills==4 && seen.evicted==2,"lost cross-client reuse");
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

void contention() {
  using Grid = pf::GridService;
  auto near = [](double x, double expected) { return std::abs(x - expected) < 1e-12; };
  auto grant = [](double x, double y, double a, double b) {
    return ports(Grid::grants(x, y, a, b, 0), x, y, a, b);
  };
  for (auto i : {0., .1, 1., 3.}) {
    check(grant(i, i, 0, 0) == Grid::grants(i, i, 0, 0, 0), "Indexer alone");
    check(grant(0, 0, i, i) == Grid::grants(0, 0, i, i, 0), "Attention alone");
  }
  check(grant(.8, 0, 0, .8) == Grid::Grant{1, 1}, "disjoint links");
  const auto light = grant(.4, .1, .5, .2);
  check(near(light.first, 1/1.1) && near(light.second, 1/1.1), "pre-saturation collision");
  check(grant(1, .1, 1, .1) == Grid::Grant{.5, .5}, "L2 saturation");
  check(grant(.1, 1, .1, 1) == Grid::Grant{.5, .5}, "DRAM saturation");
  check(grant(2, 2, 2, 2) == Grid::Grant{.25, .25}, "hard bound under overload");

  // Exact event step with two ID writers. Both clients offer half the
  // remaining L2. A four-cycle Main phase takes 4 * (1 + .5 * .25).
  Grid grid;
  grid.writing = 2;
  pf::Load load{48, 48, 0, 100, 64, .25, .5, 8, 1, 16, false, true};
  const auto step = grid.step(load, 10, 4, ports);
  check(near(step.dt, 4.5) && near(grid.scan.now, 4) && near(grid.main.now, 4),
        "phase boundary uses actual grants");
  check(near(grid.stores, 18) && near(grid.scan_l2, 192) && near(grid.scan_dram, 48) &&
        near(grid.main_l2, 192) && near(grid.main_dram, 96), "delivered bytes");
  check(near(grid.scan_joint, .5) && near(grid.main_joint, .5), "delay attribution");
  std::mt19937 rng(91);
  std::uniform_real_distribution<double> rate(.0001, 8);
  for (int n = 0; n < 20000; ++n) {
    double x = rate(rng), y = rate(rng), a = rate(rng), b = rate(rng);
    auto hard = Grid::grants(x, y, a, b, 0, 1 + rng()%170, 170);
    auto [f, g] = ports(hard, x, y, a, b);
    check(f > 0 && g > 0 && f <= hard.first && g <= hard.second &&
          x*f + a*g <= 1 + 1e-12 && y*f + b*g <= 1 + 1e-12, "dual-link conservation");
  }
}

int main() {
  dma(); cache_test(); reference(); contention();
  std::cout<<"V11 address, counter, clock, cache and grant checks passed\n";
}
