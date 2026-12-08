#pragma once
#include "cache.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cassert>
#include <array>
#include <limits>

using U=uint64_t;
using namespace sim;
using namespace std;
constexpr int B=32,Q=1024,SM=170;
constexpr U slab=1ull<<35;
constexpr U KEY=slab, IQ=2*slab+0x380000, IS=3*slab+0x210000, IW=4*slab+0x480000;
constexpr U ID=5*slab+0x400000, AQ=6*slab+0x300000, MAP=7*slab+0x120000;
constexpr U LP=8*slab+0x40000, EP=9*slab+0x2a0000, LKV=10*slab+0x30000, EKV=11*slab+0x240000;
constexpr U SINK=12*slab+0x60000, OUT=13*slab+0x140000, LSE=14*slab+0x160000;
using RowClock=array<U,36>;
template<class T> vector<T> binary(string path, size_t n) {
  ifstream f(path,ios::binary|ios::ate);
  if (!f || U(f.tellg())!=n*sizeof(T)) throw runtime_error("Wrong input size "+path);
  f.seekg(0);
  vector<T> v(n);
  f.read(reinterpret_cast<char*>(v.data()), n*sizeof(T));
  if (!f) throw runtime_error("Short input "+path);
  return v;
}
int first_row(int pair,int j) {return pair%32*1024+pair/32*16+(j%2)*8;}
struct Batch {
  unsigned H;
  vector<int32_t> ids, local, extra;
  vector<RowClock> times;
  double scale;
  U calibrated_cycles = 0;
  array<U,25> barrier{};
  Batch(unsigned h,string dir,string clocks,double ms,U launch_credit):H(h) {
    ids=binary<int32_t>(dir+"/ids.bin",32768*512);
    local=binary<int32_t>(dir+"/local.bin",32768*128);
    extra=binary<int32_t>(dir+"/extra.bin",32768*512);
    times=binary<RowClock>(clocks+"/trace.bin",25*SM);
    U measured=0;
    for (int w=0;w<25;++w) {
      U sync=0,local_end=0;
      for (int j=0;j<SM;++j) {
        auto &v=times[SM*w+j];
        if (v[35] < v[34] || v[34] < v[1]) throw runtime_error("Nonmonotone CTA trace");
        sync=max(sync,v[35]-v[1]);
        local_end=max(local_end,v[34]-v[1]);
        if (w*SM+j<4096) {
          for (int i=2;i<=35;++i)
            if (v[i]<v[i-1]) throw runtime_error("Expected row and pass timestamps");
          if (v[2] == v[34]) throw runtime_error("Empty active CTA trace");
        }
      }
      measured+=sync;
      barrier[w]=sync-local_end;
    }
    if (!isfinite(ms) || ms*2895000. <= launch_credit || !measured)
      throw runtime_error("Invalid calibration");
    calibrated_cycles = llround(ms*2895000.) - launch_credit;
    scale=double(calibrated_cycles)/measured;
    for (U &v:barrier) v=llround(v*scale);
    assert(*min_element(local.begin(),local.end())>=0 && *min_element(extra.begin(),extra.end())>=0);
  }
};
struct Counts {
  U h=0,m=0,f=0,r=0;
  void add(Outcome a) {
    switch(a) {
      case Outcome::Hit: ++h;break;
      case Outcome::Merge: ++m;break;
      case Outcome::Forward: ++f;break;
      case Outcome::Retry: ++r;break;
    }
  }
  U n() const {return h+m+f;}
  void emit(ostream& o,string name) const {
    o<<",\""<<name<<"\":{\"hit\":"<<h<<",\"merge\":"<<m<<",\"forward\":"<<f<<",\"retry\":"<<r<<"}";
  }
};
struct AttStats { Counts kv, misc, writes; U stalls=0, passes=0, maps=0, segments=0; };
// Each block has just one current segment. Sector issue follows native segment
// order. Allow a final service window before extending a measured interval.
struct Consumer {
  const RowClock* log=nullptr;
  vector<U> stream;
  U begin=0,end=0,largest=0,span=0,done=0;
  U start_cycle=0, first_input=0, nominal=0;
  unsigned row=0,phase=0,at=0;
  int first=0;
  void append(U base,unsigned n,U type=0) {
    for (unsigned i=0;i<n;++i) stream.push_back((base+32*i)|type);
  }
  void fill(const Batch& b, U start, AttStats& s) {
    const auto& v=*log;
    const int x=first+row, req=x/1024;
    U d=2+4*row+phase;
    U local_end=v[d+1];
    if (phase==2) local_end=row==7?v[34]:v[d+2];
    U duration=llround((local_end-v[d] + ((row==0&&phase==0)?v[2]-v[1]:0))*b.scale);
    nominal += duration;
    stream.clear();
    auto pages=[&](U base,int n,auto index) {
      for (int i=0;i<n;i+=32) {
        U last=~U(0);
        for (int j=i;j<i+32;++j) {
          U line=(base+index(j)*4)&~U(31);
          if (line!=last) stream.push_back(line);
          last=line;
        }
      }
    };
    if (phase==0) {
      ++s.maps;
      append(ID+U(x)*2048,64);
      pages(EP+U(req)*b.H/256*4,512,[&](int i){return b.ids[x*512+i]/64;});
      pages(LP+U(req)*b.H/64*4,128,[&](int i){return (b.H-Q+x%1024-127+i)/64;});
      append(MAP+U(x)*2560,80,1);
    } else {
      ++s.passes;
      U h=phase-1;
      append(AQ+U(x)*65536+h*32768,1024);
      for (int tile=0;tile<10;++tile) {
        append(MAP+U(x)*2560+tile*256,8);
        const int32_t* list=tile<2?&b.local[x*128+tile*64]:&b.extra[x*512+(tile-2)*64];
        auto page=[&](int i){return (tile<2?LKV:EKV)+U(list[i]/64)*37376;};
        for (int i=0;i<64;++i) {
          U a=(page(i)+36864+(list[i]%64)*8)&~U(31);
          if (!(i%32) || (page(i-1)+36864+(list[i-1]%64)*8)/32!=a/32)
            stream.push_back(a|2);
        }
        for (int i=0;i<64;++i) append(page(i)+U(list[i]%64)*576,18,2);
      }
      append(SINK+h*128,4);
      append(OUT+U(x)*65536+h*32768,1024,1);
      append(LSE+U(x)*256+h*128,4,1);
    }
    ++s.segments;
    begin=start;
    end=start+duration;
    largest=start;
    span=max<U>(stream.size(),duration>1024?duration-1024:1);
    at=0;
  }
  void init(const Batch &b,int w,int j,U start,AttStats& s) {
    start_cycle=start;
    log=&b.times[w*170+j];
    first=first_row(w*85+j/2,j);
    row=phase=0;
    stream.reserve(14720);
    fill(b,start,s);
  }
  U step(const Batch& b,Cache& c,U now,AttStats& s) {
    U a=stream[at];
    auto reply=c.access(now,a&~U(31),a&1);
    ((a&1)?s.writes:(a&2)?s.kv:s.misc).add(reply.outcome);
    if (reply.outcome==Outcome::Retry) return reply.ready;
    if (phase==1 && row==0 && at==0) first_input=now;
    largest=max(largest,reply.ready);
    if (++at!=stream.size()) return max<U>(now+1,begin+at*span/stream.size());
    done=max(end,largest);
    s.stalls+=done-end;
    if (++phase==3) {
      phase=0;
      if (++row==8) return 0;
    }
    fill(b,done,s);
    return done;
  }
};
// One wake per reader and consumer. Ordinal order breaks ties even when a
// dense idle-edge walk is selected to cross-check the event schedule.
struct Wheel {
  static constexpr unsigned W=16384,K=(2*SM+63)/64;
  array<array<U,K>,W> due{};
  array<U,2*SM> times{};
  void schedule(unsigned i,U now) {
    times[i]=now;
    due[now&(W-1)][i/64]|=1ull<<(i%64);
  }
  template<class F> void process(U now,F&& step) {
    auto& slot=due[now&(W-1)];
    for (unsigned k=0;k<K;++k) {
      U mask=slot[k]; if (!mask) continue;
      slot[k]=0;
      do {
        unsigned i=k*64+__builtin_ctzll(mask);
        mask&=mask-1;
        if (times[i]!=now) {assert(times[i]>now);schedule(i,times[i]);continue;}
        U t=step(i);
        if (t) {assert(t>now);schedule(i,t);}
      } while (mask);
    }
  }
};
