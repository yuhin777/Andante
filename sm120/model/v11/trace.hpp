#pragma once
#include "cache.hpp"
#include <fstream>
#include <tuple>

namespace andante::v11 {
// Per-request, modeled addresses. KV uses the pool-relative replay offsets.
// Dedicated regions separate the scan stream, Q, IDs and auxiliary buffers.
constexpr u64 arena = 24ull<<30, K = 5ull<<30, Q = 6ull<<30, IDs = 7ull<<30;
constexpr u64 AUX = 8ull<<30, OUT = 12ull<<30;
enum Kind : uint8_t { Key, Query, Publish, Kv, Index, Scratch, Write };
struct Access {
  double time; // Main templates store fractional progress before remapping.
  u32 line;
  uint8_t mask, kind; uint16_t owner; uint8_t copies,bin;
  bool operator<(const Access &b) const {
    return std::tie(time,line,kind,owner,mask) < std::tie(b.time,b.line,b.kind,b.owner,b.mask);
  }
};
struct Trace {
  std::vector<std::vector<Access>> bucket;
  explicit Trace(double end) : bucket(2+size_t(end/65536)) {}
  void add(double time,u64 line,u32 mask,Kind kind,int owner,int copies=1,int bin=0) {
    check(line<=UINT32_MAX && owner<65536 && copies>0 && copies<=128 && time>=0 &&
          size_t(time/65536)<bucket.size(),"trace range");
    bucket[size_t(time/65536)].push_back({time,u32(line),uint8_t(mask),uint8_t(kind),
                                         uint16_t(owner),uint8_t(copies),uint8_t(bin)});
  }
  template<class Visitor> void replay(Visitor visit) {
    for (auto &b:bucket) {
      std::sort(b.begin(),b.end());
      for (const auto &e:b) visit(e);
    }
  }
};

constexpr int bins=8;
struct MainTemplate {
  std::array<u32,6> geometry{};
  std::array<u64,bins> bytes{};
  std::vector<Access> kv;
  u64 rounded=0,logical=0,ids=0,visits=0;
  u32 context = 0, window = 0, index_heads = 0;
  // One CTA per SM by default. Consume a 16/32/64-ID tile on each resident
  // CTA before advancing to its next tile. CTA arrivals within a wave are a
  // prior, not a measured warp schedule. SGLang passes are separate launches.
  MainTemplate(const Layout &map,const char *path,u32 lanes) {
    std::ifstream file(path,std::ios::binary);
    u32 header[8]{};
    file.read(reinterpret_cast<char*>(header),sizeof(header));
    auto [magic,rows,cols,width,passes,heads,length,offset]=header;
    check(file && magic==0x31314d41 && rows==1024 && cols>=512 && cols<=2176 && passes>0 &&
          passes<=4 && (width==584 || width==1152 || width==528 || width==656) &&
          heads>0 && length && offset && lanes,"mapping header");
    geometry = {rows, cols, width, passes, heads, length};
    const bool lite = heads == 16;
    check(!lite || (width == 1152 && cols == 2048 && passes == 1), "Lite mapping geometry");
    // The two 656-byte layouts share a header but have different Indexer
    // head counts. The study driver also verifies the file digest per case.
    context = length;
    window = width == 1152 && cols == 2176 ? 128 : 0;
    index_heads = width == 656 ? 0 : (lite || width == 528 || heads == 96 ? 32 : 64);
    check(context >= 1024 + window && context <= 1048576, "mapping context");
    std::vector<u32> data(rows*cols);
    file.read(reinterpret_cast<char*>(data.data()),data.size()*4);
    check(file && file.peek()==EOF,"mapping body");
    bool csa=width==584;
    ids = rows*(csa || width==528?512:2048)*4;
    u32 chunk = lite ? 16 : (width == 1152 ? 32 : 64);
    check(cols%chunk==0,"CTA width");
    u32 grid=rows*(csa?passes:1), waves=(grid+lanes-1)/lanes;
    auto span=[&](double time,u64 addr,u32 bytes){
      u64 amount=32*((addr%32+bytes+31)/32);
      rounded+=amount;
      this->bytes.at(int(time*bins))+=amount;
      map.span(addr,bytes,[&](u64 line,u32 mask){
        kv.push_back({time,u32(line),uint8_t(mask),Kv,0,1,uint8_t(time*bins)});
      });
    };
    for (u32 block=0;block<rows*passes;block++) {
      u32 row=csa?block/passes:block%rows;
      u32 wave=block/grid*waves+(block%grid)/lanes;
      u32 lane=block%grid%lanes;
      for (u32 j=0;j<cols;j++) {
        u64 addr=data[row*cols+j];
        if (addr==UINT32_MAX) continue; // invalid/padding never issues
        double within=((j/chunk)*lanes*chunk+lane*chunk+j%chunk)/double(lanes*cols);
        double t=(wave+within)/(waves*(csa?1:passes));
        if (csa) {
          u64 page=addr/37376*37376;
          check((addr-page)%576==0 && addr-page<36864,"CSA page");
          span(t,addr,576);
          span(t,page+36864+(addr-page)/576*8,8);
        } else span(t,addr,width);
        logical+=width;
        ++visits;
      }
    }
    check(!kv.empty(),"empty KV trace");
  }
};

// The 17-sector issue train, bank reuse and first command edge follow
// heap_dma.fixed. A Q credit returns one cycle after delivery.
inline u64 issue(u64 physical,int period,int reply) {
  // Physical order within a group has both scales at the end. The DMA
  // fetches the first scale before it starts the second half's values.
  u64 b=physical%34;
  u64 sector=physical-b+(b<16 ? b : b<32 ? b+1 : b==32 ? 16 : 33);
  return 1 + sector/17*8*period + sector%17 + sector/136*std::max(0,reply+21-57*period);
}
inline u64 qissue(u64 sector,int reply) {
  return sector+sector/136*std::max(0,reply+1-136);
}

struct Footprint {
  // Non-KV range traffic calibrated separately from the KV stream.
  double read=0,write=0,external=0,cold=0;
  double total(const MainTemplate &t) const { return t.rounded+read+write+t.ids; }
};
template<class Clock>
void emit_main(const Layout &map,const MainTemplate &t,Trace &trace,int r,
               Footprint aux,Clock wall) {
  u64 base=arena*r;
  for (const auto &s:t.kv) {
    trace.add(wall(s.time),base/128+s.line,s.mask,Kv,r,1,s.bin);
  }
  // Include map / workspace pollution. An ID read shares the Indexer
  // allocation. Traffic within a reused workspace wraps at its working set.
  auto stream=[&](u64 region,u64 size,u64 bytes,Kind kind) {
    if (!bytes) return;
    size=std::max<u64>(128,((size+127)/128)*128);
    for (u64 pos=0;pos<bytes;pos+=size) {
      map.span(base+region,std::min(size,bytes-pos),[&](u64 line,u32 mask){
        double f=(pos+(128*line-base-region))/double(bytes);
        trace.add(wall(f),line,mask,kind,r);
      });
    }
  };
  stream(IDs,t.ids,t.ids,Index);
  stream(AUX,aux.read,aux.read,Scratch);
  stream(OUT,std::max(aux.external,double(MiB)),aux.write,Write);
}
}  // namespace andante::v11
