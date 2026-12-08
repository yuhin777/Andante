#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cassert>
#include <omp.h>
// Expose unmodified private arithmetic and selector methods to this test.
#define private public
#include "score.h"
#undef private
using andante::Scores;
extern "C" int select_ranks(const uint32_t* ranks,int32_t* ids,int n,const uint8_t* q,
                            const uint8_t* qs,const float* w,const uint8_t* k,const uint8_t* ks) {
  int wrong=0;
#pragma omp parallel for schedule(static) reduction(+:wrong)
  for(unsigned tile=0;tile<128;++tile) {
    unsigned start=tile*8;
    Scores model;
    model.reset(8,8,n*4-1024+start,n);
    if (!model.setup(0,0,q+4096*start,8*4096)||
        !model.setup(1,0,qs+256*start,8*256)||
        !model.setup(2,0,reinterpret_cast<const uint8_t*>(w+64*start),8*256)) {
      ++wrong;continue;
    }
    for(unsigned i=0;i<8;++i) {
      auto& row=model.row_[i];
      unsigned r=start+i;
      const uint32_t* rank=ranks+size_t(r)*n;
      assert(row.visible==(4*n-1024+r+1)/4);
      // Cover the first two, midpoint and final causal keys with the
      // original packed two-K64 path. The full prefix uses the fused GPU path.
      for(unsigned j:{0u,1u,row.visible/2,row.visible-1}) {
        uint32_t check;
        if(!model.reduce(i,k+64*j,ks+4*j,check)||check!=rank[j]) ++wrong;
      }
      while (row.begin<row.visible) {
        memcpy(row.ranks,rank+row.begin,sizeof(uint32_t)*(row.end-row.begin));
        row.next=row.end;
        row.merge();
        row.begin=row.end;
        row.end=std::min(row.visible,row.begin+512);
      }
      assert(model.count(i)==512);
      for(unsigned j=0;j<512;++j) ids[r*512+j]=model.id(i,j);
    }
  }
  return wrong;
}
