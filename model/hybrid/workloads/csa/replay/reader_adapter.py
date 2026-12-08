"""Build a scratch copy for prevalidated data and empty-edge elision."""
from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:])
s = source.read_text()
if s.count('#include "score.h"') != 1:
    raise ValueError("Unexpected scan controller includes")
s=s.replace('#include "score.h"','#include "scores_replay.h"')
pos=s.index('  const Request *request()')
# Edges 0/8 include grants, pop, ranks, retirement and frame boundaries.
# Edges 1/9 include returns delayed by 25. Edge 6 includes stage reads and pop.
extra="""  unsigned queued() const { return fifo_.size(); }
  uint64_t wake(uint64_t reply_at, bool dense) const {
    if (dense || phase_ != Phase::keys || offered_ || group_ < stats_.issued)
      return now_+1;
    // With all frames retired the next transition is the export edge.
    if (final() && frames_.empty()) return std::max(now_+1, stats_.selector_done+1);
    static constexpr uint8_t delta[16]={1,5,4,3,2,1,2,1,1,7,6,5,4,3,2,1};
    auto next = now_ + delta[(now_-origin_+frame_-skew_)&15];
    return std::min(next,std::max(now_+1,reply_at));
  }
"""
target.write_text(s[:pos]+extra+s[pos:])
