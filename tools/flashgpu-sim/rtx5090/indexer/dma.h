#ifndef ANDANTE_INDEXER_DMA_H
#define ANDANTE_INDEXER_DMA_H

#include <cstdint>
#include <cstdlib>

namespace andante {

struct Tag {
  unsigned sm, group, sector;
};

struct Counters {
  uint64_t issued, returned, completed, peak_credits;
  uint64_t initial_wait, recurring_wait, gaps, last_gap_group, retries;
  uint64_t elapsed, last_reply;
};

// One producer. On each active SM edge deliver any reply, try the request
// port, then tick. All times count clocks since this producer's release.
class Dma {
 public:
  Dma(unsigned sm, unsigned groups, unsigned frame_cycles)
      : sm_(sm), groups_(groups), frame_(frame_cycles), left_(frame_cycles) {
    if (!frame_) std::abort();
  }

  const Counters &stats() const { return counts_; }
  bool done() const { return counts_.completed == groups_; }

  bool offer(Tag &out) {
    if (accepted_) return false;
    if (!held_) {
      const unsigned group = counts_.issued / sectors;
      if (group == groups_ || group >= counts_.completed + slots ||
          counts_.issued - counts_.returned >= slots * sectors)
        return false;
      const unsigned sector = counts_.issued % sectors;
      // Reserve the destination even if the first sector cannot inject.
      if (!sector) ring_[group % slots].group = group;
      request_ = Tag{sm_, group, sector};
      held_ = true;
    }
    out = request_;
    return true;
  }

  void accept(const Tag &tag) {
    if (!held_ || tag.sm != sm_ || tag.group != request_.group ||
        tag.sector != request_.sector)
      std::abort();
    held_ = false;
    accepted_ = true;
    ++counts_.issued;
    const uint64_t used = counts_.issued - counts_.returned;
    if (used > counts_.peak_credits) counts_.peak_credits = used;
  }

  bool reply(const Tag &tag) {
    // Sequential injection gives an exact upper bound on valid sectors.
    if (tag.sm != sm_ || tag.sector >= sectors || tag.group < counts_.completed ||
        uint64_t(tag.group) * sectors + tag.sector >= counts_.issued ||
        counts_.last_reply == counts_.elapsed + 1)
      return false;
    Slot &slot = ring_[tag.group % slots];
    const uint64_t bit = uint64_t(1) << tag.sector;
    if (slot.group != tag.group || (slot.receipts & bit)) return false;
    slot.receipts |= bit;
    ++counts_.returned;
    counts_.last_reply = counts_.elapsed + 1;
    if (slot.receipts == (uint64_t(1) << sectors) - 1)
      slot.ready = counts_.last_reply;  // No same-edge write bypass.
    return true;
  }

  void tick() {
    if (done()) return;
    accepted_ = false;
    if (held_) ++counts_.retries;
    Slot &slot = ring_[counts_.completed % slots];
    if (!slot.ready || counts_.elapsed < slot.ready) {
      if (!counts_.completed) {
        ++counts_.initial_wait;
      } else {
        if (!waiting_) ++counts_.gaps;
        counts_.last_gap_group = counts_.completed;
        ++counts_.recurring_wait;
        waiting_ = true;
      }
    } else if (--left_ == 0) {
      slot = Slot{};  // Refill can first be offered on the following edge.
      ++counts_.completed;
      left_ = frame_;
      waiting_ = false;
    }
    ++counts_.elapsed;
  }

 private:
  enum : unsigned { slots = 4, sectors = 34 };
  struct Slot {
    unsigned group;
    uint64_t receipts, ready;
  };
  unsigned sm_, groups_, frame_, left_;
  Slot ring_[slots]{};
  Counters counts_{};
  Tag request_{};
  bool held_ = false, accepted_ = false, waiting_ = false;
};

}  // namespace andante

#endif
