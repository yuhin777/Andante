#pragma once

#include "types.h"
#include "score.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <deque>
#include <unordered_map>

namespace andante {

struct ScanStats {
  unsigned groups = 0, issued = 0, admitted = 0, checks = 0, misses = 0;
  unsigned first_checks = 0, first_misses = 0;
  unsigned grants = 0, results = 0, ranks = 0;
  unsigned regular_merges = 0, final_merges = 0;
  unsigned setup_writes = 0, key_writes = 0, stage_reads = 0, winner_reads = 0;
  unsigned peak_fifo = 0, peak_pending = 0;
  uint64_t first_issue = 0, first_admission = 0, last_admission = 0;
  uint64_t first_grant = 0, last_grant = 0, last_result = 0, last_rank = 0;
  uint64_t selector_done = 0;
  uint64_t setup_bytes = 0, key_bytes = 0, store_bytes = 0;
  uint64_t setup_requests = 0, key_requests = 0, store_requests = 0;
};

// One persistent instance per SM. The controller validates descriptors, routes
// peer reports and fences publication. Each edge runs tick, at most one reply,
// then optional request acceptance. Backend credits may further limit issue.
class Scan {
  enum class Phase { idle, setup, keys, exporting, complete, fault };
  struct Tag {
    // Setup: plane and plane-relative byte offset. Keys: group and sector.
    unsigned index, offset, size;
  };
  struct Packet {
    Tag tag;
    uint8_t bytes[32];
  };
  struct Slot {
    unsigned group;
    uint64_t receipts;
    uint8_t bytes[1088];
  };
  struct Frame {
    uint64_t boundary;
    unsigned group;
    // Functional snapshot retained through reduction. The physical latch
    // stops feeding the array at B+2F+8, before B+2F+22 can overwrite it.
    uint8_t bytes[1088];
  };
  struct Line {
    unsigned index, reads, sent;
    uint64_t ready;
    uint8_t bytes[128];
  };

  Phase phase_ = Phase::idle;
  Descriptor d_{};
  ScanStats stats_{};
  Scores scores_;
  uint64_t origin_ = 0, acceptance_ = 0, now_ = 0, next_token_ = 1;
  unsigned frame_ = 0, skew_ = 0, visible_[8]{};
  unsigned staged_ = 0, peer_staged_ = 0, filled_ = 0;
  bool peer_final_ = false, hold_ = false, retry_ = false;
  std::array<Slot, 6> slots_{};
  std::deque<Frame> frames_;

  // The six ring slots bound useful Key credits to 204. Share this finite
  // token budget across all phases. Only accepted requests enter pending_.
  std::unordered_map<uint64_t, Tag> pending_;
  Request offer_{};
  Tag tag_{};
  bool offered_ = false, blocked_ = false;
  std::deque<Packet> fifo_;
  unsigned setup_cursor_ = 0, group_ = 0, sector_ = 0;
  bool scale_second_ = false, split_ = false;
  Packet assembly_{};
  unsigned assembled_ = 0;
  std::deque<Line> lines_;
  unsigned next_line_ = 0;

  static uint64_t complete_mask() { return (uint64_t(1) << 34) - 1; }
  unsigned keys(unsigned g) const {
    return std::min(16u, visible_[d_.valid_rows - 1] - 16 * g);
  }

  void offer(uint64_t address, unsigned length, unsigned index,
             unsigned offset, const uint8_t *data = nullptr) {
    unsigned size = std::min(length, 32u - unsigned(address & 31));
    offer_ = {next_token_, address, size, data != nullptr, {}};
    if (data) std::memcpy(offer_.data, data, size);
    tag_ = {index, offset, size};
    offered_ = true;
  }

  void load_setup() {
    unsigned n = d_.valid_rows;
    if (setup_cursor_ == 4608 * n) return;
    unsigned plane = setup_cursor_ < 4096 * n ? 0 :
                     setup_cursor_ < 4352 * n ? 1 : 2;
    unsigned offset = setup_cursor_ - (plane == 0 ? 0 :
                                        plane == 1 ? 4096 : 4352) * n;
    uint64_t address = (plane == 0 ? d_.q : plane == 1 ? d_.scales :
                        d_.weights) + offset;
    if (split_ && !(offset & 31)) return;  // Wait for both fragments.
    if (!(offset & 31) && (address & 31)) {
      if (!pending_.empty() || !fifo_.empty()) return;
      split_ = true;
      assembled_ = 0;
      assembly_.tag = {plane, offset, 32};
    }
    offer(address, 32 - (offset & 31), plane, offset);
  }

  void write_setup() {
    if (fifo_.empty()) return;
    const Packet &p = fifo_.front();
    ++stats_.setup_writes;
    // Each scale block is scattered to two records, one half per edge.
    // The functional planes become visible on the last masked write.
    if (p.tag.index == 1 && !scale_second_) {
      scale_second_ = true;
      return;
    }
    scale_second_ = false;
    if (!scores_.setup(p.tag.index, p.tag.offset, p.bytes, 32)) {
      abort();
      return;
    }
    fifo_.pop_front();
  }

  void boundary() {
    unsigned &i = stats_.issued;
    if (peer_final_ || i <= peer_staged_ + 128) hold_ = false;
    else if (i + 1 > peer_staged_ + 192) hold_ = true;

    // Primer writes and this edge's pop cannot bypass into admission.
    if (filled_ >= std::min(d_.slots, stats_.groups) &&
        staged_ < stats_.groups) {
      ++stats_.checks;
      if (!retry_) ++stats_.first_checks;
      const Slot &s = slots_[staged_ % d_.slots];
      if (staged_ < i && s.group == staged_ && s.receipts == complete_mask()) {
        if (!stats_.admitted++) stats_.first_admission = now_;
        stats_.last_admission = now_;
        retry_ = false;
        frames_.emplace_back();
        frames_.back().boundary = now_;
        frames_.back().group = staged_;
      } else {
        ++stats_.misses;
        if (!retry_) ++stats_.first_misses;
        retry_ = true;
      }
    }
    if (i == stats_.groups || i - staged_ == d_.slots || hold_ ||
        now_ - acceptance_ < d_.delay * frame_) return;
    Slot &s = slots_[i % d_.slots];
    unsigned n = keys(i);
    uint64_t values = (uint64_t(1) << (2 * n)) - 1;
    uint64_t scales = uint64_t(n > 8 ? 3 : 1) << 32;
    s.receipts = complete_mask() ^ (values | scales);
    s.group = i;
    std::memset(s.bytes, 0, sizeof s.bytes);
    if (!i++) stats_.first_issue = now_;
  }

  void load_key() {
    if (group_ >= stats_.issued) return;
    unsigned n = keys(group_);
    unsigned size = sector_ < 32 ? 32 :
                    std::min(32u, 4 * n - 32 * (sector_ - 32));
    offer(d_.key + 1088 * group_ + 32 * sector_, size, group_, sector_);
  }

  void pop_key() {
    if (fifo_.empty()) return;
    blocked_ = true;  // Single port. The freed entry is usable next edge.
    const Packet &p = fifo_.front();
    Slot &s = slots_[p.tag.index % d_.slots];
    uint64_t bit = uint64_t(1) << p.tag.offset;
    if (s.group == p.tag.index && !(s.receipts & bit)) {
      std::memcpy(s.bytes + 32 * p.tag.offset, p.bytes, p.tag.size);
      s.receipts |= bit;
      if (s.receipts == complete_mask()) ++filled_;
      ++stats_.key_writes;
    }
    fifo_.pop_front();
  }

  // For each partition, row r issues at 64r+8p+16i. Include both
  // coincident grants, even when the two owners belong to different frames.
  unsigned events(unsigned age) const {
    if (age % 8) return 0;
    unsigned count = 0;
    for (unsigned p = (age / 8) % 2; p < 4; p += 2)
      if (age >= 8 * p && age - 8 * p < frame_) ++count;
    return count;
  }

  bool rank(const Frame &f, unsigned row) {
    unsigned end = 16 * (f.group + 1);
    if (row >= d_.valid_rows || visible_[row] <= end - 16) return false;
    if (!scores_.score(row, f.group, f.bytes)) {
      abort();
      return false;
    }
    ++stats_.ranks;
    stats_.last_rank = now_;
    // Functional selection happens with the rank write. Time the exclusive
    // selector by the full specification reservation, including handoff.
    if (end >= visible_[row]) {
      ++stats_.final_merges;
    } else if (end % 512 == Scores::first_block(d_.rows, row) % 512) {
      assert(stats_.selector_done <= now_);  // Single spare rank slice.
      ++stats_.regular_merges;
      stats_.selector_done = now_ + 1664;
    }
    return true;
  }

  void run_keys() {
    unsigned offset = ((now_ - origin_) % frame_ + frame_ - skew_) % frame_;
    if (!offset) boundary();
    bool stage_read = false, rank_write = false;
    for (Frame &f : frames_) {
      unsigned age = unsigned(now_ - f.boundary);
      if (age >= 22 && age <= 150 && (age - 22) % 16 == 0) {
        unsigned line = (age - 22) / 16;
        const Slot &s = slots_[f.group % d_.slots];
        std::memcpy(f.bytes + 128 * line, s.bytes + 128 * line,
                    line < 8 ? 128 : 64);
        ++stats_.stage_reads;
        stage_read = true;
        if (line == 8) ++staged_;
      }
      if (age < frame_) continue;
      unsigned t = age - frame_;
      unsigned grants = events(t);
      if (grants) {
        if (!stats_.grants) stats_.first_grant = now_;
        stats_.grants += grants;
        stats_.last_grant = now_;
      }
      unsigned results = t < 25 ? 0 : events(t - 25);
      if (results) {
        stats_.results += results;
        stats_.last_result = now_;
      }
      if (t >= 144 && (t - 144) % 64 == 0) {
        rank_write = rank(f, (t - 144) / 64);
        if (failed()) return;
      }
    }
    unsigned slot = offset % 16;
    if ((slot == 0 && !rank_write) || (slot == 6 && !stage_read) || slot == 8)
      pop_key();

    // The last reduction retires 80 cycles past the compute frame. All
    // nonempty finals keep their slices until the last regular job finishes.
    if (!frames_.empty() && now_ - frames_.front().boundary == 2 * frame_ + 80) {
      frames_.pop_front();
      if (frames_.empty() && final()) {
        stats_.selector_done = std::max(now_, stats_.selector_done) +
                               1664 * stats_.final_merges;
      }
    }
    if (final() && frames_.empty() && now_ > stats_.selector_done)
      phase_ = Phase::exporting;
  }

  void prepare_export() {
    // Two transfer lines. Charge one private read for every live 16-tuple
    // half, with a one-edge return delay. Never fetch a padded winner line.
    if (lines_.size() < 2 && next_line_ < 16 * d_.valid_rows &&
        (lines_.empty() || lines_.back().reads == 0)) {
      lines_.emplace_back();
      Line &l = lines_.back();
      l.index = next_line_++;
      l.sent = 0;
      l.ready = now_;
      unsigned count = scores_.count(l.index / 16);
      unsigned base = 32 * (l.index % 16);
      l.reads = (count > base) + (count > base + 16);
      std::memset(l.bytes, 0xff, sizeof l.bytes);
    }
    if (lines_.empty()) {
      if (pending_.empty()) phase_ = Phase::complete;
      return;
    }
    Line &l = lines_.back();
    if (l.reads) {
      unsigned row = l.index / 16, base = 32 * (l.index % 16);
      unsigned half = l.reads == 2 || scores_.count(row) <= base + 16 ? 0 : 16;
      for (unsigned i = half; i < half + 16; ++i) {
        uint32_t id = uint32_t(scores_.id(row, base + i));
        for (unsigned b = 0; b < 4; ++b)
          l.bytes[4 * i + b] = uint8_t(id >> (8 * b));
      }
      ++stats_.winner_reads;
      --l.reads;
      l.ready = now_ + 1;
    }
  }

  void store_ids() {
    if (lines_.empty()) return;
    const Line &l = lines_.front();
    if (l.reads || l.ready > now_) return;
    uint64_t addr = d_.output + (l.index / 16) * d_.stride +
                    (l.index % 16) * 128 + l.sent;
    offer(addr, 128 - l.sent, l.index, l.sent, l.bytes + l.sent);
  }

 public:
  void start(const Descriptor &d, unsigned ordinal, uint64_t origin,
             uint64_t acceptance, bool peer_feedback = false) {
    assert(drained() && acceptance >= origin);
    d_ = d;
    stats_ = {};
    phase_ = Phase::setup;
    origin_ = origin;
    acceptance_ = acceptance;
    frame_ = 64 * d.rows;
    skew_ = (3 * ordinal) % frame_;
    staged_ = peer_staged_ = filled_ = 0;
    // Paired admission alone does not impose a progress or completion wait.
    peer_final_ = !peer_feedback || d.peer == no_peer;
    hold_ = retry_ = offered_ = blocked_ = scale_second_ = split_ = false;
    setup_cursor_ = group_ = sector_ = next_line_ = 0;
    for (unsigned r = 0; r < d.valid_rows; ++r) {
      uint64_t prefix = d.position / 4 + ((d.position % 4 + r + 1) / 4);
      visible_[r] = unsigned(std::min<uint64_t>(d.compressed, prefix));
      stats_.groups = (visible_[r] + 15) / 16;
    }
    scores_.reset(d.rows, d.valid_rows, d.position, d.compressed);
  }

  void tick(uint64_t cycle) {
    now_ = cycle;
    if (cycle <= acceptance_ || done() || failed() || phase_ == Phase::idle)
      return;
    blocked_ = fifo_.size() == 8;
    if (phase_ == Phase::setup) {
      if (setup_cursor_ == 4608 * d_.valid_rows && pending_.empty() &&
          fifo_.empty() && !split_) {
        phase_ = stats_.groups ? Phase::keys : Phase::exporting;
      } else {
        write_setup();
      }
    }
    if (phase_ == Phase::keys) run_keys();
    if (phase_ == Phase::exporting) prepare_export();
    if (offered_ || pending_.size() >= 204) return;
    if (phase_ == Phase::setup) load_setup();
    if (phase_ == Phase::keys) load_key();
    if (phase_ == Phase::exporting) store_ids();
  }

  const Request *request() const { return offered_ ? &offer_ : nullptr; }

  void accepted() {
    assert(offered_);
    offered_ = false;
    pending_.emplace(next_token_++, tag_);
    stats_.peak_pending = std::max(stats_.peak_pending, unsigned(pending_.size()));
    if (phase_ == Phase::setup) {
      setup_cursor_ += tag_.size;
      ++stats_.setup_requests;
      stats_.setup_bytes += tag_.size;
    } else if (phase_ == Phase::keys) {
      unsigned n = keys(group_);
      if (++sector_ == 2 * n) sector_ = 32;
      if (sector_ == 32 + (n + 7) / 8) {
        ++group_;
        sector_ = 0;
      }
      ++stats_.key_requests;
      stats_.key_bytes += tag_.size;
    } else {
      Line &l = lines_.front();
      l.sent += tag_.size;
      if (l.sent == 128) lines_.pop_front();
      ++stats_.store_requests;
      stats_.store_bytes += tag_.size;
    }
  }

  bool reply(uint64_t token, const uint8_t *data, bool error = false) {
    auto it = pending_.find(token);
    if (it == pending_.end()) return true;  // Stale or duplicate token.
    if (!failed() && !error && phase_ != Phase::exporting && blocked_)
      return false;
    Tag tag = it->second;
    pending_.erase(it);
    if (error) abort();
    if (failed() || phase_ == Phase::exporting) return true;
    if (!data || (phase_ == Phase::keys && tag.offset >= 32 &&
                  !Scores::valid_key_scales(data, tag.size))) {
      abort();
      return true;
    }
    if (split_) {
      std::memcpy(assembly_.bytes + (tag.offset & 31), data, tag.size);
      assembled_ += tag.size;
      if (assembled_ != 32) return true;
      fifo_.push_back(assembly_);
      split_ = false;
    } else {
      fifo_.emplace_back();
      fifo_.back().tag = tag;
      std::memcpy(fifo_.back().bytes, data, tag.size);
    }
    stats_.peak_fifo = std::max(stats_.peak_fifo, unsigned(fifo_.size()));
    return true;
  }

  void abort() {
    phase_ = Phase::fault;
    offered_ = false;
    fifo_.clear();
    frames_.clear();
    lines_.clear();
  }
  bool drained() const {
    return pending_.empty() && (done() || failed() || phase_ == Phase::idle);
  }
  bool done() const { return phase_ == Phase::complete; }
  bool failed() const { return phase_ == Phase::fault; }
  unsigned staged() const { return staged_; }
  bool final() const { return staged_ == stats_.groups; }
  void peer(unsigned staged, bool final) {
    if (peer_final_) return;
    peer_staged_ = std::max(peer_staged_, staged);
    peer_final_ |= final;
  }
  bool peer_final() const { return peer_final_; }
  bool held() const { return hold_; }
  unsigned pending() const { return unsigned(pending_.size()); }
  const ScanStats &stats() const { return stats_; }
};

}  // namespace andante
