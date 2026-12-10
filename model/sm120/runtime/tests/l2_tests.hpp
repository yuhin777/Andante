#ifndef ANDANTE_SM120_RUNTIME_TESTS_L2_TESTS_HPP
#define ANDANTE_SM120_RUNTIME_TESTS_L2_TESTS_HPP

#include "../memory/l2.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace andante::sm120::tests {

inline void l2_check(bool cond, const std::string& label, int& failures) {
  if (!cond) {
    std::cerr << "FAIL (L2): " << label << '\n';
    ++failures;
  }
}

inline uint32_t parity64(uint64_t x) {
  uint32_t p = 0;
  while (x != uint64_t{0}) {
    p ^= static_cast<uint32_t>(x & uint64_t{1});
    x >>= 1;
  }
  return p;
}

inline void run_l2_cache_tests(int& failures) {
  using namespace andante::sm120::memory;

  // 1. xor7 decoder parity check against FlashGPU-Sim bit-parity masks (including >32-bit addrs).
  {
    constexpr uint64_t h7[] = {uint64_t{0x1fc9}, uint64_t{0x3f92}, uint64_t{0x7f24}, uint64_t{0xfe49},
                               uint64_t{0x1fc92}, uint64_t{0x3f924}, uint64_t{0x7f248}};
    constexpr uint64_t h8[] = {uint64_t{0xeb49d}, uint64_t{0x1d693a}, uint64_t{0x3ad274}, uint64_t{0x75a4e8},
                               uint64_t{0xeb49d1}, uint64_t{0x1d693a2}, uint64_t{0x3ad2744}, uint64_t{0x75a4e88}};
    std::mt19937_64 rng(uint64_t{0x5090});
    for (unsigned i = 0; i < 20000; ++i) {
      const uint64_t a = ((i < 64) ? (uint64_t{1} << i) : static_cast<uint64_t>(rng())) & ~uint64_t{31};
      uint32_t p = static_cast<uint32_t>(((a & uint64_t{0xf00}) >> 5) | ((a & uint64_t{0x80}) >> 7) |
                                         ((a & uint64_t{0x30000}) >> 15));
      for (unsigned j = 0; j < 7; ++j) {
        p ^= parity64((a >> 8) & h7[j]) << j;
      }
      uint64_t packed = 0;
      for (unsigned k = 0, bit = 0; k < 64; ++k) {
        if ((uint64_t{0x30f80} & (uint64_t{1} << k)) == uint64_t{0}) {
          packed |= ((a >> k) & uint64_t{1}) << bit++;
        }
      }
      uint32_t idx = static_cast<uint32_t>((packed >> 7) & uint64_t{255});
      for (unsigned j = 0; j < 8; ++j) {
        idx ^= parity64((packed >> 15) & h8[j]) << j;
      }
      if (L2Cache::xor7_partition(a) != p || L2Cache::xor7_set(a) != idx) {
        l2_check(false, "xor7 decoder parity mismatch", failures);
        break;
      }
    }
  }

  // 2. Sectors: miss, merge, write-allocate, read-hit, write-merge, dram_reads/writes.
  {
    L2Config cfg;
    cfg.dram_latency_q16 = uint64_t{254} * uint64_t{65536};
    cfg.dram_service_q16 = uint64_t{4} * uint64_t{65536};
    L2Cache c(cfg);
    const Answer a = c.access(0, 0, false);
    const Answer b = c.access(0, 0, false);
    l2_check(a.outcome == Outcome::Miss && b.outcome == Outcome::Merge, "miss then merge", failures);
    l2_check(a.ready > 514 && b.ready > a.ready, "drain calendar serialization", failures);
    l2_check(c.access(1, 32, false).outcome == Outcome::Miss && c.dram_reads() == 2,
             "adjacent sector miss", failures);
    l2_check(c.access(1, 64, true).outcome == Outcome::Miss, "write miss", failures);
    l2_check(c.access(1, 64, false).outcome == Outcome::Hit && c.dram_reads() == 2,
             "read hit after write", failures);
    l2_check(c.access(2, 32, true).outcome == Outcome::Merge, "write during pending read", failures);
    l2_check(c.access(2, 32, false).outcome == Outcome::Hit, "read hit after write merge", failures);
    const Answer hit = c.access(b.ready, 0, false);
    l2_check(hit.outcome == Outcome::Hit && hit.ready - b.ready >= 260 &&
                 hit.ready - b.ready < 270 && c.dram_writes() == 0,
             "hit after return and zero dram writes", failures);
  }

  // 3. Replacement, pinning, clean vs dirty eviction writeback.
  {
    constexpr uint64_t kStride = uint64_t{1} << 49;
    L2Config cfg;
    cfg.dram_latency_q16 = uint64_t{254} * uint64_t{65536};
    cfg.dram_service_q16 = uint64_t{4} * uint64_t{65536};
    L2Cache c(cfg);
    for (uint64_t i = 0; i < 24; ++i) {
      l2_check(c.access(0, i * kStride, false).outcome == Outcome::Miss, "fill 24 ways", failures);
    }
    const Answer blocked = c.access(0, 24 * kStride, false);
    l2_check(blocked.outcome == Outcome::Retry && blocked.ready > 0, "25th way blocked", failures);
    l2_check(c.access(0, 24 * kStride, false).ready == blocked.ready && c.dram_reads() == 24,
             "retry repeats and consumes no dram read", failures);
    l2_check(c.access(blocked.ready, 24 * kStride, false).outcome == Outcome::Miss,
             "retry at ready succeeds", failures);
    // Clean eviction triggers zero dram writes; dirty 4-sector line eviction writes back 4 sectors.
    l2_check(c.dram_writes() == 0, "clean eviction calls no writeback", failures);

    L2Cache w(cfg);
    for (uint64_t off = 0; off < 128; off += 32) {
      w.access(0, off, true);
    }
    for (uint64_t i = 1; i <= 24; ++i) {
      w.access(0, i * kStride, true);
    }
    l2_check(w.dram_writes() == 4 && w.dram_reads() == 0,
             "dirty line eviction writes 4 sectors", failures);
  }

  // 4. Lookup queue, merge limit, and MSHR exhaustion retries.
  {
    L2Config cfg;
    cfg.dram_latency_q16 = uint64_t{254} * uint64_t{65536};
    cfg.dram_service_q16 = uint64_t{4} * uint64_t{65536};
    L2Cache c(cfg);
    for (uint64_t i = 0; i < 64; ++i) {
      l2_check(c.access(0, 0, true).outcome != Outcome::Retry, "fill lookup queue 64", failures);
    }
    const Answer busy = c.access(0, 0, false);
    l2_check(busy.outcome == Outcome::Retry && c.access(busy.ready, 0, false).outcome == Outcome::Hit,
             "lookup queue retry then hit", failures);

    L2Cache m(cfg);
    for (uint64_t i = 0; i < 96; ++i) {
      l2_check(m.access((i * 5) / 4, 0, false).outcome == (i ? Outcome::Merge : Outcome::Miss),
               "merge up to 96", failures);
    }
    const Answer limited = m.access(120, 0, false);
    l2_check(limited.outcome == Outcome::Retry && limited.ready > 120,
             "merge limit retry", failures);
    l2_check(m.access(limited.ready, 0, false).outcome == Outcome::Hit && m.dram_reads() == 1,
             "merge limit retry later hits", failures);

    L2Cache r(cfg);
    uint64_t n = 0;
    for (uint64_t a = 0; n < 193; a += 128) {
      if (L2Cache::xor7_partition(a) != 0) {
        continue;
      }
      const Answer ans = r.access((n * 5) / 4, a, false);
      if (n < 192) {
        l2_check(ans.outcome == Outcome::Miss, "fill 192 mshrs", failures);
      } else {
        l2_check(ans.outcome == Outcome::Retry && r.dram_reads() == 192,
                 "193rd mshr retries", failures);
        l2_check(r.access(ans.ready, a, false).outcome == Outcome::Miss,
                 "mshr retry succeeds", failures);
      }
      ++n;
    }
  }

  // 5. Config validation, custom linear hash, pending-read write protection, and q16 scaling.
  {
    auto expect_invalid = [&](const L2Config& bad, const std::string& name) {
      bool threw = false;
      try {
        L2Cache tmp(bad);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      l2_check(threw, "invalid L2Config throws: " + name, failures);
    };
    { L2Config c; c.partitions = 0; expect_invalid(c, "parts=0"); }
    { L2Config c; c.partitions = 3; expect_invalid(c, "parts=3"); }
    { L2Config c; c.sets = 6; expect_invalid(c, "sets=6"); }
    { L2Config c; c.ways = 0; expect_invalid(c, "ways=0"); }
    { L2Config c; c.ways = 32; expect_invalid(c, "ways=32"); }
    { L2Config c; c.mshrs = 0; expect_invalid(c, "mshrs=0"); }
    { L2Config c; c.mshrs = 1025; expect_invalid(c, "mshrs=1025"); }
    { L2Config c; c.merge_limit = 0; expect_invalid(c, "merge_limit=0"); }
    { L2Config c; c.lookup_queue = 0; expect_invalid(c, "lookup_queue=0"); }
    { L2Config c; c.dram_channels = 0; expect_invalid(c, "dram_channels=0"); }
    { L2Config c; c.dram_channels = uint64_t{2147483648}; expect_invalid(c, "dram_channels>2^31-1"); }
    { L2Config c; c.writeback_entries = 3; expect_invalid(c, "writeback_entries<4"); }
    { L2Config c; c.dram_banks = 0; expect_invalid(c, "dram_banks=0"); }
    { L2Config c; c.dram_banks = uint64_t{2147483648}; expect_invalid(c, "dram_banks>2^31-1"); }
    { L2Config c; c.dram_row_bytes = 64; expect_invalid(c, "dram_row_bytes<128"); }
    { L2Config c; c.dram_row_bytes = 384; expect_invalid(c, "dram_row_bytes not pow2"); }
    { L2Config c; c.dram_row_window = 1025; expect_invalid(c, "dram_row_window>1024"); }
    { L2Config c; c.core_mhz = 99; expect_invalid(c, "core_mhz=99"); }
    { L2Config c; c.l2_mhz = 5001; expect_invalid(c, "l2_mhz=5001"); }
    { L2Config c; c.hash = L2Hash::Xor7; c.partitions = 64; expect_invalid(c, "xor7 parts!=128"); }

    L2Config custom;
    custom.partitions = 4;
    custom.sets = 8;
    custom.ways = 2;
    custom.mshrs = 3;
    custom.merge_limit = 2;
    custom.lookup_queue = 2;
    custom.hash = L2Hash::Linear;
    custom.dram_channels = 2;
    custom.rop_cycles = 10;
    custom.dram_latency_q16 = uint64_t{50} * uint64_t{65536};
    custom.dram_service_q16 = uint64_t{5} * uint64_t{65536};
    L2Cache g(custom);
    for (uint64_t a = 0; a < 8192; a += 128) {
      l2_check(g.partition_of(a) == ((a >> 7) & 3u) && g.set_of(a) == ((a >> 9) & 7u),
               "linear hash indices", failures);
    }
    l2_check(g.access(0, 0, false).outcome == Outcome::Miss, "custom miss", failures);
    l2_check(g.access(0, 0, false).outcome == Outcome::Merge, "custom merge", failures);
    l2_check(g.access(0, 0, false).outcome == Outcome::Retry, "custom lookup_queue=2", failures);
    l2_check(g.access(10, 0, false).outcome == Outcome::Retry, "custom merge_limit=2", failures);

    // Write during pending read keeps line pinned via pending_until.
    L2Config tiny;
    tiny.core_mhz = 1000;
    tiny.l2_mhz = 1000;
    tiny.partitions = 1;
    tiny.sets = 1;
    tiny.ways = 1;
    tiny.mshrs = 4;
    tiny.merge_limit = 4;
    tiny.lookup_queue = 8;
    tiny.hash = L2Hash::Linear;
    tiny.dram_channels = 1;
    tiny.rop_cycles = 0;
    tiny.dram_latency_q16 = uint64_t{20} * uint64_t{65536};
    tiny.dram_service_q16 = 0;
    L2Cache s(tiny);
    l2_check(s.access(0, 0, false).outcome == Outcome::Miss, "pending pin read miss", failures);
    l2_check(s.access(1, 0, true).outcome == Outcome::Merge, "pending pin write merge", failures);
    l2_check(s.access(2, 0, false).outcome == Outcome::Hit, "pending pin subsequent read hit", failures);
    const Answer blk = s.access(2, 128, false);
    l2_check(blk.outcome == Outcome::Retry && s.dram_writes() == 0,
             "pending_until blocks eviction", failures);
    const Answer ev = s.access(blk.ready, 128, false);
    l2_check(ev.outcome == Outcome::Miss && s.dram_writes() == 1 && s.dram_reads() == 2,
             "eviction after pending read writes dirty line", failures);

    // MSHR search: cursor first, then 0 upward (no wrap from cursor).
    L2Config mcfg = tiny;
    mcfg.ways = 8;
    mcfg.mshrs = 3;
    mcfg.dram_latency_q16 = uint64_t{10} * uint64_t{65536};
    L2Cache mc(mcfg);
    // Miss 0 uses MSHR 0 (cursor -> 1, release=13); Miss 1 uses MSHR 1 (cursor -> 2, release=14);
    // Wait until cycle 13: MSHR 0 is free (release=13 <= 14), MSHR 2 is free (release=0 <= 14).
    // Cursor is at 2, so Miss 2 uses MSHR 2 (cursor -> 0)!
    l2_check(mc.access(0, 0, false).outcome == Outcome::Miss, "mshr0", failures);
    l2_check(mc.access(1, 128, false).outcome == Outcome::Miss, "mshr1", failures);
    l2_check(mc.access(13, 256, false).outcome == Outcome::Miss, "mshr2", failures);
    // Now Miss 3 at cycle 13: cursor=0, MSHR 0 has release=13 <= arrival(14) -> uses MSHR 0!
    // Miss 4 at cycle 13: cursor=1, MSHR 1 has release=14 <= arrival(14) -> uses MSHR 1!
    // Miss 5 at cycle 13: cursor=2, MSHR 2 busy, MSHR 0 busy, MSHR 1 busy -> retries at min(release)!
    l2_check(mc.access(13, 384, false).outcome == Outcome::Miss, "mshr0 reuse", failures);
    l2_check(mc.access(13, 512, false).outcome == Outcome::Miss, "mshr1 reuse", failures);
    l2_check(mc.access(13, 640, false).outcome == Outcome::Retry, "mshr all busy retries", failures);

    // Partial-sector write semantics (step 6 & step 8):
    // 1. Partial write to unfilled sector leaves fill=0 -> subsequent read misses and clears written_mask.
    L2Config pwcfg = tiny;
    pwcfg.ways = 4;
    L2Cache pw(pwcfg);
    l2_check(pw.access(0, 0, true, uint32_t{0x0000ffff}).outcome == Outcome::Miss,
             "partial write miss", failures);
    l2_check(pw.dram_reads() == uint64_t{0}, "partial write does not fetch", failures);
    const Answer r_after_partial = pw.access(2, 0, false);
    l2_check(r_after_partial.outcome == Outcome::Miss && pw.dram_reads() == uint64_t{1},
             "read after partial write misses and fetches", failures);
    l2_check(pw.access(r_after_partial.ready, 0, false).outcome == Outcome::Hit,
             "read after fetch hits", failures);

    // 2. Two partial writes whose union covers all 32 bytes fill the sector -> subsequent read hits.
    L2Cache pfull(pwcfg);
    l2_check(pfull.access(0, 0, true, uint32_t{0x0000ffff}).outcome == Outcome::Miss,
             "partial write lower half", failures);
    l2_check(pfull.access(1, 0, true, uint32_t{0xffff0000}).outcome == Outcome::Miss,
             "partial write upper half fills mask", failures);
    l2_check(pfull.access(2, 0, false).outcome == Outcome::Hit && pfull.dram_reads() == uint64_t{0},
             "read hits after union of partial writes covers 32B", failures);

    // 3. Partial write-back counts each dirty sector once, whatever its byte mask.
    L2Config wbcfg = tiny;
    wbcfg.ways = 1;
    L2Cache pwb(wbcfg);
    l2_check(pwb.access(0, 0, true, uint32_t{0x0000000f}).outcome == Outcome::Miss,
             "partial dirty sec 0", failures);
    l2_check(pwb.access(1, 32, true, uint32_t{0x000000f0}).outcome == Outcome::Miss,
             "partial dirty sec 1", failures);
    l2_check(pwb.access(2, 128, false).outcome == Outcome::Miss,
             "evict partial dirty line", failures);
    l2_check(pwb.dram_writes() == uint64_t{2} && pwb.dram_reads() == uint64_t{1},
             "writeback counts each dirty sector once regardless of mask", failures);

    // 4. Write-back buffer rejection and retry tick:
    //    writeback_entries=4, ways=1, dram_lat=20:
    //    Write 4 sectors of line 0 at c=0 (t=1..4, lookup=5), evict line 0 at c=2 (t=max(3,5)=5,
    //    4 wb entries at tick 5+1+20=26), then read line 256 at c=7 (t=8) -> retries at tick 26 -> cycle 25!
    L2Config wbuf_cfg = tiny;
    wbuf_cfg.ways = 1;
    wbuf_cfg.writeback_entries = 4;
    L2Cache wbuf(wbuf_cfg);
    for (uint64_t sec_off = 0; sec_off < 128; sec_off += 32) {
      wbuf.access(0, sec_off, true);
    }
    for (uint64_t sec_off = 128; sec_off < 256; sec_off += 32) {
      l2_check(wbuf.access(2, sec_off, true).outcome != Outcome::Retry, "fill line 128", failures);
    }
    const Answer wb_rej = wbuf.access(7, 256, false);
    l2_check(wb_rej.outcome == Outcome::Retry && wb_rej.ready == uint64_t{25},
             "writeback buffer retry tick 26 -> core cycle 25", failures);
    l2_check(wbuf.access(wb_rej.ready, 256, false).outcome == Outcome::Miss &&
                 wbuf.dram_writes() == uint64_t{8},
             "writeback buffer retry succeeds at cycle 25", failures);

    // 5. DRAM row miss vs row hit and bank interleaving:
    L2Config rcfg = tiny;
    rcfg.ways = 4;
    rcfg.dram_banks = 2;
    rcfg.dram_row_bytes = 256;
    rcfg.dram_latency_q16 = uint64_t{10} * uint64_t{65536};
    rcfg.dram_service_q16 = uint64_t{2} * uint64_t{65536};
    rcfg.dram_row_miss_q16 = uint64_t{20} * uint64_t{65536};
    L2Cache rc(rcfg);
    const Answer a0 = rc.access(0, 0, false);       // bank 0 row 0 miss -> ready 36
    const Answer a1 = rc.access(a0.ready, 256, false); // bank 1 row 0 miss -> ready 72
    const Answer a2 = rc.access(a1.ready, 128, false); // bank 0 row 0 HIT -> ready 88
    l2_check(a0.ready == uint64_t{36} && a1.ready == uint64_t{72} && a2.ready == uint64_t{88},
             "dram bank interleaving preserves bank 0 row 0 open", failures);

    // 6. l2_mshrs = 512 (> 255) works with uint16_t Line::slot[4] without truncating >= 256.
    L2Config m512 = tiny;
    m512.ways = 16;
    m512.sets = 64;
    m512.mshrs = 512;
    m512.merge_limit = 2;
    m512.lookup_queue = 512;
    m512.dram_latency_q16 = uint64_t{500} * uint64_t{65536};
    L2Cache cm512(m512);
    for (uint64_t idx = 0; idx < 300; ++idx) {
      l2_check(cm512.access(0, idx * uint64_t{128}, false).outcome == Outcome::Miss,
               "l2_mshrs=512 > 255 misses cleanly", failures);
    }
    l2_check(cm512.dram_reads() == uint64_t{300}, "l2_mshrs=512 dram_reads=300", failures);
    l2_check(cm512.access(0, uint64_t{256} * uint64_t{128}, false).outcome == Outcome::Merge,
             "mshr 256 second reader merges", failures);
    l2_check(cm512.access(0, uint64_t{256} * uint64_t{128}, false).outcome == Outcome::Retry,
             "mshr 256 third reader retries at merge_limit=2", failures);
    l2_check(cm512.access(0, uint64_t{0}, false).outcome == Outcome::Merge,
             "mshr 0 untouched when mshr 256 saturates (no uint8 truncation)", failures);

    // 7. Huge dram_channels and dram_banks (2^31-1) use sparse storage cleanly without OOM.
    L2Config sparse_cfg = tiny;
    sparse_cfg.dram_channels = uint64_t{2147483647};
    sparse_cfg.dram_banks = uint64_t{2147483647};
    L2Cache sp(sparse_cfg);
    l2_check(sp.access(0, 0, false).outcome == Outcome::Miss, "sparse 2^31-1 channel/bank works", failures);

    // 8. DRAM FR-FCFS row_window batching and expiry after idle.
    L2Config fw = tiny;
    fw.ways = 4;
    fw.dram_banks = 1;
    fw.dram_row_bytes = 256;
    fw.dram_latency_q16 = uint64_t{10} * uint64_t{65536};
    fw.dram_service_q16 = uint64_t{20} * uint64_t{65536};
    fw.dram_row_miss_q16 = uint64_t{30} * uint64_t{65536};
    fw.dram_row_window = 0;
    L2Cache f0(fw);
    f0.access(0, 0, false);   // row 0 miss -> ready 64
    f0.access(1, 256, false); // row 1 miss -> ready 114
    l2_check(f0.access(2, 128, false).ready == uint64_t{164},
             "dram_row_window=0 pays miss (+30)", failures);

    fw.dram_row_window = 2;
    L2Cache f2(fw);
    f2.access(0, 0, false);   // row 0 miss -> ready 64, active=[(0,0,62)]
    f2.access(1, 256, false); // row 1 miss -> ready 114, active=[(0,0,62),(0,1,112)]
    const Answer fw_hit = f2.access(2, 128, false);
    l2_check(fw_hit.ready == uint64_t{134},
             "dram_row_window=2 hits active row 0 (ready=134)", failures);
    // After idle past 132 (cycle 134 -> arrival_q=146 > 132), active list prunes and row 0 misses!
    l2_check(f2.access(134, 64, false).ready == uint64_t{198},
             "dram_row_window=2 expires active rows after idle", failures);
  }
}

}  // namespace andante::sm120::tests

#endif  // ANDANTE_SM120_RUNTIME_TESTS_L2_TESTS_HPP
