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

    // 9. MSHR 512 full saturation + chunk_min pruning + all-busy retry fast-path.
    L2Config m512_full = tiny;
    m512_full.partitions = 1;
    m512_full.sets = 64;
    m512_full.ways = 16;
    m512_full.mshrs = 512;
    m512_full.merge_limit = 8;
    m512_full.lookup_queue = 1024;
    m512_full.rop_cycles = 0;
    m512_full.dram_latency_q16 = uint64_t{1000} * uint64_t{65536};
    m512_full.dram_service_q16 = uint64_t{0};
    L2Cache cfull(m512_full);
    for (uint64_t idx = 0; idx < 512; ++idx) {
      l2_check(cfull.access(0, idx * uint64_t{128}, false).outcome == Outcome::Miss,
               "mshrs=512 fill misses cleanly", failures);
    }
    // t=513 at cycle 0: mshr_release = 1003..1514 across chunks 0..7 -> earliest = 1003 -> ready = 1002.
    const Answer r513 = cfull.access(0, uint64_t{512} * uint64_t{128}, false);
    l2_check(r513.outcome == Outcome::Retry && r513.ready == uint64_t{1002},
             "mshrs=512 513th miss retries at cycle 1002", failures);
    // Repeated retry before ready hits mshr_all_busy_until fast-path cleanly.
    const Answer r513_fast = cfull.access(100, uint64_t{513} * uint64_t{128}, false);
    l2_check(r513_fast.outcome == Outcome::Retry && r513_fast.ready == uint64_t{1002},
             "mshrs=512 fast all-busy retry preserves ready=1002", failures);
    // Merge on MSHR >= 256 (idx=300) succeeds even while MSHRs are full, and pre-push
    // MSHR 64 (to 1071) and MSHR 66 (to 1072) so chunk-1 probes must skip them later.
    l2_check(cfull.access(100, uint64_t{300} * uint64_t{128}, false).outcome == Outcome::Merge,
             "mshrs=512 merge succeeds on mshr 300", failures);
    for (int m = 0; m < 4; ++m) {
      l2_check(cfull.access(100, uint64_t{64} * uint64_t{128}, false).outcome == Outcome::Merge,
               "mshrs=512 merge pushes mshr 64 release", failures);
    }
    for (int m = 0; m < 3; ++m) {
      l2_check(cfull.access(100, uint64_t{66} * uint64_t{128}, false).outcome == Outcome::Merge,
               "mshrs=512 merge pushes mshr 66 release", failures);
    }
    // Reuse 64 MSHRs in chunk 0 at ready=1002 (t=1003..1066, all releasing at >= 1515),
    // leaving cursor=64 (release=1071 > 1068) while mshr 65 releases at 1068.
    for (uint64_t idx = 0; idx < 64; ++idx) {
      l2_check(cfull.access(uint64_t{1002} + idx, (uint64_t{512} + idx) * uint64_t{128}, false).outcome ==
                   Outcome::Miss,
               "mshrs=512 reuses chunk 0 slots", failures);
    }
    // First scan at cycle 1067 (t=1068) caches chunk 0 min >= 1515 and finds MSHR 65 (release=1068).
    l2_check(cfull.access(uint64_t{1067}, uint64_t{576} * uint64_t{128}, false).outcome == Outcome::Miss,
             "mshrs=512 populates chunk 0 min and allocates chunk 1 MSHR 65", failures);
    // Next access at cycle 1069 (t=1070) skips chunk 0 via chunk_min > t and allocates MSHR 67 (1070 <= 1070).
    l2_check(cfull.access(uint64_t{1069}, uint64_t{577} * uint64_t{128}, false).outcome == Outcome::Miss,
             "mshrs=512 skips chunk 0 via chunk_min and allocates MSHR 67", failures);

    // 10. dram_row_window = 3 ring buffer compaction (> 2*cap = 6 misses without idle expiry).
    L2Config rwc = tiny;
    rwc.ways = 16;
    rwc.mshrs = 32;
    rwc.merge_limit = 32;
    rwc.lookup_queue = 64;
    rwc.dram_banks = 1;
    rwc.dram_row_bytes = 256;
    rwc.rop_cycles = 0;
    rwc.dram_latency_q16 = uint64_t{10} * uint64_t{65536};
    rwc.dram_service_q16 = uint64_t{10} * uint64_t{65536};
    rwc.dram_row_miss_q16 = uint64_t{20} * uint64_t{65536};
    rwc.dram_row_window = 3;
    L2Cache crw(rwc);
    // First 8 misses on rows 0..7 at cycles 0..7 force ar_tail==6 compaction with zero idle pruning.
    // Open row ends at 7, active window holds [5, 6, 7], tail advances to 252 (drain 253, ready 254).
    Answer last_rw;
    for (uint64_t r = 0; r < 8; ++r) {
      last_rw = crw.access(r, r * uint64_t{256}, false);
      l2_check(last_rw.outcome == Outcome::Miss,
               "dram_row_window=3 warmup access misses cleanly", failures);
    }
    l2_check(last_rw.ready == uint64_t{254},
             "dram_row_window=3 after 8 misses gives ready=254", failures);
    // Row 5 (fresh sector +32 in same row) hits active window (extra=0, tail += 10 -> 262 -> ready 264),
    // moving 5 to back -> active window [6, 7, 5].
    const Answer rw_h5 = crw.access(8, uint64_t{5} * uint64_t{256} + uint64_t{32}, false);
    l2_check(rw_h5.outcome == Outcome::Miss && rw_h5.ready == uint64_t{264},
             "dram_row_window=3 retains row 5 across compaction", failures);
    // Evicted row 4 (fresh sector +32) misses (+20 -> tail += 30 -> 292 -> ready 294),
    // evicting front (6) -> window [7, 5, 4].
    const Answer rw_m4 = crw.access(9, uint64_t{4} * uint64_t{256} + uint64_t{32}, false);
    l2_check(rw_m4.outcome == Outcome::Miss && rw_m4.ready == uint64_t{294},
             "dram_row_window=3 evicted row 4 pays row miss", failures);
    // Newly evicted row 6 (fresh sector +32) misses (+20 -> tail += 30 -> 322 -> ready 324),
    // window [5, 4, 6].
    const Answer rw_m6 = crw.access(10, uint64_t{6} * uint64_t{256} + uint64_t{32}, false);
    l2_check(rw_m6.outcome == Outcome::Miss && rw_m6.ready == uint64_t{324},
             "dram_row_window=3 evicted row 6 pays row miss after move-to-back", failures);
    // Row 5 (fresh sector +64) still resident -> hits (+0 -> tail += 10 -> 332 -> ready 334).
    const Answer rw_k5 = crw.access(11, uint64_t{5} * uint64_t{256} + uint64_t{64}, false);
    l2_check(rw_k5.outcome == Outcome::Miss && rw_k5.ready == uint64_t{334},
             "dram_row_window=3 keeps moved row 5 alive", failures);

    // 11. Unpacked active-row key sentinel never collides with (row=0, bank=0) for row >= 2^48 - 1
    //     or dram_banks > 65536.
    {
      L2Config ucfg = tiny;
      ucfg.ways = 8;
      ucfg.mshrs = 16;
      ucfg.merge_limit = 16;
      ucfg.lookup_queue = 32;
      ucfg.dram_banks = 1;
      ucfg.dram_row_bytes = 128;
      ucfg.rop_cycles = 0;
      ucfg.dram_latency_q16 = uint64_t{10} * uint64_t{65536};
      ucfg.dram_service_q16 = uint64_t{10} * uint64_t{65536};
      ucfg.dram_row_miss_q16 = uint64_t{20} * uint64_t{65536};
      ucfg.dram_row_window = 2;
      L2Cache uc(ucfg);

      // row = 2^48 (!pack_key -> sentinel ~uint64_t{0}): miss -> tail=42, ready=44.
      const uint64_t addr_r2p48 = uint64_t{1} << 55;
      const Answer u0 = uc.access(0, addr_r2p48, false);
      l2_check(u0.outcome == Outcome::Miss && u0.ready == uint64_t{44},
               "row=2^48 initial miss ready=44", failures);
      // (row=0, bank=0, pack_key=true, key=0) MUST NOT match unpacked sentinel! Pays miss (+20 -> tail=72, ready=74).
      const Answer u1 = uc.access(1, uint64_t{0}, false);
      l2_check(u1.outcome == Outcome::Miss && u1.ready == uint64_t{74},
               "row=0 bank=0 interleaved with row=2^48 misses cleanly (no sentinel collision)",
               failures);
      // row = 2^48 (+32B sector) still in active window: hits (+0 -> tail=82, ready=84).
      const Answer u2 = uc.access(2, addr_r2p48 + uint64_t{32}, false);
      l2_check(u2.outcome == Outcome::Miss && u2.ready == uint64_t{84},
               "row=2^48 hits active window via unpacked compare", failures);
      // Exact boundary row = 2^48 - 1 (!pack_key): misses (+20 -> tail=112, ready=114).
      const uint64_t addr_r2p48_m1 = ((uint64_t{1} << 48) - uint64_t{1}) << 7;
      const Answer u3 = uc.access(3, addr_r2p48_m1, false);
      l2_check(u3.outcome == Outcome::Miss && u3.ready == uint64_t{114},
               "row=2^48-1 boundary misses cleanly", failures);

      // dram_banks = 65537 (> 65536 -> !pack_key) preserves exact row-hit/miss tracking.
      ucfg.dram_banks = uint64_t{65537};
      L2Cache ubig(ucfg);
      l2_check(ubig.access(0, uint64_t{0}, false).ready == uint64_t{44},
               "dram_banks=65537 row 0 miss ready=44", failures);
      l2_check(ubig.access(1, uint64_t{65537} * uint64_t{128}, false).ready == uint64_t{74},
               "dram_banks=65537 row 1 bank 0 miss ready=74", failures);
      l2_check(ubig.access(2, uint64_t{32}, false).ready == uint64_t{84},
               "dram_banks=65537 row 0 bank 0 hits active window ready=84", failures);
      l2_check(ubig.access(3, uint64_t{2} * uint64_t{65537} * uint64_t{128}, false).ready ==
                   uint64_t{114},
               "dram_banks=65537 row 2 bank 0 misses ready=114", failures);
    }
  }
}

}  // namespace andante::sm120::tests

#endif  // ANDANTE_SM120_RUNTIME_TESTS_L2_TESTS_HPP
