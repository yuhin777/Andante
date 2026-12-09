"""Unit tests for physical sector amplification, L2 working-set decay, and cache trackers."""

from math import exp
import unittest

from .cache_sim import (
    AccessPattern,
    AddressSetCache,
    L2WorkingSetState,
    SectorFootprintTracker,
    analyze_access_pattern,
)


class TestAccessPattern(unittest.TestCase):
    def test_aligned_vs_subsector_gather_and_unaligned_stride(self):
        # Aligned 128 B block: 4 sectors exact -> 1.0x amplification.
        aligned = analyze_access_pattern(
            entry_bytes=128,
            tokens_per_block=1,
            alignment_bytes=128,
            sector_bytes=32,
            line_bytes=128,
            num_selected_blocks=512,
        )
        self.assertEqual(aligned.useful_bytes, 512 * 128)
        self.assertEqual(aligned.issued_sectors, 512 * 4)
        self.assertEqual(aligned.issued_sector_bytes, 512 * 128)
        self.assertAlmostEqual(aligned.sector_amplification, 1.0)

        # Sub-sector 1-token gather: 16 B entry in 32 B sector -> 2.0x amplification.
        sub = analyze_access_pattern(
            entry_bytes=16,
            tokens_per_block=1,
            alignment_bytes=16,
            sector_bytes=32,
            line_bytes=128,
            num_selected_blocks=512,
        )
        self.assertEqual(sub.useful_bytes, 512 * 16)
        self.assertEqual(sub.issued_sectors, 512)
        self.assertEqual(sub.issued_sector_bytes, 512 * 32)
        self.assertAlmostEqual(sub.sector_amplification, 2.0)

        # Unaligned stride: 20 B entries at 16 B alignment -> half touch 1 sector, half touch 2 -> 1.5 sectors avg.
        unaligned = analyze_access_pattern(
            entry_bytes=20,
            tokens_per_block=1,
            alignment_bytes=16,
            sector_bytes=32,
            line_bytes=128,
            num_selected_blocks=100,
        )
        self.assertEqual(unaligned.useful_bytes, 2000)
        self.assertEqual(unaligned.issued_sectors, 150)
        self.assertAlmostEqual(unaligned.sector_amplification, 4800 / 2000)

    def test_block_granularities_and_partial_tail(self):
        # QSA-like 4-token blocks with 16 B/token + 1 visible tail token.
        no_tail = analyze_access_pattern(
            AccessPattern(
                entry_bytes=16,
                tokens_per_block=4,
                alignment_bytes=64,
                sector_bytes=32,
                line_bytes=128,
                num_selected_blocks=512,
                tail_tokens=0,
            )
        )
        with_tail = analyze_access_pattern(
            AccessPattern(
                entry_bytes=16,
                tokens_per_block=4,
                alignment_bytes=64,
                sector_bytes=32,
                line_bytes=128,
                num_selected_blocks=512,
                tail_tokens=1,
            )
        )
        self.assertEqual(no_tail.issued_sectors, 512 * 2)
        self.assertAlmostEqual(no_tail.sector_amplification, 1.0)
        # 1 tail token = 16 B useful, 1 sector = 32 B issued -> amplification > 1.0.
        self.assertEqual(with_tail.useful_bytes, 512 * 64 + 16)
        self.assertEqual(with_tail.issued_sectors, 512 * 2 + 1)
        self.assertGreater(with_tail.sector_amplification, 1.0)

        # MSA-like 128-token blocks (16 blocks of 128 tokens * 256 B/token = 512 KiB).
        msa = analyze_access_pattern(
            entry_bytes=256,
            tokens_per_block=128,
            alignment_bytes=128,
            num_selected_blocks=16,
        )
        self.assertEqual(msa.useful_bytes, 16 * 128 * 256)
        self.assertAlmostEqual(msa.sector_amplification, 1.0)
        self.assertAlmostEqual(msa.line_amplification, 1.0)

    def test_cross_query_coupon_collector_reuse(self):
        # Pool of 1024 blocks, 128 selected per query, 8 sharing queries.
        n_pool = 1024
        k = 128
        m = 8
        expected_unique = n_pool * (1.0 - (1.0 - k / n_pool) ** m)

        fits = analyze_access_pattern(
            entry_bytes=512,
            tokens_per_block=1,
            alignment_bytes=128,
            num_selected_blocks=k,
            total_pool_entries=n_pool,
            sharing_queries=m,
            l2_capacity_bytes=16 * 1024 * 1024,
        )
        self.assertAlmostEqual(fits.unique_blocks, expected_unique)
        self.assertAlmostEqual(fits.dram_read_bytes, expected_unique * 512.0)
        self.assertAlmostEqual(fits.l2_hit_bytes, m * k * 512.0 - fits.dram_read_bytes)
        self.assertGreater(fits.reuse_factor, 1.0)

        # Tiny L2 forces evictions and higher DRAM traffic.
        tiny_l2 = analyze_access_pattern(
            entry_bytes=512,
            tokens_per_block=1,
            alignment_bytes=128,
            num_selected_blocks=k,
            total_pool_entries=n_pool,
            sharing_queries=m,
            l2_capacity_bytes=65536,
        )
        self.assertGreater(tiny_l2.dram_read_bytes, fits.dram_read_bytes)
        self.assertAlmostEqual(
            tiny_l2.dram_read_bytes + tiny_l2.l2_hit_bytes,
            float(tiny_l2.issued_sector_bytes),
        )


class TestL2WorkingSetState(unittest.TestCase):
    def test_buffer_decay_and_onchip_sram_pinning(self):
        l2_cap = 1000
        state = L2WorkingSetState(l2_capacity_bytes=l2_cap, associativity_efficiency=1.0)

        state.write_buffer("scores", 200)
        l2_hit, dram_read, sram_hit = state.read_buffer("scores", 200)
        self.assertAlmostEqual(l2_hit, 200.0)
        self.assertAlmostEqual(dram_read, 0.0)
        self.assertAlmostEqual(sram_hit, 0.0)

        # Advance 500 bytes of intervening traffic -> retention = exp(-500 / 1000).
        state.advance_traffic(500)
        l2_hit2, dram_read2, sram_hit2 = state.read_buffer("scores", 200)
        expected_ret = exp(-500.0 / 1000.0)
        self.assertAlmostEqual(l2_hit2, 200.0 * expected_ret)
        self.assertAlmostEqual(dram_read2, 200.0 * (1.0 - expected_ret))
        self.assertAlmostEqual(sram_hit2, 0.0)

        # Pinned buffer in on-chip SRAM avoids L2/DRAM traffic even after huge traffic.
        state.write_buffer("pinned_idx", 512, pin_onchip_sram=True)
        state.advance_traffic(100_000)
        l2_h, dram_r, onchip_h = state.read_buffer("pinned_idx", 512, onchip_sram_bytes=1024)
        self.assertAlmostEqual(onchip_h, 512.0)
        self.assertAlmostEqual(l2_h, 0.0)
        self.assertAlmostEqual(dram_r, 0.0)

        # Partial spill when pinned buffer exceeds on-chip SRAM capacity.
        state.write_buffer("big_idx", 1000, pin_onchip_sram=True)
        l2_h2, dram_r2, onchip_h2 = state.read_buffer("big_idx", 1000, onchip_sram_bytes=400)
        self.assertAlmostEqual(onchip_h2, 400.0)
        self.assertAlmostEqual(l2_h2 + dram_r2, 600.0)


class TestDiscreteCacheTrackers(unittest.TestCase):
    def test_sector_footprint_tracker_dedup(self):
        tracker = SectorFootprintTracker(sector_bytes=32)
        # Two overlapping 16-byte accesses in sector 0 and one in sector 2.
        tracker.access_range(0, 16)
        tracker.access_range(16, 16)
        tracker.access_range(64, 16)
        self.assertEqual(tracker.total_requested_sectors, 3)
        self.assertEqual(tracker.unique_sectors, 2)
        self.assertEqual(tracker.deduplicated_sectors, 1)
        self.assertEqual(tracker.useful_bytes, 48)
        self.assertEqual(tracker.issued_sector_bytes, 96)
        self.assertAlmostEqual(tracker.sector_amplification, 2.0)

    def test_address_set_cache_sector_mask_and_eviction(self):
        # 1 set, 2 ways, 128 B lines (4 sectors of 32 B per line).
        cache = AddressSetCache(num_sets=1, ways=2, line_bytes=128, sector_bytes=32)
        # Touch sector 0 of line 0 -> miss + line alloc.
        self.assertEqual(cache.access(0, 32), (0, 1))
        # Touch sector 0 again -> hit.
        self.assertEqual(cache.access(0, 32), (1, 0))
        # Touch sector 1 of line 0 -> tag hits, sector bitmask misses.
        self.assertEqual(cache.access(32, 32), (0, 1))
        self.assertEqual(cache.access(32, 32), (1, 0))

        # Fill line 1 and line 2 -> evicts LRU line 0.
        self.assertEqual(cache.access(128, 32), (0, 1))
        self.assertEqual(cache.access(256, 32), (0, 1))
        self.assertEqual(cache.evictions, 1)
        # Re-accessing line 0 misses again.
        self.assertEqual(cache.access(0, 32), (0, 1))


if __name__ == "__main__":
    unittest.main()
