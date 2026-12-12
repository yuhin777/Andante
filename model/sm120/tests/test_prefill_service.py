"""Conditional service and profile boundaries on small synthetic fixtures."""

from dataclasses import replace
import unittest

from model.sm120.frontend.prefill import PROFILES
from model.sm120.prefill import Board, Demand, Scenario, frame_ends, interpolate, preload, tiles


class TestService(unittest.TestCase):
    def test_endpoints_only(self):
        values = {"131072": dict(index_us=0.5, rest_us=2),
                  "524288": dict(index_us=5, rest_us=2)}
        self.assertEqual(interpolate(values, 262144), dict(index_us=2, rest_us=2, total_us=4))
        for bad in (dict(values, extra={}), {}, {**values, "262144": {}}):
            with self.assertRaises(ValueError):
                interpolate(bad, 262144)
        for n in (1, 1048576):
            with self.assertRaises(ValueError):
                interpolate(values, n)

    def test_preload_credit_reuse(self):
        # First four accepted at 0..3, last two at 11..12. Last handoff at
        # 22, then a FIFO write and the first legal key issue at 24.
        self.assertEqual(preload(6, 10, 4), 24)
        self.assertEqual(preload(6, 10, 12), 17)
        self.assertEqual(preload(1, 10, 1), 12)

    def test_one_frame_and_missed_deadlines(self):
        profile = PROFILES["kimi"]
        ends = frame_ends(profile, 3, 40, 34)
        self.assertEqual(ends, (0, 235, 363, 491))
        slow = frame_ends(profile, 3, 40, 2)
        self.assertGreater(slow[-1] - slow[1], 256)
        self.assertEqual((slow[-1] - slow[1]) % 128, 0)

    def test_tile_service_and_footprint(self):
        board = Board(8, 1000, 10, 10, 100, 40, 80, 900, 300)
        with self.assertRaises(ValueError):
            replace(board, dram_cycles=10)
        p = PROFILES["csa"]
        demand = [Demand(4000, 5120)] * 128
        ends = tuple(i * 512 for i in range(2049))
        records, counts = tiles(p, 131072, demand, board, Scenario("reuse"), ends)
        cold, full = tiles(p, 131072, demand, board, Scenario("stream", cold=True), ends)
        self.assertEqual(counts["bubbles"], 0)
        self.assertEqual(counts["groups"], sum((n // 4 + 15) // 16
                                                for n in range(130056, 131073, 8)))
        self.assertEqual(full["scan_offer_bytes"], counts["scan_offer_bytes"])
        self.assertEqual(cold[-1][3] - records[-1][3], (2 * 5120 - 4000) * 584)
        with self.assertRaises(ValueError):
            tiles(p, 131072, demand[:-1], board, Scenario("reuse"), ends)
