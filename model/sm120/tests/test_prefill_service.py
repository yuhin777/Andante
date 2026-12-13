"""Throughput and request service checks on small synthetic fixtures."""

from dataclasses import replace
import unittest

from model.sm120.prefill import Board, Delivery, compare_throughput, preload


class TestService(unittest.TestCase):
    def test_measured_denominator_and_complete_interval(self):
        args = dict(prepare_us=100, index_us=300, consumer_us=112,
                    native_rows_s=2500000, estimated_us=256)
        result = compare_throughput(**args)
        self.assertEqual(result["estimate_rows_s"], 2000000)
        self.assertEqual(result["andante_rows_s"], 4000000)
        self.assertEqual(result["speedup"], 1.6)
        self.assertAlmostEqual(result["error_pct"], -20)
        self.assertAlmostEqual(result["absolute_error_pct"], 20)
        for key in args:
            for bad in (0, -1, True, float("nan"), float("inf")):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    compare_throughput(**{**args, key: bad})

    def test_preload_credit_reuse(self):
        # First four accepted at 0..3, last two at 11..12. Last handoff at
        # 22, then a FIFO write and the first legal key issue at 24.
        self.assertEqual(preload(6, 10, 4), 24)
        self.assertEqual(preload(6, 10, 12), 17)
        self.assertEqual(preload(1, 10, 1), 12)

    def test_board_and_request_contract(self):
        board = Board(170, 3000, 1, 1, 136, 100, 500, 6000, 1600)
        with self.assertRaises(ValueError):
            replace(board, dram_cycles=10)
        d = Delivery(1, 0.5, 501)
        for invalid in (dict(join_cycles=0), dict(join_cycles=True), dict(scan=2),
                        dict(gather=-1), dict(prepare_bytes=128), dict(prepare_us=float("nan"))):
            with self.subTest(**invalid), self.assertRaises(ValueError):
                replace(d, **invalid)
