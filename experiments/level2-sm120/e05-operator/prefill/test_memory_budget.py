import unittest

from memory_budget import budgets
from recheck import screened
from types import SimpleNamespace
from model.sm120.frontend.prefill import PROFILES
from model.sm120.prefill import Delivery, service_waves


class EnvelopeTests(unittest.TestCase):
    def test_stock_consumer_counts_once(self):
        def arm(r, w):
            return dict(dram_read_B=r, dram_write_B=w)
        counters = dict(status="collected", traffic=dict(
            consumer=arm(700, 50), joint_banded=arm(1550, 100)))
        row = dict(scan_bytes=1100, nonkey_bytes=100, total_us=1.5)
        x = screened(row, counters, SimpleNamespace(dram_gbps=1.0))
        self.assertAlmostEqual(x["conditional_key_share_at_stock_solo"], .65)
        self.assertEqual(x["stock_joint_external_B"], 1650)
        self.assertEqual(screened(row, {"status": "unsupported"}, None),
                         {"counter_status": "unsupported"})

    def test_limits_are_not_clipped_or_measured(self):
        x = budgets(5000, 3000, 1, 4, 1)
        self.assertEqual(x["solo_ceiling_bytes"], 1000)
        self.assertEqual(x["gather_budget_at_full_scan_bytes"], -1000)
        self.assertEqual(x["max_scan_share_at_solo_ceiling"], .6)
        x = budgets(1000, 32, 1, 4, 1)
        self.assertEqual(x["solo_ceiling_bytes"], 32)
        self.assertGreater(x["max_scan_share_at_solo_ceiling"], 1)

    def test_waves_and_invalid_inputs(self):
        self.assertEqual(service_waves(PROFILES["ernie"], 170, True), 25)
        self.assertEqual(service_waves(PROFILES["mistral"], 170, True), 7)
        self.assertEqual(service_waves(PROFILES["kimi"], 170, False), 1024 / 170)
        for args in ((-1, 0), (1, 2), (0, 1, 56), (1, float("nan"))):
            with self.assertRaises(ValueError):
                Delivery(*args)
