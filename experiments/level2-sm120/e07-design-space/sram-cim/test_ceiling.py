"""Synthetic clock and service checks for the E7 driver."""

import unittest

from ceiling import CASES, LENGTHS, point, post_run_sm_mhz, validate
from model.sm120.frontend.prefill import CIM_PROFILES
from model.sm120.prefill import Board


class TestClock(unittest.TestCase):
    base = Board(170, 3000, 100, 900, 256, 301, 902, 6000, 1600)

    def setUp(self):
        self.records = [
            dict(name=name, length=n, offset=offset, batch=8, sm_mhz=mhz,
                 native_rows_s=1, high=1, prepare=1, convert=1, attention=1)
            for name in CIM_PROFILES for n in LENGTHS
            for offset, mhz in ((200000, 2900), (300000, 1800), (400000, 2500))
        ]

    def test_shared_median_and_fixed_controls(self):
        nominal = validate(self.records)
        self.assertEqual(nominal, 2500)
        fixed = dict(relaxed=1500, half_rate=1000, fast_clock=2407, pressure=1500)
        for label in CASES:
            board = point(self.base, nominal, label)
            self.assertEqual(board.mhz, fixed.get(label, nominal))
            rates = (5400, 1440) if label == "pressure" else (6000, 1600)
            self.assertEqual((board.l2_gbps, board.dram_gbps), rates)
        # Round launch and link delays up to whole cycles at the new clock.
        board = point(self.base, nominal, "nominal")
        self.assertEqual((board.launch, board.l2_cycles, board.dram_cycles), (84, 251, 752))
        self.assertEqual(board.credits, 136)

    def test_reject_retired_scenarios(self):
        for label in ("previous", "group_only"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                point(self.base, 2500, label)

    def test_post_run_device_and_clock(self):
        case = dict(before={"clocks.sm": "2900"},
                    after={"uuid": "GPU-ABCD", "clocks.sm": "2500", "clocks.mem": "9000"})
        self.assertEqual(post_run_sm_mhz(case, "abcd"), 2500)
        with self.assertRaisesRegex(ValueError, "device"):
            post_run_sm_mhz(case, "GPU-1234")
        case["after"]["clocks.sm"] = "N/A"
        with self.assertRaisesRegex(ValueError, "SM clock"):
            post_run_sm_mhz(case, "abcd")

    def test_missing_or_invalid_service_clock(self):
        self.records[0].pop("sm_mhz")
        with self.assertRaisesRegex(ValueError, "--collect"):
            validate(self.records)
        for bad in (0, -1, True, "N/A", float("nan")):
            self.records[0]["sm_mhz"] = bad
            with self.assertRaisesRegex(ValueError, "sm_mhz"):
                validate(self.records)


if __name__ == "__main__":
    unittest.main()
