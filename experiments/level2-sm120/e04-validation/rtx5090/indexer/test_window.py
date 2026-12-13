"""Synthetic closed-form checks of the E4 bandwidth calculation."""

import unittest

from window import forecast


class TestWindow(unittest.TestCase):
    board = dict(sms=170, mhz=3000, launch=100, grid_launch=900, credits=256,
                 l2_cycles=300, dram_cycles=902, l2_gbps=6000, dram_gbps=1447.5)
    # At 2895 MHz the external cap is 500 B/clock. Latency rounds up to 871.
    body = 184320 + 34 + 871
    attention = 200000

    def factor(self, active):
        return (74876160 / self.attention + active * 320 * 1088 / self.body) / 500

    def test_synchronous(self):
        r = forecast(self.board, self.attention, [0] * 128, 1)
        self.assertEqual(r["solo_scan"], self.body)
        self.assertEqual(r["consumer_bytes"], 74876160)
        extra = (self.factor(128) - 1) * self.body
        self.assertAlmostEqual(r["all_external"]["attention_finish"], self.attention + extra)
        self.assertAlmostEqual(r["all_external"]["scan_cycles"], self.body + extra)
        self.assertEqual(r["unique_keys"]["scale"], 1.)
        self.assertEqual(r["unique_keys"]["makespan"], self.attention)

    def test_stagger_during_contention(self):
        # The first 120 producers already saturate DRAM. They make less than
        # 1,000 clocks of progress before the last eight join at wall time 1,000.
        r = forecast(self.board, self.attention, [1000] * 8 + [0] * 120, 128)
        self.assertEqual(r["unique_keys"], r["all_external"])
        advance = 1000 / self.factor(120)
        shared = (self.body - advance) * self.factor(128)
        self.assertAlmostEqual(r["all_external"]["scan_finish"], 1000 + shared + advance)
        self.assertEqual(r["solo_scan"], self.body + 1000)

    def test_native_first_and_disjoint(self):
        native = 170000
        offsets = [0] * 128
        r = forecast(self.board, native, offsets, 8, frame=320)
        self.assertEqual(r["key_bytes"], 128 * 576 * 1088)
        self.assertEqual(r["unique_keys"]["key_spill"], 1 / 16)
        pair = r["all_external"]
        self.assertAlmostEqual(pair["overlap"], native * pair["scale"])
        self.assertAlmostEqual(pair["makespan"], pair["overlap"] + self.body - native)
        later = forecast(self.board, native, offsets, 8, frame=320, phase=native)["all_external"]
        self.assertEqual(later["overlap"], 0)
        self.assertEqual(later["serial_over_joint"], 1.)

    def test_invalid(self):
        for n, owners in ((127, 1), (128, 0), (128, 129)):
            with self.assertRaises(ValueError):
                forecast(self.board, self.attention, [0] * n, owners)


if __name__ == "__main__":
    unittest.main()
