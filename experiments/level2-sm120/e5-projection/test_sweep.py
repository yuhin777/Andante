"""Regression tests for the nominal batch-size sweep."""

from copy import deepcopy
import unittest

from sweep import OFFSETS, compare, native_time, reduce_offsets


class BatchSweep(unittest.TestCase):
    def test_anchors_and_sources(self):
        for target in (4, 8):
            for b in range(1, 17):
                value, kind = native_time(b, target, 10.0, 8.0 * target + 2.0)
                self.assertEqual(value, 8 * b + 2)
                self.assertEqual(kind, "measured" if b in (1, target)
                                 else "extrapolated" if b > target else "interpolated")

    def test_invalid_anchors(self):
        for args in [(0, 4, 1, 3), (17, 8, 1, 9), (3, 2, 1, 3), (1, 4, 4, 2),
                     (1, 4, -1, 3), (2, 8, 4, float("inf"))]:
            with self.assertRaises(ValueError):
                native_time(*args)

    def test_pair_before_reducing_and_keep_loss(self):
        rows = []
        for offset, (one, elapsed) in zip(OFFSETS, ((1, 4), (2, 10), (4, 5)), strict=True):
            key = "csa", 131072, offset
            base = dict(native_us=one, serial_us=1, native_sha256="n",
                        calibration_sha256="c", trace_sha256="t")
            ref = {(*key, 1): base, (*key, 4): dict(base, native_us=4 * one)}
            rows.append(compare((*key, 2), dict(serial_us=2, async_us=elapsed), ref))
        summary = reduce_offsets(rows)
        self.assertEqual(summary["native_over_async"], 0.5)
        self.assertNotEqual(summary["native_over_async"],
                            summary["native_median_us"] / summary["async_median_us"])
        for name in ("offset", "profile", "batch", "native_source", "scenario"):
            wrong = deepcopy(rows)
            wrong[-1][name] = 0
            with self.assertRaises(ValueError):
                reduce_offsets(wrong)

    def test_measurement_matches_original_ratio(self):
        key = "glm", 131072, OFFSETS[0]
        one = dict(native_us=1, serial_us=1, async_us=1, native_over_async=1,
                   native_sha256="n", calibration_sha256="c", trace_sha256="t")
        ref = {(*key, 1): one, (*key, 4): dict(one, native_us=5, async_us=3, native_over_async=5/3)}
        for b, elapsed in ((1, 1), (4, 3)):
            row = compare((*key, b), dict(serial_us=b, async_us=elapsed), ref)
            self.assertEqual(row["native_source"], "measured")
            with self.assertRaises(ValueError):
                compare((*key, b), dict(serial_us=b, async_us=elapsed+1), ref)


if __name__ == "__main__":
    unittest.main()
