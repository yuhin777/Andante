import unittest

from overlap_limit import bound


class OverlapLimit(unittest.TestCase):
    def test_fill_and_drain(self):
        for i, a in [(2, 4), (4, 2), (3, 3)]:
            record = dict(queries=16, C_us_per_query=9,
                          marked_us_per_query=dict(index=i, attention=a))
            for width in [1, 2, 4, 8, 16]:
                case = bound(record, width)
                self.assertAlmostEqual(case["R"], 1 - width / 16)
                self.assertAlmostEqual(case["projected_C_us_per_query"],
                                       9 - min(i, a) * (1 - width / 16))
            self.assertAlmostEqual(bound(record)["R"], 1)

    def test_tail(self):
        record = dict(queries=5, C_us_per_query=8,
                      marked_us_per_query=dict(index=4, attention=2))
        # Producer finishes at 8, 16 and 20. Consumer finishes at 12, 20 and 22.
        self.assertAlmostEqual(bound(record, 2)["projected_ms"], .032)
        with self.assertRaises(ValueError):
            bound(record, 0)


class PromptSensitivity(unittest.TestCase):
    def test_sum_per_chunk_before_dividing(self):
        from prompt_sensitivity import ANCHORS, project
        points = {k: (k / 32, 1., 2.) for k in ANCHORS}
        case = project(points, 64, flat_prefix=True)
        self.assertAlmostEqual(case["serial_ms"], (64 * 4 + 16.5) * 1.024)
        self.assertAlmostEqual(case["serial_ms"] - case["ideal_ms"], 64 * 1.024)
        self.assertAlmostEqual(project(points, 1)["speedup"], (3 + 1/32) / 3)
        with self.assertRaises(ValueError):
            project(points, 257)
