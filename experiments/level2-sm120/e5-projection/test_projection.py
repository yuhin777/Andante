"""Check the paired experiment without requiring the private archive."""

import unittest

import run


class Projection(unittest.TestCase):
    def setUp(self):
        self.native = dict.fromkeys(run.KEYS, 30.)
        self.rows = [dict(profile=p, length=n, offset=o, model=run.MODEL, schedule=s,
                          native_us=30., predicted_us=t)
                     for p, n, o in run.KEYS for s, t in (("async", 5.), ("serial", 10.))]

    def test_pair_before_reducing(self):
        self.rows[0]["predicted_us"] = 60.
        results = run.pair(reversed(self.rows), self.native)
        self.assertEqual(results[0]["native_over_async"], .5)
        summary = run.summarize(results)
        self.assertEqual(len(summary), 28)
        self.assertEqual([summary[0][k] for k in run.RATIOS], [3., 2., 6.])

    def test_reject_incomplete_or_mixed_sources(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                run.pair(rows, self.native)
        for field, value in (("schedule", "other"), ("offset", 0), ("model", "other"),
                             ("native_us", 31), ("predicted_us", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                run.pair([{**self.rows[0], field: value}, *self.rows[1:]], self.native)


if __name__ == "__main__":
    unittest.main()
