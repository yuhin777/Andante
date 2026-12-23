"""Acquisition design, counter decomposition and conditional prediction checks."""
from math import gcd
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyze import predict, ranks, solution
from design import cases
from observe import deltas


class Probe(unittest.TestCase):
    def test_design(self):
        training, test = (cases(part, 1222) for part in ("train", "test"))
        self.assertEqual(set(test), set(cases("test", 1224)))
        self.assertTrue({c.split for c in training}.isdisjoint(c.split for c in test))
        for rows in (training, test):
            self.assertEqual(len({c.name for c in rows}), 40)
            for c in rows:
                records, remainder = divmod(c.main_mib*2048, c.slices)
                self.assertEqual(remainder, 0)
                self.assertEqual(gcd(records, c.stride), 1)
                self.assertLess((records-1)*c.stride, 2**32)
                self.assertLessEqual(c.main_mib, 384)

    def test_joint_minus_serial(self):
        raw = {("A", j): dict(panel="T", wc=1., scale_mib=64, profile_overlap_ns=12, l2=v, dram=v)
               for j, v in enumerate([40, 70, 120, 112, 135, 108], 1)}
        rows = list(deltas(raw))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["dram_history"], 25)
        self.assertEqual(rows[0]["dram_overlap"], -15)
        self.assertEqual(rows[0]["dram_excess"], 10)
        self.assertEqual(rows[1]["dram_history"], -2)
        for r in rows:
            self.assertEqual(r["dram_history"]+r["dram_overlap"], r["dram_excess"])

    def test_solo_tail(self):
        req = 1., 1., 1., 1., 42, 42
        self.assertEqual(solution(100, 80, -80, *req), (100, 80, 180))
        self.assertEqual(solution(100, 80, 100, *req), (100, 80, 180))
        self.assertEqual(solution(100, 80, -50, *req), (130, 110, 180))
        self.assertEqual(solution(100, 80, 50, *req), (150, 130, 180))
        self.assertEqual(solution(100, 80, 0, *req), (180, 160, 180))

    def test_weights(self):
        i, a, elapsed = solution(100., 100., 0., 1., 1., 1., 1., 21, 63)
        self.assertAlmostEqual(i, 200)
        self.assertAlmostEqual(a, 100*4/3)
        self.assertAlmostEqual(elapsed, 200)

    def test_no_joint_leakage(self):
        calls = []

        def runtime(*args, input, **kwargs):
            calls.append(input)
            return SimpleNamespace(stdout="100 100 100\n"*4)

        obs = dict(case="test0-c96-r04", scale_mib=96, split=56, solo_i_ns=100, solo_a_ns=100,
                   lag_ns=0, index=2, main=3, elapsed=300)
        solo = {(obs["case"].replace("96", str(scale)), side): dict(l2=20., dram=10.)
                for scale in (64, 96) for side in (1, 2)}
        with patch("analyze.subprocess.run", runtime):
            for e in (300, 500):
                obs.update(elapsed=e, main=e/100, actual_overlap_ns=e/4)
                rows = list(predict(Path("predict"), [obs], solo, {"L2_pre": 1., "DRAM_pre": 1.}, "5090"))
                self.assertEqual(len(rows), 6)
                self.assertEqual(rows[0]["a_l2"], .2)
                self.assertEqual(rows[3]["a_l2"], .3)
                self.assertTrue(all(r["pred_elapsed"] == 100 for r in rows))
        self.assertEqual(calls[0], calls[1])

    def test_average_ranks(self):
        self.assertEqual(ranks([7, 2, 7, 5, 7]), [4, 1, 4, 2, 4])


if __name__ == "__main__":
    unittest.main()
