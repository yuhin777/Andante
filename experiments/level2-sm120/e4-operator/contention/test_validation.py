"""Cohort, offer, stagger and leakage tests without a GPU or archived data."""
import random
import unittest

from design import manifest
from validate import closed_form, metrics, requests


class Validation(unittest.TestCase):
    def test_group_holdout(self):
        def designs(group, seed):
            return [s.split()[1:] for s in manifest(group, seed) if s.startswith(group)]
        train, test, repeat = designs("train", 1222), designs("test", 1223), designs("repeat", 1224)
        self.assertEqual(len(train), 75)
        self.assertEqual(len(test), 75)
        self.assertEqual(sorted(test), sorted(repeat))
        self.assertNotEqual(test, repeat)
        self.assertTrue({row[0] for row in train}.isdisjoint({row[0] for row in test}))
        self.assertEqual({row[3]+row[6] for row in train}, {"22"})
        self.assertEqual({row[3]+row[6] for row in test}, {"23", "32"})

    def test_solo_requests_only(self):
        case = dict(layout="PC", split=42, i_bytes=800, a_bytes=1500, solo_i_ns=20,
                    solo_a_ns=100, lag_ns=-15)
        a = requests(case, (50, 20), True)
        self.assertEqual(a[0], (20, 100, -15, .8, 1, .3, .75, 42, 128))
        case.update(index=99, main=77, elapsed=555, actual_overlap_ns=45)
        self.assertEqual(requests(case, (50, 20), True), a)
        self.assertEqual(requests(case, (50, 10), False)[1], [.8, 2, .3, 1.5])

    def test_ordered_probe_excludes_joint_counters(self):
        case = dict(layout="P_ID", split=42, num_sources=84, solo_i_ns=20, solo_a_ns=40,
                    i_proxy_l2=800, i_proxy_dram=200, a_proxy_l2=1600, a_proxy_dram=120,
                    lag_ns=10)
        inputs = requests(case, (50, 10), True)
        self.assertEqual(inputs[0], (20, 40, 10, .8, 1, .8, .3, 42, 42))
        case.update(joint_proxy_l2=2700, joint_proxy_dram=999)
        self.assertEqual(requests(case, (50, 10), True), inputs)

    def test_simultaneous_and_delayed(self):
        for lag in (-150, -100, -75, 0, 10, 100, 150):
            delay = max(0, 100-abs(lag))
            di, da, wall = closed_form(100, 100, lag, 1, 1, 1, 1, 0, 0)
            self.assertAlmostEqual(di, 100+delay)
            self.assertAlmostEqual(da, 100+delay)
            self.assertAlmostEqual(wall, 100+max(abs(lag), 100))

    def test_swap(self):
        rng = random.Random(1222)
        for n in range(100):
            ni, na = ((34, 136) if n%2 else (0, 0))
            x, y, a, b = [rng.random() for _ in range(4)]
            i, m, t = closed_form(120, 80, -42, x, y, a, b, ni, na)
            p, q, r = closed_form(80, 120, 42, a, b, x, y, na, ni)
            for first, second in ((i, q), (m, p), (t, r)):
                self.assertAlmostEqual(first, second)

    def test_no_disjoint_dilution(self):
        rows = []
        for j in range(21):
            r = dict(case=str(j), model="base", delay_pct=145 if j == 20 else 50, split=42, layout="HC")
            for k in ("index", "main", "elapsed"):
                r.update({k: 1, "pred_"+k: 1+j/100, k+"_error_pct": -j})
            rows.append(r)
        first = next(r for r in metrics(rows) if r["group"] == "overlap")
        self.assertEqual((first["n"], first["mape"], first["p95"], first["maximum"]), (20, 9.5, 18, 19))


if __name__ == "__main__":
    unittest.main()
