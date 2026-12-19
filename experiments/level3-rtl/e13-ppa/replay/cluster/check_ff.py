"""Exhaustive edge, phase and evidence checks for the settled DFF power model."""

import gzip
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare import check_ff
from ff_power import DFF, MODEL, Liberty, activity, interpolate, joint, load, reprice, sha, technology


def observe(history):
    # Two leading D values specify the incoming D and QN transitions independently.
    d = history[1:]
    q = [1 - x for x in history[:-1]]

    def counts(bits):
        return sum(a != b for a, b in zip(bits, bits[1:])), sum(bits[1:])

    states = [2*x + y for x, y in zip(d[1:], q[1:])]
    return (*counts(d), *counts(q)), tuple(states.count(i) for i in range(4))


class TestEdges(unittest.TestCase):
    def test_all_walks_and_impossible_counters(self):
        for n in range(1, 9):
            observed = {}
            for bits in product(range(2), repeat=n+2):
                k, hist = observe(bits)
                self.assertEqual(observed.setdefault(k, hist), hist)
            for k in product(range(n+1), repeat=4):
                if k in observed:
                    self.assertEqual(joint(n, *k), observed[k])
                else:
                    with self.assertRaises(ValueError):
                        joint(n, *k)

    def test_capture_and_delivery_on_different_edges(self):
        self.assertEqual(joint(1, 1, 1, 0, 1), (0, 0, 0, 1))
        self.assertEqual(joint(1, 0, 1, 1, 0), (0, 0, 1, 0))
        with self.assertRaises(ValueError):
            joint(2, 1, 2, 0, 1)

    def test_load_grid(self):
        for x, y in ((0, -2), (1, -1), (2, 0), (4, 3), (6, 7)):
            self.assertEqual(interpolate((1, 3, 5), (-1, 1, 5), x), y)

    def test_activity_binding(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "counts"
            path.write_text("0 0\n0 1\n")
            with self.assertRaisesRegex(ValueError, "activity mismatch"):
                activity(path, "wrong", 2, 1)
            with self.assertRaisesRegex(ValueError, "activity mismatch"):
                activity(path, sha(path), 3, 1)

    def test_signed_arcs_and_phase_bounds(self):
        class Model:
            rise, fall = (0, 2, 2, 0), (4, 1, 1, 2)
            cycle = (4, 3, 3, 2)

            def rates(self, sr, sf, cap):
                return 1, -1, 3, 0, 8, 6

        # Here the cheaper phase depends on the transition direction.
        r = Liberty.evaluate(Model(), 2, 2, 1, 2, 1, 20, 20, 1)
        self.assertEqual((r.d_fJ, r.qn_fJ, r.rise_fJ, r.fall_fJ), (0, 14, 0, 6))
        self.assertEqual((r.d_late_fJ, r.fall_late_fJ), (3, 2))
        self.assertEqual((r.low_fJ, r.high_fJ), (18, 21))
        down = Liberty.evaluate(Model(), 1, 1, 0, 0, 0, 20, 20, 1)
        self.assertEqual((down.d_fJ, down.qn_fJ, down.marginal_qn_fJ), (-1, 8, 0))

    def test_reject_unbalanced_control_before_repricing(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            raw = tmp / "raw.json"
            technology.save(tmp / "timing.json", {})
            technology.save(raw, dict(totals=dict(internal_uJ=3), scopes=[
                dict(kind="ff", internal_uJ=2), dict(kind="logic", internal_uJ=11)]))
            with self.assertRaisesRegex(ValueError, "raw internal energy"):
                reprice(raw, tmp / "unused", tmp, None, "pair", tmp / "out")
            self.assertFalse((tmp / "out").exists())

    def test_swapped_d_charges_preserve_cluster_total(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            caps, audit = tmp / "caps.txt", tmp / "ff.json"
            caps.write_text(f"{DFF} CLK 2 D 1\n")
            meta = dict(graph="graph", steps=1, tc_sha256="counts")
            scopes, rows = [], []
            for name, k in (("held", 0), ("update", 1)):
                scopes.append(dict(scope=name, cells=1, internal_uJ=2e-9,
                                   N00=0, N01=1-k, N10=0, N11=k, D_tc=k, D_high=k, QN_high=1,
                                   rise_fJ=1-k, fall_fJ=1, d_fJ=0, qn_fJ=k))
                rows.append(dict(scope=name, kind="ff", cells=1, internal_uJ=2e-9,
                                 input_switch_uJ=k*0.245e-9))
            technology.save(audit, dict(**meta, model=MODEL, window="pair",
                                        scopes=scopes, timing_sha256="timing"))
            price = dict(**meta, ff_model=MODEL, ff_sha256=sha(audit), scopes=rows)
            self.assertEqual(check_ff(price, audit, "pair", caps), "timing")
            a, b = rows
            key = "input_switch_uJ"
            a[key], b[key] = b[key], a[key]
            with self.assertRaisesRegex(ValueError, "D pin charge mismatch"):
                check_ff(price, audit, "pair", caps)

    @unittest.skipUnless(os.environ.get("SEQ_LIB"), "supply the pinned SEQ_LIB for end-to-end pricing")
    def test_pinned_cell(self):
        lib = Liberty(Path(os.environ["SEQ_LIB"]))
        # Identical D and QN duties. The marginal clock term must miss the
        # difference between occasional and alternating updates.
        burst = lib.evaluate(64, 2, 32, 2, 32, 20, 20, 1.44)
        alt = lib.evaluate(64, 64, 32, 64, 32, 20, 20, 1.44)
        self.assertEqual(burst.marginal_clk_fJ, alt.marginal_clk_fJ)
        self.assertGreater(burst.rise_fJ, alt.rise_fJ)
        self.assertLess(lib.rates(20, 20, 1.44)[1], 0)
        self.assertAlmostEqual(lib.rise[0], 0)
        self.assertAlmostEqual(lib.rise[3], 0)
        with TemporaryDirectory() as td:
            tmp = Path(td)
            paths = {"flops.tsv.gz": "4 3 0\n", "timing.tsv.gz": "4 20 20 1.44\n"}
            for name, text in paths.items():
                with gzip.open(tmp / name, "wt") as f:
                    f.write(text)
            (tmp / "scopes.tsv").write_text("0 top\n")
            paths["scopes.tsv"] = None
            tc = tmp / "activity.tc"
            tc.write_text("0 0\n0 64\n0 0\n2 32\n2 32\n")
            caps = tmp / "caps.txt"
            caps.write_text(f"{DFF} D {lib.d_cap} CLK 1\n")
            meta = dict(netlist="v", graph="g", sta_sha256="sta", table_sha256={},
                        liberty_sha256=technology.LIBRARIES, period_ps=3333, voltage_v=.7)
            technology.save(tmp / "timing.json", dict(**meta, nets=5, flops=1,
                            files={name: sha(tmp / name) for name in paths}))
            old = (burst.marginal_clk_fJ + burst.marginal_d_fJ + burst.marginal_qn_fJ)*1e-9
            row = dict(scope="top", kind="ff", cells=1, internal_uJ=old,
                       input_switch_uJ=lib.d_cap*.7**2*1e-9, leakage_uJ=1)
            ref = tmp / "legacy.json"
            technology.save(ref, dict(**meta, steps=64, tc_sha256=sha(tc),
                                       scopes=[row], totals=dict(internal_uJ=old), counts={DFF: 1}))
            dest = tmp / "pair"
            reprice(ref, tc, tmp, lib, "pair", dest)
            new = load(dest / "energy.json")
            self.assertEqual(new["scopes"][0]["leakage_uJ"], row["leakage_uJ"])
            self.assertGreater(new["totals"]["internal_uJ"], old)
            check_ff(new, dest / "ff.json", "pair", caps)
            with self.assertRaisesRegex(ValueError, "another window"):
                check_ff(new, dest / "ff.json", "stage", caps)
            with self.assertRaisesRegex(ValueError, "already repriced"):
                reprice(dest / "energy.json", tc, tmp, lib, "pair", tmp / "twice")
            with self.assertRaisesRegex(ValueError, "not parked"):
                reprice(ref, tc, tmp, lib, "idle", tmp / "idle")
            with self.assertRaisesRegex(ValueError, "invalid FF correction"):
                check_ff(load(ref), dest / "ff.json", "pair", caps)
            (tmp / "scopes.tsv").write_text("0 wrong\n")
            with self.assertRaisesRegex(ValueError, "changed FF inventory"):
                reprice(ref, tc, tmp, lib, "pair", tmp / "wrong")


if __name__ == "__main__":
    unittest.main()
