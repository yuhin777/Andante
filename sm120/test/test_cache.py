"""Ideal overlap and incremental Main reads in the finite grid event engine."""

import json
import subprocess
import unittest

from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Grid


class CacheSensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def case(self, *, batch=2, overlap=1, sms=1, l2=100, dram=100, main=400, miss=.4,
             service=40, scan=64, launch=2, extra=0, persist=0, private=0, version=9, priority=0):
        # One tile per request. Four cycles of Q, ten of K and three of publication.
        header = (version, sms, batch, 1, 4, 1, overlap, 0, 1, service, l2, dram, 1, miss,
                  1, 0, 0, sms, 2, 4, 1, priority, launch, 4, 32, 1)
        if version == 9:
            header += (private, extra, persist)
        tiles = [(launch + 14, 3, scan, main)]
        data = "".join(" ".join(map(str, row))+"\n" for row in [header, *tiles])
        r = json.loads(subprocess.run([self.engine, "prefill"], input=data, check=True,
                                      capture_output=True, text=True, timeout=5).stdout)
        self.assertAlmostEqual(r["main_l2"], main * batch)
        self.assertAlmostEqual(r["main_dram"], main * batch * miss + r.get("extra_dram", 0))
        self.assertAlmostEqual(r["consumer_pressure"], r["main_alone"] + r["main_joint"])
        self.assertAlmostEqual(r["scan_pressure"], r["scan_alone"] + r["scan_joint"])
        if private or extra:
            exposed = r["concurrent_main_l2"] + r["residual_main_l2"]
            self.assertAlmostEqual(r["extra_dram"], exposed * extra / main)
        for link, rate in (("l2", l2), ("dram", dram)):
            self.assertAlmostEqual(r["scan_" + link], scan * batch)
            self.assertLessEqual(r["peak_" + link], 1 + 1e-10)
            s, a = r["scan_" + link] + r["stores"], r["main_" + link]
            self.assertLessEqual(max(s, a) if private else s + a, rate * r["cycles"] + 1e-7)
        return r

    def test_zero_loss_retains_v8(self):
        self.assertEqual(self.case(version=8, batch=5, dram=10), self.case(batch=5, dram=10))

    def test_only_overlapped_work_and_no_leak_to_next_main(self):
        # At t=21 Main starts with Q. Overlap ends at t=35, despite subsequent
        # ID writes. Persistence extends to t=61. The next grid is unaffected.
        for mode, residual, extra in ((0, 0, 70), (1, 260, 200)):
            r = self.case(extra=200, persist=mode)
            self.assertEqual(r["concurrent_main_l2"], 140)
            self.assertEqual(r["residual_main_l2"], residual)
            self.assertEqual(r["extra_dram"], extra)
            self.assertEqual(r["cycles"], 101)
            self.assertEqual(r["main_joint"], 0)

    def test_grant_limited_service_charges_progress_once(self):
        # Main receives 5 B/cycle for 6.4 cycles of Q and 6.8 for 10 of K.
        # It advances 100 B, not 164 B. The remaining 300 B see the original
        # rate unless persistence is selected. Writers then cost 0.4 cycles.
        for mode, extra, wait in ((0, 60, 6.4), (1, 240, 6.8)):
            r = self.case(extra=240, persist=mode, dram=10)
            self.assertAlmostEqual(r["concurrent_main_l2"], 100)
            self.assertAlmostEqual(r["extra_dram"], extra)
            self.assertAlmostEqual(r["main_joint"], wait)
            self.assertAlmostEqual(r["main_alone"], 0)
            self.assertAlmostEqual(r["cycles"], 101 + wait)

    def test_nonoverlap_and_launch_do_not_activate_pollution(self):
        for options in (dict(overlap=0), dict(batch=1), dict(launch=20, service=10)):
            r = self.case(extra=240, persist=1, **options)
            self.assertEqual(r["extra_dram"], 0)
            self.assertEqual(r["cycles"], self.case(version=8, **options)["cycles"])

    def test_ideal_retains_solo_floors_and_dependencies(self):
        for main in (320, 600):
            r = self.case(private=1, l2=16, dram=16, sms=2, scan=192,
                          service=20, main=main, miss=1, batch=3)
            self.assertEqual([t["visible"] for t in r["timeline"]], [29, 29, 48])
            self.assertAlmostEqual(r["cycles"], 31 + 3 * main / 16)
            self.assertAlmostEqual(r["main_joint"] + r["scan_joint"], 0)
            self.assertAlmostEqual(r["main_alone"], 3 * (main / 16 - 20))

    def test_blocked_scanner_cannot_trigger_a_read_loss(self):
        # At main priority, Main alone saturates L2. A queued scanner
        # cannot displace a line without receiving any service.
        for priority in (1, 2):
            with self.assertRaises(ValueError):
                Grid(2, 1, query_bytes=32, priority=priority, extra_main_reads=200)
            with self.assertRaises(subprocess.CalledProcessError):
                self.case(priority=priority, l2=10, dram=6, extra=200)

    def test_invalid_controls(self):
        for kwargs in (dict(extra_main_reads=-1), dict(extra_main_reads=float("nan")),
                       dict(private_ports=True, extra_main_reads=10), dict(persist=1)):
            with self.assertRaises(ValueError):
                Grid(4, 1, query_bytes=32, **kwargs)
        for kwargs in (dict(extra=-1), dict(extra=401), dict(extra=10, private=1), dict(persist=2)):
            with self.assertRaises(subprocess.CalledProcessError):
                self.case(**kwargs)


if __name__ == "__main__":
    unittest.main()
