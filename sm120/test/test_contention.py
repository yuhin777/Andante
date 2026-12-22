"""Phase-aware V8 event and resource invariants, independent of archived traces."""
import json
import random
import subprocess
import unittest

from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Grid, preload


class Phased(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def run_case(self, tiles, *, sms=2, batch=1, service=20, l2=16, dram=16, k=1, a=1,
                 order=0, sources=0, launch=2, qtime=4, q=32, overlap=1):
        n = len(tiles)
        header = (8, sms, batch, n, 4, 1, overlap, 0, 1, service, l2, dram, k, a,
                  n, 0, 0, sms, 2, 4, 1, order, launch, qtime, q, sources)
        record = "".join(" ".join(map(str, row))+"\n" for row in [header, *tiles])
        r = json.loads(subprocess.run([self.engine, "prefill"], input=record, check=True,
                                      capture_output=True, text=True, timeout=5).stdout)
        reads = batch * sum(t[2] for t in tiles)
        main = batch * sum(t[3] for t in tiles)
        private = batch * n * q
        for key, expected in dict(scan_l2=reads, scan_dram=private+(reads-private)*k,
                                  main_l2=main, main_dram=main*a, stores=batch*n*4,
                                  admissions=batch*n, joins=batch, reused=0).items():
            self.assertAlmostEqual(r[key], expected, delta=1e-6)
        for port in ("l2", "dram"):
            self.assertLessEqual(r["peak_"+port], 1+1e-9)
        self.assertAlmostEqual(sum(t["complete"]-t["consume"] for t in r["timeline"]),
                               batch*service+r["main_alone"]+r["main_joint"])
        return r

    def test_first_preload_and_no_reuse_before_ack(self):
        # Two simultaneous Q loads need 8 cycles on DRAM. K hits at L2.
        tile = (16, 3, 64, 0)
        r = self.run_case([tile]*2, k=0, dram=8, batch=2)
        self.assertEqual(r["timeline"][0]["visible"], 2+8+10+3)
        self.assertEqual(r["timeline"][1]["scan"], 23)
        self.assertEqual(r["scan_alone"], 8)
        self.assertEqual(r["scan_joint"], 0)

    def test_unequal_sources(self):
        # The first two K streams take 20 cycles together. At t=31 the
        # third Q gets 16/3 B/cycle for 6 cycles, then K gets the same
        # rate for 30, spanning the handoff from the first to second Main.
        # Main gets 32/3 B/cycle, so the first 320 B retire at t=61.
        tiles = [(16, 3, 192, 320)]
        r = self.run_case(tiles, sources=1, batch=3)
        self.assertAlmostEqual(r["scan_joint"], (6-4)+(30-10))
        self.assertAlmostEqual(r["timeline"][0]["complete"], 61)
        self.assertAlmostEqual(r["timeline"][2]["visible"], 70)

    def test_no_phantom_demand_during_launch(self):
        # At t=44 Main starts and has strict priority through 84. Only from
        # 57 is there Q demand. Stale (3.2+6.4)-3.2-6.4 must not stall a launch.
        r = self.run_case([(34, 3, 64, 320), (39, 3, 128, 320)], launch=20, batch=2, order=2)
        self.assertEqual(r["cycles"], 148)
        self.assertEqual(r["scan_joint"], 27)
        self.assertEqual(r["main_alone"], 40)

    def test_full_board_query_burst(self):
        for query in (18432, 36864):
            t = preload(query//32, 852, 136)
            dram = 1669.70698278*1000/2730
            z = self.run_case([(118+t+100, 3, query+32, 0)]*170, sms=170, k=.5,
                              launch=118, qtime=t, q=query, l2=2200, dram=dram)
            self.assertAlmostEqual(z["scan_alone"], 170*query/dram-t)
            self.assertAlmostEqual(z["first_ready"], 118+170*query/dram+100+3+2)

    def test_fuzz(self):
        rng = random.Random(1222)
        for n in range(36):
            tiles = [(rng.randint(7, 31), rng.randint(3, 16), rng.randint(32, 400),
                      rng.randint(0, 400)) for _ in range(rng.randint(2, 10))]
            params = dict(sms=rng.randint(1, 6), k=rng.random(), a=rng.random(),
                          order=n%3, sources=n%2, dram=12.5)
            self.run_case(tiles, batch=6, **params)
            serial = self.run_case(tiles, batch=3, overlap=0, **params)
            solo = self.run_case(tiles, **params)
            self.assertAlmostEqual(serial["cycles"], 3*solo["cycles"])
            self.assertAlmostEqual(serial["scan_joint"]+serial["main_joint"], 0)

    def test_invalid_grid(self):
        for args in (dict(query_bytes=1), dict(query_bytes=-32), dict(per_source=True)):
            with self.assertRaises(ValueError):
                Grid(4, 1, **args)
        for args in (dict(q=0), dict(q=64), dict(launch=0), dict(sources=2), dict(qtime=11)):
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_case([(12, 3, 32, 50)], **args)


if __name__ == "__main__":
    unittest.main()
