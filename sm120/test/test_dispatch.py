"""Finite batch preparation, issue, join and final output boundaries."""
import json
import random
import subprocess
import unittest

from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, simulate
from sm120.model.frontend.prefill import CIM_PROFILES


class TestBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def schedule(self, batch=3, *, sms=2, prep=5, prep_bytes=0, overlap=1,
                 warm=0, epochs=1, tiles=("2 1 0 0",), version=6):
        n = len(tiles)
        header = (version, sms, batch, n, 4, 1, overlap, warm, epochs, 1, 10, 10,
                  1, 1, n, prep, prep_bytes, sms, 1)
        data = "\n".join([" ".join(map(str, header)), *tiles]) + "\n"
        run = subprocess.run([self.engine, "prefill"], input=data, text=True,
                             check=True, capture_output=True, timeout=5)
        return json.loads(run.stdout)

    def test_all_inputs_before_first_scan(self):
        # Three preparations finish at cycle 15. The first two tiles fit at
        # once. A writer retires one cycle after scan, the join one cycle later.
        r = self.schedule()
        t = r["timeline"]
        self.assertEqual(t[0], dict(prepare=0, prepared=5, scan=15, visible=18,
                                    joined=19, consume=19, complete=21))
        self.assertEqual([x["prepared"] for x in t], [5, 10, 15])
        self.assertEqual([x["scan"] for x in t], [15, 15, 18])
        self.assertEqual([x["complete"] for x in t], [21, 23, 25])
        self.assertEqual((r["cycles"], r["concurrent_cycles"]), (25, 1))
        # Pressure on preparation stretches the barrier before any scan.
        r = self.schedule(prep_bytes=100)
        self.assertEqual((r["prep_pressure"], r["timeline"][0]["scan"]), (15, 30))
        self.assertEqual(r["cycles"], 40)
        self.assertLess(self.schedule(version=4)["first_ready"], t[0]["joined"])

    def test_serial_and_one_request(self):
        r = self.schedule(overlap=0)
        self.assertEqual([t["scan"] for t in r["timeline"]], [15, 21, 27])
        self.assertEqual((r["cycles"], r["concurrent_cycles"]), (33, 0))
        self.assertEqual(self.schedule(1), self.schedule(1, overlap=0))
        self.assertEqual(self.schedule(prep=0)["cycles"], 10)
        for params in (dict(version=5), dict(warm=1), dict(epochs=2)):
            with self.assertRaises(subprocess.CalledProcessError):
                self.schedule(**params)

    def test_finite_stress(self):
        rng = random.Random(1629)
        for _ in range(36):
            b, sms, n = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 6)
            tiles = [f"{rng.randint(1,50)} {rng.randint(1,25)} {rng.randrange(512)} 20"
                     for _ in range(n)]
            params = dict(batch=b, sms=sms, prep=rng.randint(0, 9), tiles=tiles)
            for overlap in (0, 1):
                r = self.schedule(overlap=overlap, **params)
                self.assertEqual((r["completed_rows"], r["joins"]), (b*n*4, b))
                self.assertEqual((r["admissions"], r["reused"]), (b*n, 0))
                t = r["timeline"]
                self.assertEqual(max(x["complete"] for x in t), r["cycles"])
                self.assertEqual(max(x["prepared"] for x in t), min(x["scan"] for x in t))
                intervals = sorted((x["consume"], x["complete"]) for x in t)
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])))
                if not overlap:
                    self.assertEqual(r["concurrent_cycles"], 0)
                    self.assertTrue(all(a["complete"] <= b["scan"] for a,b in zip(t,t[1:])))

    def test_python_batch_barrier(self):
        board = Board(170, 2730, 1, 1, 136, 100, 852, 6000, 1600)
        args = (self.engine, board, CIM_PROFILES["glm"], [(10, 2, 0, 0)] * 128, 1)
        config = dict(batch=2, overlap=True, epochs=1, delivery=Delivery(1, 1, 853, 1),
                      batch_barrier=True)
        r = simulate(*args, warm=0, **config)
        self.assertEqual(r["timeline"][0]["joined"], 2*2730+12+853)
        with self.assertRaises(ValueError):
            simulate(*args, warm=1, **config)
