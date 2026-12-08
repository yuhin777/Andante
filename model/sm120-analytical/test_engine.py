import unittest
from dataclasses import replace

from engine import Cache, blocks, fair_rates, run
import hardware
from predict import parse
from schema import Node, Traffic, Unsupported


class Service(unittest.TestCase):
    def setUp(self):
        self.h = hardware.default()
        self.a = Node("a", "index", ctas=170, threads=384, regs=168, smem=97936,
                      traffic=(Traffic("in", 1<<24, 1<<24),), depth=2)

    def test_limits_and_tail(self):
        self.assertEqual(blocks(self.a, self.h), 1)
        with self.assertRaises(Unsupported):
            blocks(replace(self.a, regs=169), self.h)
        result = run([replace(self.a, ctas=171)], self.h)
        self.assertEqual(result["timeline"]["a"]["waves"], 2)
        self.assertEqual(result["stats"]["reads"], 1<<19)

    def test_sector_alignment(self):
        for repeats in (1, 2):
            n = replace(self.a, traffic=(Traffic("u", repeats*32, 32, offset=4),))
            s = run([n], self.h)["stats"]
            self.assertEqual((s["reads"], s["misses"]), (2*repeats, 2))

    def test_eviction(self):
        c = Cache(128)
        self.assertEqual(c.touch("x", 0, 3), 0)
        self.assertEqual(c.touch("x", 2, 4), 1)
        self.assertEqual(c.touch("y", 0, 2), 0)
        self.assertEqual(c.touch("x", 0, 4), 2)
        self.assertEqual(c.used, 4)

    def test_merging_and_contention(self):
        a = replace(self.a, traffic=(Traffic("x", 4096, 512, mergeable=True),))
        self.assertEqual(run([a], self.h)["stats"]["merges"], 112)
        self.assertEqual(run([a], self.h, warm=1)["stats"]["hits"], 128)
        h = dict(self.h, dram_bw=32)
        dma = replace(self.a, name="b", engine="dma", traffic=(Traffic("y", 1<<24, 1<<24),))
        solo = run([self.a], h)["cycles"]
        pair = run([self.a, dma], h)
        self.assertGreater(pair["cycles"], solo)
        self.assertGreater(pair["stats"]["arbitration_stall_cycles"], 0)
        self.assertEqual(pair["stats"]["dram_bytes"], 1<<25)
        with self.assertRaises(Unsupported):
            run([replace(self.a, work={"fp4": 1}), dma], h)

    def test_release_and_bandwidth(self):
        self.assertEqual(fair_rates([(2, {"l2": 10}), (100, {"l2": 10})]), [.09, .01])
        b = Node("b", "attention", ("a",), floor=500)
        result = run([b, self.a], self.h)
        self.assertEqual(result["timeline"]["b"]["start"], result["timeline"]["a"]["end"])
        with self.assertRaises(Unsupported):
            run([replace(self.a, deps=("b",)), b], self.h)

    def test_deny_duration(self):
        with self.assertRaises(Unsupported):
            parse(dict(batch=1, rows=128, length=4096, duration_us=5))

    def test_no_unrelated_merges(self):
        n = replace(self.a, traffic=(Traffic("z", 4096, 512, scattered=True),))
        result = run([n], dict(self.h, l2_bytes=256), warm=1)
        self.assertEqual(result["stats"]["misses"], 128)
        self.assertEqual(result["stats"]["merges"], 0)
        self.assertEqual(result["stats"]["scattered_misses"], 128)
