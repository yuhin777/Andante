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

    def test_heterogeneous_last_block(self):
        n = replace(self.a, ctas=171, traffic=(), cta_cycles=(5000,)*170+(500,))
        self.assertAlmostEqual(run([n],self.h)["cycles"], self.h["launch"]+5500)
        for invalid in ((0,), (0,)*170+(-1,), (0,)*170+(float("nan"),)):
            with self.assertRaises(Unsupported):
                run([replace(n,cta_cycles=invalid)], self.h)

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

    def test_short_waves_share_local_credits(self):
        h = dict(self.h, mlp=48, dma_credits=48, dram_latency=768)
        size = 100 * 48 * 32
        a = replace(self.a, ctas=100, depth=1, launch=False, traffic=(Traffic("a", size, size),))
        b = replace(a, engine="dma", name="b", traffic=(Traffic("b", size, size),))
        self.assertAlmostEqual(run([a], h)["cycles"], 768)
        self.assertAlmostEqual(run([a,b], h)["cycles"], 1536)

    def test_native_grant_ceiling(self):
        for name, peak in (("fp4_rate", .25), ("bf16_rate", .125), ("fp8_rate", .125)):
            db = hardware.database()
            self.assertLessEqual(db["parameters"][name]["high"], peak)
            db["parameters"][name]["high"] = 2*peak
            with self.assertRaises(ValueError):
                hardware.values(db)

    def test_sidecar_cannot_mix_partial_counts_and_defaults(self):
        with self.assertRaises(Unsupported):
            parse(dict(batch=1, rows=128, length=262144, candidates={"0": 512}))

    def test_closed_chain(self):
        from engine import response
        self.assertEqual(response(1, 8, 2), 10)
        self.assertAlmostEqual(response(2, 8, 2), 10.4)
        for n in range(1,33):
            self.assertGreaterEqual(response(n, 8, 2)+1e-12, max(n*2, 8))
        with self.assertRaises(ValueError):
            response(0, 8, 2)
