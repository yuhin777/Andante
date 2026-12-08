"""Independent differential, schedule, capacity and functional checks. No GPU data."""
from random import Random
import unittest

import hardware
from engine import run
from indexer import FIRST, _export, _setup, build, scan, select, waves
from reference import cycles
from schema import Unsupported, Workload


MODES = [(r, d) for r in range(4, 9) for d in range(4, 7) if (d - 2) * r >= 16]


class PrivateService(unittest.TestCase):
    def check_service(self, r, d, visible, credits, latency, **kwargs):
        args = r, d, visible, credits, latency
        got = scan(*args, **kwargs)
        self.assertEqual(got, cycles(*args, **kwargs))
        self.assertLessEqual(got["peak_fifo"], 8)
        self.assertLessEqual(got["peak_pending"], credits)
        self.assertEqual(got["writes"], got["requests"])
        self.assertEqual(got["grants"], got["results"])
        self.assertEqual(got["grants"], 16 * r * got["groups"])
        self.assertLessEqual(got["first_misses"], got["misses"])
        return got

    def test_short_masked_and_reordered(self):
        rng = Random(70215)
        for r, d in MODES:
            self.check_service(r, d, (), 1, 1)
            self.check_service(r, d, (0, 0), 1, 1)
            for v in (1, 8, 9, 15, 16, 17, 128, 513):
                valid = rng.randint(1, min(r, 4 * v))
                visible = tuple((4 * v - valid + i + 1) // 4 for i in range(valid))
                waits = [rng.randint(1, 303) for _ in range(2 * v + (v + 7) // 8)]
                waits[0] = 1907  # Later groups can return before the first Key.
                self.check_service(r, d, visible, 68, tuple(waits))

    def test_period_translation_and_spill(self):
        for r, d in MODES:
            for streaming in (True, False):
                self.check_service(r, d, (1027,) * (r - 1), 34, 528, cold=736,
                                   streaming=streaming)

    def test_same_edge_write_is_late(self):
        # Group 6 starts issue at 7F. Its final sector returns at 12F-1,
        # writes at 12F and first becomes visible to admission at 13F.
        waits = [1] * (8 * 34)
        waits[6 * 34 + 33] = 12 * 256 - 1 - (7 * 256 + 33)
        out = self.check_service(4, 6, (128,) * 4, 204, tuple(waits))
        self.assertEqual(out["admissions"][6], 13 * 256)
        self.assertEqual((out["misses"], out["first_misses"], out["peak_fifo"]), (1, 1, 8))

    def test_capacity_and_time_bounds(self):
        self.assertEqual(len(MODES), 9)
        for r, d in MODES:
            f = 64 * r
            self.assertLessEqual(53 * r + 43, f)
            phases = sorted((length // 16 - 1) * f + row * 64
                            for row, length in enumerate(FIRST[r]))
            gaps = [b - a for a, b in zip(phases, phases[1:] + [phases[0] + 32 * f])]
            self.assertGreaterEqual(min(gaps), 1856)
            for length in (131072, 262144, 524288):
                g = length // 64
                a = scan(r, d, (length // 4,) * r, 204, 1)
                self.assertEqual(a["misses"], 0)
                self.assertEqual(a["requests"], 34 * g)
                self.assertEqual(a["first_grant"], (d + 1) * f)
                self.assertEqual(a["last_result"], (d + g + 1) * f + 33)
                earliest = (d + g + 1) * f + 80 + r * 1664
                self.assertTrue(earliest <= a["cycles"] <= earliest + 1664)

    def test_sensitivity_and_bounded_drains(self):
        a = scan(8, 4, (1024,) * 8, 68, 256)
        b = self.check_service(8, 4, (1024,) * 8, 4, 256)
        self.assertGreater(b["misses"], a["misses"])
        self.assertGreater(b["cycles"], a["cycles"])
        slow = scan(8, 4, (1024,) * 8, 68, 256, selector=1800)
        self.assertGreaterEqual(slow["cycles"] - a["cycles"], 8 * (1800 - 1664))
        self.assertEqual(_setup(1, 204, 1), 154)
        self.assertGreater(_setup(8, 1, 128), _setup(8, 68, 128))
        self.assertEqual(_export((0,), 204, 1), 65)
        self.assertEqual(_export((512,), 204, 1), 67)
        for args in [(4, 4, (1,), 204), (8, 6, (131073,), 204), (8, 6, (4,), 0)]:
            with self.assertRaises(Unsupported):
                scan(*args, 1)


class Functional(unittest.TestCase):
    def test_ordered_selection(self):
        rng = Random(973)
        for r in FIRST:
            for row in range(r):
                a = [rng.choice([-3, -1, -0., 0., 2**-149, 1., 3., 4.]) for _ in range(1557)]
                ids = sorted(range(len(a)), key=lambda i: (a[i], i), reverse=True)[:512]
                self.assertEqual(select(a, r, row), sorted(ids))
        self.assertEqual(select([0.] * 513), list(range(1, 513)))
        self.assertEqual(select([1.] * 512 + [1. + 2**-26]), list(range(1, 513)))
        self.assertEqual(select([1, -1]), [0, 1] + [-1] * 510)
        self.assertEqual(select([]), [-1] * 512)
        for bad in [float("inf"), float("nan"), 1e80]:
            with self.assertRaises(ValueError):
                select([bad])


class WaveDAG(unittest.TestCase):
    def test_ownership(self):
        for mode in ("native", "persistent", "remap"):
            w = Workload(3, 20, 4096, design="P3", mode=mode)
            jobs = list(waves(w, 4))
            rows = [x for wave in jobs for _, first, n in wave for x in range(first, first+n)]
            self.assertEqual(sorted(rows), list(range(w.total)))
            if mode == "native":
                self.assertEqual(rows, sorted(rows))
            for wave in jobs:
                self.assertEqual(len(set(j for j, _, _ in wave)), len(wave))
                for j, first, n in wave:
                    self.assertLess(j, 4)
                    self.assertEqual(first // w.rows, (first + n - 1) // w.rows)
        w = Workload(32, 1024, 131072, design="P3", mode="persistent")
        self.assertEqual([len(wave) for wave in waves(w, 170)], [170] * 24 + [16])

    def test_consumer_order_and_accounting(self):
        for mode in ("native", "persistent", "remap"):
            for design in ("P1", "P2", "P3"):
                w = Workload(3, 32, 4096, design=design, mode=mode)
                graph = build(w, dict(hardware.default(), sms=4))
                result = run(graph, dict(hardware.default(), sms=4))
                self.assertEqual(result["stats"].get("overlap_cycles", 0) > 0, design == "P3")
                nodes = {}
                for node in graph:
                    self.assertNotIn(node.name, nodes)
                    self.assertTrue(all(dep in nodes for dep in node.deps))
                    nodes[node.name] = node
                self.assertEqual(sum(n.stats.get("attention_rows", 0) for n in graph), w.total)
                scans = [n for n in graph if n.name.endswith(".scan")]
                self.assertTrue(all(x.engine == "dma" and not x.work for x in scans))
                counts = sum((w.length - w.rows + j + 1) // 4 for j in range(w.rows))
                self.assertEqual(sum(x.stats["visible_scores"] for x in scans), w.batch * counts)
                for node in scans:
                    self.assertEqual(sum(t.size for t in node.traffic if t.tag == "packed_key"),
                                     32 * node.stats["dma_requests"])
                stores = sum(t.size for n in graph for t in n.traffic if t.write and t.tag == "ids")
                self.assertEqual(stores, w.total * 2048)
                if design == "P3":
                    self.assertEqual(nodes["w1.release"].deps, ("w1.publish", "c0.attention"))
                    self.assertEqual(next(x for x in graph if x.name.startswith("c0.")).deps,
                                     ("w1.submit",))
                    self.assertEqual(graph[-1].deps, ("c2.attention",))
                else:
                    self.assertEqual(nodes["w1.release"].deps, ("w1.publish",))
                if design == "P1":
                    self.assertTrue(any(t.tag == "spill" and t.write for n in scans for t in n.traffic))
                    self.assertTrue(all(n.stats["dma_finals"] == 0 for n in scans))


if __name__ == "__main__":
    unittest.main()
