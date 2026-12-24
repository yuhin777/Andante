"""Functional and timing checks for the opt-in shared heap model."""

from array import array
from dataclasses import replace
from random import Random
import unittest

from sm120.model.frontend.dma import continuous_halves
from sm120.model.frontend.heap import Config, IssueQueue, SharedHeap, _order, publish
from sm120.model.frontend.heap_dma import fixed, irregular
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.heap import estimate, replay, replay_packed, trace_tiles
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, simulate
from sm120.model.tests.check_captures import control


BOARD = Board(128, 1000, 118, 1071, 136, 325, 852, 1024, 1024)


class Heap(unittest.TestCase):
    def test_storage(self):
        for k in (512, 2048):
            cfg = Config(32, k)
            bits = cfg.storage_bits
            self.assertEqual(bits["scratch"], 20 * k)
            self.assertEqual(bits["heap"], 8 * k * 52)
            self.assertEqual(sum(bits.values()), 8 * (32768 + 4096 + 4352 + 110 + 192) + 436 * k)
            self.assertEqual(cfg.clear, 2 * k)
        for h, k in ((31, 512), (32, 1024), (8, 511)):
            with self.assertRaises(ValueError):
                Config(h, k)

    def test_id_passes(self):
        # Include the ID zero, the largest legal ID and ties on the low 15 bits.
        tokens = [0xfffff, 0, 31, 32, 0x8000, 0x10000, 0x80000, 1, 0x40001, 1024, 17]
        words = [(0x80000000 << 20) | i for i in tokens]
        words[2:2] = [0] * 3
        scratch = [0xdeadc] * len(words)
        self.assertEqual(_order(words, scratch), tuple(sorted(tokens)) + (-1,) * 3)

    def test_ties_and_rejection(self):
        for h in (32, 64):
            for k in (512, 2048):
                cfg = Config(h, k)
                n = k + 32
                bounds = [n] * 8
                same = replay(cfg, bounds, BOARD, lambda r, i: -0. if i % 2 else 0.)
                self.assertEqual(same.candidates, same.accepted)
                self.assertEqual(same.ids, (tuple(range(32, n)),) * 8)
                self.assertEqual(same.timing, estimate(cfg, bounds, BOARD))
                self.assertEqual(same.fifo_peak, 9)
                self.assertEqual(same.fifo_credits, 10)
                self.assertEqual(same.timing.scan.scoring, n * h // 2)
                self.assertEqual(same.timing.scan.supply_wait, 0)
                self.assertEqual(same.timing.publication.order, 8 * (9 * k + 130))
                self.assertEqual(same.timing.retirement,
                                 49 + same.timing.drain + 8 * (11 * k + 131) - 1 + 852)
                self.assertEqual(same.reads, (n * 8,) * cfg.levels)
                self.assertEqual(same.writes, same.reads)
                desc = replay(cfg, bounds, BOARD, lambda r, i: -i)
                self.assertEqual(desc.accepted, k * 8)
                self.assertEqual(desc.ids, (tuple(range(k)),) * 8)
                self.assertEqual(desc.timing.scan, same.timing.scan)
                self.assertLess(desc.timing.drain, same.timing.drain)

    def test_short_tile_pays_for_order(self):
        # At exactly K there is no compression to offset the four ID passes.
        cfg = Config(32, 2048)
        n = cfg.k
        bounds = [n] * 8
        old, stops = control(cfg, bounds, array("I", [0x80000000]) * (8 * n), n)
        t = replay(cfg, bounds, BOARD, lambda *_: 0).timing
        self.assertEqual(stops, 0)
        self.assertEqual(t.publication.reusable - old, t.drain + t.publication.order + 7 - 9)
        self.assertGreater(t.publication.reusable, old)

    def test_mask_and_writer(self):
        cfg = Config(32, 512)
        bounds = [0, 1, 496, 511, 512, 513, 1600, 1999]
        rng = Random(34)
        data = [[rng.randrange(-9, 9) for i in range(n)] for n in bounds]
        def read(r, i):
            return data[r][i]
        def wait(r, i):
            return (r + i) % 3
        result = replay(cfg, bounds, BOARD, read, wait=wait)
        base = replay(cfg, bounds, BOARD, read)
        self.assertEqual(base.ids, result.ids)
        pub = result.timing.publication
        delays = 0
        for r, n in enumerate(bounds):
            winners = sorted(range(n), key=lambda i: (data[r][i], i))[-512:]
            self.assertEqual(result.ids[r], tuple(sorted(winners)) + (-1,) * (512 - len(winners)))
            begin, end = base.timing.publication.windows[r]
            self.assertEqual(pub.windows[r][0], begin + delays)
            delays += sum(wait(r, j) for j in range(512))
            self.assertEqual(pub.windows[r][1], end + delays)
        self.assertEqual(pub.blocked, delays)
        self.assertEqual(pub.reusable, base.timing.publication.reusable + delays)
        self.assertEqual(pub.reusable, pub.visible)
        self.assertEqual(result.candidates, sum(bounds))
        self.assertEqual(result.timing.scan.query_bytes, 7 * 32 * 72)
        self.assertEqual(result.timing.output_bytes, 8 * 512 * 4)
        self.assertLessEqual(base.timing.drain, estimate(cfg, bounds, BOARD).drain)

    def test_empty_and_inactive(self):
        cfg = Config(32, 2048)
        result = replay(cfg, [0], BOARD, lambda *_: self.fail())
        self.assertEqual(result.ids, ((-1,) * 2048,))
        t = result.timing
        self.assertEqual(t.scan.body, BOARD.launch + 4096)
        self.assertEqual(t.scan.groups, 0)
        self.assertEqual(t.publication.order, 8 * (2048 + 2))
        self.assertEqual(t.publication.send, 8 * 4096)
        self.assertEqual(len(t.publication.windows), 1)
        self.assertGreater(t.publication.reusable, t.publication.visible)
        self.assertEqual(t, estimate(cfg, [0], BOARD))

    def test_issue_and_abort(self):
        cfg = Config(32, 512)
        heap = SharedHeap(cfg)
        # An accepted row must observe the earlier node's committed value.
        for i in range(8):
            d = heap.push(cfg.clear + i, 0, i, 0x80000000)
            self.assertEqual(d.pop, cfg.clear + 2 + 4 * i)
        with self.assertRaises(BufferError):
            for i in range(8, 40):
                heap.push(cfg.clear + i, 0, i, 0x80000000)
        self.assertEqual(heap.reserved, 16)
        # A new tile after cancellation has fresh credits and no stale ID.
        clean = SharedHeap(cfg)
        first = clean.push(cfg.clear + 1, 0, 0, 0x80000000)
        self.assertEqual(first.pop, cfg.clear + 4)
        start, ids = clean.close(first.push, 1)
        self.assertEqual(start, first.pop + 2 * cfg.levels + 2)
        self.assertEqual(ids, ((0,) + (-1,) * 511,))
        with self.assertRaises(ValueError):
            clean.push(start, 0, 1, 0x80000000)

    def test_packed_broadcast(self):
        one = bytes([2]) + bytes(63) + bytes([127]) * 4
        neg = bytes([10]) + one[1:]
        for heads in (8, 16, 32, 64):
            q = [[one] * heads, [neg] * heads]
            w = [[1] * heads] * 2
            cfg = Config(heads, 512)
            args = (cfg, [7, 8], BOARD, q, w, [one, neg] * 4 + [b"masked"])
            case = replay_packed(*args)
            self.assertEqual(case, replay_packed(*args, banked=True))
            self.assertEqual(case.timing.scan.query_bytes, 2 * max(32, heads) * 72)
            self.assertEqual(case.ids[1], tuple(range(8)) + (-1,) * 504)
            self.assertEqual(case.candidates, 15)

    def test_invalid(self):
        c = Config(32, 512)
        for bounds in ([], [0] * 9, [-1], [True], [2**20 + 1]):
            with self.assertRaises(ValueError):
                estimate(c, bounds, BOARD)
            with self.assertRaises(ValueError):
                publish(c, bounds, 0, 1)
        with self.assertRaises(ValueError):
            IssueQueue(c).schedule(c.clear, -1, lambda: True)
        for rank in (-1, 0, 0x7fffffff, 0xff800000, 0xffffffff, 3.0):
            with self.assertRaises(ValueError):
                replay(c, [1], BOARD, lambda *_: rank, ranks=True)
        with self.assertRaises(ValueError):
            replay(c, [1], BOARD, lambda *_: float("nan"))
        with self.assertRaises(ValueError):
            replay(c, [1], BOARD, lambda *_: 0, wait=lambda *_: -1)
        with self.assertRaises(ValueError):
            replay_packed(c, [1], BOARD, [[]], [[]], [])
        with self.assertRaises(ValueError):
            replay(c, [1], replace(BOARD, credits=135), lambda *_: 0)


class Supply(unittest.TestCase):
    def test_fixed_against_burst_and_sector(self):
        for name in ("kimi", "ax"):
            p = CONTINUOUS_PROFILES[name]
            step = p.heads // 2
            for lag in (1, 852, 57 * step - 21, 57 * step - 20, 5000):
                sectors = irregular(20, step, lambda *_: (0, lag))
                closed = fixed(step, lag)
                self.assertLessEqual(sectors.outstanding, 136)
                self.assertEqual(sectors.retries, 0)
                for h, burst in enumerate(continuous_halves(p, 20, lag, 136)):
                    for key in range(8):
                        self.assertEqual(sectors.low(8 * h + key), burst.low + key * step)
                        self.assertEqual(closed.low(8 * h + key), burst.low + key * step)

    def test_gap_conflict_and_jitter(self):
        for heads in (32, 64):
            cfg = Config(heads, 512)
            rng = Random(120)
            requests = []
            def service(h, j):
                requests.append((h, j))
                return rng.randrange(5), rng.randrange(1, 18 * 8 * cfg.period)
            result = replay(cfg, [640] * 8, BOARD, lambda *_: 1, dma=service)
            self.assertEqual(requests, [(h, j) for h in range(80) for j in range(17)])
            self.assertGreater(result.timing.scan.read_retries, 0)
            self.assertGreater(result.timing.scan.supply_wait, 0)
            self.assertEqual(result.ids, (tuple(range(128, 640)),) * 8)
            self.assertEqual(result.accepted, result.candidates)
            self.assertLessEqual(result.fifo_credits, 16)

    def test_shortcut(self):
        rng = Random(96)
        for heads in (32, 64):
            cfg = Config(heads, 512)
            for lag in (851, 852, 57 * cfg.period - 20, 5000):
                board = replace(BOARD, dram_cycles=lag)
                for end in (1, 63, 64, 65, 80, 127, 128, 131):
                    bounds = [rng.randint(0, end) for _ in range(7)] + [end]
                    t = estimate(cfg, bounds, board)
                    self.assertEqual(t, replay(cfg, bounds, board, lambda r, i: i).timing)
                    self.assertEqual(t, replay(cfg, bounds, board, lambda r, i: i,
                                               dma=lambda *_: (0, lag)).timing)

    def test_grid_records(self):
        engine = ensure_engine_binary()
        b = replace(BOARD, dram_cycles=325, dram_gbps=10000, l2_gbps=10000)
        for p in CONTINUOUS_PROFILES.values():
            logical = 8 if p.heads == 32 else 64
            records, grid = trace_tiles(p, 1048576, b, logical_heads=logical)
            self.assertTrue(grid.heap)
            self.assertEqual(len(records), 128)
            self.assertTrue(all(t[3] == 0 for t in records))
            # Give the scheduler unit test a known uniform load without a KV map.
            records = [(*t[:3], 1 << 17) for t in records]
            result = simulate(engine, b, p, records, 600, batch=1, overlap=True, warm=0, epochs=1,
                              delivery=Delivery(.25, .25, 50), grid=grid, batch_barrier=True)
            self.assertAlmostEqual(result["timeline"][0]["visible"], max(x + y for x, y, *_ in records))
            self.assertAlmostEqual(result["stores"], 128 * grid.id_bytes)
            self.assertAlmostEqual(result["scan_l2"], sum(t[2] for t in records), delta=.01)
            self.assertAlmostEqual(result["main_l2"], 1 << 24, delta=.01)


if __name__ == "__main__":
    unittest.main()
