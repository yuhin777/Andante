"""The SRAM-CIM indexer and joined request traffic."""

import unittest

from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, mapped_ids, visible
from sm120.model.heap import Config, estimate, replay
from sm120.model.prefill import Board, LENGTHS

BOARD = Board(170, 2730, 118, 1071, 136, 325, 852, 6241., 1669.)


class TestCim(unittest.TestCase):
    def test_final_tile_at_1mi(self):
        n = 1048576
        for name, p in CONTINUOUS_PROFILES.items():
            prepared = 262144 if name == "csa" else None
            bounds = [visible(p, row, prepared) for row in range(n - 7, n + 1)]
            v = {"glm": 262144, "csa": 262144, "ernie": 1048448}.get(name, n)
            self.assertEqual(bounds[-1], v)
            ids = tuple(range(v - p.k, v))
            selected, local = mapped_ids(p, n, ids, prepared)
            self.assertEqual(selected, tuple(range(n - 2048, n)) if name == "glm" else ids)
            self.assertEqual(local, tuple(range(n - 128, n)) if name in ("csa", "ernie") else ())
            with self.assertRaises(ValueError):
                visible(p, n + 1, prepared)
            with self.assertRaises(ValueError):
                mapped_ids(p, n, ids[:-1] + (v,), prepared)

            timing = estimate(Config(p.heads, p.k), bounds, BOARD)
            self.assertEqual(timing.scan.groups, v // 16)
            self.assertEqual(timing.scan.key_bytes, v // 16 * 1088)

    def test_all_profiles_and_frontiers(self):
        self.assertEqual(LENGTHS, (131072, 262144, 524288, 1048576))
        total = 0
        for p in CONTINUOUS_PROFILES.values():
            cfg = Config(p.heads, p.k)
            for length in LENGTHS:
                for start in range(length - 1024 + 1, length + 1, p.rows):
                    prepared = length // 4 if p.name == "csa" else None
                    bounds = [visible(p, n, prepared) for n in range(start, start + p.rows)]
                    work = estimate(cfg, bounds, BOARD)
                    self.assertEqual(work.scan.groups, (bounds[-1] + 15) // 16)
                    self.assertEqual(work.scan.scoring, 16 * work.scan.groups * cfg.period)
                    self.assertEqual(work.scan.query_bytes, p.rows * p.heads * 72)
                    self.assertEqual(work.output_bytes, p.rows * p.k * 4)
                    self.assertEqual(work.scan.supply_wait, 0)
                    total += p.rows
        self.assertEqual(total, 7 * 4 * 1024)

    def test_budget_edges_and_consumer_mapping(self):
        for name, profile in CONTINUOUS_PROFILES.items():
            k = profile.k
            for v in (0, 1, k - 1, k, k + 1):
                cap = v if name == "csa" else None
                n = (4 * v + 3 if k == 512 else v + (128 if name == "ernie" else 0))
                ids = replay(Config(profile.heads, k), [v], BOARD, lambda row, i: i).ids[0]
                self.assertEqual(ids, tuple(range(max(0, v - k), v)) + (-1,) * max(0, k - v))
                selected, local = mapped_ids(profile, n, ids, cap)
                if name == "glm":
                    self.assertEqual(selected, tuple(range(4 * max(0, v - k), n)))
                else:
                    self.assertEqual(selected, ids[:min(v, k)])
                self.assertEqual(len(local), min(n, 128) if name in ("csa", "ernie") else 0)
        self.assertEqual(visible(CONTINUOUS_PROFILES["csa"], 4000, 513), 513)
        self.assertEqual(visible(CONTINUOUS_PROFILES["ernie"], 127), 0)
