"""Run from this directory with python3 -B -m unittest."""

import unittest
import os
from pathlib import Path

from frontier import (CHUNK, E13, PLACEMENTS, SCENARIOS, Point, area, collect_inputs,
                      read, replace, service, skyline, sweep, traffic)
from trace_cost import paired_reads, rank_traffic
from controls import wave_bound
from lead import lead_budget, work


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.p = Point("B", 16, 4, 4, 224)
        self.base = {k: .01 for k in ("dot", "q_feeds", "key_feeds", "rank_logic",
                                      "scale_weight_reduction", "queue_ctrl", "q_banks",
                                      "key_banks", "rank_banks")}

    def test_lead_and_bank_limits(self):
        demands = [[7, 0], [6, 12], [7, 12], [6, 12]]
        a = lead_budget(demands, 10, 1)
        self.assertEqual(a["unlimited_lead_delay"], 6)
        self.assertIsNone(a["min_lead"])
        b = lead_budget(demands, 10, 2)
        self.assertEqual((b["min_lead"], b["unlimited_lead_delay"]), (7, 0))
        self.assertEqual(lead_budget([[12]]*4, 10, 4)["min_lead"], 18)
        with self.assertRaises(ValueError):
            lead_budget([[2], [1, 2]], 5, 1)

    def test_plan_occupancy(self):
        plan = [16]+[84]*12
        rows = work(131072, plan, 32, 1)
        self.assertEqual(sum(x > 0 for x in rows[0]), 16)
        self.assertEqual(sum(map(sum, rows)), 2*sum(i//4 for i in range(130049, 131073)))
        paired = work(131072, plan, 20, 2)
        self.assertEqual(paired[0][0], 7*((32512+1)//2))
        self.assertEqual(paired[0][3], 7*((32513+1)//2))
        with self.assertRaises(ValueError):
            work(131072, [1024], 32, 1)

    def test_causal_sector_counts(self):
        for length in (131072, 262144):
            seq = [i // 4 for i in range(length - CHUNK + 1, length + 1)]
            for group in (1, 2, 4):
                n, b = traffic(length, group, 1)
                self.assertEqual(n * CHUNK, sum(seq))
                self.assertEqual(b * CHUNK, sum((68 * j + 31) // 32 * 32 for j in seq[group-1::group]))
            self.assertGreaterEqual(traffic(length, 1, 4)[1], traffic(length, 1, 1)[1])

    @unittest.skipUnless(os.getenv("EXP"), "Set EXP to validate the local E13 calibration")
    def test_e13_component_identity(self):
        root = Path(os.environ["EXP"])
        _, base, _ = collect_inputs(root)
        for r in read(root/E13/"area.csv"):
            sc = r["scenario"]
            if sc not in SCENARIOS:
                continue
            util, halo = SCENARIOS[sc]
            p = Point("B", 16 if r["design"] == "B" else 20, 4, 2, 32)
            a = area(p, base[sc], sc)
            # Isolate v1 by replacing all queue, MMIO and extra network charges
            # with the original per-domain 4,096-bit E13 queue/control budget.
            addon = (a["dma_control"] + a["ring_score"] + a["sm_mod"] + a["network"]
                     - 43 * base[sc]["queue_ctrl"])
            v1 = a["gross_mm2"] - addon * (1 + halo) / util
            self.assertAlmostEqual(v1, float(r["replica43_mm2"]), places=10)

    def test_banking_and_replication(self):
        a = area(self.p, self.base)
        self.assertEqual((a["scanners"], a["slices"]), (43, 86))
        self.assertEqual((a["q_banks"], a["key_banks_1rw"], a["rank_banks_1r1w"]), (144, 72, 6))
        self.assertEqual(a["physical_kib"], 43 * (72 + 18 + 192))
        self.assertEqual(a["gross_mm2"], a["net_mm2"])
        self.assertGreater(area(self.p, self.base, sms=192)["net_pct"], a["net_pct"])
        self.assertGreater(area(replace(self.p, credits=512), self.base)["net_pct"], a["net_pct"])

    def test_tail(self):
        for group in (2, 4):
            p = replace(self.p, group=group, lanes=32)
            row = wave_bound(p, 262144, 1)
            self.assertEqual(row["tail"], 16)
            self.assertEqual(row["tail_domains"] * group, 16)
            self.assertLess(row["balanced_dot_floor_us_per_row"], row["fixed_domain_dot_floor_us_per_row"])
            self.assertGreater(row["spread_tail_extra_bytes_per_request"], 0)
            self.assertEqual(p.engines, 42)

    def test_capacity_limits(self):
        self.assertTrue(self.p.fits())
        for override in (dict(index_kib=35), dict(rank_kib=32), dict(id_depth=1), dict(score_depth=16)):
            self.assertFalse(replace(self.p, **override).fits())

    def test_staging_bank_partition(self):
        p = replace(self.p, group=2, lookahead=256)
        self.assertEqual(p.live_rank_bytes, 40 * 1024)
        self.assertEqual(p.physical_rank_min, 64 * 1024)
        self.assertTrue(replace(p, rank_kib=64).fits())
        self.assertFalse(replace(p, rank_kib=48).fits())
        self.assertEqual(replace(p, group=4).live_rank_bytes, 72 * 1024)
        for depth in (-32, 1, 544):
            self.assertFalse(replace(p, lookahead=depth).fits())
        staged = area(p, self.base)
        plain = area(replace(p, lookahead=0), self.base)
        self.assertEqual(staged["rank_sram"], plain["rank_sram"])
        self.assertGreater(staged["ring_score"], plain["ring_score"])
        with self.assertRaisesRegex(ValueError, "endpoint trace"):
            service(p, {}, staged, {})

    def test_paired_scanner(self):
        p = replace(self.p, group=2, lanes=20, banks=8, q_fanout=2)
        self.assertTrue(p.fits())
        for change in (dict(group=4), dict(lanes=66), dict(q_fanout=3)):
            self.assertFalse(replace(p, **change).fits())
        plain = area(replace(p, q_fanout=1), self.base)
        paired = area(p, self.base)
        self.assertEqual(paired["q_banks"], 90)
        self.assertEqual(paired["dot"], plain["dot"])
        self.assertGreater(paired["ring_score"], plain["ring_score"])
        events = [dict(domain=0, candidates=n) for n in (3, 5)]
        d = dict(domain=0, scanner_dot_busy=35, q_read=5*64*72, key_read=8*7*68)
        self.assertEqual(paired_reads(p, events, [d]), 320)
        for key in ("scanner_dot_busy", "q_read", "key_read"):
            with self.assertRaisesRegex(ValueError, "tails"):
                paired_reads(p, events, [{**d, key: d[key]-1}])

    def test_exact_rank_tail(self):
        # One complete tile, 16 run heads, final sort, merge and ID emission.
        self.assertEqual(rank_traffic(512), 512 * 24 + 128 + 8192 + 8192 + 8192 + 128 + 4112)
        self.assertEqual(rank_traffic(513) - rank_traffic(512), 24 + 16 + 8192)

    def test_space(self):
        points = list(sweep())
        self.assertEqual({p.placement for p in points}, set(PLACEMENTS))
        self.assertEqual(len(set(points)), len(points))
        for p in points:
            a = area(p, self.base)
            self.assertGreaterEqual(a["physical_kib"], a["live_kib"])
            self.assertGreaterEqual(p.q_bytes, p.group * 4608)
            self.assertGreaterEqual(512 * a["q_banks"], p.q_bytes)

    def test_tied_frontier(self):
        rows = [dict(x=x, y=y) for x, y in ((1, 0), (1, 1), (2, 0), (3, 1), (4, 2))]
        self.assertEqual(list(skyline(rows, "x", "y")), [rows[1], rows[4]])

    def test_rate_monotonicity(self):
        w = dict(shape="test", batch=1, length=262144, index=1., attention=.8)
        prim = {"bank": {k: dict(read_nj=.001, write_nj=.001) for k in ("q", "key", "rank")},
                "cells": {"asap7": {k: {"activity": {"0.25": {"dynamic_nj": .001}}}
                                    for k in ("feed", "rank")}}, "sampled_dot_nj": {"asap7-v4-16": .005}}
        a = area(self.p, self.base)
        baseline = service(self.p, w, a, prim)
        for override in (dict(rtt=900), dict(miss=1.), dict(clock=.5), dict(reuse=False), dict(stripe=False)):
            row = service(self.p, w, a, prim, **override)
            self.assertGreaterEqual(row["service_us"], baseline["service_us"])
            self.assertGreaterEqual(row["incremental_uj"], row["dynamic_uj"])
        self.assertLessEqual(baseline["dot_util"], 1)
        self.assertLessEqual(baseline["rank_util"], 1)
