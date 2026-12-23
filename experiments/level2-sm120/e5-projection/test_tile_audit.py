"""CPU checks for the prepared-batch scheduling and traffic audit."""

import unittest
from copy import deepcopy
from math import ceil
from pathlib import Path
from unittest.mock import patch

from tile_audit import (BLOCK, DRAM, HEADS, JOIN, L2, MHZ, SMS, TILES, analyze,
                        bound, capacity, geometry, ideal_time, load, pressure, rates, reduce_offsets, timeline,
                        transition)


class TileAudit(unittest.TestCase):
    def test_same_device_rates(self):
        self.assertEqual(rates({}), (L2, DRAM))
        v7 = dict(model_version="V7", l2_gbps="6200", dram_gbps="1500")
        self.assertEqual(rates(v7), (6200000, 1500000))
        for bad in (dict(model_version="V7"), dict(v7, dram_gbps=0), dict(v7, dram_gbps="nan"),
                    dict(v7, l2_gbps="inf"), dict(v7, l2_gbps=1499)):
            with self.assertRaises(ValueError):
                rates(bad)

        keys = [("csa", n, 200000) for n in (131072, 262144)]
        rows = [dict(v7, profile=p, length=n, offset=o, batch=1, scenario="nominal", board="gpu")
                for p, n, o in keys]
        events = [dict(r, arm=a, request=0) for r in rows for a in ("serial", "async")]
        with patch("tile_audit.KEYS", keys), patch("tile_audit.BATCHES", (1,)), \
                patch("tile_audit.read", side_effect=[rows, events, rows, events]):
            load(Path("."), "nominal")
            rows[1]["l2_gbps"] = "6201"
            with self.assertRaises(ValueError):
                load(Path("."), "nominal")

    def test_tail_windows(self):
        for b, waves, tail in ((4, 4, 2), (8, 7, 4), (12, 10, 6)):
            before, now, after = map(capacity, (b, b + 1, b + 2))
            self.assertEqual([before["tail"], now["tail"]], [tail, tail + 128])
            self.assertEqual([before["waves"], now["waves"], after["waves"]],
                             [waves, waves, waves + 1])
            self.assertEqual([before["split_tiles"], now["split_tiles"]], [tail, 0])
        for b in range(1, 17):
            shape = capacity(b)
            self.assertEqual(shape["four_waves"], 2 * shape["waves"] - bool(shape["split_tiles"]))
            self.assertEqual(ceil((TILES * b + shape["split_tiles"]) / SMS), shape["waves"])

    def test_physical_key_windows(self):
        for p in HEADS:
            for n in (131072, 262144, 524288, 1048576):
                groups = geometry(p, n)
                self.assertEqual(len(groups), TILES)
                self.assertEqual(groups[-1], n // 64 if p in ("glm", "csa") else
                                 (n - (128 if p == "ernie" else 0)) // 16)
        self.assertEqual(geometry("ax", 1048576)[-1], 65536)

    def test_milestones(self):
        for b in range(1, 17):
            for main in (1., 20.):
                exact = ideal_time([10.] * TILES, b, main)
                self.assertAlmostEqual(bound(b, main, 0, 10 * TILES / SMS, 10, 10), exact)
                self.assertEqual(bound(b, main, 1e6, 10 * TILES / SMS, 10, 10), 1e6)
        # A one-request launch never waits for an additional wave.
        self.assertAlmostEqual(ideal_time([2., 5., 3.], 1, 10.), 15 + JOIN)

    def test_main_queue(self):
        def event(t, consume):
            return dict(prepare_us=0., prepared_us=0., scan_us=0., visible_us=t - JOIN,
                        joined_us=t, consume_us=consume, complete_us=consume + 3.)
        events = [event(5., 5.), event(4., 4.)]
        row = dict(batch=2, async_core_us=10., dispatch_us=1., conversion_us=2.,
                   async_us=13., async_main_loss_us=1., main_floor_us=5.)
        with self.assertRaises(ValueError):
            timeline(row, events, "async")
        events[0] = event(5., 7.)
        parts = timeline(row, events, "async")
        self.assertEqual(parts["later_idle_us"], 0.)
        self.assertEqual(parts["mean_queue_us"], 1.)
        for field in ("visible_us", "consume_us", "complete_us"):
            wrong = deepcopy(events)
            wrong[0][field] += 0.1
            with self.assertRaises(ValueError):
                timeline(row, wrong, "async")
        with self.assertRaises(ValueError):
            timeline(dict(row, async_us=12.), events, "async")

    def test_template_and_traffic(self):
        p, n, off, b = key = ("csa", 131072, 200000, 1)
        keys = BLOCK * sum(geometry(p, n))
        query, ids, gather = 1024 * 4 * 1152, 1024 * 512 * 4, 10000
        scan = query + keys + ids
        memory = max((scan + gather) / L2, (scan + gather) / DRAM)
        event = dict(prepare_us=0., prepared_us=0., scan_us=0., visible_us=500.,
                     joined_us=500. + JOIN, consume_us=500. + JOIN, complete_us=600. + JOIN)
        row = dict(profile=p, length=n, offset=off, batch=b, scenario="nominal",
                   sha256="s", trace_sha256="t", board="gpu", prepare_us=0.,
                   dispatch_us=1., conversion_us=2., conversion_query_bytes=query,
                   id_read_bytes=ids, id_write_bytes=ids, index_bytes=scan, main_bytes=gather,
                   index_external_bytes=scan, main_external_bytes=gather, main_floor_us=100.,
                   sparse_memory_floor_us=memory, index_floor_us=TILES * 500 / SMS,
                   async_scan_loss_us=0., async_overlap_us=0.,
                   tile_min_cycles=500 * MHZ, tile_max_cycles=500 * MHZ)
        times = {}
        for arm in ("async", "serial"):
            row[arm + "_core_us"] = event["complete_us"]
            row[arm + "_us"] = event["complete_us"] + 3
            row[arm + "_main_loss_us"] = 0.
            times[*key, arm, 0] = event
        tile = [500.] * TILES
        for template in (None, tile):
            x = analyze(key, row, row, times, template)
            self.assertAlmostEqual(x["reorder_gain_cap"], 1.)
            self.assertAlmostEqual(x["four_memory_floor_us"], memory + keys / DRAM)
            self.assertGreaterEqual(x["masked_four_cached_gain_cap"], x["masked_four_gain_cap"])
            self.assertEqual(x["adaptive_extra_key_bytes"], 0)
            if template:
                self.assertEqual(x["reverse_unshared_gain"], 1.)
        with self.assertRaises(ValueError):
            analyze(key, dict(row, index_bytes=scan + 1), row, times, tile)
        with self.assertRaises(ValueError):
            analyze(key, row, row, times, [499.] + tile[1:])

        # Ready-layout batches may charge dispatch once per B. The two
        # requests still execute identical work on the Serial path.
        ready = dict(row, conversion_us=0., index_query_bytes=query, conversion_query_bytes=0.,
                     serial_us=row["serial_us"] - 2., async_us=row["async_us"] - 2.)
        pair = {k: 2 * v if k.endswith("_bytes") or k.endswith("_floor_us") else v
                for k, v in ready.items()}
        pair.update(batch=2, dispatch_us=1.5)
        second = (*key[:-1], 2)
        for arm, gap in (("serial", event["complete_us"]), ("async", 500.)):
            times[*second, arm, 0] = event
            times[*second, arm, 1] = {k: v + gap if not k.startswith("prepare") else v
                                     for k, v in event.items()}
            if arm == "async":
                times[*second, arm, 1]["scan_us"] = 0.
            pair[arm + "_core_us"] = event["complete_us"] + gap
            pair[arm + "_us"] = pair[arm + "_core_us"] + 1.5
        result = analyze(second, pair, ready, times, tile)
        self.assertEqual(result["charge_us"], 1.5)
        self.assertAlmostEqual(result["sharing_exposure_us"], 0.)

    def test_v7_producer_ownership(self):
        row = dict(batch=1, async_core_us=10., async_scan_cycles=4 * MHZ * TILES,
                   async_stores=8, id_write_bytes=8, async_scan_l2=120, index_bytes=128,
                   async_scan_dram=56, index_external_bytes=64, async_main_l2=100, main_bytes=100,
                   async_main_dram=40, main_external_bytes=40, async_scan_joint=MHZ,
                   async_scan_alone=0, async_scan_loss_us=1, async_main_joint=0,
                   async_l2_busy=5 * MHZ, async_dram_busy=0)
        parts = dict(last_visible_us=5., main_loss_us=0)
        counters = pressure(row, parts, TILES * MHZ)
        self.assertAlmostEqual(counters["owned_fraction"], TILES / SMS)
        self.assertAlmostEqual(counters["publication_fraction"], TILES / (5 * SMS))
        self.assertAlmostEqual(counters["l2_saturated_fraction"], .5)
        for field in ("async_stores", "index_external_bytes", "async_main_joint", "main_bytes"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                pressure(dict(row, **{field: 12}), parts, TILES * MHZ)
        with self.assertRaises(ValueError):
            pressure(row, parts, TILES * MHZ * 4)

    def test_pair_first(self):
        def point(b, off, t):
            return dict(profile="glm", length=131072, offset=off, scenario="nominal",
                        batch=b, waves=capacity(b)["waves"], async_us=t, async_per_request_us=t/b,
                        last_visible_us=1, drain_after_visible_us=1, first_main_us=1,
                        later_idle_us=1, main_floor_us=1, main_loss_us=1, scan_loss_us=1, charge_us=1)

        rows = [transition(point(4, o, t), point(5, o, u), point(6, o, 10))
                for o, t, u in ((200000, 1, 4), (300000, 2, 10), (400000, 4, 5))]
        self.assertAlmostEqual(reduce_offsets(rows)["fill_per_request_gain"], 5 / 16)
        with self.assertRaises(ValueError):
            reduce_offsets(rows[:2] + rows[:1])
        with self.assertRaises(ValueError):
            transition(point(4, 1, 1), point(5, 2, 2), point(6, 1, 3))


if __name__ == "__main__":
    unittest.main()
