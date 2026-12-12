"""The fixed Top-512 point and the request-local scheduling contract."""

from dataclasses import replace
import json
import random
import subprocess
import unittest

from ..frontend.dma import dma_reference
from ..frontend.prefill import CIM_PROFILES, PROFILES, mapped_ids, select_ids, service, visible
from ..predict import ensure_engine_binary
from ..prefill import Delivery


class TestCim(unittest.TestCase):
    def test_two_consumers_and_id_limits(self):
        self.assertEqual(set(CIM_PROFILES), {"glm", "csa"})
        for name, profile in CIM_PROFILES.items():
            cap = 131072 if name == "csa" else None
            self.assertEqual(visible(profile, 524288, cap), 131072)
            ids = select_ids(profile, [0] * 131072, 7)
            self.assertEqual(ids, tuple(range(131072 - 512, 131072)))
            selected, local = mapped_ids(profile, 524288, ids, cap)
            if name == "glm":
                self.assertEqual(selected, tuple(range(524288 - 2048, 524288)))
                self.assertFalse(local)
            else:
                self.assertEqual(selected, ids)
                self.assertEqual(local, tuple(range(524288 - 128, 524288)))
            with self.assertRaises(ValueError):
                service(profile, [131073])
            with self.assertRaises(ValueError):
                dma_reference(profile, 8193, credits=160, latency=1)
        with self.assertRaises(ValueError):
            service(replace(PROFILES["ernie"], cim=True), [1])

    def test_stagger_and_drain(self):
        rng = random.Random(512)
        p = CIM_PROFILES["glm"]
        for row in range(8):
            size = 1024 - row * 64
            exact = service(p, [0] * row + [size])
            self.assertEqual((exact.regular_merges, exact.final_merges), (0, 1))
            self.assertEqual(exact.drain_cycles, 21 * (32 - 2 * row) + 236)
            extra = service(p, [0] * row + [size + 1])
            self.assertEqual((extra.regular_merges, extra.final_merges), (1, 1))
            self.assertEqual(extra.drain_cycles, 908 + 21 * 17 + 236)
            scores = [rng.randrange(-4, 4) for _ in range(size + 513)]
            order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
            self.assertEqual(select_ids(p, scores, row), tuple(sorted(order[-512:])))

    def test_refill_and_backpressure(self):
        for p in CIM_PROFILES.values():
            for mapped in (False, True):
                trace = dma_reference(p, 128, credits=160, latency=1024, mapped=mapped)
                self.assertEqual((trace.accepted, trace.bubbles), (128 * 34, 0))
                self.assertGreater(trace.backpressure, 0)
                self.assertLessEqual(trace.peak_outstanding, 160)
            slow = dma_reference(p, 128, credits=160, latency=1600)
            self.assertGreater(slow.bubbles, 0)
            self.assertEqual(slow.accepted, 128 * 34)


class TestLocalSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def run_case(self, header, tiles, producers=None):
        if producers is None:
            producers = int(header.split()[0])
        data = f"3 {header} {producers}\n" + "\n".join(tiles) + "\n"
        result = subprocess.run([self.engine, "prefill"], text=True, input=data,
                                capture_output=True, timeout=10, check=True)
        return json.loads(result.stdout)

    def test_same_request_and_ready_bypass(self):
        # Both requests have a fast and a slow tile. Mixing their first tiles
        # would start the consumer at 2. Both complete groups wait until 10.
        a, b = "1 1 0 0", "9 1 0 0"
        result = self.run_case("4 2 2 4 1 1 0 1 1 10 10 1 1 2 0 0", [a, b])
        self.assertEqual((result["first_consume"], result["completed_rows"]), (10, 16))
        # Group one can start at 4 while the first group waits for tile zero.
        result = self.run_case("4 1 4 4 1 1 0 1 1 10 10 1 1 2 0 0",
                               [b, a, "3 1 0 0", a])
        self.assertEqual((result["first_consume"], result["completed_rows"]), (4, 16))

    def test_prepare_before_scan_and_charge_traffic(self):
        # Two requests, two serial 5-cycle preparations. Request 0 can scan
        # during preparation 1 but its four CTAs cannot run before edge 10.
        def cold(overlap, payload):
            return self.run_case(f"1 2 1 4 1 {overlap} 0 1 1 4 4 1 1 1 5 {payload}",
                                 ["2 1 8 0"])
        prefetched, serial, pressure = cold(1, 0), cold(0, 0), cold(1, 20)
        self.assertEqual((prefetched["first_ready"], prefetched["first_consume"]), (8, 10))
        self.assertEqual((prefetched["cycles"], serial["cycles"]), (18, 24))
        self.assertEqual((pressure["cycles"], pressure["pressure_cycles"]), (20, 2))
        self.assertEqual(serial["concurrent_cycles"], 0)
        with self.assertRaises(ValueError):
            Delivery(1., 1., prepare_us=1.)
        with self.assertRaises(ValueError):
            Delivery(1., 1., request_local=True, prepare_bytes=1)

    def test_fewer_producers_than_tiles(self):
        for overlap in (0, 1):
            # One local producer publishes three tiles at 3, 6 and 9.
            # Four native SMs then run twelve CTAs in three waves.
            result = self.run_case(f"4 1 3 4 1 {overlap} 0 1 1 10 10 1 1 3 0 0",
                                   ["2 1 0 0"] * 3, producers=1)
            self.assertEqual((result["first_consume"], result["cycles"]), (9, 12))
        for bad in (0, 5):
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_case("4 1 1 4 1 1 0 1 1 10 10 1 1 1 0 0", ["2 1 0 0"], bad)

    def test_native_grid_owns_last_wave(self):
        # Two grids of four CTAs on three SMs each occupy two full waves.
        # Reuse the three engines for a fourth request before any last reader.
        result = self.run_case("3 4 1 4 1 1 0 1 10 10 10 1 1 1 0 0", ["1 1 0 0"])
        self.assertEqual((result["cycles"], result["peak_slots"]), (82, 4))

    def test_replenishment_and_partial_packs(self):
        # A lone request cannot hide any preparation behind itself.
        one = self.run_case("1 1 1 4 1 1 1 3 1 4 4 1 1 1 5 0", ["2 1 8 0"])
        self.assertEqual((one["cycles"], one["completed_rows"]), (36, 12))
        for overlap in (0, 1):
            result = self.run_case(f"3 5 6 8 2 {overlap} 2 5 3 10 10 1 1 2 4 1",
                                   ["9 1 0 0", "1 2 1 2"] * 3)
            self.assertGreaterEqual(result["completed_rows"], 5 * 5 * 6 * 8)
            self.assertEqual(result["completed_rows"] % (6 * 8), 0)
            self.assertLessEqual(result["peak_slots"], 5 * 6 if overlap else 2)
