"""Version 4 retires writers individually and joins one complete request."""

import json
import subprocess
import unittest

from sm120.model.frontend.dma import RequestJoin, cim_frame_ends
from sm120.model.frontend.prefill import CIM_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, simulate, tiles


class TestLaunchLifetime(unittest.TestCase):
    def test_all_writers_visible_before_success(self):
        event = RequestJoin(2)
        event.admit(0)
        event.retire(0, drained=True, visible=True)
        self.assertIsNone(event.join())
        event.admit(1)
        for drained, visible in ((False, True), (True, False)):
            with self.assertRaises(ValueError):
                event.retire(1, drained=drained, visible=visible)
        self.assertIsNone(event.join())
        event.retire(1, drained=True, visible=True)
        self.assertEqual(event.join(), "success")
        with self.assertRaises(ValueError):
            event.join(cancel=True)

    def test_abort_waits_for_accepted_tiles_only(self):
        for fault in (True, False):
            event = RequestJoin(3)
            event.admit(0)
            event.admit(1)
            self.assertIsNone(event.join(cancel=True))
            with self.assertRaises(ValueError):
                event.admit(2)
            event.retire(1, drained=True, visible=False, fault=fault)
            self.assertIsNone(event.join())
            with self.assertRaises(ValueError):
                event.retire(1, drained=True, visible=False)
            event.retire(0, drained=True, visible=False)
            self.assertEqual(event.join(cancel=True), "error" if fault else "cancelled")
        self.assertEqual(RequestJoin().join(fault=True, cancel=True), "error")


class TestRequestJoin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def run_case(self, sms, batch, tiles, *, join=3, overlap=1, rows=4, prepare=0,
                 warm=0, epochs=1, pack=None, producers=None):
        header = (4, sms, batch, len(tiles), rows, 1, overlap, warm, epochs, 1, 10,
                  10, 1, 1, len(tiles) if pack is None else pack, prepare, 0,
                  sms if producers is None else producers, join)
        data = "\n".join([" ".join(map(str, header)), *tiles]) + "\n"
        result = subprocess.run([self.engine, "prefill"], input=data, text=True,
                                check=True, capture_output=True, timeout=10)
        return json.loads(result.stdout)

    def test_skew_and_simultaneous_request_joins(self):
        # Two early tiles retire at 2, one in each request. Both requests need
        # their own slower writer at 10, then one join and two native waves.
        r = self.run_case(4, 2, ["1 1 0 0", "3 7 0 0"])
        self.assertEqual((r["first_ready"], r["last_ready"], r["first_consume"]), (13, 13, 13))
        self.assertEqual((r["joins"], r["cycles"], r["completed_rows"]), (2, 17, 16))

    def test_release_before_join_and_wall_clock_pressure(self):
        # At twice the link capacity, the first writer retires at 8 + 1.
        # Its engine immediately starts request 1. Request 0 joins at 12
        # during the second slow scan, independent of the link slowdown.
        r = self.run_case(1, 2, ["4 1 80 0"])
        self.assertEqual((r["first_ready"], r["first_consume"], r["last_ready"]), (12, 12, 21))
        self.assertEqual((r["concurrent_cycles"], r["cycles"], r["joins"]), (5, 25, 2))
        self.assertEqual(r["slot_blocked_sm_cycles"], 0)

    def test_multiple_writer_waves_and_last_reader(self):
        # The two tiles retire at 3 and 6. Join at 9, then eight serial CTAs.
        # A single request slot may start again only at 17.
        for overlap in (0, 1):
            r = self.run_case(1, 1, ["2 1 0 0"] * 2, warm=1, epochs=3, overlap=overlap)
            self.assertEqual((r["start_cycle"], r["cycles"], r["completed_rows"]), (17, 51, 24))
            self.assertEqual((r["joins"], r["admissions"], r["reused"]), (4, 8, 6))
            self.assertEqual(r["last_ready"], 60)

    def test_preparation_can_hide_join(self):
        # The first join at 9 cannot interrupt the second preparation at 5..10.
        r = self.run_case(1, 2, ["2 1 0 0"], prepare=5, join=1)
        self.assertEqual((r["first_ready"], r["first_consume"], r["last_ready"]), (9, 10, 14))
        self.assertEqual((r["cycles"], r["joins"]), (18, 2))

    def test_cross_request_refill_and_serial_cohort(self):
        # The second request can start 42 tiles at zero and the rest at 11.
        tiles = ["10 1 0 0"] * 128
        parallel = self.run_case(170, 2, tiles, rows=8)
        serial = self.run_case(170, 2, tiles, rows=8, overlap=0)
        self.assertEqual((parallel["peak_scans"], serial["peak_scans"]), (170, 128))
        self.assertEqual((parallel["last_ready"], parallel["cycles"]), (25, 32))
        self.assertEqual((serial["last_ready"], serial["cycles"], serial["concurrent_cycles"]),
                         (35, 42, 0))
        for r in (parallel, serial):
            self.assertEqual((r["first_consume"], r["scan_cycles"]), (14, 2560))
            self.assertEqual((r["joins"], r["completed_rows"]), (2, 2048))

    def test_full_1mi_window_uses_wide_totals(self):
        p = CIM_PROFILES["dots_bf"]
        board = Board(170, 2730, 1, 1, 136, 100, 500, 6000, 1600)
        ends = cim_frame_ends(p, 65536, board.dram_cycles, board.credits)
        traces = [GroupTrace(0, (), (0,) * 8)] * 128
        records, counts = tiles(p, 1048576, [8 * 2048] * 128, board, ends, traces=traces)
        self.assertGreater(counts["key_bytes"], 1 << 33)
        result = simulate(self.engine, board, p, records, 5000, batch=8, overlap=True,
                          warm=4, epochs=32, delivery=Delivery(1, 1, 501, 1000, 1000000))
        self.assertEqual(result["completed_rows"], 8 * 32 * 1024)
        self.assertGreater(result["cycles"], 1 << 32)

    def test_requires_whole_request_all_sms_and_positive_integer_delay(self):
        for change in (dict(pack=1), dict(producers=1), dict(join=0),
                       dict(join=-1), dict(join=1.5), dict(join="")):
            with self.subTest(**change), self.assertRaises(subprocess.CalledProcessError):
                self.run_case(2, 1, ["1 1 0 0"] * 2, **change)
