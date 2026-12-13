"""The five-profile SRAM-CIM indexer and the request-local scheduling contract."""

from dataclasses import replace
import json
import random
import subprocess
import unittest

from ..frontend.dma import cim_frame_ends, dma_reference
from ..frontend.prefill import (
    CIM_PROFILES, PROFILES, GroupTrace, group_traces, mapped_ids, select_ids, service, shortlist, visible,
)
from ..predict import ensure_engine_binary
from ..prefill import Board, Delivery, Demand, Scenario, service_waves, tiles


class TestCim(unittest.TestCase):
    def test_all_profiles_and_id_limits(self):
        expected = {"csa": 131072, "glm": 131072, "ernie": 524160,
                    "kimi": 524288, "mistral": 524288}
        self.assertEqual(set(CIM_PROFILES), set(expected))
        for name, profile in CIM_PROFILES.items():
            cap = 131072 if name == "csa" else None
            v = expected[name]
            k = 512 if name in ("csa", "glm") else 2048
            self.assertEqual((profile.k, profile.rows, profile.slots), (k, 8, 4))
            self.assertEqual(visible(profile, 524288, cap), v)
            ids = select_ids(profile, [0] * v, 7)
            self.assertEqual(ids, tuple(range(v - k, v)))
            selected, local = mapped_ids(profile, 524288, ids, cap)
            self.assertEqual(selected, tuple(range(524288 - 2048, 524288)) if name == "glm" else ids)
            self.assertEqual(local, tuple(range(524288 - 128, 524288))
                             if name in ("csa", "ernie") else ())
            with self.assertRaises(ValueError):
                service(profile, [profile.max_entries + 1], appends=[0])
            with self.assertRaises(ValueError):
                cim_frame_ends(profile, profile.max_entries // 16 + 1, credits=136, latency=1)
        with self.assertRaises(ValueError):
            service(replace(PROFILES["ernie"], cim=True), [1], appends=[0])

    def test_budget_edges_and_consumer_mapping(self):
        for name, profile in CIM_PROFILES.items():
            k = profile.k
            for v in (0, 1, k - 1, k, k + 1):
                cap = v if name == "csa" else None
                n = (4 * v + 3 if k == 512 else v + (128 if name == "ernie" else 0))
                ids = select_ids(profile, range(v), 0)
                self.assertEqual(ids, tuple(range(max(0, v - k), v)) + (-1,) * max(0, k - v))
                selected, local = mapped_ids(profile, n, ids, cap)
                if name == "glm":
                    self.assertEqual(selected, tuple(range(4 * max(0, v - k), n)))
                else:
                    self.assertEqual(selected, ids[:min(v, k)])
                self.assertEqual(len(local), min(n, 128) if name in ("csa", "ernie") else 0)
        self.assertEqual(visible(CIM_PROFILES["csa"], 4000, 513), 513)
        self.assertEqual(visible(CIM_PROFILES["ernie"], 127), 0)

    def test_in_memory_merges(self):
        rng = random.Random(512)
        for p in (CIM_PROFILES["glm"], CIM_PROFILES["kimi"]):
            k = p.k
            for extra in (0, 1, 511, 512, 513, 1024, 1025):
                v = k + extra
                for scores in (range(v), [0.] * v, reversed(range(v))):
                    ids, writes = shortlist(p, scores)
                    self.assertIn(writes, (0, extra))
                    self.assertEqual(ids, tuple(range(writes, writes + k)))
                self.assertEqual(shortlist(p, reversed(range(v)))[1], 0)
                self.assertEqual(shortlist(p, [0., -0.] * (v // 2) + [0.] * (v % 2))[1], extra)
                work = service(p, [v], appends=[extra])
                full, tail = divmod(extra, 512)
                self.assertEqual((work.regular_merges, work.final_merges), (full, int(tail > 0)))
                self.assertEqual(work.stall_cycles, full * (3168 if k == 512 else 7776))
                tail_size = k + tail
                self.assertEqual(work.drain_cycles,
                                 32 * ((tail_size + 31) // 32 + 3) + 2 * tail_size if tail else 0)
            for row in range(8):
                scores = [rng.randrange(-4, 5) for _ in range(3*k + 1)]
                order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
                self.assertEqual(select_ids(p, scores, row), tuple(sorted(order[-k:])))
            # At k+480 the last keys are still in flight. One more group
            # launches before the raised cutoff rejects the remaining zeros.
            stream = [0] + [1]*(k-1) + [2] + [0]*600
            self.assertEqual(shortlist(p, stream)[1], 496)
            self.assertEqual(group_traces(p, [stream], [[len(stream)]])[0].appends, 496)
            with self.assertRaises(ValueError):
                shortlist(p, [1.] * k + [float("nan")])
            for malformed in (None, [], [-1], [True], [2]):
                with self.assertRaises(ValueError):
                    service(p, [k+1], appends=malformed)

    def test_watermark_and_last_group(self):
        for p in CIM_PROFILES.values():
            k = p.k
            first = k + 496
            bounds = [[k + 480], [first], [first + 1]]
            expected = [GroupTrace(0, (), (480,)), GroupTrace(0, (), (496,)),
                        GroupTrace(1, (496,), (1,))]
            self.assertEqual(group_traces(p, None, bounds), expected)
            tied = [1.0] * k + [1.0 - 2**-27] * 497
            self.assertEqual(group_traces(p, [tied], bounds), expected)
            with self.assertRaises(ValueError):
                group_traces(p, [[1] * k + [float("nan")]], [[k + 1]])
            # The second row crosses during the drain. The third stays live
            # below the watermark. All three must see their final candidate.
            data = [[0] * k + [-1] * skip + [1] * (497 - skip) for skip in (0, 16, 17)]
            limits = [first + 1] * 3
            trace, = group_traces(p, data, [limits])
            self.assertEqual(trace, GroupTrace(1, (496, 480), (1, 1, 480)))
            work = service(p, limits, trace=trace)
            def cost(n):
                return 32 * ((n + 31) // 32 + 3) + 2 * n
            self.assertEqual(work.stall_cycles, 48 + 9 + cost(first) + cost(k + 480))
            self.assertEqual(work.drain_cycles, 2 * cost(k + 1) + cost(k + 480))
            self.assertEqual((work.regular_merges, work.final_merges), (2, 3))

    def test_launch_on_crossing_edge(self):
        for p in CIM_PROFILES.values():
            pending = 3 if p.heads == 32 else 2
            # Exactly 479 writes before the decision. Admit every remaining
            # in-flight candidate and all 16 keys in the new group.
            skip = 496 - pending - 479
            stream = [0] * p.k + [-1] * skip + [1] * (513 - skip)
            bounds = [len(stream)]
            trace, = group_traces(p, [stream], [bounds])
            self.assertEqual(trace, GroupTrace(1, (495 + pending,), (1,)))
            service(p, bounds, trace=trace)
            for invalid in (GroupTrace(1, (496 + pending,), (1,)), GroupTrace(0, (480,), ()),
                            GroupTrace(1, (), (2,)), GroupTrace(1, (479,), (0,))):
                with self.assertRaises(ValueError):
                    service(p, bounds, trace=invalid)

    def test_group_rounding_and_matched_control(self):
        for p in (CIM_PROFILES["csa"], CIM_PROFILES["ernie"]):
            for tail in range(512):
                args = dict(profile=p, bounds=[p.k + 512 + tail], appends=[512 + tail])
                model = service(**args)
                slow = service(**args, split_ii=2)
                scalar = service(**args, split_ii=None)
                self.assertEqual(scalar.stall_cycles, 10 * (p.k + 512) + 136)
                self.assertEqual(slow.stall_cycles - model.stall_cycles, p.k + 512 - 32)
                self.assertEqual(scalar.drain_cycles, 10 * (p.k + tail) + 136 if tail else 0)
                if tail:
                    groups = len(range(0, p.k + tail, 32))
                    self.assertEqual(model.drain_cycles, 32 * (groups + 3) + 2 * (p.k + tail))
                    self.assertEqual(slow.drain_cycles - model.drain_cycles, 32 * (groups - 1))
            for ii in (True, 0, -1, 1.25):
                with self.assertRaises(ValueError):
                    service(p, [p.k + 1], appends=[1], split_ii=ii)

    def test_full_traffic_at_512ki(self):
        board = Board(170, 2000, 1, 1, 136, 100, 500, 6000, 1600)
        # Visits per eight rows, payload bytes, passes and CTA parts.
        checks = {"glm": (16396, 528, 1, 1), "csa": (5120, 584, 2, 2),
                  "kimi": (16384, 1152, 3, 3), "ernie": (17408, 1152, 4, 4),
                  "mistral": (16384, 656, 1, 1)}
        for name, p in CIM_PROFILES.items():
            visits, payload, passes, parts = checks[name]
            ends = cim_frame_ends(p, p.max_entries // 16, 500, 136)
            records, counts = tiles(p, 524288, [Demand(1, visits)] * 128, board,
                                    Scenario("cold", cold=True), ends, appends=[0] * 1024)
            self.assertEqual(service_waves(p, 170, True), (1024 * parts + 169) // 170)
            self.assertEqual(len(records), 128)
            self.assertEqual(counts["kv_bytes"], visits * 128 * payload * passes)
            # Each 16-key boundary is shared by at least two adjacent tiles.
            last = 8192 if p.k == 512 else (32760 if name == "ernie" else 32768)
            groups = (last * 128 - (8 * sum(range(16)) if p.k == 512 else 2 * sum(range(64))))
            self.assertEqual(counts["key_bytes"], 1088 * groups)
            joined, traffic = tiles(p, 524288, [Demand(1, visits)] * 128, board,
                                    Scenario("cold", cold=True), ends, join=True,
                                    traces=[GroupTrace(0, (), (0,) * 8)] * 128)
            for old, new in zip(records, joined):
                self.assertEqual(tuple(x - y for x, y in zip(old, new)), (0, 501, 32, 32))
            for key in ("scan_offer_bytes", "consumer_offer_bytes"):
                self.assertEqual(counts[key] - traffic[key], 128 * 32)
            delayed = 3 * p.frame_cycles - 34 + 1
            with self.assertRaisesRegex(ValueError, "consecutive key groups"):
                tiles(p, 524288, [Demand(1, visits)] * 128, replace(board, dram_cycles=delayed),
                      Scenario("cold", cold=True), cim_frame_ends(p, last, delayed, 136),
                      join=True, traces=[GroupTrace(0, (), (0,) * 8)] * 128)

            extra = [0] * 1024
            extra[0:2] = [512, 1]
            slower, totals = tiles(p, 524288, [Demand(1, visits)] * 128, board,
                                   Scenario("cold", cold=True), ends, appends=extra)
            self.assertEqual(slower[0][0] - records[0][0], 3168 if p.k == 512 else 7776)
            self.assertEqual(slower[0][1] - records[0][1], 3 * p.k + 130)
            self.assertEqual(totals["merges"], 2)
            self.assertEqual(slower[1:], records[1:])

    def test_four_slots_and_first_reuse(self):
        for p in CIM_PROFILES.values():
            frame = 16 * (p.heads // 2 + 4)
            for lag in (0, 1, frame):
                latency = 3 * frame - 34 + lag
                ends = cim_frame_ends(p, 5, latency, 136)
                self.assertEqual(ends[:5], (0, *(latency + 34 + i * frame for i in range(1, 5))))
                self.assertEqual(ends[5] - ends[4], frame + lag)
            with self.assertRaises(ValueError):
                cim_frame_ends(p, 1, 1, 135)
            with self.assertRaises(ValueError):
                dma_reference(p, 1, credits=136, latency=1)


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

    def test_full_board_and_request_crossover(self):
        # A request contains 128 tiles. At the same instant, 42 producers can
        # already be running the next one. No reader may combine those requests.
        records = ["10 1 0 0"] * 128
        parallel = self.run_case("170 2 128 8 1 1 0 1 1 10 10 1 1 128 0 0", records)
        serial = self.run_case("170 2 128 8 1 0 0 1 1 10 10 1 1 128 0 0", records)
        self.assertEqual((parallel["peak_scans"], serial["peak_scans"]), (170, 128))
        for result in (parallel, serial):
            self.assertEqual((result["first_consume"], result["completed_rows"]), (11, 2048))
            self.assertEqual(result["scan_cycles"], 2560)

    def test_native_grid_owns_last_wave(self):
        # Two grids of four CTAs on three SMs each occupy two full waves.
        # Reuse the three engines for a fourth request before any last reader.
        result = self.run_case("3 4 1 4 1 1 0 1 10 10 10 1 1 1 0 0", ["1 1 0 0"])
        self.assertEqual((result["cycles"], result["peak_slots"]), (82, 4))

    def test_replenishment_and_partial_packs(self):
        # A lone request cannot hide any preparation behind itself.
        one = self.run_case("1 1 1 4 1 1 1 3 1 4 4 1 1 1 5 0", ["2 1 8 0"])
        self.assertEqual((one["cycles"], one["completed_rows"]), (36, 12))
        self.assertEqual((one["scan_cycles"], one["peak_scans"]), (6, 1))
        for overlap in (0, 1):
            result = self.run_case(f"3 5 6 8 2 {overlap} 2 5 3 10 10 1 1 2 4 1",
                                   ["9 1 0 0", "1 2 1 2"] * 3)
            self.assertGreaterEqual(result["completed_rows"], 5 * 5 * 6 * 8)
            self.assertEqual(result["completed_rows"] % (6 * 8), 0)
            self.assertLessEqual(result["peak_slots"], 5 * 6 if overlap else 2)
