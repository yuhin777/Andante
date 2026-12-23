"""The SRAM-CIM indexer and joined request traffic."""

from dataclasses import replace
import random
import unittest

from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.prefill import (
    CIM_PROFILES, GroupTrace, group_traces, mapped_ids, service, shortlist, visible,
)
from sm120.model.prefill import Board, service_waves, tiles


class TestCim(unittest.TestCase):
    def test_final_tile_at_1mi(self):
        n = 1048576
        for name, p in CIM_PROFILES.items():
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

            # All candidates pass. Group counts can reach 2**16 exactly.
            trace, = group_traces(p, None, [bounds])
            self.assertEqual(trace.appends, sum(bounds) - 8 * p.k)
            work = service(p, bounds, trace=trace)
            self.assertEqual(work.groups, v // 16)
            self.assertGreater(work.stall_cycles, 0)

    def test_all_profiles_and_id_limits(self):
        expected = {"csa": 131072, "glm": 131072, "ernie": 524160,
                    "kimi": 524288, "mistral": 524288, "ax": 524288, "dots_bf": 524288}
        self.assertEqual(set(CIM_PROFILES), set(expected))
        for name, profile in CIM_PROFILES.items():
            cap = 131072 if name == "csa" else None
            v = expected[name]
            k = 512 if name in ("csa", "glm") else 2048
            self.assertEqual((profile.k, profile.rows, profile.slots), (k, 8, 4))
            self.assertEqual(visible(profile, 524288, cap), v)
            ids, _ = shortlist(profile, [0] * v)
            self.assertEqual(ids, tuple(range(v - k, v)))
            selected, local = mapped_ids(profile, 524288, ids, cap)
            self.assertEqual(selected, tuple(range(524288 - 2048, 524288)) if name == "glm" else ids)
            self.assertEqual(local, tuple(range(524288 - 128, 524288))
                             if name in ("csa", "ernie") else ())
            with self.assertRaises(ValueError):
                service(profile, [profile.max_entries + 1], trace=GroupTrace(0, (), (0,)))
            with self.assertRaises(ValueError):
                cim_frame_ends(profile, profile.max_entries // 16 + 1, credits=136, latency=1)
        with self.assertRaises(ValueError):
            service(replace(CIM_PROFILES["ernie"], rows=4), [1], trace=GroupTrace(0, (), (0,)))

    def test_budget_edges_and_consumer_mapping(self):
        for name, profile in CIM_PROFILES.items():
            k = profile.k
            for v in (0, 1, k - 1, k, k + 1):
                cap = v if name == "csa" else None
                n = (4 * v + 3 if k == 512 else v + (128 if name == "ernie" else 0))
                ids, _ = shortlist(profile, range(v))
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
            for _ in range(8):
                scores = [rng.randrange(-4, 5) for _ in range(3*k + 1)]
                order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
                self.assertEqual(shortlist(p, scores)[0], tuple(sorted(order[-k:])))
            # At k+480 the last keys are still in flight. One more group
            # launches before the raised cutoff rejects the remaining zeros.
            stream = [0] + [1]*(k-1) + [2] + [0]*600
            self.assertEqual(shortlist(p, stream)[1], 496)
            self.assertEqual(group_traces(p, [stream], [[len(stream)]])[0].appends, 496)
            with self.assertRaises(ValueError):
                shortlist(p, [1.] * k + [float("nan")])
            for malformed in (None, GroupTrace(0, (), ()), GroupTrace(0, (), (-1,)),
                              GroupTrace(0, (), (True,)), GroupTrace(0, (), (2,))):
                with self.assertRaises(ValueError):
                    service(p, [k + 1], trace=malformed)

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
            # One group stop with 496 excesses, followed by a partial final merge.
            for tail in range(497):
                args = dict(profile=p, bounds=[p.k + 496 + max(tail, 1)],
                            trace=GroupTrace(1, (496,), (tail,)))
                model = service(**args)
                slow = service(**args, split_ii=2)
                scalar = service(**args, split_ii=None)
                self.assertEqual(scalar.stall_cycles, 48 + 9 + 10 * (p.k + 496) + 136)
                self.assertEqual(slow.stall_cycles - model.stall_cycles, p.k + 512 - 32)
                self.assertEqual(scalar.drain_cycles, 10 * (p.k + tail) + 136 if tail else 0)
                if tail:
                    groups = len(range(0, p.k + tail, 32))
                    self.assertEqual(model.drain_cycles, 32 * (groups + 3) + 2 * (p.k + tail))
                    self.assertEqual(slow.drain_cycles - model.drain_cycles, 32 * (groups - 1))
            for ii in (True, 0, -1, 1.25):
                with self.assertRaises(ValueError):
                    service(p, [p.k + 1], trace=GroupTrace(0, (), (1,)), split_ii=ii)

    def test_full_traffic(self):
        for length in (524288, 1048576):
            with self.subTest(length=length):
                self.check_full_traffic(length)

    def check_full_traffic(self, length):
        board = Board(170, 3000, 1, 1, 136, 100, 500, 6000, 1600)
        # Visits per eight rows, payload bytes, passes and CTA parts.
        checks = {"glm": (16396, 528, 1, 1), "csa": (5120, 584, 2, 2),
                  "kimi": (16384, 1152, 3, 3), "ernie": (17408, 1152, 4, 4),
                  "mistral": (16384, 656, 1, 1), "ax": (16384, 656, 1, 1),
                  "dots_bf": (16384, 1152, 4, 4)}
        for name, p in CIM_PROFILES.items():
            visits, payload, passes, parts = checks[name]
            ends = cim_frame_ends(p, p.max_entries // 16, 500, 136)
            traces = [GroupTrace(0, (), (0,) * 8)] * 128
            records, counts = tiles(p, length, [visits] * 128, board, ends, traces=traces)
            self.assertEqual(service_waves(p, 170), (1024 * parts + 169) // 170)
            self.assertEqual(len(records), 128)
            self.assertEqual(counts["kv_bytes"], visits * 128 * payload * passes)
            if name in ("ax", "dots_bf"):
                heads = 64 if name == "ax" else 128
                other = 1024 * (heads * 2 * (576 + 512) + 4 * 2048)
                self.assertEqual(counts["consumer_offer_bytes"], counts["kv_bytes"] + other)
            # Each 16-key boundary is shared by at least two adjacent tiles.
            last = length // 64 if p.k == 512 else (length - (128 if name == "ernie" else 0)) // 16
            groups = last * 128 - (8 * sum(range(16)) if p.k == 512 else 2 * sum(range(64)))
            self.assertEqual(counts["key_bytes"], 1088 * groups)
            with self.assertRaisesRegex(ValueError, "Direct-fill schedule"):
                tiles(p, length, [visits] * 128, board, ends[:last], traces=traces)
            # Writers retire after export and visibility. The scheduler charges the join.
            self.assertEqual(records[0][1], 48 + 9 + 2 * 8 * p.k + board.dram_cycles)
            query = 8 * (p.heads // 16) * 1152
            output = 8 * p.k * 4
            self.assertEqual(counts["scan_offer_bytes"], 1088 * groups + 128 * (query + output))
            delayed = 3 * p.frame_cycles - 34 + 1
            with self.assertRaisesRegex(ValueError, "consecutive key groups"):
                tiles(p, length, [visits] * 128, replace(board, dram_cycles=delayed),
                      cim_frame_ends(p, last, delayed, 136), traces=traces)

            traces[0] = GroupTrace(1, (496,), (1,) + (0,) * 7)
            slower, totals = tiles(p, length, [visits] * 128, board, ends, traces=traces)
            self.assertEqual(slower[0][0] - records[0][0], 48 + 9 + 3 * p.k + 1600)
            self.assertEqual(slower[0][1] - records[0][1], 3 * p.k + 130)
            self.assertEqual(totals["merges"], 2)
            self.assertEqual(slower[1:], records[1:])
