"""Back-to-back SM120 dot issue and the paced half-group DMA contract."""

from dataclasses import replace
import unittest

from sm120.model.frontend.dma import cim_frame_ends, continuous_halves
from sm120.model.frontend.prefill import (
    CIM_PROFILES, CONTINUOUS_PROFILES, GroupTrace, group_traces, pause_cycles,
    service, shortlist,
)
from sm120.model.prefill import Board, tiles


class TestContinuous(unittest.TestCase):
    def test_adder_and_registered_stop(self):
        self.assertEqual(CIM_PROFILES.keys(), CONTINUOUS_PROFILES.keys())
        for name, p in CONTINUOUS_PROFILES.items():
            base = CIM_PROFILES[name]
            self.assertEqual(replace(base, continuous=True), p)
            self.assertEqual(base.tail_cycles, 48)
            self.assertEqual(p.tail_cycles, 49)
            step = p.heads // 2
            self.assertEqual(p.frame_cycles, 16 * step)
            self.assertEqual(base.frame_cycles, p.frame_cycles + 64)
            for gap in range(step + 1):
                occupied = range(gap + 4, gap + step)
                grant = next(t for t in range(8, 2 * step + 1) if t not in occupied)
                self.assertEqual(p.score_tail(gap), 29 + 1 + grant + 4 + 7)
            for r in range(8):
                # Count arrivals on or after the new group's first low issue.
                pending = sum(-1 - i * step + p.score_tail(0) - 7 + r >= 0 for i in range(16))
                self.assertEqual(pending, 4 if step == 16 else 3)
                self.assertEqual(p.pending, pending)
            with self.assertRaises(ValueError):
                p.score_tail(-1)
            with self.assertRaises(ValueError):
                cim_frame_ends(replace(base, continuous=1), 1, 852, 136)

    def test_old_pause_moves_without_changing_winners(self):
        for name, skip, merged in (("glm", 13, 499), ("ernie", 14, 498)):
            p, base = CONTINUOUS_PROFILES[name], CIM_PROFILES[name]
            scores = [1] * p.k + [0] * skip + [1] * (528 - skip)
            end = [len(scores)]
            self.assertEqual(shortlist(p, scores), shortlist(base, scores))
            for variant, at, extra in ((base, 496, merged - 16), (p, 512, merged)):
                pauses = []
                trace, = group_traces(variant, [scores], [end], pauses_at=pauses)
                self.assertEqual(pauses, [((p.k + at) // 16, (extra,))])
                self.assertEqual(trace, GroupTrace(1, (extra,), (528 - at,)))
                n = p.k + extra
                work = service(variant, end, trace=trace)
                self.assertEqual(work.stall_cycles,
                                 variant.tail_cycles + 9 + 32 * ((n + 31) // 32 + 3) + 2 * n)
            with self.assertRaises(ValueError):
                service(p, end, trace=GroupTrace(1, (merged + 1,), (0,)))

    def test_first_legal_reuse_and_pacing(self):
        for name, limit in (("kimi", 891), ("ax", 1803)):
            p = CONTINUOUS_PROFILES[name]
            for latency in (1, 852, limit, limit + 1, limit + 13):
                ends = cim_frame_ends(p, 13, latency, 136)
                self.assertEqual(ends[0], 0)
                for g in range(1, 14):
                    # Every eight halves the same subslot returns to service.
                    slip = (g - 1) // 4 * max(0, latency - limit)
                    self.assertEqual(ends[g], latency + 20 + g * p.frame_cycles + slip)
            self.assertEqual(cim_frame_ends(p, 65536, 852, 136)[-1],
                             872 + 65536 * p.frame_cycles)
            with self.assertRaisesRegex(ValueError, "DMA gap"):
                list(continuous_halves(p, 10, limit + 1, 136, pauses={6: 4000}))

    def test_pacing_freezes_at_first_low_and_retains_prefetch(self):
        for name in ("glm", "csa"):
            p = CONTINUOUS_PROFILES[name]
            step = p.heads // 2
            d = 8 * step
            stops = {4: pause_cycles(p, [480]), 5: pause_cycles(p, [496, 480])}
            # Include a burst starting exactly on a stop edge and one already
            # in flight a single edge earlier. Neither may lose its phase.
            for latency in (852, 2 * d - 20, 2 * d - 19, 57 * step - 21):
                halves = list(continuous_halves(p, 12, latency, 136, pauses=stops))
                ports = set()
                for h, burst in enumerate(halves):
                    before = sum(n for g, n in stops.items() if 2 * g < h)
                    deferred = sum(n for g, n in stops.items() if 2 * g * d + latency + 20 <= h * d)
                    held = stops.get(h // 2, 0) if h % 2 == 0 else 0
                    self.assertEqual(burst.issue, h * d + deferred)
                    self.assertEqual(burst.prefetch, h * d + latency + 17 + before)
                    self.assertEqual(burst.low, burst.prefetch + 3 + held)
                    self.assertEqual(burst.release, burst.low + 7 * step)
                    if h >= 8:
                        self.assertGreater(burst.issue, halves[h - 8].release)
                    writes = range(burst.issue + latency, burst.issue + latency + 17)
                    reads = [burst.prefetch] + [burst.low + i * step - 3 for i in range(1, 8)]
                    for edge in (*writes, *(t + j for t in reads for j in range(3))):
                        port = (h % 4, edge)
                        self.assertNotIn(port, ports)
                        ports.add(port)

    def test_full_request_charges_startup_and_rejects_unmodeled_gaps(self):
        p = CONTINUOUS_PROFILES["kimi"]
        board = Board(170, 2730, 1, 1, 136, 100, 852, 6000, 1600)
        visits = [8 * 2048] * 128
        descending = [GroupTrace(0, (), (0,) * 8)] * 128

        def run(profile, latency=852, schedule_latency=None):
            ends = cim_frame_ends(profile, 8192, schedule_latency or latency, 136)
            return tiles(profile, 131072, visits, replace(board, dram_cycles=latency),
                         ends, traces=descending)

        old, before = run(CIM_PROFILES[p.name])
        new, after = run(p)
        self.assertEqual(before, after)
        self.assertEqual(old[-1][0] - new[-1][0], 34 - 20 + 8192 * 64)
        self.assertEqual(new[-1][1], old[-1][1] + 1)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            run(p, 892)
        with self.assertRaisesRegex(ValueError, "startup"):
            run(p, 892, 852)
