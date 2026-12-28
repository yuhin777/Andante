"""Back-to-back SM120 dot issue and the paced half-group DMA contract."""

import unittest

from sm120.model.frontend.dma import continuous_halves
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES


class TestContinuous(unittest.TestCase):
    def test_ordered_adder_tail(self):
        for p in CONTINUOUS_PROFILES.values():
            self.assertEqual(p.tail_cycles, 49)
            step = p.heads // 2
            for gap in range(step + 1):
                occupied = range(gap + 4, gap + step)
                grant = next(t for t in range(8, 2 * step + 1) if t not in occupied)
                self.assertEqual(p.score_tail(gap), 29 + 1 + grant + 4 + 7)
            with self.assertRaises(ValueError):
                p.score_tail(-1)

    def test_first_legal_reuse_and_pacing(self):
        for name, limit in (("kimi", 891), ("ax", 1803)):
            p = CONTINUOUS_PROFILES[name]
            step = p.heads // 2
            for latency in (1, 852, limit, limit + 1, limit + 13):
                halves = list(continuous_halves(p, 13, latency, 136))
                for h, burst in enumerate(halves):
                    slip = h // 8 * max(0, latency - limit)
                    self.assertEqual(burst.issue, h * 8 * step + slip)
                    self.assertEqual(burst.prefetch, burst.issue + latency + 17)
                    self.assertEqual(burst.low, burst.prefetch + 3)
                    self.assertEqual(burst.release, burst.low + 7 * step)
                    if h >= 8:
                        self.assertGreater(burst.issue, halves[h - 8].release)

    def test_fixed_service_has_no_bank_conflicts(self):
        for name in ("glm", "csa"):
            p = CONTINUOUS_PROFILES[name]
            step = p.heads // 2
            ports = set()
            for h, burst in enumerate(continuous_halves(p, 16, 852, 136)):
                writes = range(burst.issue + 852, burst.issue + 852 + 17)
                reads = [burst.low + i * step - 3 for i in range(8)]
                for edge in (*writes, *(t + j for t in reads for j in range(3))):
                    port = (h % 4, edge)
                    self.assertNotIn(port, ports)
                    ports.add(port)

    def test_invalid_inputs(self):
        p = CONTINUOUS_PROFILES["csa"]
        defaults = dict(groups=1, latency=1, credits=136)
        for change in (dict(groups=p.max_entries // 16 + 1), dict(groups=-1),
                       dict(credits=135), dict(credits=137), dict(latency=0), dict(latency=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(continuous_halves(p, **(defaults | change)))
