"""Direct-fill ring, first legal reuse edge and fixed-latency key service."""

import unittest

from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.prefill import CIM_PROFILES


class TestDma(unittest.TestCase):
    def test_four_slots_and_first_reuse(self):
        for p in CIM_PROFILES.values():
            frame = 16 * (p.heads // 2 + 4)
            for lag in (0, 1, frame):
                latency = 3 * frame - 34 + lag
                ends = cim_frame_ends(p, 5, latency, 136)
                self.assertEqual(ends[:5], (0, *(latency + 34 + i * frame for i in range(1, 5))))
                self.assertEqual(ends[5] - ends[4], frame + lag)

    def test_isolated_prefixes_match_ring_wraps(self):
        for p in CIM_PROFILES.values():
            for latency in (1, 4 * p.frame_cycles):
                ends = cim_frame_ends(p, 17, latency, 136)
                for groups in range(18):
                    self.assertEqual(cim_frame_ends(p, groups, latency, 136), ends[:groups + 1])

    def test_invalid_inputs(self):
        p = CIM_PROFILES["csa"]
        defaults = dict(groups=1, latency=1, credits=136)
        for change in (dict(groups=p.max_entries // 16 + 1), dict(groups=-1),
                       dict(credits=135), dict(credits=137), dict(latency=0), dict(latency=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cim_frame_ends(p, **(defaults | change))
