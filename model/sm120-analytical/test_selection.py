import unittest

import hardware
from selection import ring, row, radix
from schema import Workload
from software import build


class Selector(unittest.TestCase):
    def test_claimers_and_release(self):
        self.assertEqual(ring([5], [(10,30)], 1), (35,0))
        self.assertEqual(ring([5,5], [(10,30),(1,1)], 1), (41,30))
        self.assertEqual(ring([5,5], [(10,30),(1,1)], 2), (35,0))
        # Three warps can claim the first three jobs. The fourth waits for
        # one of them. The pair holds its buffer through the later return.
        self.assertEqual(ring([1,1,1], [(10,10),(10,10),(1,1)], 2), (21,9))

    def test_dependencies_and_chunks(self):
        h = hardware.default()
        self.assertGreater(row(h,4096), row(h,2048))
        self.assertGreater(radix(h,512,1024,finalize=True,visible=65536),radix(h,512,1024))
        graph = build(Workload(2,64,262144),h)
        d = {n.name:n for n in graph}
        self.assertFalse(d["tau_0"].launch)
        self.assertGreater(d["tau_0"].floor, 4*h["prefix_latency"])
        self.assertGreater(d["finalize_0"].floor, 6*h["prefix_latency"])
        self.assertEqual(d["resident_1"].floor, 0)
