import unittest

import hardware
from selection import ring, row, radix, sectors, tau_paths
from schema import Workload
from software import build


class Selector(unittest.TestCase):
    def test_prefix_placement(self):
        h = hardware.default()
        separate, chunks = tau_paths(h, [8192]*2049, 2050, False)
        prefix = 4*h["barrier"] + 2*h["prefix_latency"]
        self.assertEqual((chunks,separate[-1]),(2,2*prefix))
        self.assertEqual(separate[0],radix(h,8192,1024))
        for rows in (128,170):
            fused, chunks = tau_paths(h,[8192]*rows,170,True)
            self.assertEqual(chunks,1)
            self.assertEqual(fused[-1],prefix+h["barrier"]+(fused[0] if rows==170 else 0))

    def test_radix_pressure(self):
        h = hardware.default()
        self.assertGreater(radix(dict(h,mlp=32),8192,1024),radix(h,8192,1024))
        for b,q in ((2,64),(2,256)):
            g = {x.name:x for x in build(Workload(b,q,262144),h)}
            tau = g["tau_0"]
            threads = 384 if b*q<=170 else 1024
            self.assertEqual(tau.stats["tau_valid_updates"],threads*b*q)
            self.assertEqual(tau.work["shuffle"],b*q*20 + 5*(threads//32+1))
            self.assertEqual(len(tau.cta_cycles),tau.ctas)
    def test_lane_tails(self):
        for n in (512, 513, 1023, 1024, 1025, 4095, 4096, 6143, 6144, 20480):
            if n <= 512:
                self.assertEqual(sectors(n), (0,0,0,0))
                continue
            # Independent enumeration of the instructions issued per lane.
            per = ((n+1023)//1024)*32
            refs = [0,0]
            addresses = set()
            for lane in range(32):
                start, stop = min(n,lane*per), min(n,(lane+1)*per)
                for i in range(start,stop,32):
                    length = min(stop-i,32)
                    addresses.update(x//8 for x in range(i,i+length))
                    refs[0] += len(range(i,i+length-3,4)) + length%4
                    refs[1] += 8 if length==32 else length
            sample = {i*(n//512)//8 for i in range(512)} if n>=4096 else set()
            self.assertEqual(sectors(n), (len(sample), *refs, len(addresses)))
        self.assertEqual(sectors(6144), (512,1536,1536,768))

    def test_scratch_footprint(self):
        h = hardware.default()
        n = next(x for x in build(Workload(2,64,24576),h) if x.name == "resident_1")
        sample, sweeps = (t for t in n.traffic if t.tag == "scratch" and not t.write)
        self.assertTrue(sample.scattered)
        self.assertEqual(sample.size,128*512*32)
        self.assertEqual(sweeps.size,32*n.stats["resident_sweep_sectors"])
        self.assertGreater(n.stats["resident_sweep_references"],n.stats["resident_sweep_sectors"])
        self.assertGreater(row(dict(h,mlp=32),6144),row(h,6144))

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
