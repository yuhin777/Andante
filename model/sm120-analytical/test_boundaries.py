"""Independent interval arithmetic and launch-boundary checks."""
import unittest

from kernels import group
from pdl_check import coverage
from schema import Node


class Boundaries(unittest.TestCase):
    def test_nested_and_partial(self):
        x = coverage([("a",1,10), ("b",3,3), ("c",8,5), ("d",16,2)])
        self.assertEqual((x["span_us"], x["union_us"], x["overlap_us"], x["sum_us"]), (17,14,6,20))
        self.assertEqual([y["exposed_us"] for y in x["launches"]], [10,0,2,2])

    def test_adjacent(self):
        x = coverage([("a",0,8), ("b",8,2)])
        self.assertEqual(x["overlap_us"], 0)
        self.assertEqual(x["union_us"], 10)

    def test_invalid(self):
        for rows in [[("x",3,1),("y",0,2)], [("x",0,float("nan"))], [("x",0,-1)]]:
            with self.assertRaises(ValueError):
                coverage(rows)

    def test_grid_and_fusion(self):
        nodes = [Node("sample_0", "index"), Node("tau_0","index",launch=False),
                 Node("counter_zero","index",engine="control"), Node("scan_0","index")]
        timeline = {n.name:{"cycles":t} for n,t in zip(nodes,(900,100,400,700),strict=True)}
        h = dict(launch=200, mhz=1000)
        g = group(nodes,timeline,h)
        self.assertEqual([x["predicted_us"] for x in g], [1,.7])
        self.assertEqual(g[0]["parts"], ["sample_0","tau_0"])
