"""Preflight checks for input isolation, boundary accounting and score math."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from score import Score, summarize, quantile, write, read, category
from real_predict import get_times
from boundary import convert
from geometry import split


class ValidationTests(unittest.TestCase):
    def test_signed_and_zero(self):
        obj=Score()
        for obs,pred in [(-20,-18),(0,40),(4,2)]:
            obj.add(dict(case="a",mode="joint"),"M5","dr",pred,obs,["all"],"cluster")
        stats=summarize(obj.points)
        self.assertEqual(stats["mape"],30)
        self.assertEqual(stats["zero"],1)
        self.assertEqual(stats["mpe"],-20)
        self.assertEqual(stats["maximum"],40)
        self.assertEqual(quantile(range(1,21)),19)

    def test_solo_whitelist(self):
        rows=[dict(case="one",mode=m,i_ns=1,a_ns=2,pilot_i_ns=3,pilot_a_ns=4)
              for m in ("I","A","control_I")]
        design={"one":[dict(case="one",mode="I")]}
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"times.csv"
            write(p,rows)
            self.assertEqual(get_times(p,design)["one"]["A"],2)
            for bad in (rows+[dict(rows[1],mode="AI")],rows+[rows[0]],
                        [dict(r,dr=0) for r in rows],[dict(rows[0],pilot_i_ns=6),*rows[1:]]):
                write(p,bad)
                with self.assertRaises(ValueError):
                    get_times(p,design)

    def test_queue_boundary(self):
        with TemporaryDirectory() as tmp:
            a,b,c=[Path(tmp)/p for p in ("a","b","c")]
            r=dict(case="a",mode="minus25",variant="M5",lag_ns=-2,i_ns=12,a_ns=8,
                   elapsed_ns=14,overlap_ns=6)
            write(a,[r])
            write(b,[dict(r,lag_ns=-8,elapsed_ns=20,overlap_ns=0)])
            convert(b,a,c)
            p=read(c)[0]
            self.assertEqual(float(p["i_ns"]),18)
            self.assertEqual(float(p["elapsed_ns"]),20)
            self.assertEqual(float(p["overlap_ns"]),0)
            self.assertEqual(int(p["lag_ns"]),-2)

    def test_split_tail(self):
        s=split(Path(__file__).with_name("real.cpp").read_text())
        self.assertIn("int odd=(fan-lo+1)/2",s)
        for n in (2,8,128):
            for lo in range(n):
                odds=sum(j%2 for j in range(lo,n))
                self.assertEqual(odds,(n-lo+1)//2)

    def test_partition(self):
        self.assertEqual([category(m) for m in ("I","A","IA","AI","joint","minus25",
                           "control_I","control_minus75")],
                         ["I","A","serial","serial","concurrent","concurrent","control_I","control"])


if __name__=="__main__":
    unittest.main()
