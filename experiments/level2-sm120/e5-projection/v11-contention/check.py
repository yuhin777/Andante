"""Unit checks on units, constraints, causal inputs and sensitivity boundaries."""
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from proxy import releases, get_times, stage as stage_proxy
from stage import HERE, stage


class Contention(unittest.TestCase):
    def test_release(self):
        t = dict(pi=161, pa=97, A=100)
        edges = [(0, .1), (.2, .7), (.8, 1)]
        self.assertEqual(releases(25, t, edges, True), (40,0))
        self.assertEqual(releases(-25, t, edges, True), (-24,46))
        self.assertEqual(releases(-25, t, edges, False), (-24,0))
        self.assertEqual(releases(-15, t, edges, True), (-14,0))

    def test_reject_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = Path(tmp)/"solo.csv"
            design = {"x":[{"case":"","mode":""}]}
            for field, mode in (("i_ns","joint"), ("overlap_ns","A")):
                x.write_text(f"case,mode,{field}\nx,{mode},100\n")
                with self.assertRaises(ValueError):
                    get_times(x, design)

    def test_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            stage(path/"grid")
            stage_proxy(path/"native")
            with self.assertRaises(FileExistsError):
                stage_proxy(path/"native")
            source = path/"invariants.cpp"
            source.write_text(r'''
#include "coincidence.hpp"
#include <cassert>
#include <cmath>
int main() {
  using C = Coincidence;
  using Rate = std::pair<double,double>;
  // No further latency when one client is absent or service is hard-limited.
  assert(C::bound({1,1},0,0,.5,.1,1)==Rate(1,1));
  assert(C::bound({.1,.1},.8,.5,.7,.9,1)==Rate(.1,.1));
  for (double x : {0.,.2,1.,2.})
    for (double y : {0.,.1,.7,4.})
      for (double a : {0.,.5,1.,3.})
        for (double b : {0.,.4,.9,7.}) {
          double p=C::exposure(x,y,a,b);
          assert(p>=0 && p<=1 && p==C::exposure(a,b,x,y));
          assert(p==std::max(C::exposure(x,y,a,b,1),C::exposure(x,y,a,b,2)));
          auto h=Rate(.65,.3);
          assert(C::bound(h,x,y,a,b,0)==h);
          auto i=C::bound(h,x,y,a,b,.5), j=C::bound(h,x,y,a,b,1);
          assert(j.first<=i.first && i.first<=h.first);
          assert(j.second<=i.second && i.second<=h.second);
        }
  assert(std::abs(C::bound({1,1},.5,0,.5,0,.5).first-1./1.125)<1e-12);
}''')
            args = shlex.split(os.environ.get("CXX","c++"))+shlex.split(os.environ.get("CXXFLAGS",""))
            subprocess.run([*args,"-std=c++17","-I",HERE,source,"-o",path/"test"],check=True)
            subprocess.run([path/"test"],check=True)


if __name__=="__main__":
    unittest.main()
