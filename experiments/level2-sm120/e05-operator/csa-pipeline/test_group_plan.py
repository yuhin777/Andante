"""Host geometry and physical event accounting, without a device."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from calibration.wave_report import summarize


CXX = os.environ.get("CXX", "c++")


class GroupPlan(unittest.TestCase):
    @unittest.skipUnless(shutil.which(CXX), "requires a host C++17 compiler")
    def test_driver_geometry(self):
        source = r"""
#include "group_plan.hpp"
#include <cassert>
int main() {
  auto fixed = csa::group_plan(1024, 84, 2, nullptr);
  assert(fixed.size() == 13 && fixed.back().start == 1008 && fixed.back().packing == 1);
  auto head = csa::group_plan(1024, 84, 2, "16,84,84,84,84,84,84,84,84,84,84,84,84");
  assert(head.size() == 13 && head.front().packing == 1 && head.back().start == 940);
  auto split = csa::group_plan(6, 2, 2, "1,2,1,2");
  assert(split[2].start == 3 && split[2].packing == 1 && split[3].packing == 2);
  assert(csa::bank_stride(head) == 84);
  assert(csa::bank_stride(csa::group_plan(42, 42, 1, nullptr)) == 83);
  assert(csa::bank_stride(csa::group_plan(168, 168, 4, nullptr)) == 168);
  for (int a : {1, 2}) for (int b : {1, 2})
    for (int n = 1; n <= 42*a; ++n) for (int m = 1; m <= 42*b; ++m) {
      const int stride = csa::bank_stride({{0, n, a}, {n, m, b}});
      int owners[84];
      std::fill_n(owners, 84, -1);
      for (int i = 0; i < n; ++i) owners[2*(i/a) + (i%a)] = i;
      for (int j = 0; j < m; ++j) {
        const int pair = 2*(j/b) + (j%b);
        assert(csa::descriptor_index(j, b) == pair && pair < stride && stride <= 84);
        const int owner = csa::refill_owner(j, b, n, a);
        assert(owner >= 0 && owner < n);
        assert(owner == (owners[pair] < 0 ? j%n : owners[pair]));
      }
    }
  for (const char *p : {"", "0,2", "2,", "1, 1", "1,1,1", "1,,1", "1", "3", "-1", "999999999999999"}) {
    try { csa::group_plan(2, 2, 2, p); return 1; }
    catch (const std::invalid_argument &) {}
  }
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "plan"
            subprocess.run([CXX, "-std=c++17", "-I", str(Path(__file__).resolve().parent),
                            "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True)

    def test_wave_accounting(self):
        rows = [dict(sample=i, group=g, start=start, rows=n, full_us=78+i, marked_us=100,
                     prep_us=10, index_us=15, map_us=1, attention_us=14)
                for i in range(21) for g, (start, n) in enumerate([(0, 42), (42, 43), (85, 939)])]
        r = summarize(rows, 84)
        self.assertEqual(r["median"]["full_us"], 88)
        self.assertEqual([g["waves"] for g in r["groups"]], [1, 2, 23])
        for key, value in (("start", 1), ("index_us", 25), ("full_us", float("nan")), ("rows", 45)):
            with self.assertRaises(ValueError):
                summarize([dict(rows[0], **{key: value})] + rows[1:], 84)
        with self.assertRaises(ValueError):
            summarize(rows[3:], 84)
