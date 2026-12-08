"""Synthetic differential checks. No device measurements or operator inputs."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import dependency as d
import hardware


class DependencyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "dependency.cu").write_bytes(d.SOURCE.read_bytes())
        (self.root / "check.log").write_text(d.DEVICE + "\n" + d.PASS + "\n")
        self.rows = []
        for (arm, n), name in d.ARMS.items():
            base, transition = {"register": (27, 42), "warm": (300, 48),
                                "oversized": (800, 54)}[name]
            for r in d.REPS:
                for span in d.SPANS:
                    ticks = n * base + (n // span) * transition + r
                    self.rows.append(dict(arm=arm, steps=n, span=span, rep=r, median_cycles=ticks,
                                          max_cycles=ticks+100, mhz=2500, registers=16,
                                          sms=170, validated=1))

    def write(self, rows):
        with (self.root / "probe.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=d.HEADER)
            writer.writeheader()
            writer.writerows(rows)

    def test_pairing_and_exclusion(self):
        self.write(self.rows)
        report = d.measure(self.root)
        self.assertAlmostEqual(report["arms"]["register"]["median_group"], 42)
        self.assertLess(report["arms"]["oversized"]["span3_median_ape"], 1e-10)
        for row in self.rows:
            if row["arm"] == "cg" or row["span"] == 3:
                row["median_cycles"] //= 2
        self.write(self.rows)
        db = hardware.database()
        before = hardware.values(db)
        d.import_stream(self.root, db)
        after = hardware.values(db)
        self.assertAlmostEqual(after.pop("warp_group"), 42)
        before.pop("warp_group")
        self.assertEqual(before, after)
        self.assertEqual(db["parameters"]["warp_group"]["category"], "B")
        self.assertIn("dependency/probe.csv", db["evidence"])
        self.assertGreater(d.measure(self.root)["arms"]["register"]["span3_median_ape"], 0.9)

    def test_reject_changed_inputs(self):
        for change in (dict(mhz="nan"), dict(arm="kernel"), dict(validated=0), dict(sms=169),
                       dict(median_cycles=0), dict(registers=40), dict(span=3), dict(max_cycles=1)):
            self.write([dict(self.rows[0], **change)] + self.rows[1:])
            with self.assertRaises(ValueError):
                d.measure(self.root)
        self.write(self.rows[1:])
        with self.assertRaises(ValueError):
            d.measure(self.root)
        self.write(self.rows)
        (self.root / "dependency.cu").write_text("different")
        with self.assertRaises(ValueError):
            d.measure(self.root)

    def test_warp_recurrence(self):
        h = dict(l2_latency=100, dram_latency=700, ffma_latency=4, warp_group=30)
        solo = d.stream_floor(20, 1, 2, 3, 0., h)
        tiled = d.stream_floor(5, 4, 2, 3, 0., h)
        self.assertEqual(solo - tiled, 15 * 30)
        self.assertEqual(tiled, 20 * (100 + 3 * 4) + 5 * 30)
        self.assertEqual(d.stream_floor(5, 4, 2, 3, .5, h) - tiled, 20 * 300)
        for args in ((0, 1, 2, 3, 0.), (1, 1, 1, 1, 1.1), (1, 1, 0, 1, 0.)):
            with self.assertRaises(ValueError):
                d.stream_floor(*args, h)


if __name__ == "__main__":
    unittest.main()
