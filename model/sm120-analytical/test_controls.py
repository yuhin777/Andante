"""Validate controls without opening a GPU measurement or any blind data."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import controls as c
import hardware


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.hw = hardware.default()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv, self.log = Path(folder.name) / "data.csv", Path(folder.name) / "run.log"
        self.log.write_text(c.DEVICE + "\n" + c.PASS + "\n")

    def write(self, change=None):
        with self.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, c.HEADER)
            writer.writeheader()
            for i, cfg in enumerate(c.CASES):
                for rep in range(c.REPS):
                    aux = cfg["competitor"] != "none"
                    row = dict({k: cfg[k] for k in c.AXES}, **c.counts(cfg), rep=rep,
                               elapsed_us=3 + aux, aux_us=5 if aux else 0, registers=36)
                    if change and not (i or rep):
                        row.update(change)
                    writer.writerow(row)

    def test_reject_other_address_recipes(self):
        for cfg in (dict(c.CASES[0], locality="permuted"),
                    dict(c.CASES[0], locality="random", working_set_mib=12)):
            with self.assertRaises(c.Unsupported):
                c.predict(cfg, self.hw)
            with self.assertRaises(c.Unsupported):
                c.counts(cfg)

    def test_full_matched_family(self):
        self.write()
        report = c.evaluate(self.csv, self.log, self.hw)
        self.assertEqual(report["elapsed"]["count"], 432)
        self.assertEqual(report["slowdown"]["count"], 288)
        self.assertEqual(report["by_competitor"]["memory"]["count"], 144)
        self.assertEqual(report["directions"]["competitor"]["significant"], 288)
        self.assertEqual(report["directions"]["depth"]["significant"], 0)
        self.assertTrue(all(x["measured_ratio"] == 4 / 3 for x in report["slowdowns"]))
        self.assertTrue(all(len(x["times"]["elapsed"]) == 9 for x in report["observations"]))

    def test_reject_unpaired_or_invalid(self):
        for bad in (dict(rep=1), dict(tile=32), dict(words=7), dict(validated=0),
                    dict(elapsed_us="nan"), dict(overlap_sms=3), dict(sectors=1)):
            self.write(bad)
            with self.assertRaises(ValueError):
                c.load(self.csv, self.log)
        self.write()
        data = self.csv.read_text().splitlines()
        self.csv.write_text("\n".join(data[:-1]))
        with self.assertRaises(ValueError):
            c.load(self.csv, self.log)
        self.log.write_text("PASS\n")
        with self.assertRaises(ValueError):
            c.load(self.csv, self.log)

    def test_address_and_sector_conservation(self):
        for cfg in c.CASES:
            estimate = c.predict(cfg, self.hw)
            self.assertGreater(estimate["elapsed_us"], 0)
            self.assertEqual(len(estimate["demands"]), 1 + (cfg["competitor"] != "none"))
            for i, d in enumerate(estimate["demands"]):
                counts = c.counts(cfg)
                read = counts["aux_sectors" if i else "sectors"]
                req = d["requests"]
                self.assertEqual(read, req.get("reads", 0))
                self.assertEqual(read, sum(req.get(k, 0) for k in ("misses", "hits", "merges")))
                self.assertEqual(req["stores"], 4 * 170 * cfg["warps"])
        for n in (16 << 18, 256 << 18):
            self.assertEqual(len({((x * 2654435761 + 1013904223) % n) // 8
                                  for x in range(32)}), 32)

    def test_shared_resource_sensitivity(self):
        cfg = dict(c.CASES[0], tile=128, intensity=8, depth=4, warps=8, locality="contiguous")
        narrow = dict(self.hw, fabric_bw=100)
        solo = c.predict(cfg, narrow)["elapsed_us"]
        busy = c.predict(dict(cfg, competitor="memory"), narrow)["elapsed_us"]
        self.assertAlmostEqual(busy / solo, 2)
        self.assertLess(c.predict(cfg, self.hw)["elapsed_us"], solo)
        # A long compute tail cannot extend the measured foreground interval.
        pair = c.predict(dict(cfg, competitor="compute"), self.hw)
        self.assertLess(pair["elapsed_us"] * self.hw["mhz"],
                        max(pair["demands"][1]["local"].values()) * 2)


if __name__ == "__main__":
    unittest.main()
