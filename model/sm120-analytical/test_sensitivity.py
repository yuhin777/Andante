"""Regression checks for the development audit. No measurement files."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

import hardware
from predict import predict
from sensitivity import (VARIANTS, audit, comparisons, reversals, scenarios,
                         study, workload)


class Sensitivity(unittest.TestCase):
    def test_scope_and_axes(self):
        self.assertEqual(workload("development").length, 32768)
        self.assertEqual(workload("smoke").total, 128)
        with self.assertRaises(KeyError):
            workload("custom")
        with self.assertRaises(ValueError):
            workload("smoke", {"duration": 1})
        db = hardware.database()
        original = deepcopy(db)
        h, points, axes = scenarios(db)
        self.assertEqual(db, original)
        self.assertEqual(len(VARIANTS), 11)
        self.assertEqual(len(set(comparisons())), 34)
        for key, r in db["parameters"].items():
            if r["low"] == r["high"]:
                self.assertNotIn(key, axes)
                continue
            self.assertEqual([x for x, _ in axes[key]], sorted({r["low"], h[key], r["high"]}))
            for x, point in axes[key]:
                self.assertEqual(points[point], {} if x == h[key] else {key: x})
        for key, r in db["parameters"].items():
            if r["category"] == "D":
                self.assertEqual(points["private.constrained"][key],
                                 r["low" if key == "dma_credits" else "high"])

    def test_crossings(self):
        axis = [(1, "a"), (2, "b"), (3, "c")]
        report = reversals(axis, dict(a=1.2, b=.8, c=1.01))
        self.assertEqual(report["brackets"], [[1, 2], [2, 3]])
        self.assertFalse(report["censored"])
        tie = reversals(axis, dict(a=1.2, b=1., c=.9))
        self.assertEqual(tie["ties"], [2])
        self.assertFalse(tie["brackets"])
        hole = reversals(axis, dict(a=1.2, c=.8))
        self.assertTrue(hole["censored"])
        self.assertEqual(hole["unsupported"], [2])
        self.assertFalse(hole["brackets"])
        self.assertTrue(reversals(axis, dict(a=.8, b=.7, c=.9))["censored"])

    def test_paired_predictions(self):
        db = hardware.database()
        for key, r in db["parameters"].items():
            if key != "selector_cycles":
                r.update(low=r["value"], high=r["value"])
        report = study("smoke", db)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["accepted"])
        rows = report["samples"]
        center = rows["center"]
        for row in rows.values():
            for key in VARIANTS:
                self.assertEqual(row[key]["status"], "prediction")
                if key.startswith(("B", "P1")):
                    self.assertEqual(row[key], center[key])
        self.assertGreater(rows["selector_cycles.high"]["P2.native"]["complete_us"],
                           rows["selector_cycles.low"]["P2.native"]["complete_us"])
        pair = report["comparisons"]["B1/P3.native"]["complete_us"]
        for point, row in rows.items():
            self.assertEqual(pair["ratios"][point],
                             row["B1"]["complete_us"]/row["P3.native"]["complete_us"])

    def test_unavailable_credit_is_retained(self):
        db = hardware.database()
        for r in db["parameters"].values():
            r.update(low=r["value"], high=r["value"])
        db["parameters"]["dram_latency"].update(value=1536, low=1536, high=1536)
        db["parameters"]["dma_credits"]["low"] = 34
        report = study("smoke", db)
        entry = report["samples"]["dma_credits.low"]
        self.assertEqual(entry["P1.native"]["status"], "unsupported")
        self.assertEqual(entry["P2.native"]["status"], "prediction")
        pair = report["comparisons"]["B0/P1.native"]["complete_us"]
        self.assertNotIn("dma_credits.low", pair["ratios"])
        self.assertEqual(pair["by_axis"]["dma_credits"]["unsupported"], [34])

    def test_overlap_and_broken_invariants(self):
        # Fewer workers force multiple producer waves in this small unit test.
        w = replace(workload("smoke"), design="P3")
        h = dict(hardware.default(), sms=4)
        result = predict(w, h)
        checks = audit(w, h, result)
        self.assertGreater(checks["overlap_excess_cycles"], 0)
        self.assertGreater(checks["tail_cycles"], 0)
        for key in ("dma_requests", "hits", "private_stall_cycles", "attention_rows",
                    "arbitration_stall_cycles", "max_fifo"):
            broken = deepcopy(result)
            broken["stats"][key] += 100
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(w, h, broken)


if __name__ == "__main__":
    unittest.main()
