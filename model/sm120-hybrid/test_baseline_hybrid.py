"""Synthetic boundary, holdout and rejection checks for the hybrid adapter."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    model = import_module("model.sm120-hybrid.baseline")
finally:
    sys.path.pop(0)


def prediction():
    return dict(cycles=dict(prepare=300, index=700, count_and_map=50, attention=1000,
                            index_to_output=1750, complete=2050),
                estimated_edges=dict(first_qk=320, final_write=2045))


def control():
    def arm(value):
        return dict(samples_ms=[value] * 21, median_ms=value, mad_ms=0, correct=True, occupancy=1,
                    minus_stock=dict(median_ms=value - 10))
    return dict(identity={}, environment=dict(verified_sources=model.oracle.SOURCES),
                boundary="Frozen IDs through outputs", expected_lse_sha256="a"*64,
                actual_lse_sha256="a"*64, graph_order=[["stock", model.OPT]] * 21,
                results={"stock": arm(10), model.OPT: arm(8)})


class TestHybrid(unittest.TestCase):
    def test_boundaries(self):
        p = prediction()
        arm = model._arm(p, -100)
        self.assertEqual(arm["complete"], 1950)
        self.assertEqual(arm["index_to_output"], 1650)
        self.assertEqual(arm["consumer"], 950)
        self.assertEqual(arm["final_write"], 1945)
        self.assertEqual(arm["first_qk_offset"], 20)
        self.assertEqual(arm["sparse"], 1625)
        self.assertEqual(p, prediction())
        replacement = model._arm(p, replacement=900)
        self.assertEqual(replacement["consumer"], 900)
        self.assertEqual(replacement["final_write"], 1900)
        self.assertEqual(replacement["sparse"], 1580)
        with self.assertRaises(ValueError):
            model._arm(p, -100, replacement=900)
        with self.assertRaises(ValueError):
            model._arm(p, replacement=50)

    def test_own_component_does_not_fit_main_prediction(self):
        controls = {k: dict(paired_delta_ms=-100/model.CLOCK, optimized_ms=950/model.CLOCK)
                    for k in model.CONTEXTS}
        predictions = {k: prediction() for k in model.CONTEXTS}
        b1, alternatives = model._transfer("128", predictions, controls, prediction())
        controls["128"].update(paired_delta_ms=-200/model.CLOCK, optimized_ms=800/model.CLOCK)
        changed, sensitivity = model._transfer("128", predictions, controls, prediction())
        self.assertEqual(changed, b1)
        self.assertNotEqual(sensitivity["paired_local"], alternatives["paired_local"])
        self.assertNotEqual(sensitivity["consumer_local"], alternatives["consumer_local"])
        self.assertEqual(sensitivity["consumer_cross_context"], alternatives["consumer_cross_context"])

    def test_control(self):
        record = control()
        self.assertEqual(model._control(record, {}, False)["paired_delta_ms"], -2)
        with self.assertRaises(ValueError):
            model._control(record, {}, True)
        with self.assertRaises(ValueError):
            model._control(record, dict(seed=714), False)
        for key, bad in (("correct", False), ("occupancy", 2), ("median_ms", 9),
                         ("samples_ms", [8]*20), ("samples_ms", [8]*20 + [float("nan")]),
                         ("minus_stock", {"median_ms": -1})):
            test = deepcopy(record)
            test["results"][model.OPT][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                model._control(test, {}, False)

    def test_marked_index(self):
        data = dict(control(), boundary="Preparation start through outputs", capture_sha256="c"*64)
        full = deepcopy(data)
        arm = data["results"][model.OPT]
        arm["index_to_output"] = dict(samples_ms=[6]*21, median_ms=6, mad_ms=0)
        self.assertEqual(model._marked_index(data, full), 6)
        arm["index_to_output"]["samples_ms"][2] = 9
        with self.assertRaises(ValueError):
            model._marked_index(data, full)

    def test_fused_grid_stays_whole(self):
        names = ["rows", "empty_resident", "sample", "tau", "scan", "finalize", "exact"]
        grouped = model._group([dict(phase="index", name=n) for n in names], [2, 3, 100, 4, 900, 7, 1])
        self.assertEqual(grouped, dict(setup=6, fused_score_select=1000, standalone_selection=11))
        self.assertEqual(model._cancellation([12, -9, -2])["cancelled_us"], 11)

    def test_each_context_must_pass(self):
        reports = {k: model._errors({"complete": 110}, {"complete": 100}) for k in model.CONTEXTS}
        self.assertTrue(model._summary(reports, ["complete"])["passed"])
        reports["512"] = model._errors({"complete": 111}, {"complete": 100})
        summary = model._summary(reports, ["complete"])
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["max_abs_error_pct"]["complete"], 11)


if __name__ == "__main__":
    unittest.main()
