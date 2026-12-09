"""Check CSA prediction boundaries and leave-one-context-out transfer."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
try:
    from model.hybrid.workloads.csa import software as model
    from model.hybrid.workloads.csa.test_baseline import case
finally:
    sys.path.pop(0)


def inputs():
    traces, controls, rates = {}, {}, {}
    for i, k in enumerate(model.CONTEXTS, 1):
        traces[k], card = case(int(k))
        rates.update(card["cycles_per_unit"])
        controls[k] = dict(paired_delta_ms=-100*i/model.CLOCK, optimized_ms=170000/model.CLOCK)
    return dict(card, cycles_per_unit=rates), traces, controls


def prediction():
    return dict(cycles=dict(prepare=300, index=700, count_and_map=50, attention=1000,
                            index_to_output=1750, complete=2050),
                estimated_edges=dict(first_qk=320, final_write=2045))


class TestSoftware(unittest.TestCase):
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
        card, traces, controls = inputs()
        before = model.predict(card, traces, controls)
        target = before["128"]
        self.assertEqual(target["B1"]["complete"], target["B0"]["complete"] - 250)
        self.assertEqual(target["B1"]["index"], sum(target["index_breakdown"].values()))
        self.assertNotIn("independent_map", target["alternatives"])

        controls["128"].update(paired_delta_ms=-200/model.CLOCK, optimized_ms=160000/model.CLOCK)
        after = model.predict(card, traces, controls)
        self.assertEqual(after["128"]["B1"], target["B1"])
        self.assertNotEqual(after["256"]["B1"], before["256"]["B1"])
        for key in ("paired_local", "consumer_local"):
            self.assertNotEqual(after["128"]["alternatives"][key], target["alternatives"][key])
        self.assertEqual(after["128"]["alternatives"]["consumer_cross_context"],
                         target["alternatives"]["consumer_cross_context"])

    def test_independent_map(self):
        card, traces, controls = inputs()
        alternate = deepcopy(card)
        alternate["cycles_per_unit"]["count_ids"] *= 2
        alternate["map_control"] = {"seed": 1009}
        for result in model.predict(card, traces, controls, alternate).values():
            main = result["B1"]
            sensitivity = result["alternatives"]["independent_map"]
            self.assertEqual(sensitivity["complete"] - main["complete"], 32 * 1024)
            self.assertEqual(sensitivity["attention"], main["attention"])
        with self.assertRaisesRegex(ValueError, "sensitivity"):
            model.predict(alternate, traces, controls)
        alternate["anchors"]["first_wave"] += 1
        with self.assertRaisesRegex(ValueError, "only change count and map"):
            model.predict(card, traces, controls, alternate)

    def test_reject_incomplete_or_mislabeled_inputs(self):
        card, traces, controls = inputs()
        with self.assertRaisesRegex(ValueError, "all CSA contexts"):
            model.predict(card, traces, {"128": controls["128"]})
        with self.assertRaisesRegex(ValueError, "Mismatched CSA trace"):
            model.predict(card, {**traces, "128": traces["512"]}, controls)
        controls["128"]["paired_delta_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid frozen"):
            model.predict(card, traces, controls)
        for field, value in (("paired_delta_ms", True), ("paired_delta_ms", False), ("optimized_ms", True)):
            _, _, bad_controls = inputs()
            bad_controls["128"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "Invalid frozen"):
                model.predict(card, traces, bad_controls)

    def test_fused_grid_stays_whole(self):
        names = ["rows", "empty_resident", "sample", "tau", "scan", "finalize", "exact"]
        grouped = model.group_index([dict(phase="index", name=n) for n in names], [2, 3, 100, 4, 900, 7, 1])
        self.assertEqual(grouped, dict(setup=6, fused_score_select=1000, standalone_selection=11))


if __name__ == "__main__":
    unittest.main()
