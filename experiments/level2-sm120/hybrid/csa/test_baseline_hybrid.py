"""Check the archived CSA evidence and held-out scoring paths."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
try:
    model = import_module("experiments.level2-sm120.hybrid.csa.software")
finally:
    sys.path.pop(0)


def control():
    def arm(value):
        return dict(samples_ms=[value] * 21, median_ms=value, mad_ms=0, correct=True, occupancy=1,
                    minus_stock=dict(median_ms=value - 10))
    return dict(identity={}, environment=dict(verified_sources=model.oracle.SOURCES),
                boundary="Frozen IDs through outputs", expected_lse_sha256="a"*64,
                actual_lse_sha256="a"*64, graph_order=[["stock", model.OPT]] * 21,
                results={"stock": arm(10), model.OPT: arm(8)})


def full_control():
    return dict(control(), boundary="Preparation start through outputs", capture_sha256="c"*64,
                stock_build_sha256="d"*64)


class TestHybrid(unittest.TestCase):
    def test_independent_mapping_preserves_calibration(self):
        root = Path("archive")
        card = {"cycles_per_unit": {"count_ids": 3}}
        with patch.object(model.e4, "calibrate_mapping") as mapping:
            alternate = model._mapping_card(root, card)
            mapping.assert_called_once_with(alternate, root / "map-matpool/artifacts/data/controls")
            alternate["cycles_per_unit"]["count_ids"] = 9
            self.assertEqual(card["cycles_per_unit"]["count_ids"], 3)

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

    def test_plain_full_control(self):
        full = full_control()
        self.assertEqual(model._control(full, {}, True)["optimized_ms"], 8)
        with self.assertRaises(ValueError):
            model._control(dict(full, index_boundary=None), {}, True)
        for name in full["results"]:
            mixed = deepcopy(full)
            mixed["results"][name]["index_to_output"] = dict(samples_ms=[6]*21, median_ms=6, mad_ms=0)
            with self.subTest(arm=name), self.assertRaises(ValueError):
                model._control(mixed, {}, True)

    def test_marked_index(self):
        full = full_control()
        data = deepcopy(full)
        data["index_boundary"] = "External CUDA events before metadata and after BF16 and LSE"
        for name, value in (("stock", 7), (model.OPT, 6)):
            data["results"][name]["index_to_output"] = dict(
                samples_ms=[value]*21, median_ms=value, mad_ms=0)
        self.assertEqual(model._marked_index(data, full), 6)
        with self.assertRaises(ValueError):
            model._marked_index(data, deepcopy(data))
        for name in data["results"]:
            partial = deepcopy(data)
            del partial["results"][name]["index_to_output"]
            with self.subTest(arm=name), self.assertRaises(ValueError):
                model._marked_index(partial, full)
        for key in ("stock_build_sha256", "capture_sha256", "index_boundary"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                model._marked_index(dict(data, **{key: "changed"}), full)
        for name in data["results"]:
            invalid = deepcopy(data)
            invalid["results"][name]["index_to_output"]["samples_ms"][2] = 11
            with self.subTest(arm=name), self.assertRaisesRegex(ValueError, "inside the marked graph"):
                model._marked_index(invalid, full)

    def test_independent_boards(self):
        def native(uuid):
            return {k: dict(environment=dict(uuid=uuid)) for k in model.CONTEXTS}

        first = "GPU-00112233-4455-6677-8899-aabbccddeeff"
        second = "GPU-00112233-4455-6677-8899-aabbccddeef0"
        fresh, archive = native(first), native(second)
        archive["512"]["environment"]["uuid"] = second.upper()
        model._check_boards(fresh, archive)
        for uuid in (first, first.upper(), second[4:], "GPU-invalid", None,
                     "GPU-00000000-0000-0000-0000-000000000000"):
            with self.subTest(uuid=uuid), self.assertRaises(ValueError):
                model._check_boards(fresh, native(uuid))
        for i, source in enumerate(("fresh", "archive")):
            pair = deepcopy((fresh, archive))
            env = pair[i]["512"]["environment"]
            env["uuid"] = "GPU-00112233-4455-6677-8899-aabbccddeef1"
            with self.subTest(changed=source), self.assertRaises(ValueError):
                model._check_boards(*pair)
            del env["uuid"]
            with self.subTest(missing=source), self.assertRaises(ValueError):
                model._check_boards(*pair)
            del pair[i]["512"]
            with self.subTest(incomplete=source), self.assertRaises(ValueError):
                model._check_boards(*pair)

    def test_cancellation(self):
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
