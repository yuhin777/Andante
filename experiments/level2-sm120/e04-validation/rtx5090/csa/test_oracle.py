"""Run with an optional path to the intact prefill-matrix/e1 directory."""

import copy
import json
from pathlib import Path
import sys
import unittest

import oracle


ARCHIVE = None


def synthetic_point():
    """A plain graph and a slower marked graph make boundary mixups observable."""
    def timing(us):
        return dict(samples_us=[us] * 21, median_us=us)

    hashes = {key: [str(i) * 64] for i, key in enumerate(oracle.OUTPUTS)}
    request = dict(
        rows=1024, unique_winner_lists=1024, selected_incoming=50,
        index_arithmetic=dict(max_score_difference_vs_fp64=1e-7, winner_substitutions_vs_fp64=1),
        attention=dict(elements=1024 * 64 * 512, rms=0.001, max_abs=0.01, relative_rms=0.02,
                       atol=0.005, rtol=0.03, relative_rms_limit=0.05, archive_tolerance_misses=5,
                       archive_miss_fraction_limit=0.0001, fp8_weight_bound_violations=0),
        **{key: values[0] for key, values in hashes.items()})
    return dict(
        status="ok", batch=1, length=128 * 1024, seed=713, rows_per_request=1024,
        environment=dict(gpu="NVIDIA GeForce RTX 5090", sm=[12, 0], sms=170, l2_bytes=96 * 1024**2,
                         flashinfer_revision=oracle.REVISION, verified_sources=oracle.SOURCES.copy()),
        fixture_sha256={key: "a" * 64 for key in oracle.FIXTURE}, correctness=[request],
        uninstrumented=dict(complete=timing(100), replay_hashes=hashes),
        marked=dict(complete=timing(120), prepare=timing(60), index=timing(40),
                    count_and_map=timing(1), attention=timing(19), count_map_attention=timing(20),
                    index_to_output=timing(60), replay_hashes=copy.deepcopy(hashes)))


def prediction(point, prepare=40, index=40):
    us = dict(prepare=prepare, index=index, count_and_map=1, attention=19,
              index_to_output=index + 20, complete=prepare + index + 20)
    return dict(identity=oracle.validate_reference(point), core_mhz=2895,
                cycles={k: t * 2895 for k, t in us.items()})


class TestOracle(unittest.TestCase):
    def test_independent_boundaries(self):
        point = synthetic_point()
        pred = prediction(point)
        result = oracle.compare(pred, point)
        self.assertTrue(result["passed"])
        self.assertEqual(result["signed_error_pct"]["complete"], 0)
        self.assertLess(result["signed_error_pct"]["prepare"], 0)
        # The two primary gates apply independently and include exactly 10%.
        for prep, index, passed in ((50, 40, True), (51, 40, False), (30, 40, True),
                                    (29, 40, False), (34, 46, True), (33, 47, False)):
            with self.subTest(prep=prep, index=index):
                self.assertEqual(oracle.compare(prediction(point, prep, index), point)["passed"], passed)

    def test_identity_does_not_depend_on_timing(self):
        point = synthetic_point()
        pred = prediction(point)
        point["uninstrumented"]["complete"].update(samples_us=[200] * 21, median_us=200)
        self.assertEqual(pred["identity"], oracle.validate_reference(point))
        self.assertEqual(oracle.compare(pred, point)["signed_error_pct"]["complete"], -50)
        point["fixture_sha256"]["model_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            oracle.compare(pred, point)

    def test_bad_reference(self):
        for path, replacement in (
            (("environment", "gpu"), "NVIDIA GeForce RTX 5080"),
            (("environment", "sm"), [12, 1]),
            (("environment", "verified_sources", "mla/_core.py"), "0" * 64),
            (("batch",), True), (("batch",), 32), (("seed",), 714),
            (("fixture_sha256", "model_sha256"), "bad"),
            (("correctness", 0, "unique_winner_lists"), 1),
            (("correctness", 0, "attention", "relative_rms"), 0.05),
            (("correctness", 0, "attention", "fp8_weight_bound_violations"), 1),
            (("correctness", 0, "attention", "archive_tolerance_misses"), 4000),
            (("correctness", 0, "index_arithmetic", "max_score_difference_vs_fp64"), float("nan")),
            (("marked", "replay_hashes", "slots_sha256"), ["f" * 64]),
            (("uninstrumented", "replay_hashes", "output_sha256"), []),
            (("marked", "index", "samples_us"), [40] * 20),
        ):
            with self.subTest(path=path):
                point = synthetic_point()
                node = point
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    oracle.validate_reference(point)

    def test_bad_timings(self):
        point = synthetic_point()
        for field, value in (("complete", 1), ("index_to_output", 1), ("prepare", 0),
                             ("attention", 19.0), ("count_and_map", True)):
            pred = prediction(point)
            pred["cycles"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                oracle.compare(pred, point)
        for value in (float("inf"), 0, 42):
            point["marked"]["index"]["samples_us"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                oracle.compare(prediction(point), point)
        point = synthetic_point()
        point["uninstrumented"]["complete"]["median_us"] = 99
        with self.assertRaises(ValueError):
            oracle.compare(prediction(point), point)

    def test_native_matrix(self):
        if ARCHIVE is None:
            self.skipTest("Pass the native e1 directory to check archived records")
        for batch in (1, 32):
            for rows in (1024, 2048):
                for length in (32, 64, 128, 256, 512, 1024):
                    path = ARCHIVE / f"b{batch}-h{length}k-q{rows}.json"
                    with self.subTest(path=path):
                        point = json.loads(path.read_text())
                        pred = prediction(point)
                        identity = pred["identity"]
                        self.assertEqual((batch, rows, length * 1024),
                                         (identity["batch"], identity["rows_per_request"], identity["length"]))
                        result = oracle.compare(pred, point)
                        self.assertEqual(result["native_median_us"]["complete"],
                                         point["uninstrumented"]["complete"]["median_us"])
                        for key in (*oracle.STAGES, "index_to_output"):
                            self.assertEqual(result["native_median_us"][key], point["marked"][key]["median_us"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        ARCHIVE = Path(sys.argv.pop(1))
    unittest.main()
