"""Synthetic regression tests for archive extraction and scoring."""

import copy
from pathlib import Path
import tempfile
import unittest

import archives as a


def fixture():
    return dict(
        schema="andante-5090-prefill-stage-share-v1", gpu=a.GPU, sm=[12, 0], batch=1,
        queries=1024, new_queries=1024, history=131072, workload="kimi", index_heads=32,
        topk=2048, sample_count=21, graph_fallback=None, validation={"status": "passed"},
        units="microseconds except index_share_pct",
        timing_boundary="prepared index operands to attention output",
        timing_method="same-stream CUDA graph event nodes",
        stages=["index", "map", "attention"], index_stages=["index"],
        samples=dict(index=[5] * 21, map=[1, 1, 4] * 7, attention=[4, 1, 1] * 7,
                     total=[11, 8, 11] * 7))


class ArchiveTests(unittest.TestCase):
    def test_paired_remainder_and_independent_total(self):
        # Median(map + attention) is 5. Adding separate medians would give 2.
        self.assertEqual(a.summarize(fixture(), "kimi", 131072),
                         dict(index_us=5, rest_us=5, total_us=11))

    def test_metadata_and_samples(self):
        for key, value in (("gpu", "NVIDIA GeForce RTX 5080"), ("history", 524288),
                           ("validation", {"status": "failed"}), ("batch", 2),
                           ("stages", ["index", "attention"]), ("graph_fallback", "yes")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.summarize({**fixture(), key: value}, "kimi", 131072)
        for samples in ([1] * 20, [float("nan")] * 21, [True] * 21, [-1] * 21):
            doc = fixture()
            doc["samples"]["index"] = samples
            with self.assertRaises(ValueError):
                a.summarize(doc, "kimi", 131072)

    def test_provenance_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            a.write(path, fixture())
            digest = a.sha(path)
            self.assertEqual(a.verified(path, digest), fixture())
            with self.assertRaises(FileExistsError):
                a.write(path, {})
            path.write_text("{}")
            with self.assertRaises(ValueError):
                a.verified(path, digest)

    def setUp(self):
        native = {m: {str(h): dict(index_us=3, rest_us=5, total_us=8)
                      for h in a.HISTORIES} for m in a.MODELS}
        steady = [dict(model=m, history=h, batch=b, serial_us=6, dependent_us=4)
                  for m, h, b in a.steady_cells()]
        self.targets = dict(native=native, steady=steady)
        self.predictions = dict(native=copy.deepcopy(native))

    def test_distinct_populations_and_batch_best(self):
        self.predictions["native"]["csa"]["262144"]["index_us"] = 6
        self.targets["steady"][0]["serial_us"] = 2
        report = a.score(self.targets, self.predictions)
        self.assertEqual(report["midpoint"]["metrics"]["index_us"]["mape_pct"], 20)
        self.assertEqual(report["endpoint_diagnostics"]["metrics"]["index_us"]["mape_pct"], 0)
        cases = report["steady"]["cases"]
        self.assertEqual(len(cases), 28)
        self.assertEqual(cases[0]["observed_us"], 2)
        self.assertEqual(cases[1]["observed_us"], 4)
        self.assertEqual(cases[1]["signed_error_pct"], 100)

    def test_coverage(self):
        cells = self.targets["steady"]
        cells[-1] = cells[0]
        with self.assertRaises(ValueError):
            a.score(self.targets, self.predictions)
        del self.predictions["native"]["csa"]["262144"]
        with self.assertRaisesRegex(ValueError, "context lengths"):
            a.score(self.targets, self.predictions)


if __name__ == "__main__":
    unittest.main()
