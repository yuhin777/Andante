"""Exercise the optional count and map fit with separate, synthetic controls."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import evaluate
import oracle
from test_oracle import synthetic_point


def control(k, rows, us):
    point = synthetic_point()
    req = point["correctness"][0]
    req.update(rows=rows, unique_winner_lists=rows)
    req["attention"]["elements"] = rows * 64 * 512
    point.update(batch=32, length=k * 1024, rows_per_request=rows, seed=1009,
                 correctness=[deepcopy(req) for _ in range(32)])
    for key in oracle.OUTPUTS:
        values = [f"{i:064x}" for i in range(32)]
        for request, value in zip(point["correctness"], values):
            request[key] = value
        for series in ("uninstrumented", "marked"):
            point[series]["replay_hashes"][key] = values
    for field in ("count_and_map", "count_map_attention", "index_to_output", "complete"):
        data = point["marked"][field]
        value = data["median_us"] + us - 1
        data.update(median_us=value, samples_us=[value] * 21)
    return point


class TestActivity(unittest.TestCase):
    def test_grid_identity_and_coverage(self):
        grid = evaluate.baseline.Launch("index", "rows", "rows_kernel", 128, 256, 128)
        record = ("rows_kernel", 128, 256, 12, 60)
        evaluate.match([grid], [record])
        for records in ([], [record, record], [("other", *record[1:])],
                        [("rows_kernel", 127, 256, 12, 60)], [("rows_kernel", 128, 32, 12, 60)],
                        [("rows_kernel", 128, 256, 60, 60)]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                evaluate.match([grid], records)


class TestMapControls(unittest.TestCase):
    def test_independent_controls(self):
        card = dict(sources={}, cycles_per_unit=dict(count_ids=2, map_batch=6, tau=11))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for k, rows, us in ((96, 768, 60), (384, 768, 80), (96, 1280, 100), (384, 1280, 120)):
                point = control(k, rows, us)
                with self.assertRaises(ValueError):
                    oracle.validate_reference(point)
                file = path / f"b32-h{k}k-q{rows}.json"
                file.write_text(json.dumps(point))
            evaluate.calibrate_mapping(card, path)
            self.assertEqual(len(card["sources"]), 4)
            rates = card["cycles_per_unit"]
            self.assertAlmostEqual(rates["map_batch"], 3 * rates["count_ids"])
            us = (rates["count_ids"] + rates["map_batch"]) * 32 * 1024 / evaluate.baseline.MHz
            self.assertAlmostEqual(us, 90)
            self.assertEqual(rates["tau"], 11)

            for field, wrong in (("seed", 713), ("rows_per_request", 1024), ("length", 96 * 1024)):
                file.write_text(json.dumps(dict(point, **{field: wrong})))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    evaluate.calibrate_mapping(card, path)


if __name__ == "__main__":
    unittest.main()
