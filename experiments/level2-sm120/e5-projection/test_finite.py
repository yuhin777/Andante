"""CPU-only handoff checks using synthetic times and no archived measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import native_reference
from finite import point, stage_operator


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.key = ("csa", 131072, 200000)
        self.sample = dict(board="test", sha256="test", prepare_us=2, conversion_us=1,
                           index_us=3, consumer_us=10, native_serial_us=500, native_pipeline_us=400)
        self.batch = dict(board="test", sha256="test", prepare_us=8, conversion_us=4, dispatch_us=128,
                          native_model_us=60, **native_reference(500, 400))
        self.timeline = {}
        for arm in ("serial", "async"):
            last = 12
            for i in range(4):
                scan = last if arm == "serial" else 12 + 3*i
                joined = scan + 3 + 853 / 2730
                consume = max(last, joined)
                last = consume + 10
                self.timeline[*self.key, "nominal", arm, i] = dict(
                    prepare_us=i*3, prepared_us=(i+1)*3, scan_us=scan, visible_us=scan+3,
                    joined_us=joined, consume_us=consume, complete_us=last)
            self.batch[arm + "_us"] = 128 + last
            self.batch[arm + "_sparse_us"] = last - 12
            self.batch[arm + "_speedup"] = 400 / (128 + last)
        self.batch["scheduling"] = self.batch["serial_us"] / self.batch["async_us"]

    def evaluate(self):
        return point(self.batch, self.timeline, self.sample, self.key, "nominal")

    def test_distinct_replay_tables(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src / "replay"
            out.mkdir()
            (src / "calibration.json").write_text("{}")
            (src / "by-offset.csv").write_text("native")
            stage_operator(src, out)
            with (out / "by-offset.csv").open("x") as report:
                report.write("projection")
            self.assertEqual((out / "e4/by-offset.csv").read_text(), "native")
            self.assertEqual((out / "e4/calibration.json").read_text(), "{}")

    def test_common_reference(self):
        self.assertEqual(native_reference(1, 1)["native_arm"], "serial")
        self.assertEqual(native_reference(1, 2)["native_us"], 1)
        row = self.evaluate()
        self.assertEqual(row["native_us"], 400)
        self.assertAlmostEqual(row["async_speedup"], row["serial_speedup"] * row["scheduling"])

    def test_reject_bad_boundaries(self):
        for arm, request, field in (("async", 0, "scan_us"), ("serial", 1, "scan_us"),
                                    ("serial", 3, "complete_us"), ("async", 0, "joined_us")):
            with self.subTest(arm=arm, request=request, field=field):
                event = self.timeline[*self.key, "nominal", arm, request]
                event[field] -= 0.01
                with self.assertRaises(ValueError):
                    self.evaluate()
                event[field] += 0.01

    def test_reject_swapped_policy_or_missing_cost(self):
        for key in ("dispatch_us", "conversion_us", "native_us", "async_us", "scheduling"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                point({**self.batch, key: 0}, self.timeline, self.sample, self.key, "nominal")


if __name__ == "__main__":
    unittest.main()
