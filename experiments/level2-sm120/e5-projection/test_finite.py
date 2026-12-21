"""CPU-only checks using synthetic prepared-batch events and no measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import digest, native_reference
from finite import point, stage_operator


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.key = ("csa", 131072, 200000, 4)
        self.sample = dict(board="new", sha256="new", trace_board="prior", trace_sha256="prior",
                           conversion_us=1, consumer_us=10)
        self.native = dict(native_board="new", native_sha256="new", trace_board="prior",
                           trace_sha256="prior", **native_reference(500, 400))
        self.batch = dict(board="new", sha256="new", trace_board="prior", trace_sha256="prior",
                          prepare_us=0, conversion_us=4, dispatch_us=128, main_floor_us=40)
        self.timeline = {}
        for arm in ("serial", "async"):
            last = 0
            for i in range(4):
                scan = last if arm == "serial" else 3*i
                joined = scan + 3 + 853 / 2730
                consume = max(last, joined)
                last = consume + 10
                self.timeline[*self.key, "nominal", arm, i] = dict(
                    prepare_us=0, prepared_us=0, scan_us=scan, visible_us=scan+3,
                    joined_us=joined, consume_us=consume, complete_us=last)
            self.batch[arm + "_us"] = 128 + last + 4
            self.batch[arm + "_core_us"] = last
            self.batch[arm + "_no_copy_us"] = 128 + last
            self.batch[arm + "_overlap_us"] = 0 if arm == "serial" else 8
        self.batch["scheduling"] = self.batch["serial_us"] / self.batch["async_us"]

    def evaluate(self):
        return point(self.batch, self.timeline, self.sample, self.key, "nominal", self.native)

    def test_distinct_replay_tables(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src / "replay"
            out.mkdir()
            raw = src / "confirmed/1/run.json"
            raw.parent.mkdir(parents=True)
            raw.write_text("{}")
            table = src / "by-offset.csv"
            table.write_text("profile,length,offset,batch,raw,native_sha256\n"
                             f"csa,131072,200000,1,confirmed/1/run.json,{digest(raw)}\n")
            stage_operator(src, src, out)
            with (out / "by-offset.csv").open("x") as report:
                report.write("projection")
            self.assertEqual((out / "e4/by-offset.csv").read_bytes(), table.read_bytes())
            self.assertEqual((out / "e4/confirmed/1/run.json").read_text(), "{}")
            self.assertEqual((out / "native.txt").read_text().strip(), digest(table))

    def test_common_reference(self):
        self.assertEqual(native_reference(1, 1)["native_arm"], "serial")
        row = self.evaluate()
        self.assertEqual(row["native_us"], 400)
        self.assertEqual(row["native_status"], "measured")
        self.assertAlmostEqual(row["native_over_async"], row["native_over_serial"] * row["serial_over_async"])

    def test_model_only(self):
        self.native = None
        row = self.evaluate()
        self.assertEqual(row["native_status"], "pending")
        for name in ("native_us", "native_over_serial", "native_over_async"):
            self.assertEqual(row[name], "")
        self.assertGreater(row["serial_over_async"], 1)

    def test_reject_bad_boundaries(self):
        for arm, request, field in (("async", 0, "scan_us"), ("serial", 1, "scan_us"),
                                    ("serial", 3, "complete_us"), ("async", 0, "joined_us"),
                                    ("serial", 0, "prepare_us"), ("async", 1, "prepared_us")):
            with self.subTest(arm=arm, request=request, field=field):
                event = self.timeline[*self.key, "nominal", arm, request]
                value = event[field]
                event[field] += 0.01 if field.startswith("prep") else -0.01
                with self.assertRaises(ValueError):
                    self.evaluate()
                event[field] = value

    def test_reject_swapped_policy_or_missing_cost(self):
        for key in ("dispatch_us", "conversion_us", "async_us", "scheduling", "serial_no_copy_us"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                point({**self.batch, key: 0}, self.timeline, self.sample, self.key, "nominal")
        for key in ("native_us", "native_arm", "native_sha256", "native_board", "trace_sha256"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                point(self.batch, self.timeline, self.sample, self.key, "nominal", {**self.native, key: 0})


if __name__ == "__main__":
    unittest.main()
