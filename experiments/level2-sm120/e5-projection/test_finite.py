"""CPU-only checks using synthetic prepared-batch events and no measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import GROUPS, PREPARED, digest, native_reference
from finite import aggregate, point, stage_operator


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

    def test_current_numerator_and_frozen_projection(self):
        prior = self.evaluate()
        self.native.update(native_us=520, native_serial_us=520, native_pipeline_us=410,
                           native_barrier_us=430, native_batched_us=390, native_arm="serial",
                           native_sha256="newer", calibration_board="new", calibration_sha256="new",
                           prior_native_serial_us=500, prior_native_pipeline_us=400,
                           prior_native_us=400, prior_native_arm="pipeline",
                           best_native_us=390, best_native_arm="batched")
        result = self.evaluate()
        self.assertEqual((result["native_us"], result["best_native_us"]), (520, 390))
        self.assertEqual(result["best_native_over_async"], 390 / result["async_us"])
        self.assertEqual(result["prior_native_over_async"], prior["native_over_async"])
        self.assertEqual(result["serial_over_async"], prior["serial_over_async"])
        self.assertEqual(result["native_pipeline_over_async"], 410 / result["async_us"])
        for field in ("native_arm", "native_us", "best_native_arm", "best_native_us", "prior_native_us",
                      "prior_native_arm", "calibration_sha256", "calibration_board", "native_board"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                point(self.batch, self.timeline, self.sample, self.key, "nominal", {**self.native, field: 0})

    def test_staging_keeps_calibration_and_comparison_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / PREPARED
            new = old.with_name("20261221-native-batched")
            raw = Path("confirmed/1/run.json")
            compared = Path("fetch-matrixa/artifacts") / raw
            for path, label in ((old / raw, "calibration"), (new / compared, "comparison")):
                path.parent.mkdir(parents=True)
                path.write_text(label)
            (root / "by-offset.csv").write_text(
                "profile,length,offset,batch,raw,native_sha256,calibration_raw,calibration_sha256\n"
                f"csa,131072,200000,1,{compared},{digest(new/compared)},{raw},{digest(old/raw)}\n")
            stage_operator(old, root, root)
            self.assertEqual((root / "e4" / raw).read_text(), "calibration")
            self.assertEqual((root / "e4" / compared).read_text(), "comparison")

    def test_b1_cannot_benefit_from_overlap(self):
        key = (*self.key[:3], 1)
        timeline = {(*key, "nominal", arm, 0): self.timeline[*self.key, "nominal", arm, 0]
                    for arm in ("serial", "async")}
        case = dict(self.batch, conversion_us=1, dispatch_us=32, main_floor_us=10, scheduling=1)
        for arm in ("serial", "async"):
            end = timeline[*key, "nominal", arm, 0]["complete_us"]
            case.update({arm + "_core_us": end, arm + "_overlap_us": 0,
                         arm + "_us": end + 33, arm + "_no_copy_us": end + 32})
        self.assertEqual(point(case, timeline, self.sample, key, "nominal")["serial_over_async"], 1)
        with self.assertRaises(ValueError):
            point({**case, "async_overlap_us": 1}, timeline, self.sample, key, "nominal")

    def test_separate_b1_and_target_geometric_means(self):
        rows = []
        for p, n, b in GROUPS:
            value = 1 if b == 1 else (8 if n == 131072 else 0.5)
            rows.append(dict(scenario="nominal", batch=b, length=n,
                             native_over_async=value, best_native_over_async=value / 2))
        pooled = {(x["mode"], x["length"]): x for x in aggregate(rows)}
        self.assertEqual(len(pooled), 10)
        target = pooled["target", "all"]
        self.assertEqual((target["shapes"], target["wins"]), (28, 7))
        self.assertAlmostEqual(target["native_over_async"], 1)
        self.assertAlmostEqual(target["best_native_over_async"], .5)
        self.assertEqual(pooled["b1", "all"]["wins"], 0)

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
