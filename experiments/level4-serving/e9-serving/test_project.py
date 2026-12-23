"""CPU tests with synthetic E5 data, independent of archived measurements."""

import unittest
import project


def sample(scenario="nominal"):
    return dict(native_arm="serial", native_status="measured", native_board="GPU", service_board="GPU",
                scenario=scenario, native_us=40, serial_us=32, async_us=20, native_pipeline_us=31,
                native_batched_us=26, native_barrier_us=42, best_native_arm="batched", best_native_us=26,
                native_over_serial=1.25, serial_over_async=1.6, native_over_async=2,
                best_native_over_async=1.3)


def anchor():
    return dict(sample(), model_version="V7", async_source="V7 model", native_source="measured",
                best_native_source="measured", rows_per_request=1024, anchor_batch=4,
                native_b1_us=10, native_target_us=40)


class Projection(unittest.TestCase):
    key = ("ax", 131072, 200000, 4)

    def test_v7_anchor_gate(self):
        row = anchor()
        self.assertEqual(project.V7_ANCHORS, {"nominal": "anchors/by-offset.csv"})
        self.assertEqual(project.times(row, "nominal", self.key, v7=True),
                         project.times(sample(), "nominal", self.key))
        for change in (dict(model_version="V6"), dict(async_source="V6 model"),
                       dict(native_source="interpolated"), dict(best_native_source="estimated policy envelope"),
                       dict(native_target_us=41), dict(rows_per_request=512), dict(anchor_batch=8),
                       dict(native_status="interpolated"), dict(scenario="cold"),
                       dict(best_native_us=31), dict(native_arm="batched")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                project.times(dict(row, **change), "nominal", self.key, v7=True)
        with self.assertRaises(ValueError):
            project.times(row, "nominal", self.key)
        with self.assertRaises(ValueError):
            project.times(sample(), "nominal", self.key, v7=True)
        with self.assertRaises(ValueError):
            project.times(dict(row, scenario="cold"), "cold", self.key, v7=True)

    def test_v7_best_keeps_stock_separate(self):
        row = anchor()
        t = project.times(row, "nominal", self.key, v7=True)
        meta = dict(local_b=4, clients=64, microbatch=16, stock_sparse_ns=24)
        core, controls = project.project(meta, [124]*4, [1]*4, 10, t, v7=True)
        self.assertAlmostEqual(core["native_over_async"], 140 / 120)
        self.assertAlmostEqual(controls["best_native_over_async"], 126 / 120)
        self.assertAlmostEqual(controls["stock_over_async"], 124 / 120)
        self.assertEqual(set(controls), {arm + suffix for arm in ("best_native", "stock")
                                         for suffix in ("_over_async", "_ttft_ms", "_req_s")})

    def test_ledger(self):
        pair = [["index", 4, "NONE"], ["mla", 6, "NONE"]]
        ledger = pair + [["reuse_mla", 6, "NONE"], ["post", 5, "tp"]] + pair * 3
        self.assertEqual(project.fresh_layers(dict(ledger=ledger, cuts=[2, 4, 6])), (10, [1, 0, 1, 2]))
        with self.assertRaises(ValueError):
            project.fresh_layers(dict(ledger=ledger, cuts=[1, 4, 6]))

    def test_three_arms_and_controls(self):
        # One fresh layer per stage. Replace 30 ns stock with 4 x 10 ns,
        # then scale only this part. Hold 100 ns of other work fixed.
        t = project.times(sample(), "nominal", self.key)
        meta = dict(local_b=4, clients=64, microbatch=16, stock_sparse_ns=30)
        core, controls = project.project(meta, [130]*4, [1]*4, 10, t)
        for arm, stage in (("native", 140), ("serial", 132), ("async", 120)):
            self.assertAlmostEqual(core[arm + "_ttft_ms"], stage * 4 / 1e6)
            self.assertAlmostEqual(core[arm + "_req_s"], 64e9 / (stage * 4))
        self.assertAlmostEqual(core["native_over_serial"], 140 / 132)
        self.assertAlmostEqual(core["serial_over_async"], 132 / 120)
        self.assertAlmostEqual(core["native_over_async"], 140 / 120)
        self.assertAlmostEqual(controls["best_native_over_async"], 126 / 120)
        self.assertAlmostEqual(controls["stock_over_async"], 130 / 120)
        self.assertAlmostEqual(controls["fastest_available_over_async"], 126 / 120)
        # The original system model can also beat every transferred policy.
        meta["stock_sparse_ns"] = 24
        _, controls = project.project(meta, [124]*4, [1]*4, 10, t)
        self.assertAlmostEqual(controls["fastest_available_over_async"], 124 / 120)

    def test_bottleneck_can_change(self):
        t = project.times(sample(), "nominal", self.key)
        meta = dict(local_b=4, clients=64, microbatch=16, stock_sparse_ns=30)
        core, _ = project.project(meta, [140, 135, 120, 120], [1, 0, 1, 1], 10, t)
        self.assertAlmostEqual(core["native_over_async"], 150 / 135)
        self.assertEqual(project.clock([140, 135, 120, 120], 16, 16), 515)
        with self.assertRaises(ValueError):
            project.clock([140, 135, 120, 120], 18, 16)

    def test_reject_mismatched_inputs(self):
        for field, value in (("native_arm", "pipeline"), ("native_status", "pending"),
                             ("service_board", "other"), ("scenario", "cold"), ("best_native_us", 27),
                             ("best_native_arm", "serial"), ("async_us", float("nan")),
                             ("serial_over_async", 1), ("native_pipeline_us", 0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                project.times({**sample(), field: value}, "nominal", self.key)
        with self.assertRaises(ValueError):
            project.times(sample(), "nominal", (*self.key[:-1], 1))


if __name__ == "__main__":
    unittest.main()
