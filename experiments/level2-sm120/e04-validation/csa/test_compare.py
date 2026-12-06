"""Synthetic timing controls only. No GPU or benchmark artifacts required."""

import unittest

from compare import CLOCK_MHZ, compare, ideal


def inputs():
    reference = dict(queries=1024, fixture_sha256={"model": "example"},
                     replay_hashes={"ids_sha256": ["ids"], "slots_sha256": ["slots"]},
                     C_us_per_query=100 / CLOCK_MHZ / 1024,
                     marked_us_per_query={k: v / CLOCK_MHZ / 1024 for k, v in
                                          dict(prepare=15, index=30, count_and_map=5,
                                               attention=50, index_to_output=85).items()})
    e2 = dict(A_last=30, B_last=50, AB_last=80, BA_last=80)
    reference["e2"] = {}
    for mode in ("A", "B", "AB", "BA"):
        for branch in mode:
            e2[f"{mode}_{branch}_span"] = e2[branch + "_last"]
            if len(mode) == 2:
                reference["e2"][f"{mode}_{branch}_slowdown"] = 1
                reference["e2"][mode + "_saved_pct"] = 0
    reference["e2"].update({k + "_us": v / CLOCK_MHZ for k, v in e2.items()})
    common = dict(kind="full-simulation", profile="sparse-5090", rows=1024,
                  fixture_sha256=reference["fixture_sha256"], **reference["replay_hashes"],
                  dynamic_topk=True, all_outputs_finite=True, oracle_pass=True,
                  includes_preparation=True, A_cycles=30)
    whole = dict(common, name="whole", B_cycles=85, C_cycles=100, prepare_cycles=15,
                 count_and_map_cycles=5, attention_cycles=50)
    dual = dict(common, name="dual-stream", B_cycles=75, C_cycles=90)
    side = dict(common, hardware_sha256="a"*64, work_sha256="b"*64, group_rows=512,
                slots=2, delivery="ordered-whole-group")
    serial = dict(side, name="serial", B_cycles=85, C_cycles=100, pre_cycles=15, post_cycles=5,
                  producer_cycles=[15, 15], consumer_cycles=[25, 25])
    pipeline = dict(side, name="pipeline", B_cycles=70, C_cycles=85)
    name = "b1-h128k-q1024"
    record = dict(verified_sources={"index": "kernel"}, native=[whole, dual],
                  serial=serial, pipeline=pipeline, e2_cycles=e2)
    audit = dict(shapes={name: reference}, verified_sources=record["verified_sources"])
    return audit, record, name


class Accounting(unittest.TestCase):
    def setUp(self):
        self.audit, self.r, self.name = inputs()

    def score(self):
        return compare(self.audit, {self.name: self.r}, 1, 1)["shapes"][self.name]

    def test_fast_native_not_double_counted(self):
        result = self.score()
        self.assertEqual(result["native_cycles"], 90)
        self.assertEqual(result["native_ideal_cycles"], 70)
        self.assertEqual(result["R"], .25)
        self.assertEqual(result["eta"], 1)
        self.assertEqual(result["S_overlap"], 100/85)

    def test_single_buffer_and_tail(self):
        self.r["serial"]["slots"] = self.r["pipeline"]["slots"] = 1
        self.assertIsNone(self.score()["eta"])
        self.assertEqual(ideal(dict(self.r["serial"], slots=2, group_rows=450,
                                    producer_cycles=[20, 10, 5], consumer_cycles=[30, 10, 5])), 85)

    def test_mapper_releases_before_output(self):
        # Ten cycles of producer work fit under the prior attention. Releasing
        # only at final output would leave the one-bank schedule serial.
        s = dict(self.r["serial"], slots=1, delivery="ordered-packed-map", mapper_cycles=[15, 5])
        self.assertEqual(ideal(s), 90)
        self.assertEqual(ideal(dict(s, slots=2)), 85)
        for invalid in ([25, 0], [-1, 2], [3]):
            with self.assertRaises(ValueError):
                ideal(dict(s, mapper_cycles=invalid))

    def test_explicit_plan(self):
        serial = dict(self.r["serial"], group_plan=[256, 512, 256],
                      producer_cycles=[20, 10, 5], consumer_cycles=[30, 10, 5])
        self.assertEqual(ideal(serial), 85)
        for bad in ([256, 512, 255], [257, 513, 254], [512, 0, 512], "512,512"):
            with self.assertRaisesRegex(ValueError, "group plan"):
                ideal(dict(serial, group_plan=bad))
        self.r["serial"]["group_plan"] = [512, 512]
        with self.assertRaisesRegex(ValueError, "different group"):
            self.score()

    def test_fusion_needs_control(self):
        for r in (self.r["serial"], self.r["pipeline"]):
            r.update(delivery="ordered-packed-map", slots=1, packing=2, prep=2, ptx_sha256="e"*64)
        self.r["serial"].update(mapper_cycles=[5, 5])
        pipe = self.r["pipeline"]
        pipe.update(fused=1)
        with self.assertRaisesRegex(ValueError, "missing or extraneous"):
            self.score()
        self.r["unfused"] = dict(pipe, name="unfused", fused=0, C_cycles=87)
        result = self.score()
        self.assertIsNone(result["eta"])
        self.assertAlmostEqual(result["S_refill"] * result["S_schedule_only"], result["S_overlap"])
        self.assertAlmostEqual(result["eta_unfused"], 13/15)
        self.r["unfused"].update(prep=3)
        with self.assertRaisesRegex(ValueError, "unmatched unfused"):
            self.score()

    def test_contention_gate(self):
        self.r["e2_cycles"]["BA_last"] += 10
        self.assertNotIn("S_total", self.score())

    def test_reject_invalid_records(self):
        for key, value in (("kind", "sampled"), ("rows", 64), ("dynamic_topk", False),
                           ("includes_preparation", False), ("slots_sha256", ["bad"]),
                           ("C_cycles", float("nan")), ("hardware_sha256", "f"*64)):
            with self.subTest(key=key):
                self.setUp()
                self.r["pipeline"][key] = value
                with self.assertRaises(ValueError):
                    self.score()

    def test_invalid_serial_accounting(self):
        self.r["serial"]["consumer_cycles"][-1] += 1
        with self.assertRaises(ValueError):
            self.score()


if __name__ == "__main__":
    unittest.main()
