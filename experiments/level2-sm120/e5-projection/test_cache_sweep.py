"""Independent break-even arithmetic and cache scenario checks."""

import unittest

import cache_sweep as study
from cache_thresholds import METRICS, brackets, loss_detail, thresholds


def row(label, native, elapsed, offset=200000):
    result = dict(profile="kimi", length=131072, batch=4, scenario=label, offset=offset,
                  native_us=native, async_us=elapsed, serial_us=13., best_native_us=native-1,
                  delta_dram_bytes=20., delta_dram_pct=4., main_solo_us=6., dispatch_us=1.,
                  async_main_joint_us=1., serial_main_joint_us=0., key_external_share=.5,
                  native_source="measured", best_native_source="measured", andante_source="prediction")
    for m in METRICS:
        a, b = (result[f + "_us"] for f in m.split("_over_"))
        result[m] = a / b
        result[m + "_slack_us"] = a - b
    return result


class Limits(unittest.TestCase):
    def test_transitions_in_both_directions_and_ties(self):
        points = [(n, x) for n, x in enumerate([1.5, .8, 1., 1., 1.1, .9])]
        changes = list(brackets(points))
        self.assertEqual([(a[0], b[0]) for _, _, a, b in changes], [(0, 1), (1, 2), (3, 4), (4, 5)])
        self.assertEqual([x for x, _, _, _ in changes],
                         ["loss_of_margin", "recovery", "recovery", "loss_of_margin"])
        for x, status in ((1., "at"), (1.1, "above"), (.9, "below")):
            self.assertEqual(list(brackets([(0, x), (1, x)]))[0][:2], (status + "_at_all_samples", 0))

    def test_paired_slack_and_no_unmatched_competitor(self):
        # Ratio median and time margin median are independent paired summaries.
        group = [row("nominal", n, d, o) for o, n, d in zip(study.OFFSETS, (10, 15, 24), (11, 14, 21))]
        baseline = study.v8.reduce_offsets(group)
        self.assertAlmostEqual(baseline["native_over_async"], 15 / 14)
        self.assertEqual(baseline["native_over_async_slack_us"], 1.)
        damaged = row("stress", 12, 15)
        metrics = [dict(r, best_native_over_async="") for r in (baseline, damaged)]
        info = list(thresholds(dict(nominal=metrics[0], stress=metrics[1]),
                               {"hit_loss": {.2: "stress"}}, "median"))
        self.assertEqual({a["metric"] for a in info}, set(METRICS[:-1]))
        by_name = {a["metric"]: a for a in info}
        x = by_name["native_over_async"]
        self.assertAlmostEqual(x["latency_slack_pct"], 100 / 14)
        self.assertEqual((x["latency_slack_us"], x["left_pct"], x["right_pct"]), (1., 0., 20.))
        self.assertEqual(x["right_extra_dram_bytes"], 20.)
        self.assertEqual(by_name["native_over_serial"]["right_extra_dram_bytes"], 0.)

    def test_bridge_uses_offset_of_the_selected_ratio(self):
        baseline = [row("nominal", 12, 10, o) for o in study.OFFSETS]
        group = [row("stress", 12, d, o) for o, d in zip(study.OFFSETS, (13, 16, 15))]
        group[2].update(main_solo_us=7., async_main_joint_us=4.)
        result = loss_detail(group, baseline, "native_over_async", baseline[0], baseline[0])
        self.assertEqual((result["offset"], result["deficit_us"]), (400000, 3.))
        self.assertEqual(result["delta_deficit_us"], 5.)
        self.assertEqual(result["delta_outside_main_us"], 1.)

    def test_refinement_preserves_coarse_grid_and_deduplicates(self):
        bracket = dict(profile="kimi", length=131072, batch=4, metric="best_native_over_async",
                       transitions=1, axis="dram_loss", left_pct=10., right_pct=12.5)
        other = dict(bracket, axis="persistent_loss", left_pct=10., right_pct=20.)
        fine, static, extra = study.refine([bracket, bracket, other, dict(other, batch=2)])
        self.assertEqual(len(static), 10)  # Nominal plus nine subdivisions.
        self.assertEqual(len(extra), 9)
        self.assertTrue(all(persist for _, _, persist in extra))
        self.assertEqual(len(fine["dram_loss"]), len(study.DRAM) + 9)
        self.assertEqual(fine["dram_loss"][.125], "dram_0875")

    def test_parameter_bounds_and_no_write_double_count(self):
        # Writeback exceeds in-range L2 writes. It must not reduce the read budget.
        r = dict(l2_read_bytes=100, dram_read_bytes=60, l2_write_bytes=5, dram_write_bytes=9)
        self.assertEqual(study.residual(r), 40)
        with self.assertRaises(ValueError):
            study.residual(dict(r, dram_read_bytes=101))
        for bad in (-.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                list(study.experiments(bad))
        self.assertEqual(list(study.experiments(.03))[-1], ("transfer", .03, False))

    def test_retains_all_v8_knobs_and_exact_endpoints(self):
        cases = list(study.cases({}, .25, None))
        self.assertEqual(cases[:20], list(study.v8.scenarios(.25)))
        by_label = {s.name: s for s in cases}
        self.assertEqual(len(by_label), len(cases))
        for x, label in study.DRAM.items():
            self.assertEqual(by_label[label].dram, 1 - x)
        for x, label in study.KEY.items():
            self.assertEqual(by_label[label].key_share, x)
        self.assertEqual(max(study.LOCAL), 1.)
        self.assertEqual(max(study.TAIL), 1.)


if __name__ == "__main__":
    unittest.main()
