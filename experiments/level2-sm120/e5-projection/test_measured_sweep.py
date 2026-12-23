"""CPU regression tests for replacing only non-anchor Serial times."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import measured_sweep as m


def frozen(k):
    p, n, o, b = k
    anchor = k in m.CASES
    serial = 4. if b == 1 else 8.
    wait = 0. if b == 1 else .25
    kind = "measured" if anchor else "interpolated" if b < m.BATCHES[n] else "extrapolated"
    return dict(profile=p, length=n, offset=o, batch=b, scenario="nominal",
                model_version="V7", async_source="V7 model", model=m.MODELS[p],
                anchor_batch=m.BATCHES[n], rows_per_request=1024, native_source=kind,
                native_status=kind, native_arm="serial", native_board="gpu", service_board="gpu",
                native_sha256="a" * 64, native_b1_us=6., native_target_us=6.,
                native_us=6., serial_us=serial, async_us=4., native_over_serial=6 / serial,
                dispatch_us=.2, conversion_us=0., main_floor_us=2., async_main_loss_us=wait,
                async_main_busy_us=2. + wait, serial_core_us=serial - .2, async_core_us=3.8,
                serial_over_async=serial / 4, native_over_async=1.5,
                best_native_source="measured" if anchor else "estimated policy envelope",
                best_native_arm="pipeline", best_native_us=5., best_native_over_async=1.25,
                native_pipeline_us=5., native_batched_us=8., native_barrier_us=7.,
                native_pipeline_over_async=1.25, native_batched_over_async=2., native_barrier_over_async=1.75)


def rolled(row):
    result = dict(row, native_median_us=row["native_us"], async_median_us=row["async_us"],
                  ratio_min=1.5, ratio_max=1.5, offsets=3)
    for key in ("offset", "native_us", "async_us", "native_status", "native_sha256"):
        del result[key]
    return result


def capture(k, status="measured"):
    p, n, o, b = k
    recorded = status != "missing"
    return dict(profile=p, length=n, offset=o, batch=b, status=status,
                source=m.origin(*k), native_serial_us=8. if status == "measured" else "",
                native_board="gpu" if recorded else "", native_sha256="b" * 64 if recorded else "",
                raw="b.json" if recorded else "", reason="" if status == "measured" else status,
                request_sha256="c" * 64, anchor_sha256="a" * 64)


class MeasuredSweep(unittest.TestCase):
    key = ("ax", 131072, 200000, 5)

    def test_anchor_never_replaced(self):
        for k in m.CASES:
            raw = frozen(k)
            result = m.pair(raw, None)
            self.assertTrue(all(result[field] == value for field, value in raw.items()))
            self.assertEqual(result["delta_native_over_async"], 0.)
            with self.assertRaises(ValueError):
                m.pair(raw, capture(k))

    def test_provenance_and_control(self):
        r = m.pair(frozen(self.key), capture(self.key))
        self.assertEqual(r["original_native_source"], "extrapolated")
        self.assertEqual(r["native_status"], "measured")
        self.assertEqual(r["native_sha256"], "b" * 64)
        self.assertEqual(r["native_over_async"], 2.)
        self.assertEqual(r["delta_native_over_async"], .5)
        self.assertEqual(r["delta_serial_over_async"], 0.)
        self.assertEqual(r["best_native_source"], "unavailable")
        self.assertTrue(all(r[k] == "" for k in m.CONTROLS))
        for field, invalid in (("offset", 400000), ("anchor_sha256", "b" * 64), ("native_board", "other"),
                               ("source", "heldout"), ("native_serial_us", float("nan")),
                               ("request_sha256", ""), ("native_sha256", ""), ("status", "estimated")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                m.pair(frozen(self.key), dict(capture(self.key), **{field: invalid}))

    def test_heldout_and_coverage(self):
        self.assertEqual(len(m.SUPPLEMENT), 1176)
        self.assertEqual(sum(m.origin(*k) == "heldout" for k in m.SUPPLEMENT), 28)
        k = ("glm", 262144, 400000, 16)
        self.assertEqual(m.pair(frozen(k), capture(k))["native_origin"], "heldout")
        for invalid in (dict(capture(k), source="supplemental"), capture(k, "oom")):
            with self.assertRaises(ValueError):
                m.pair(frozen(k), invalid)

    def test_gaps(self):
        for status in ("oom", "not_run", "missing"):
            keys = [("ax", 131072, o, 5) for o in m.OFFSETS]
            rows = [m.pair(frozen(k), capture(k, status if k == keys[1] else "measured")) for k in keys]
            item = m.reduce_offsets(rolled(frozen(keys[0])), rows)
            self.assertEqual(item["measured_offsets"], 2)
            self.assertEqual(item[status + "_offsets"], 1)
            self.assertEqual(item["status_300000"], status)
            for field in ("native_median_us", "native_over_serial", "native_over_async", "ratio_min",
                          "ratio_max", "delta_native_over_async", "change_pct_native_over_async"):
                self.assertEqual(item[field], "")
            self.assertEqual(item["serial_over_async"], 2.)
            self.assertEqual(item["original_native_over_async"], 1.5)
            for bad in (dict(native_serial_us=5), dict(reason="")):
                with self.assertRaises(ValueError):
                    m.pair(frozen(keys[1]), dict(capture(keys[1], status), **bad))

    def test_pair_before_reduction(self):
        keys = [("ax", 131072, o, 5) for o in m.OFFSETS]
        rows = []
        for key, t, elapsed in zip(keys, (1, 2, 5), (4, 10, 5), strict=True):
            old = dict(frozen(key), async_us=elapsed, serial_us=2 * elapsed)
            rows.append(m.pair(old, dict(capture(key), native_serial_us=t)))
        base = dict(rolled(frozen(keys[0])), serial_us=10., async_median_us=5.)
        r = m.reduce_offsets(base, rows)
        self.assertEqual(r["native_over_async"], median((1/4, 2/10, 1)))
        self.assertNotEqual(r["native_over_async"], r["native_median_us"] / r["async_median_us"])
        with self.assertRaises(ValueError):
            m.reduce_offsets(base, [rows[0], rows[1], rows[1]])

    def test_deficits_follow_each_median_offset(self):
        rows = []
        for offset, t, elapsed in zip(m.OFFSETS, (3., 5., 4.), (6., 7., 5.), strict=True):
            key = ("ax", 131072, offset, 5)
            old = dict(frozen(key), async_us=elapsed, async_core_us=elapsed - .2,
                       serial_over_async=8 / elapsed)
            rows.append(m.pair(old, dict(capture(key), native_serial_us=t)))
        base = dict(rolled(frozen(self.key)), async_median_us=6., serial_over_async=8 / 6)
        losses, below = m.shortfalls(rows, m.reduce_offsets(base, rows))
        self.assertEqual(len(losses), 6)
        self.assertEqual([(r["metric"], r["offset"], r["ref_us"]) for r in below],
                         [("native_over_serial", 400000, 4.), ("native_over_async", 300000, 5.)])
        for r in losses + below:
            self.assertEqual(r["reference_source"], "measured")
            self.assertAlmostEqual(r["ref_us"] / r["total_us"], r["ratio"])
            self.assertAlmostEqual(r["total_us"] - r["ref_us"], r["deficit_us"])
            self.assertAlmostEqual(r["solo_main_us"] + r["exposed_us"] + r["main_wait_us"]
                                   + r["control_us"], r["total_us"])
            self.assertAlmostEqual(r["exposed_us"] + r["main_wait_us"] + r["control_us"]
                                   - r["ref_above_solo_main_us"], r["deficit_us"])

    def test_missing_offset_and_shared_control(self):
        rows = []
        for off in m.OFFSETS:
            k = ("ax", 131072, off, 5)
            old = dict(frozen(k), async_us=8.125, async_core_us=7.925, serial_over_async=8 / 8.125)
            data = capture(k, "oom") if off == 300000 else dict(capture(k), native_serial_us=6.)
            rows.append(m.pair(old, data))
        base = dict(rolled(old), async_median_us=8.125)
        losses, below = m.shortfalls(rows, m.reduce_offsets(base, rows))
        self.assertEqual(len(losses), 7)
        self.assertEqual([r["metric"] for r in below], ["serial_over_async"])
        self.assertEqual(below[0]["offset"], 300000)
        self.assertEqual(below[0]["reference_source"], "V7 model")
        self.assertEqual(below[0]["native_source"], "unavailable")
        self.assertEqual(below[0]["common_control_us"], .2)
        self.assertAlmostEqual(below[0]["deficit_us"], .125)
        self.assertIn("cancels", below[0]["reason"])
        self.assertNotIn("within the dispatch", below[0]["reason"])
        self.assertFalse(any(r["reference"] != "serial" and r["offset"] == 300000 for r in losses))

    def test_anchor_best_and_invalid_charges(self):
        rows = []
        for o in m.OFFSETS:
            old = dict(frozen(("ax", 131072, o, 1)), best_native_us=3.9, native_pipeline_us=3.9,
                       best_native_over_async=3.9/4, native_pipeline_over_async=3.9/4)
            rows.append(m.pair(old, None))
        losses, below = m.shortfalls(rows, m.reduce_offsets(rolled(old), rows))
        self.assertEqual(len(losses), 3)
        self.assertEqual(len(below), 1)
        self.assertEqual(below[0]["arm"], "pipeline")
        self.assertEqual(below[0]["metric"], "best_native_over_async")
        self.assertIn("within the dispatch", below[0]["reason"])
        for change in (dict(dispatch_us=3.), dict(async_main_busy_us=1.),
                       dict(native_source="interpolated"), dict(best_native_source="estimated policy envelope"),
                       dict(native_origin="supplemental"), dict(conversion_us=1.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                m.deficit(dict(rows[0], **change), "best_native_over_async")

    def test_empty_or_duplicate_input(self):
        with TemporaryDirectory() as root:
            p = Path(root)
            m.write(p, "data.csv", [capture(self.key)] * 2)
            with self.assertRaises(ValueError):
                m.keyed(p / "data.csv", {self.key})
            m.write(p, "partial.csv", [capture(self.key)])
            with self.assertRaises(ValueError):
                m.keyed(p / "partial.csv", m.SUPPLEMENT)

    def test_merge_all_offsets(self):
        with TemporaryDirectory() as root:
            p = Path(root)
            m.write(p, "by-offset.csv", [frozen(k) for k in sorted(m.GRID)])
            m.write(p, "summary.csv", [rolled(frozen((n, length, 200000, b)))
                                       for n, length in m.SHAPES for b in m.SIZES])
            m.write(p, "supplemental.csv", [capture(k, "oom" if k == self.key else "measured")
                                             for k in sorted(m.SUPPLEMENT)])
            with self.assertRaises(ValueError):
                m.report(p, p / "supplemental.csv", p / "out")
            with patch.dict(m.FROZEN, {f: m.digest(p / f) for f in m.FROZEN}):
                m.report(p, p / "supplemental.csv", p / "out")
            data = m.keyed(p / "out/by-offset.csv", m.GRID)
            self.assertEqual(sum(x["native_origin"] == "anchor" for x in data.values()), 168)
            self.assertEqual(len(m.keyed(p / "out/gaps.csv", {self.key})), 1)
            for name, count in (("losses.csv", 84), ("below-parity.csv", 28)):
                with (p / "out" / name).open(newline="") as f:
                    records = list(csv.DictReader(f))
                self.assertEqual(len(records), count)
                self.assertTrue(all(r["metric"] == "native_over_serial" and r["native_origin"] == "anchor"
                                    for r in records))


if __name__ == "__main__":
    unittest.main()
