"""CPU regression tests for replacing only non-anchor Serial times."""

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
    kind = "measured" if anchor else "interpolated" if b < m.BATCHES[n] else "extrapolated"
    return dict(profile=p, length=n, offset=o, batch=b, scenario="nominal",
                model_version="V7", async_source="V7 model", model=m.MODELS[p],
                anchor_batch=m.BATCHES[n], rows_per_request=1024, native_source=kind,
                native_status=kind, native_arm="serial", native_board="gpu", service_board="gpu",
                native_sha256="a" * 64, native_b1_us=6., native_target_us=6.,
                native_us=6., serial_us=serial, async_us=4., native_over_serial=6 / serial,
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


if __name__ == "__main__":
    unittest.main()
