"""Accounting, sensitivity and pairing checks without private result files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import contention_sweep as sweep


KEY = "glm", 131072, 200000, 2
QUERY = 1024 * 2 * 1152
IDS = 1024 * 512 * 4
ONE = dict(l2_gbps=6000, dram_gbps=1600, visibility_cycles_per_tile=852, join_cycles=853,
           index_query_bytes=QUERY, id_write_bytes=IDS, index_bytes=9 * QUERY + IDS,
           key_external_share=.5, proxy_l2_bytes=2000000)
COUNTER = dict(l2_read_bytes=1800000, dram_read_bytes=900000, dram_write_bytes=100000)


def point(native, elapsed):
    return dict(native_us=native, async_us=elapsed, serial_us=2 * elapsed,
                native_over_serial=native / (2 * elapsed), serial_over_async=2.,
                native_over_async=native / elapsed, best_native_us="", best_native_over_async="",
                best_native_source="unavailable")


class ContentionSweep(unittest.TestCase):
    def test_input_digest_before_staging(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)
            path = archive / next(iter(sweep.INPUTS))
            path.parent.mkdir(parents=True)
            path.write_text("different")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                sweep.stage(archive, archive / "out")
            self.assertFalse((archive / "out").exists())

    def test_source_pairing_and_competitive_coverage(self):
        fields = dict(profile=KEY[0], length=KEY[1], offset=KEY[2], batch=KEY[3], scenario="nominal",
                      model_version="V7", trace_sha256="t", dispatch_us=1, main_floor_us=3)
        old = dict(**fields, board="gpu", sha256="s", prepare_us=0, conversion_us=0,
                   l2_excess_bytes=0, dram_excess_bytes=0, serial_us=10, async_us=5)
        native = dict(**fields, **point(11, 5), native_board="gpu", service_board="gpu",
                      native_source="measured", native_status="measured", native_arm="serial",
                      calibration_sha256="s")
        sweep.validate_pair(KEY, old, native)
        for change in (dict(native_status="missing"), dict(trace_sha256="b"), dict(best_native_us=8),
                       dict(calibration_sha256="c"), dict(native_source="interpolated")):
            with self.assertRaises(ValueError):
                sweep.validate_pair(KEY, old, dict(native, **change))
        with self.assertRaises(ValueError):
            sweep.validate_pair(KEY, dict(old, dram_excess_bytes=1), native)
        anchor = dict(native, batch=4, native_pipeline_us=8, native_batched_us=7, native_barrier_us=9,
                      best_native_us=7, best_native_source="measured", best_native_over_async=1.4)
        sweep.validate_pair((*KEY[:3], 4), dict(old, batch=4), anchor)
        with self.assertRaises(ValueError):
            sweep.validate_pair((*KEY[:3], 4), dict(old, batch=4), dict(anchor, best_native_us=8))

    def test_v7_and_phased_traffic(self):
        cases = {c.name: c for c in sweep.scenarios(.25)}
        base, avg, _, ledger, _ = sweep.service(ONE, COUNTER, cases["v7"], True)
        self.assertAlmostEqual(avg.scan, 5 / 9)
        self.assertEqual(ledger["stores"], IDS)
        self.assertEqual(ledger["scan_l2"], 9 * QUERY)
        self.assertEqual(ledger["scan_dram"], 5 * QUERY)
        for name in ("nominal", "equal_client", "per_source", "l2_050", "both_075", "dram_0875", "scan_first",
                     "main_first"):
            board, delivery, grid, traffic, _ = sweep.service(ONE, COUNTER, cases[name], True)
            self.assertEqual(ledger, traffic)
            self.assertEqual(board.l2_gbps, cases[name].l2 * base.l2_gbps)
            self.assertEqual(board.dram_gbps, cases[name].dram * base.dram_gbps)
            self.assertEqual(grid.per_source, name not in ("equal_client", "scan_first", "main_first"))
            self.assertEqual(delivery.scan, .5)
            self.assertEqual(grid.query_bytes, QUERY // sweep.TILES)
        for name in ("nominal", "equal_client", "per_source", "v7"):
            _, _, grid, _, _ = sweep.service(ONE, COUNTER, cases[name], False)
            self.assertEqual(grid.per_source, name == "per_source")

    def test_read_perturbations_preserve_writes(self):
        cases = {c.name: c for c in sweep.scenarios(.25)}
        for name, dram, k in (("k_quad", 1000000, 3), ("k_cold", 1000000, 9),
                              ("main_half_reads", 550000, 5), ("main_mid_reads", 1450000, 5),
                              ("main_cold", 2000000, 5), ("cold_both", 2000000, 9)):
            _, delivery, _, ledger, _ = sweep.service(ONE, COUNTER, cases[name], False)
            self.assertEqual(ledger["scan_dram"], k * QUERY)
            self.assertEqual(ledger["main_dram"], dram)
            self.assertEqual(delivery.gather, dram / ledger["main_l2"])

    def test_offset_ratios_before_reduction(self):
        rows = []
        for offset, n, old, new in zip(sweep.OFFSETS, (1, 2, 4), (8, 6, 2), (4, 10, 5), strict=True):
            row = dict(scenario="nominal", profile="glm", length=131072, batch=2, offset=offset,
                       async_us=new, serial_us=2 * new)
            sweep.compare(point(n, old), row)
            rows.append(row)
        summary = sweep.reduce_offsets(rows)
        self.assertEqual(summary["native_over_async"], .25)
        self.assertEqual(summary["best_native_over_async"], "")
        self.assertNotEqual(summary["native_us"] / summary["async_us"], .25)
        self.assertAlmostEqual(summary["async_us_vs_v7_pct"], 100 * (10 / 6 - 1))
        for change in (dict(profile="ax"), dict(scenario="v7"), dict(offset=sweep.OFFSETS[0])):
            with self.assertRaises(ValueError):
                sweep.reduce_offsets([*rows[:2], dict(rows[2], **change)])

    def test_stressed_main_floor_charged_once(self):
        board, _, _, _, _ = sweep.service(ONE, COUNTER, sweep.Scenario("v7"), False)
        traffic = dict(scan_l2=9 * QUERY, scan_dram=5 * QUERY, stores=IDS,
                       main_l2=16000000, main_dram=16000000)
        mhz = board.mhz
        event = dict(prepare=0, prepared=0, scan=0, visible=20 * mhz - 853, joined=20 * mhz,
                     consume=20 * mhz, complete=30 * mhz)
        run = dict(**traffic, completed_rows=1024, joins=1, admissions=128, reused=0, prep_pressure=0,
                   peak_l2=.4, peak_dram=1., main_alone=2 * mhz, main_joint=0, consumer_pressure=2 * mhz,
                   scan_pressure=0, scan_alone=0, scan_joint=0, cycles=30 * mhz, timeline=[event])
        args = (1, traffic, "async", board, 10., 8., 1.)
        self.assertEqual(sweep.audit(run, *args)["main_loss_us"], 2.)
        for change in (dict(peak_l2=1.1), dict(stores=IDS * 2), dict(main_joint=1 * mhz),
                       dict(main_alone=0), dict(reused=1), dict(timeline=[dict(event, joined=1)])):
            with self.assertRaises(ValueError):
                sweep.audit(dict(run, **change), *args)


if __name__ == "__main__":
    unittest.main()
