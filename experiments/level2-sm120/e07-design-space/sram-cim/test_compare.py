"""Synthetic confirmation, scheduling and aggregation checks without a GPU."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ceiling import LENGTHS, OFFSETS, collect
from compare import LENGTH, PROFILES, compare, report
from model.sm120.frontend.prefill import CIM_PROFILES


def fixture(root):
    """Give the selected profiles different clocks from the rest of the matrix."""
    board = dict(sms=170, mhz=3000, launch=128, grid_launch=900, credits=256,
                 l2_cycles=301, dram_cycles=902, l2_gbps=4000, dram_gbps=1000)
    (root / "calibration.json").write_text(json.dumps(dict(board=board)))
    (root / "scored").mkdir()
    rows, schedule = [], []
    for name in CIM_PROFILES:
        for n in LENGTHS:
            for i, offset in enumerate(OFFSETS):
                selected = n == LENGTH and name in PROFILES
                path = root / f"{name}-{n}-{offset}"
                path.mkdir()
                native = (198, 400, 612)[i]
                # The median of sums differs from the sum of stage medians.
                serial = [dict(pair=j, arm="serial", first_qk_us=40 + (j < 10),
                               index_us=120 + 200*i + (10 <= j < 20), map_attention_us=40)
                          for j in range(21)]
                one = dict(batch=1, verified=True, samples=serial + [dict(arm="pipeline")])
                steady = [dict(pair=j, arm="pipeline", window_us=[1, 256 * (native + j - 10)])
                          for j in range(21)]
                full = dict(batch=8, verified=True, steady=True, windows=[8, 32],
                            rows_per_window=[65536, 262144], samples=steady + [dict(arm="serial")],
                            after={"uuid": "unit", "clocks.sm": "2600" if selected else "2400"})
                raw = dict(tier="confirm", workload=name, context=n, seed_offset=offset, rows=1024,
                           device=dict(uuid="unit", gpu="NVIDIA GeForce RTX 5090", sms=170),
                           conversion=dict(verified=True, history_bytes=0, samples_us=[4]*21),
                           cases=[one, full])
                (path / "run.json").write_text(json.dumps(raw))
                rate = 1024e6 / native
                rows.append(dict(profile=name, length=n, offset=offset, raw=path.name, B=8,
                                 steady_policy="pipeline", steady_rows_s=rate,
                                 steady_rows_s_high=rate, conversion_us=4))
                if selected:
                    duration = (210, 125, 260)[i]
                    key, kv = (1, 1) if name == "csa" else (.375, .4)
                    schedule.append(dict(profile=name, length=n, offset=offset, scenario="nominal",
                                         batch=8, rows=8, producers=170, mhz=2400, join_cycles=723,
                                         key_share=key, kv_share=kv, key_bytes=1e6, kv_bytes=1e6,
                                         prep_bytes=22e6, scan_ext=10e6, gather_ext=12e6,
                                         dram_us=44, l2_us=(46-key-kv)/4, memory_us=44, engine_us=80,
                                         prep_us=44, consumer_us=40, native_us=native,
                                         estimated_us=duration, speedup=native/duration))
    with (root / "scored/by-input.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return schedule


class TestCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.schedule = fixture(cls.root)
        cls.inputs = collect(cls.root)

    def test_paired_offsets_and_table(self):
        schedule = [dict(self.schedule[0], scenario="cold"), *reversed(self.schedule)]
        saved = self.root / "selected.csv"
        rows = compare(self.inputs, schedule, save_schedule=saved)
        with saved.open(newline="") as f:
            self.assertEqual(compare(self.inputs, csv.DictReader(f)), rows)
        with self.assertRaises(FileExistsError):
            compare(self.inputs, schedule, save_schedule=saved)
        self.assertEqual(len(rows), 9)
        first = rows[0]
        self.assertEqual((first["profile"], first["offset"], first["sm_mhz"]), ("csa", 200000, 2400))
        self.assertEqual(first["estimate_rows_s"], 1024e6 / 200)
        self.assertEqual(first["native_rows_s"], 1024e6 / 198)
        self.assertAlmostEqual(first["error_pct"], -1)
        self.assertAlmostEqual(first["speedup"], 198 / 210)
        text = StringIO()
        with redirect_stdout(text):
            report(rows)
        # The middle paired ratio is 612/260. Dividing the median rates gives 400/210.
        self.assertIn("| csa | 2560.00 | 2560.00 | 2.000% | 4876.19 | 2.3538× |", text.getvalue())
        self.assertIn("MAPE 1.000%", text.getvalue())

    def test_missing_duplicate_or_stale_schedule(self):
        row, *rest = self.schedule
        for bad in (rest, [row, *self.schedule]):
            with self.assertRaises(ValueError):
                compare(self.inputs, bad)
        for field in ("batch", "mhz", "join_cycles", "native_us", "prep_us", "consumer_us",
                      "producers", "key_share", "kv_share", "speedup", "estimated_us"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(self.inputs, [dict(row, **{field: 0}), *rest])
        with self.assertRaisesRegex(ValueError, "dispatch"):
            compare(self.inputs, [dict(row, estimated_us=84, speedup=198/84), *rest])
        slower = dict(self.inputs, board=dict(self.inputs["board"], dram_gbps=500))
        with self.assertRaisesRegex(ValueError, "prep_bytes"):
            compare(slower, self.schedule)

    def test_wrong_policy_stale_inputs_and_one_outlier(self):
        chosen = next(r for r in self.inputs["records"] if r["length"] == LENGTH and r["name"] == "csa")
        for changes, message in ((dict(steady_policy="serial"), "pipeline"), (dict(index=150), "5%")):
            records = [dict(r, **changes) if r == chosen else r for r in self.inputs["records"]]
            with self.assertRaisesRegex(ValueError, message):
                compare(dict(self.inputs, records=records), self.schedule)
        records = [r.copy() for r in self.inputs["records"]]
        for r in records:
            del r["index"]
        with self.assertRaisesRegex(ValueError, "--collect"):
            compare(dict(self.inputs, records=records), self.schedule)

    def test_invalid_confirmation(self):
        path = self.root / "csa-524288-200000/run.json"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        for field, value in (("windows", [8, 16]), ("rows_per_window", [65536, 1]), ("verified", False)):
            raw = json.loads(original)
            raw["cases"][1][field] = value
            path.write_text(json.dumps(raw))
            with self.subTest(field=field), self.assertRaises(ValueError):
                collect(self.root)
        raw = json.loads(original)
        raw["cases"][0]["samples"][1]["pair"] = 0
        path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "21 verified"):
            collect(self.root)


if __name__ == "__main__":
    unittest.main()
