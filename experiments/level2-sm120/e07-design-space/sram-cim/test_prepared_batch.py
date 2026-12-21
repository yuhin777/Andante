"""Direct prepared replay checks with synthetic descending score streams."""

import unittest

from prepared_batch import adapter_bytes, study
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board


class PreparedBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()
        cls.base = Board(170, 2981, 128, 1071, 256, 354, 930, 6246, 1670)
        cls.traces = [GroupTrace(0, (), (0,) * 8)] * 128

    def replay(self, name="glm", scenario="nominal", **changes):
        # Supply no projection, native batch or throughput timings.
        sample = dict(profile=name, length=131072, offset=200000, batch=4,
                      consumer_us=800, conversion_us=15, sha256="test", board="synthetic")
        sample.update(changes)
        return study(self.engine, self.base, sample, self.traces, scenario)

    def test_real_joins_and_final_output(self):
        (one, full), events = self.replay()
        self.assertEqual(one["scheduling"], 1)
        self.assertEqual(one["async_overlap_us"], 0)
        self.assertAlmostEqual(full["serial_us"], 4 * one["serial_us"])
        self.assertGreater(full["async_overlap_us"], 0)
        for row in (one, full):
            b = row["batch"]
            self.assertEqual(row["prepare_us"], 0)
            for arm in ("serial", "async"):
                t = [r for r in events if r["batch"] == b and r["arm"] == arm]
                self.assertEqual(len(t), b)
                self.assertEqual(min(r["scan_us"] for r in t), 0)
                self.assertEqual(max(r["prepared_us"] for r in t), 0)
                for r in t:
                    self.assertAlmostEqual(r["joined_us"] - r["visible_us"], 853 / 2730)
                    self.assertLessEqual(r["joined_us"], r["consume_us"])
                core = max(r["complete_us"] for r in t)
                self.assertEqual(core, row[arm + "_core_us"])
                self.assertEqual(core + b * 32, row[arm + "_no_copy_us"])
                self.assertEqual(core + b * (32 + 15), row[arm + "_us"])

    def test_only_adapter_in_timed_input_path(self):
        a, prior = self.replay()
        b, after = self.replay(prepare_us=10000, native_serial_us=1, native_pipeline_us=2)
        self.assertEqual((a, prior), (b, after))
        changed, other = self.replay(conversion_us=21)
        self.assertEqual(prior, other)
        for x, y in zip(a, changed):
            for arm in ("serial", "async"):
                self.assertAlmostEqual(y[arm + "_us"] - x[arm + "_us"], 6 * x["batch"])
        for bad in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                self.replay(conversion_us=bad)

    def test_traffic(self):
        for p in CONTINUOUS_PROFILES.values():
            q, tail = adapter_bytes(p)
            self.assertEqual(q, 1024 * p.heads * (64 + 4 + 4))
            self.assertEqual(tail, (256 if p.k == 512 else 1024) * 68)
        (one, full), _ = self.replay("kimi", "cold")
        for x in (one, full):
            b = x["batch"]
            self.assertEqual(x["conversion_read_bytes"], x["conversion_write_bytes"])
            self.assertEqual(x["conversion_read_bytes"], b * 1024 * (32 * 72 + 68))
            self.assertEqual(x["id_read_bytes"], b * 1024 * 2048 * 4)
            self.assertEqual(x["id_read_bytes"], x["id_write_bytes"])
            self.assertEqual(x["index_external_bytes"], x["index_bytes"])
            self.assertEqual(x["main_external_bytes"], x["main_bytes"])
