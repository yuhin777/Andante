"""Direct prepared replay checks with synthetic descending score streams."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prepared_batch import adapter_bytes, calibrated, load_services, study
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board


class PreparedBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()
        cls.base = Board(170, 2981, 128, 1071, 256, 354, 930, 6246, 1670)
        cls.traces = [GroupTrace(0, (), (0,) * 8)] * 128

    def replay(self, name="glm", scenario="nominal", sweep=False, **changes):
        # Supply no projection, native batch or throughput timings.
        sample = dict(profile=name, length=131072, offset=200000, batch=4,
                      consumer_us=800, conversion_us=15, sha256="test", board="synthetic")
        sample.update(changes)
        return study(self.engine, self.base, sample, self.traces, scenario, sweep=sweep)

    def test_nominal_sweep_replays_each_complete_batch(self):
        original, events = self.replay()
        rows, timeline = self.replay(sweep=True)
        self.assertEqual([r["batch"] for r in rows], list(range(1, 17)))
        self.assertEqual([r for r in rows if r["batch"] in (1, 4)], original)
        self.assertEqual([e for e in timeline if e["batch"] in (1, 4)], events)
        self.assertEqual(len(timeline), 2 * sum(range(1, 17)))
        for row in rows:
            b = row["batch"]
            self.assertEqual(row["conversion_us"], 15 * b)
            self.assertEqual(row["dispatch_us"], 32 * b)
            drain = max(e["complete_us"] for e in timeline if e["batch"] == b and e["arm"] == "async")
            self.assertAlmostEqual(row["async_us"], drain + 47 * b)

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

class Calibration(unittest.TestCase):
    def setUp(self):
        self.sample = dict(profile="glm", length=131072, batch=4, offset=200000,
                           sha256="original", board="prior", conversion_us=10, consumer_us=20)
        q, suffix = adapter_bytes(CONTINUOUS_PROFILES["glm"])
        self.record = dict(
            schema="sm120.prepared.v1", boundary="prepared_sparse", tier="confirm",
            workload="glm", context=131072, seed_offset=200000, rows=1024, counts=[1, 4],
            device=dict(uuid="fresh", gpu="NVIDIA GeForce RTX 5090", sms=170),
            requests=[dict(inputs_sha256=str(i), ids_sha256=str(i)) for i in range(4)],
            conversion=dict(verified=True, rows=1024, heads=32, appended_keys=256, requantize=False,
                            query_bytes=q, append_bytes=suffix, history_bytes=0, map_bytes=0,
                            implementation="five preallocated byte copies", logical_read_bytes=q + suffix,
                            logical_write_bytes=q + suffix, samples_us=list(range(9, 30))),
            cases=[])
        for b in (1, 4):
            rows = [dict(arm=arm, pair=i, unmarked_us=2500*b)
                    for i in range(21) for arm in ("serial", "pipeline")]
            if b == 1:
                for r in rows[::2]:
                    r.update(index_us=100, map_attention_us=800 + r["pair"], marked_us=900 + r["pair"])
            self.record["cases"].append(dict(batch=b, inputs_verified=True, verified=True,
                                             pairs=21, samples=rows, finite_rows=1024*b))

    def test_source_and_trace_bindings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "confirmed/200000/131072/glm/run.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(self.record))
            with self.assertRaisesRegex(ValueError, "winners"):
                load_services(root, [self.sample])
            digest = hashlib.sha256(b'[["glm",131072,200000,"0","0"]]').hexdigest()
            with patch("prepared_batch.REQUEST_ZERO", digest):
                x, = load_services(root, [self.sample])
            self.assertEqual((x["board"], x["sha256"]), ("fresh", hashlib.sha256(path.read_bytes()).hexdigest()))
            self.assertEqual((x["trace_board"], x["trace_sha256"]), ("prior", "original"))
            self.assertEqual((x["consumer_us"], x["conversion_us"]), (810, 19))

    def test_reject_foreign_or_incomplete_measurements(self):
        record = self.record
        case = record["cases"][0]
        for obj, key, bad in ((record, "boundary", "complete"), (record, "seed_offset", 400000),
                              (record["device"], "sms", 84), (case, "inputs_verified", False),
                              (case["samples"][0], "pair", 1), (case["samples"][0], "marked_us", 890),
                              (record["conversion"], "history_bytes", 32),
                              (record["conversion"], "samples_us", [float("nan")] * 21)):
            original, obj[key] = obj[key], bad
            with self.subTest(field=key), self.assertRaises(ValueError):
                calibrated(self.sample, record)
            obj[key] = original
