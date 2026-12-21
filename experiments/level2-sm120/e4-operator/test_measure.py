"""Synthetic checks of archival validation. No GPU required."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matched import BUNDLE, check_observations, pair
from measure import ARMS, ENVIRONMENT, IDENTITY, MARKS, PAIRS, check_inputs, conversion, summarize


class PreparedTest(unittest.TestCase):
    @staticmethod
    def case(batch):
        samples = []
        for pair in range(PAIRS):
            for arm in (ARMS if pair % 2 == 0 else ARMS[::-1]):
                x = dict(pair=pair, arm=arm, unmarked_us=batch * (10 + pair + (arm == "serial")))
                if batch == 1 and arm == "serial":
                    x.update(index_us=6, map_attention_us=13, marked_us=19)
                samples.append(x)
        return dict(batch=batch, finite_rows=batch * 1024, pairs=PAIRS, samples=samples,
                    verified=True, inputs_verified=True)

    def test_reject_replaced_campaign(self):
        with self.assertRaisesRegex(ValueError, "Four-arm observations"):
            check_observations({f"confirmed/{i}/run.json": "0" * 64 for i in range(84)})

    def test_unmarked_medians(self):
        for b in (1, 4, 8):
            r = summarize(self.case(b), b)
            self.assertEqual(r["native_us"], b * 20)
            self.assertEqual(r["native_serial_us"], b * 21)
            self.assertEqual(r["native_arm"], "pipeline")
            self.assertEqual(r["marked_us"], 19 if b == 1 else "")

    def test_reject_broken_pairs_or_marks(self):
        for field in ("verified", "inputs_verified", "pairs", "finite_rows"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize({**self.case(1), field: False}, 1)
        for field in (*MARKS, "pair", "unmarked_us"):
            case = self.case(1)
            case["samples"][0][field] = 999 if field != "unmarked_us" else float("nan")
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(case, 1)

    @staticmethod
    def raw():
        gpu = dict.fromkeys(ENVIRONMENT, "fixture")
        gpu.update(gpu="NVIDIA GeForce RTX 5090", sms=170, sm=[12, 0],
                   uuid="GPU-00000000-0000-0000-0000-000000000000")
        requests = []
        for i in range(4):
            request = dict.fromkeys(IDENTITY, str(i))
            request.update(results_sha256="a"*64, checked_sha256="a"*64,
                           output_sha256="b"*64, lse_sha256=None, validation=dict(rows=1024))
            requests.append(request)
        return dict(schema="sm120.prepared.v1", tier="confirm", boundary="prepared_sparse",
                    workload="csa", context=131072, seed_offset=200000, rows=1024,
                    requests=requests, cases=[{}, {}], counts=[1, 4], device=gpu)

    def test_private_requests_and_environment(self):
        key = "csa", 131072, 200000
        old = self.raw()
        for field in (*IDENTITY, "results_sha256", "output_sha256"):
            log = deepcopy(old)
            log["requests"][3][field] = "changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_inputs(log, old, key)
        log = deepcopy(old)
        log["device"]["driver"] = "different"
        log["requests"][3].update(results_sha256="c"*64, checked_sha256="c"*64)
        self.assertEqual(check_inputs(log, old, key), (False, [False, False, False, True]))

    def test_reject_old_window_and_other_target(self):
        log = self.raw()
        for delta in (dict(boundary="operator"), dict(tier="check"),
                      dict(device={**log["device"], "sms": 84})):
            with self.assertRaises(ValueError):
                check_inputs({**log, **delta}, log, ("csa", 131072, 200000))

    def test_fixed_reference_even_when_another_schedule_wins(self):
        key = "csa", 131072, 200000, 1
        prior = dict(summarize(self.case(1), 1), raw="confirmed/200000/131072/csa/run.json",
                     native_board="gpu", native_sha256="previous", conversion_us=2,
                     trace_board="gpu0", trace_sha256="trace")
        row = dict(bundle=BUNDLE, native_board="gpu", prior_board="gpu", prior_sha256="previous",
                   same_environment="True", raw="200000/131072/csa/run.json", native_sha256="current",
                   prior_serial_us=21, prior_pipeline_us=20, prior_optimized_us=20,
                   prior_optimized_arm="pipeline", serial_us=22, pipeline_us=19, barrier_us=18,
                   batched_us=17, best_arm="batched", best_us=17)
        result = pair(key, row, prior)
        self.assertEqual((result["native_us"], result["best_native_us"]), (22, 17))
        self.assertEqual((result["prior_native_serial_us"], result["prior_native_us"]), (21, 20))
        self.assertEqual((result["native_sha256"], result["calibration_sha256"]), ("current", "previous"))
        self.assertEqual(result["map_attention_us"], 13)
        for field in ("bundle", "native_board", "prior_sha256", "same_environment",
                      "best_arm", "best_us", "prior_serial_us", "prior_optimized_us"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                pair(key, {**row, field: 0}, prior)

    def test_conversion(self):
        info = dict(verified=True, history_bytes=0, map_bytes=0, requantize=False,
                    logical_read_bytes=10, logical_write_bytes=10, query_bytes=8, append_bytes=2,
                    samples_us=[1]*PAIRS)
        self.assertEqual(conversion(info, info), 1)
        for field in ("history_bytes", "append_bytes", "logical_read_bytes", "requantize"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                conversion({**info, field: 1}, info)


if __name__ == "__main__":
    unittest.main()
