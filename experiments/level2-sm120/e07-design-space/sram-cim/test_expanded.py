"""Admission and pairing tests for the two per-offset score replays."""

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import ceiling
from expanded import (ADDITIONS, CIM_PROFILES, audited_service, captured, check_fixture,
                      continuous_replay, medians)
from extension import BATCHES, FIXTURES, NEW_SHAPES
from sm120.model.prefill import LENGTHS


def fixture(name):
    length, heads, kv = ADDITIONS[name]
    requests = [dict(workload=name, context=length, seed=20461210 + 97 * i,
                     checked_sha256="out", results_sha256="out", ids_sha256="ids",
                     validation=dict(rows=1024, heads=heads, ids_exact=True, mapped_support_exact=True))
                for i in range(9)]
    return dict(workload=name, context=length, seed_offset=200000, main_kv=kv,
                geometry=dict(model=name, heads=heads, index_heads=64, k=2048, local=0,
                              ratio=1, rope=64, fp4=True),
                device=dict(gpu="NVIDIA GeForce RTX 5090", sms=170, sm=[12, 0]),
                tier="confirm", rows=1024, counts=[1, 8], spare="one", requests=requests,
                ids=dict(sha256="ids"), request_pool="cyclic_private_prefixes")


class TestExpanded(unittest.TestCase):
    def test_selection_and_traffic(self):
        for name, length, kv in (("ax", 262144, 1.), ("dots_bf", 524288, .4)):
            p = CIM_PROFILES[name]
            self.assertEqual((p.heads, p.k, p.frame_cycles), (64, 2048, 576))
            self.assertEqual(check_fixture(fixture(name)), (name, length, 200000))
            self.assertEqual(ceiling.geometry(p, length),
                             (sum(range(length - 1023, length + 1)) * 4, [8 * 2048] * 128))
            self.assertEqual(ceiling.traffic_shares(p, "nominal"), (.375, kv))
            self.assertEqual(ceiling.traffic_shares(p, "cold"), (1., 1.))
            with self.assertRaisesRegex(ValueError, "per-offset"):
                ceiling.group_counts(Path("scores.bin"), profiles=(name,))

    def test_new_shapes(self):
        self.assertEqual(tuple(BATCHES), LENGTHS)
        self.assertEqual(set(FIXTURES), set(CIM_PROFILES))
        for name, length in NEW_SHAPES:
            f = FIXTURES[name]
            p = CIM_PROFILES[name]
            self.assertEqual((f.index_heads, f.k), (p.heads, p.k))
            last = ceiling.frontiers(p, length)[-1]
            self.assertEqual(last, [(n - f.local) // f.ratio for n in range(length - 7, length + 1)])
            d = fixture("ax")
            b = BATCHES[length]
            d.update(workload=name, context=length, main_kv=f.kv, counts=[1, b],
                     geometry=dict(model=name, fp4=True, window=128, **f._asdict()))
            d["requests"] = d["requests"][:b + 1]
            for i, q in enumerate(d["requests"]):
                q.update(workload=name, context=length)
                q["validation"]["heads"] = f.heads
                if name == "csa":
                    q.update(seed=200713 + 97 * i, maps_sha256={"compressed": "slots"},
                             output_sha256="out", lse_sha256="f" * 64)
                    q["validation"] = dict(
                        rows=1024, ids_sha256="ids", slots_sha256="slots", output_sha256="out",
                        lse=dict(base=2, max_abs=0, atol=1e-5),
                        attention=dict(elements=1024 * 64 * 512, fp8_weight_bound_violations=0,
                                       relative_rms=0, relative_rms_limit=.05,
                                       archive_tolerance_misses=0, archive_miss_fraction_limit=.0001))
            self.assertEqual(check_fixture(d, new=True), (name, length, 200000))
            with self.assertRaises(ValueError):
                check_fixture(d)
            with self.assertRaises(ValueError):
                check_fixture(dict(d, counts=[1]), new=True)
            if name == "csa":
                d["requests"][0]["validation"]["lse"]["max_abs"] = 1e-4
                with self.assertRaises(ValueError):
                    check_fixture(d, new=True)

    def test_wrong_inputs(self):
        d = fixture("dots_bf")
        for bad in (dict(d, main_kv="torch.uint8"), dict(d, context=262144),
                    dict(d, counts=[1, 4]), dict(d, tier="pilot"), dict(d, seed_offset=300000),
                    dict(d, geometry=dict(d["geometry"], index_heads=32)),
                    dict(d, device=dict(d["device"], sms=84))):
            with self.assertRaises(ValueError):
                check_fixture(bad)
        d["requests"][-1]["validation"]["mapped_support_exact"] = False
        with self.assertRaises(ValueError):
            check_fixture(d)

    @unittest.skipUnless(find_spec("test_dispatch"), "Add E5 prefill/native to PYTHONPATH")
    def test_raw_service_join(self):
        from benchmark import order
        from dispatch import dispatch
        from evaluate import summarize
        from test_dispatch import case

        def samples(batch):
            telemetry = {"uuid": "GPU-board", "clocks.sm": "2600"}
            return dict(batch=batch, pool=batch + 1, verified=True, steady=True,
                        pairs=21, warm_epochs=2, windows=[8, 32], before=telemetry, after=telemetry,
                        finite_rows=1024*batch, rows_per_window=[8192*batch, 32768*batch],
                        rows_after_window=1024*batch, samples=[
                            dict(pair=i, arm=a, t0_us=0, first_qk_us=3, final_us=11,
                                 index_to_output_us=8, unmarked_us=10, index_us=5, map_attention_us=3,
                                 window_us=[w * (10 if a == "serial" else 8) for w in (8, 32)])
                            for i in range(21) for a in order(i)])

        d = fixture("ax")
        d["device"]["uuid"] = "board"
        launch = case("ax", False)
        for q in d["requests"]:
            q["validation"]["backend"] = launch["requests"][0]["validation"]["backend"]
        d.update(dispatch=launch["dispatch"], cases=[samples(1), samples(8)],
                 conversion=dict(history_bytes=0, verified=True, samples_us=[2] * 21),
                 trace=[[0, [], [0] * 8]] * 128, stops=[[]] * 128)
        raw = json.dumps(d).encode()
        sealed = dict(file_sha256=hashlib.sha256(raw).hexdigest(), dispatch=dispatch(d),
                      cells={str(x["batch"]): summarize(x, "confirm") for x in d["cases"]},
                      conversion_us=2)
        audit = {"ax": dict(uuid="GPU-board", records={"200000/262144": {"ax": sealed}})}
        key, record, _ = audited_service(raw, audit)
        self.assertEqual(key, ("ax", 262144, 200000))
        self.assertEqual([record[f] for f in ("prepare", "index", "attention", "convert")], [3, 5, 3, 2])
        self.assertEqual(record["native_rows_s"], 1024e6)
        with self.assertRaisesRegex(ValueError, "digest"):
            audited_service(raw + b" ", audit)
        sealed["cells"]["8"]["pipeline"]["median_95"][1] *= 2
        with self.assertRaisesRegex(ValueError, "measurements"):
            audited_service(raw, audit)

    def test_independent_tile_stops(self):
        d = fixture("ax")
        d["trace"] = [[0, [], [0] * 8] for _ in range(128)]
        d["trace"][1] = [1, [496], [1] * 8]
        d["stops"] = [[] for _ in range(128)]
        with self.assertRaises(ValueError):
            captured(d)
        d["stops"][1] = [[159, [496]]]
        traces, stops = captured(d)
        self.assertEqual([t.appends for t in traces[:3]], [0, 504, 0])
        self.assertEqual(stops[1], [[159, [496]]])
        d["trace"].pop()
        with self.assertRaises(ValueError):
            captured(d)

    def test_continuous_join(self):
        d = fixture("ax")
        req = d["requests"][0]
        req.update(weights_sha256="w", hidden_sha256="h", inputs_sha256="inputs")
        req["validation"]["selected_score_bits_sha256"] = "bits"
        d.update(trace=[[0, [], [0] * 8]] * 128, stops=[[]] * 128)
        raw = json.dumps(d).encode()
        source = hashlib.sha256(raw).hexdigest()
        record = dict(name="ax", length=262144, offset=200000, run_sha256=source)
        prior = json.dumps([d["trace"], d["stops"]], separators=(",", ":")).encode()
        replay = dict(d, run_sha256=source, continuous=True, pending=3,
                      weights_sha256="w", hidden_sha256="h", archived_inputs_sha256="inputs",
                      replay_inputs_sha256="inputs", inputs_match=True,
                      ids_sha256="ids", selected_score_bits_sha256="bits",
                      original_trace_verified=True, original_stops_verified=True,
                      old_trace_sha256=hashlib.sha256(prior).hexdigest())
        traces, _ = continuous_replay(replay, raw, record)
        self.assertEqual(len(traces), 128)
        for field, bad in (("seed_offset", 300000), ("pending", 2), ("continuous", False),
                           ("original_stops_verified", False), ("old_trace_sha256", "other"),
                           ("selected_score_bits_sha256", "other"), ("inputs_match", False),
                           ("replay_inputs_sha256", "other"), ("ids_sha256", "other"),
                           ("trace", d["trace"][:-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                continuous_replay(dict(replay, **{field: bad}), raw, record)
        with self.assertRaises(ValueError):
            continuous_replay(replay, raw + b" ", record)

    def test_median_of_paired_ratios_and_maximum_error(self):
        rows, pairs = [], {}
        for o, native, projected, error in zip(ceiling.OFFSETS, (1, 2, 3), (4, 8, 6), (0, 1, 6)):
            row = dict(profile="ax", length=262144, offset=o, batch=8, absolute_error_pct=error,
                       native_rows_s=native, estimate_rows_s=native, andante_rows_s=projected)
            for label in (*ceiling.CASES, "serialized"):
                row[label] = projected / native
                row[label + "_rows_s"] = projected
            rows.append(row)
            pairs["ax", 262144, o] = {label + suffix: value
                                      for label in ("ideal", "evidence", "adverse")
                                      for suffix, value in (("_speedup", projected/native),
                                                            ("_rows_s", projected))}
        result, = medians(rows, pairs)
        self.assertEqual((result["native_rows_s"], result["andante_rows_s"]), (2, 6))
        self.assertEqual((result["nominal"], result["evidence_speedup"]), (4, 4))
        self.assertFalse(result["within_5pct"])
        with self.assertRaises(ValueError):
            medians(rows[:-1], pairs)


if __name__ == "__main__":
    unittest.main()
