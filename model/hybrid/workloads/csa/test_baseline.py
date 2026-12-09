"""Exercise the complete graph without CUDA or access to any timing reference."""

import unittest
from unittest.mock import patch

from model.hybrid.workloads.csa import baseline
from model.hybrid.workloads.csa.baseline import FLASHINFER, MHz, TRAIN_K, plan, predict


def case(k):
    work, launches = plan(1024, k * 1024)
    identity = dict(batch=32, rows_per_request=1024, length=k * 1024, seed=713, sms=170,
                    gpu="NVIDIA GeForce RTX 5090", flashinfer_revision=FLASHINFER)
    trace = dict(identity=identity, chunks=[dict(c, pdl=True) for c in work["chunks"]])
    calibration = dict(training_rows=2048, training_k=list(TRAIN_K), core_mhz=MHz,
                       anchors=dict(first_wave=700, next_wave=300, qk_offset=20, ack_tail=9),
                       cycles_per_unit={g.name: 1 for g in launches if g.phase != "attention"})
    return trace, calibration


class TestBaseline(unittest.TestCase):
    def test_trajectory_and_boundaries(self):
        for k, count, scorer in [(128, 31, "resident_2"), (256, 72, "sample"), (512, 72, "sample")]:
            with self.subTest(k=k):
                out = predict(*case(k))
                launches = out["launches"]
                self.assertEqual(len(launches), count)
                self.assertEqual([g["name"] for g in launches[-3:]], ["count_ids", "map_batch", "attention"])
                self.assertEqual(sum(g["phase"] == "prepare" for g in launches), 25)
                self.assertTrue(all(a["end"] == b["start"] for a, b in zip(launches, launches[1:])))
                cycles = out["cycles"]
                self.assertEqual(cycles["complete"], launches[-1]["end"])
                self.assertEqual(cycles["attention"], 700 + 385 * 300)
                self.assertEqual(cycles["index_to_output"], cycles["complete"] - cycles["prepare"])
                edges = out["estimated_edges"]
                first = next(g for g in launches if g["name"] == scorer)
                self.assertEqual(edges["first_qk"], first["start"] + 20)
                self.assertEqual(edges["final_write"], cycles["complete"] - 9)
                self.assertLess(edges["sparse_cycles"], cycles["index_to_output"])

    def test_stage_isolation(self):
        trace, fit = case(512)
        first = predict(trace, fit)
        fit["cycles_per_unit"]["scan"] *= 2
        changed = predict(trace, fit)
        for span in ("index", "index_to_output", "complete"):
            self.assertEqual(changed["cycles"][span] - first["cycles"][span],
                             first["work"]["scan_tile_lanes"])
        for span in ("attention", "prepare", "count_and_map"):
            self.assertEqual(changed["cycles"][span], first["cycles"][span])

    def test_incomplete_or_unmodeled_work(self):
        for bad in (dict(pdl=False), dict(sample_tile_lanes=0),
                    dict(fallback_rows=1), dict(useful_scores=0)):
            trace, card = case(256)
            trace["chunks"][-1].update(bad)
            with self.assertRaises(ValueError):
                predict(trace, card)
        trace, card = case(256)
        trace["chunks"].pop()
        with self.assertRaises(ValueError):
            predict(trace, card)

    def test_trace_identity(self):
        for key in ("gpu", "flashinfer_revision"):
            trace, card = case(128)
            trace["identity"][key] = "foreign"
            with self.subTest(key=key), self.assertRaises(ValueError):
                predict(trace, card)

    def test_invalid_calibration(self):
        for bad in (dict(training_rows=1024), dict(core_mhz=1), dict(training_k=[128])):
            trace, card = case(128)
            card.update(bad)
            with self.assertRaises(ValueError):
                predict(trace, card)
        trace, card = case(128)
        card["cycles_per_unit"]["resident_2"] = float("nan")
        with self.assertRaises(ValueError):
            predict(trace, card)

    def test_resident_4_only_and_missing_qk(self):
        trace, card = case(64)
        with patch.object(baseline, "CONTEXTS", (64, 128, 256, 512)):
            out = predict(trace, card)
            launches = out["launches"]
            self.assertEqual([g["name"] for g in launches if g["name"].startswith("resident_")], ["resident_4"])
            first = next(g for g in launches if g["name"] == "resident_4")
            self.assertEqual(out["estimated_edges"]["first_qk"], first["start"] + 20)
            self.assertEqual(out["estimated_edges"]["qk_source"], "resident")
            self.assertIs(type(out["estimated_edges"]["sparse_cycles"]), int)

            work, launches = plan(1024, 64 * 1024)
            no_qk = [g for g in launches if g.name != "resident_4"]
            with patch.object(baseline, "plan", return_value=(work, no_qk)):
                with self.assertRaisesRegex(ValueError, "First QK grid missing"):
                    predict(trace, card)


if __name__ == "__main__":
    unittest.main()
