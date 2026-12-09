"""Tests for the DSA workload on the common DAG engine."""

import unittest

from ...cache_sim import analyze_access_pattern
from ...core import Hardware, evaluate, request
from ..gemm.test_gemm import TestGEMMWorkload


def _calibration():
    card = dict(TestGEMMWorkload.__dict__ and {})
    base = TestGEMMWorkload()
    base.setUp()
    card = dict(base.calibration)
    card["topk_cycles_per_elem"] = 0.25
    return base.hardware, card


class TestDSAWorkload(unittest.TestCase):
    def setUp(self):
        self.hardware, self.calibration = _calibration()

    def _run(self, queries, history):
        job = request("dsa", self.hardware, self.calibration,
                      {"queries": queries, "history_tokens": history})
        return evaluate(job)

    def test_evaluates_and_reports_both_stages(self):
        result, analysis = self._run(1024, 8192)
        row = result["results"][0]
        self.assertEqual(row["case"], "q1024_h8192")
        self.assertEqual(row["method"], "calibrated_dag_simulation")
        cycles = row["cycles"]
        self.assertGreater(cycles["indexer"], 0)
        self.assertGreater(cycles["attention"], 0)
        # Two kernel launches plus both stages, so the total exceeds either stage.
        self.assertGreater(cycles["complete"], cycles["indexer"])
        self.assertGreater(cycles["complete"], cycles["attention"])
        self.assertEqual(analysis["num_ctas"], 16)

    def test_indexer_grows_with_history_attention_does_not(self):
        short, _ = self._run(1024, 8192)
        long, _ = self._run(1024, 65536)
        short_cycles = short["results"][0]["cycles"]
        long_cycles = long["results"][0]["cycles"]
        self.assertGreater(long_cycles["indexer"], 2 * short_cycles["indexer"])
        # Attention gathers a fixed Top-k, so it stays flat apart from the
        # small change in cross-query reuse inside the pool.
        ratio = long_cycles["attention"] / short_cycles["attention"]
        self.assertLess(abs(ratio - 1.0), 0.1)

    def test_gather_amplification_comes_from_geometry(self):
        _, analysis = self._run(1024, 8192)
        gather = analysis["gather"]
        # The default entry is the BF16 sparse-prefill token: 576 elements,
        # 1152 bytes. That is an exact multiple of both the 32-byte sector and
        # the 128-byte line, so the geometry gives no amplification at all.
        self.assertEqual(gather["useful_bytes_per_query"], 1152 * 2048)
        self.assertEqual(gather["issued_sector_bytes"], gather["useful_bytes"])
        self.assertEqual(gather["line_amplification"], 1.0)
        # The reported amplification must equal the geometry model, not a constant.
        summary = analyze_access_pattern(
            entry_bytes=1152, tokens_per_block=1, alignment_bytes=1152,
            sector_bytes=32, line_bytes=128,
            num_selected_blocks=2048, total_pool_entries=8192, sharing_queries=64,
        )
        self.assertEqual(gather["issued_sector_bytes"],
                         summary.issued_sector_bytes * analysis["num_ctas"])
        self.assertAlmostEqual(gather["line_amplification"],
                               summary.line_amplification, places=6)

    def test_unaligned_entry_is_timed_at_the_gather_rate(self):
        # An entry that is not a multiple of the line overshoots it, and the
        # engine times that stage at the gather rate. 576 bytes is 4.5 lines.
        inputs = {"queries": 1024, "history_tokens": 8192, "kv_entry_bytes": 576}
        job = request("dsa", self.hardware, self.calibration, inputs)
        _, analysis = evaluate(job)
        gather = analysis["gather"]
        self.assertEqual(gather["issued_sector_bytes"], gather["useful_bytes"])
        self.assertGreater(gather["line_amplification"], 1.0)
        summary = analyze_access_pattern(
            entry_bytes=576, tokens_per_block=1, alignment_bytes=576,
            sector_bytes=32, line_bytes=128,
            num_selected_blocks=2048, total_pool_entries=8192, sharing_queries=64,
        )
        self.assertAlmostEqual(gather["line_amplification"],
                               summary.line_amplification, places=6)
        # The overshoot changes timing, not the reported byte counts, so
        # collapsing the gather bandwidth to the dense bandwidth must make the
        # attention stage faster.
        dense = dict(self.calibration)
        dense["l2_gather_gbs"] = dense["l2_bw_gbs"]
        dense_result, _ = evaluate(request("dsa", self.hardware, dense, inputs))
        base_result, _ = evaluate(job)
        self.assertLess(dense_result["results"][0]["cycles"]["attention"],
                        base_result["results"][0]["cycles"]["attention"])

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            self._run(0, 8192)
        with self.assertRaises(ValueError):
            self._run(1024, 100)  # history below the Top-k
        other = Hardware.load("rtx5090").with_overrides()
        other = type(self.hardware)("other", self.hardware.spec)
        job = request("dsa", self.hardware, self.calibration,
                      {"queries": 1024, "history_tokens": 8192})
        job["hardware"] = "rtx5090"
        job["inputs"] = {"queries": 1024}
        with self.assertRaises(ValueError):
            evaluate(job)


if __name__ == "__main__":
    unittest.main()
