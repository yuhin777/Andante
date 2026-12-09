"""Tests for the Qwen QSA workload on the common DAG engine."""

import unittest

from ...cache_sim import analyze_access_pattern
from ...core import evaluate, request
from ..gemm.test_gemm import TestGEMMWorkload


def _calibration():
    base = TestGEMMWorkload()
    base.setUp()
    card = dict(base.calibration)
    card["topk_cycles_per_elem"] = 0.25
    return base.hardware, card


class TestQSAWorkload(unittest.TestCase):
    def setUp(self):
        self.hardware, self.calibration = _calibration()

    def _run(self, queries, history, calibration=None, **overrides):
        inputs = {"queries": queries, "history_tokens": history, **overrides}
        job = request("qsa", self.hardware, calibration or self.calibration, inputs)
        result, analysis = evaluate(job)
        return result["results"][0], analysis

    def test_evaluates_and_reports_both_stages(self):
        row, analysis = self._run(1024, 65536)
        self.assertEqual(row["case"], "q1024_h65536")
        self.assertEqual(row["method"], "calibrated_dag_simulation")
        cycles = row["cycles"]
        self.assertGreater(cycles["indexer"], 0)
        self.assertGreater(cycles["attention"], 0)
        # Two kernel launches plus both stages, so the total exceeds either stage.
        self.assertGreater(cycles["complete"], cycles["indexer"])
        self.assertGreater(cycles["complete"], cycles["attention"])
        self.assertEqual(analysis["num_query_ctas"], 16)
        # One attention CTA per (query group, KV head); two KV heads by default.
        self.assertEqual(analysis["num_attention_ctas"], 32)
        self.assertEqual(set(analysis["stages"]), {"indexer", "attention"})
        for stage in analysis["stages"].values():
            self.assertGreater(stage["waves"], 0)

    def test_default_geometry_covers_512_blocks_of_4_tokens(self):
        _, analysis = self._run(1024, 65536)
        gather = analysis["gather"]
        self.assertEqual(analysis["selected_blocks"], 512)
        self.assertEqual(analysis["tail_tokens"], 0)
        self.assertEqual(gather["raw_tokens_per_query"], 2048)
        self.assertEqual(gather["gather_blocks_per_query"], 512)
        # One raw token per KV head is a K row and a V row of 256 BF16 values.
        self.assertEqual(gather["entry_bytes"], 2 * 256 * 2)
        self.assertEqual(gather["useful_bytes_per_query"], 2048 * 1024 * 2)
        # A 4096-byte block aligned to its size is whole lines and sectors.
        self.assertEqual(gather["issued_sector_bytes_per_query"],
                         gather["useful_bytes_per_query"])
        self.assertEqual(gather["line_amplification"], 1.0)

    def test_indexer_grows_with_history_attention_work_does_not(self):
        short_row, short = self._run(1024, 8192)
        long_row, long = self._run(1024, 65536)
        self.assertGreater(long_row["cycles"]["indexer"], 2 * short_row["cycles"]["indexer"])
        self.assertGreater(long["indexer_macs_per_cta"], 2 * short["indexer_macs_per_cta"])
        # Attention reads a fixed Top-k budget, so its work and bytes are equal.
        self.assertEqual(long["attention_macs_per_cta"], short["attention_macs_per_cta"])
        self.assertEqual(long["gather"]["useful_bytes"], short["gather"]["useful_bytes"])
        self.assertEqual(long["gather"]["issued_sector_bytes"],
                         short["gather"]["issued_sector_bytes"])
        # Its timing still moves at 1024 queries: a larger pool lowers the
        # reuse among the queries of a CTA, so more of the gather comes from
        # DRAM. That is the only source of the change.
        self.assertGreater(long["stages"]["attention"]["dram_read_bytes"],
                           short["stages"]["attention"]["dram_read_bytes"])

    def test_attention_is_flat_without_cross_query_reuse(self):
        short_row, _ = self._run(1, 8192)
        long_row, _ = self._run(1, 65536)
        self.assertGreater(long_row["cycles"]["indexer"], short_row["cycles"]["indexer"])
        ratio = long_row["cycles"]["attention"] / short_row["cycles"]["attention"]
        self.assertLess(abs(ratio - 1.0), 0.1)

    def test_gather_numbers_come_from_geometry(self):
        _, analysis = self._run(1024, 65536)
        gather = analysis["gather"]
        summary = analyze_access_pattern(
            entry_bytes=1024, tokens_per_block=4, alignment_bytes=4096,
            sector_bytes=32, line_bytes=128,
            num_selected_blocks=512, tail_tokens=0,
            total_pool_entries=65536 // 4, sharing_queries=64,
        )
        ctas = analysis["num_attention_ctas"]
        self.assertEqual(gather["issued_sector_bytes"], summary.issued_sector_bytes * ctas)
        self.assertEqual(gather["useful_bytes"], summary.useful_bytes * ctas)
        self.assertEqual(gather["useful_bytes_per_query"], summary.useful_bytes_per_query * 2)
        self.assertEqual(gather["issued_sectors_per_query"],
                         summary.issued_sectors_per_query * 2)
        self.assertAlmostEqual(gather["line_amplification"],
                               summary.line_amplification, places=12)

    def test_visible_tail_is_counted(self):
        _, full = self._run(1024, 65536)
        _, tailed = self._run(1024, 65539)
        self.assertEqual(tailed["tail_tokens"], 3)
        self.assertEqual(tailed["selected_blocks"], 512)
        self.assertEqual(tailed["gather"]["raw_tokens_per_query"], 2048 + 3)
        self.assertEqual(tailed["gather"]["gather_blocks_per_query"], 513)
        # The tail adds exactly three raw tokens of K and V per KV head.
        tail_bytes = 3 * tailed["gather"]["entry_bytes"] * 2
        self.assertEqual(tailed["gather"]["useful_bytes_per_query"],
                         full["gather"]["useful_bytes_per_query"] + tail_bytes)
        self.assertGreater(tailed["attention_macs_per_cta"], full["attention_macs_per_cta"])
        summary = analyze_access_pattern(
            entry_bytes=1024, tokens_per_block=4, alignment_bytes=4096,
            num_selected_blocks=512, tail_tokens=3,
            total_pool_entries=65539 // 4, sharing_queries=64,
        )
        self.assertEqual(tailed["gather"]["issued_sector_bytes"],
                         summary.issued_sector_bytes * tailed["num_attention_ctas"])

    def test_unaligned_geometry_is_timed_at_the_gather_rate(self):
        # A 1-byte KV element with head_dim 36 gives a 72-byte token and a
        # 288-byte block: whole sectors but 2.25 lines, so a block aligned to
        # its own size straddles an extra line on some offsets.
        overrides = {"head_dim": 36, "kv_elem_bytes": 1}
        base_row, analysis = self._run(1024, 8192, **overrides)
        gather = analysis["gather"]
        self.assertEqual(gather["issued_sector_bytes"], gather["useful_bytes"])
        self.assertGreater(gather["line_amplification"], 1.0)
        summary = analyze_access_pattern(
            entry_bytes=72, tokens_per_block=4, alignment_bytes=288,
            num_selected_blocks=512, total_pool_entries=2048, sharing_queries=64,
        )
        self.assertAlmostEqual(gather["line_amplification"],
                               summary.line_amplification, places=12)
        # Collapsing the gather bandwidth to the dense bandwidth must make the
        # attention stage faster, so the stage is timed at the gather rate.
        dense = dict(self.calibration)
        dense["l2_gather_gbs"] = dense["l2_bw_gbs"]
        dense_row, _ = self._run(1024, 8192, calibration=dense, **overrides)
        self.assertLess(dense_row["cycles"]["attention"], base_row["cycles"]["attention"])

    def test_aligned_default_is_not_timed_at_the_gather_rate(self):
        base_row, _ = self._run(1024, 8192)
        dense = dict(self.calibration)
        dense["l2_gather_gbs"] = dense["l2_bw_gbs"]
        dense_row, _ = self._run(1024, 8192, calibration=dense)
        self.assertEqual(dense_row["cycles"]["attention"], base_row["cycles"]["attention"])

    def test_short_history_selects_every_visible_block(self):
        _, analysis = self._run(64, 10)
        self.assertEqual(analysis["full_blocks"], 2)
        self.assertEqual(analysis["selected_blocks"], 2)
        self.assertEqual(analysis["tail_tokens"], 2)
        self.assertEqual(analysis["gather"]["raw_tokens_per_query"], 10)
        self.assertEqual(analysis["gather"]["gather_blocks_per_query"], 3)

    def test_rejects_bad_inputs(self):
        bad = [
            (0, 8192, {}),
            (1024, 0, {}),
            (1024, 3, {}),                        # no full block
            (1024, 8192, {"top_k_blocks": 0}),
            (1024, 8192, {"block_tokens": -4}),
            (1024, 8192, {"kv_heads": 5}),        # 24 heads not a multiple of 5
            (1024, 8192, {"head_dim": 2.0}),
            (1024, 8192, {"unknown": 1}),
        ]
        for queries, history, overrides in bad:
            with self.subTest(queries=queries, history=history, overrides=overrides):
                with self.assertRaises(ValueError):
                    self._run(queries, history, **overrides)
        job = request("qsa", self.hardware, self.calibration, {"queries": 1024})
        with self.assertRaises(ValueError):
            evaluate(job)
        no_topk = dict(self.calibration)
        del no_topk["topk_cycles_per_elem"]
        with self.assertRaises(ValueError):
            self._run(1024, 8192, calibration=no_topk)


if __name__ == "__main__":
    unittest.main()
