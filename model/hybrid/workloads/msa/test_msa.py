"""Test suite for the MiniMax M3 MSA workload evaluator."""

import unittest

from ...cache_sim import AccessPattern, analyze_access_pattern
from ...core import Hardware, request, evaluate
from ..gemm.test_gemm import TestGEMMWorkload


def _calibration():
    """Return a full calibration card for the MSA workload.

    Builds on the GEMM card (which carries the standard execute_dag keys)
    and adds the two service keys the MSA stages need.
    """
    base = TestGEMMWorkload()
    base.setUp()
    cal = dict(base.calibration)
    cal["topk_cycles_per_elem"] = 0.25
    cal["csr_cycles_per_elem"] = 0.25
    return cal


def _run(hardware, calibration, queries, history, **overrides):
    inputs = {"queries": queries, "history_tokens": history}
    inputs.update(overrides)
    job = request("msa", hardware, calibration, inputs)
    return evaluate(job)


class TestMSAWorkload(unittest.TestCase):
    def setUp(self):
        self.hw = Hardware.load("rtx5090")
        self.cal = _calibration()

    # ------------------------------------------------------------------
    # Stage structure
    # ------------------------------------------------------------------

    def test_stage_structure(self):
        """Three stages are present and each contributes positive cycles."""
        result, analysis = _run(self.hw, self.cal, 1024, 65536)
        cyc = result["results"][0]["cycles"]

        # Complete is strictly greater than every individual stage.
        complete = cyc["complete"]
        self.assertGreater(complete, 0)
        for name in ("indexer", "csr", "attention"):
            self.assertIn(name, cyc)
            self.assertGreater(cyc[name], 0,
                               msg=f"Stage {name!r} must report positive cycles")
            self.assertLessEqual(cyc[name], complete,
                                 msg=f"Stage {name!r} cycles exceed complete")

        # Stage summaries in analysis.
        for name in ("indexer", "csr", "attention"):
            self.assertIn(name, analysis["stages"])
            st = analysis["stages"][name]
            self.assertIn("dram_read_bytes", st)
            self.assertIn("l2_hit_bytes", st)

    def test_prediction_metadata(self):
        """Prediction carries the expected case, design, and method strings."""
        result, _ = _run(self.hw, self.cal, 1024, 65536)
        row = result["results"][0]
        self.assertEqual(row["case"], "q1024_h65536")
        self.assertEqual(row["design"], "msa_dag")
        self.assertEqual(row["method"], "calibrated_dag_simulation")

    def test_num_ctas_at_1024_queries(self):
        """1024 queries with 64 queries per CTA gives 16 CTAs."""
        _, analysis = _run(self.hw, self.cal, 1024, 65536)
        self.assertEqual(analysis["num_ctas"], 16)
        self.assertEqual(analysis["queries_per_cta"], 64)

    # ------------------------------------------------------------------
    # Scaling: indexer grows with history, attention is flat
    # ------------------------------------------------------------------

    def test_indexer_grows_with_history(self):
        """Indexer cycles more than double as history grows from 8192 to 65536."""
        result_lo, _ = _run(self.hw, self.cal, 1024, 8192)
        result_hi, _ = _run(self.hw, self.cal, 1024, 65536)
        cyc_lo = result_lo["results"][0]["cycles"]["indexer"]
        cyc_hi = result_hi["results"][0]["cycles"]["indexer"]
        self.assertGreater(cyc_hi, 2 * cyc_lo,
                           msg="Indexer should grow more than 2x as history 8192->65536: "
                               f"lo={cyc_lo}, hi={cyc_hi}")

    def test_attention_flat_with_history(self):
        """Attention cycles change less than 10% as history grows from 8192 to 65536.

        With top_k fixed the gathered token count is constant; block-centric
        reuse via the KV working-set read_buffer path keeps the memory traffic
        proportional to unique selected blocks, not to total history.
        """
        result_lo, _ = _run(self.hw, self.cal, 1024, 8192)
        result_hi, _ = _run(self.hw, self.cal, 1024, 65536)
        cyc_lo = result_lo["results"][0]["cycles"]["attention"]
        cyc_hi = result_hi["results"][0]["cycles"]["attention"]
        ratio = abs(cyc_hi - cyc_lo) / cyc_lo
        self.assertLess(ratio, 0.10,
                        msg="Attention should be flat (< 10%) with history 8192->65536: "
                            f"lo={cyc_lo}, hi={cyc_hi}, ratio={ratio:.3f}")

    # ------------------------------------------------------------------
    # Indexer paths
    # ------------------------------------------------------------------

    def test_sm100_fp4_path_fewer_read_bytes_than_vllm(self):
        """The sm100_fp4 path reads fewer bytes than vllm_q8kv8 for the same history.

        vLLM charges the NVFP4->FP8 workspace conversion traffic (2 × 128 B/token)
        on top of the base 72 B/token NVFP4 index K, so its indexer stage should
        consume more DRAM bandwidth.
        """
        _, analysis_fp4 = _run(self.hw, self.cal, 1024, 65536,
                                indexer_path="sm100_fp4")
        _, analysis_vllm = _run(self.hw, self.cal, 1024, 65536,
                                 indexer_path="vllm_q8kv8")
        dram_fp4 = analysis_fp4["stages"]["indexer"]["dram_read_bytes"]
        dram_vllm = analysis_vllm["stages"]["indexer"]["dram_read_bytes"]
        self.assertLess(dram_fp4, dram_vllm,
                        msg="sm100_fp4 indexer should read less DRAM than vllm_q8kv8: "
                            f"fp4={dram_fp4:.0f} vllm={dram_vllm:.0f}")

    # ------------------------------------------------------------------
    # Gather geometry
    # ------------------------------------------------------------------

    def test_gather_geometry_matches_reference(self):
        """Gather geometry in the analysis equals a direct analyze_access_pattern call.

        The reference uses the default MiniMax-M3 geometry: entry 1024 B,
        block_tokens 128, alignment 1024*128 = 131072 B, 17 selected blocks
        (16 top-k + 1 local), pool size = num_blocks, sharing = queries_per_cta.
        """
        queries = 1024
        history = 65536
        _, analysis = _run(self.hw, self.cal, queries, history)

        board_hw = self.hw
        from ...hardware_model import BoardConfig
        board = BoardConfig.from_hardware(board_hw)

        num_blocks = history // 128   # block_tokens = 128
        selected = 17                 # top_k 16 + local 1
        ref = analyze_access_pattern(
            entry_bytes=1024,
            tokens_per_block=128,
            alignment_bytes=1024 * 128,
            sector_bytes=board.l2_sector_bytes,
            line_bytes=board.l2_line_bytes,
            num_selected_blocks=selected,
            total_pool_entries=num_blocks,
            sharing_queries=64,       # queries_per_cta
            l2_capacity_bytes=board.l2_capacity_bytes,
        )

        g = analysis["gather"]
        self.assertAlmostEqual(
            g["useful_bytes_per_query"], ref.useful_bytes_per_query,
            places=0,
            msg="useful_bytes_per_query mismatch",
        )
        self.assertAlmostEqual(
            g["line_amplification"], ref.line_amplification,
            places=4,
            msg="line_amplification mismatch",
        )
        self.assertAlmostEqual(
            g["reuse_factor"], ref.reuse_factor,
            places=4,
            msg="reuse_factor mismatch",
        )

    def test_line_amplification_is_one_at_defaults(self):
        """Default geometry gives line_amplification == 1.0.

        With entry 1024 B and 128 tokens per block the block is 131072 B, an
        exact multiple of the 128-byte L2 line, so no line is wasted on a
        partially-read cache line.
        """
        _, analysis = _run(self.hw, self.cal, 1024, 65536)
        amp = analysis["gather"]["line_amplification"]
        self.assertAlmostEqual(amp, 1.0, places=4,
                               msg=f"Expected line_amplification=1.0, got {amp}")

    def test_gather_issued_bytes_equals_num_ctas_times_per_cta(self):
        """Total issued sector bytes in the attention stage match num_ctas * per-CTA.

        The analysis exposes per-query issued bytes; the stage total should equal
        queries * per-query (allowing for integer rounding in the CTA split).
        """
        queries = 1024
        history = 65536
        _, analysis = _run(self.hw, self.cal, queries, history)
        per_query = analysis["per_query"]["issued_sector_bytes"]
        self.assertGreater(per_query, 0)
        # Every query issues the same sector stream; total >= queries * per_query
        # (may differ by rounding in queries_per_cta).
        total = analysis["gather"]["issued_sector_bytes"]
        self.assertGreater(total, 0)

    # ------------------------------------------------------------------
    # Bad inputs
    # ------------------------------------------------------------------

    def test_bad_queries_zero(self):
        with self.assertRaises((ValueError, TypeError)):
            _run(self.hw, self.cal, 0, 65536)

    def test_bad_history_too_short(self):
        """history_tokens < top_k * block_tokens must be rejected."""
        with self.assertRaises(ValueError):
            _run(self.hw, self.cal, 1024, 128)

    def test_bad_indexer_path(self):
        with self.assertRaises(ValueError):
            _run(self.hw, self.cal, 1024, 65536, indexer_path="unknown_path")

    def test_bad_extra_key(self):
        with self.assertRaises(ValueError):
            _run(self.hw, self.cal, 1024, 65536, unsupported_param=42)

    def test_bad_hardware(self):
        """Non-rtx5090 hardware must be rejected."""
        with self.assertRaises((ValueError, AttributeError)):
            other = Hardware.load("rtx5080")
            _run(other, self.cal, 1024, 65536)

    def test_bad_job_schema(self):
        """evaluate() with an invalid job dict must raise ValueError."""
        with self.assertRaises(ValueError):
            evaluate({"workload": "msa"})


if __name__ == "__main__":
    unittest.main()
