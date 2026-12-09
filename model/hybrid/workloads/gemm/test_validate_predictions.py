"""Unit tests for GEMM validation logic.

Tests the validation script components with mock data, without requiring GPU hardware.
"""

import json
import unittest
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import from validation_utils (pure functions with no framework dependencies)
from validation_utils import parse_problem_id, compare_results, generate_markdown_report


class TestValidationUtils(unittest.TestCase):

    def test_parse_problem_id_simple(self):
        """Test parsing simple problem IDs."""
        M, N, K, batch, prec = parse_problem_id("m2048_n4096_k1024_tf32")
        self.assertEqual(M, 2048)
        self.assertEqual(N, 4096)
        self.assertEqual(K, 1024)
        self.assertEqual(batch, 1)
        self.assertEqual(prec, "tf32")

    def test_parse_problem_id_batched(self):
        """Test parsing batched problem IDs."""
        M, N, K, batch, prec = parse_problem_id("b4_m1024_n1024_k512_fp16")
        self.assertEqual(M, 1024)
        self.assertEqual(N, 1024)
        self.assertEqual(K, 512)
        self.assertEqual(batch, 4)
        self.assertEqual(prec, "fp16")

    def test_parse_problem_id_small(self):
        """Test parsing small problem sizes."""
        M, N, K, batch, prec = parse_problem_id("m128_n256_k64_tf32")
        self.assertEqual(M, 128)
        self.assertEqual(N, 256)
        self.assertEqual(K, 64)
        self.assertEqual(batch, 1)
        self.assertEqual(prec, "tf32")

    def test_compare_results_perfect_match(self):
        """Test comparison with perfect prediction match."""
        measurements_data = {
            "results": {
                "m1024_n1024_k512_tf32": {
                    "M": 1024, "N": 1024, "K": 512, "batch": 1,
                    "precision": "tf32", "latency_us": 1000.0, "tflops": 2.0,
                }
            }
        }

        predictions_result = {
            "core_mhz": 2895,
            "results": [
                {"case": "m1024_n1024_k512_tf32",
                 "cycles": {"complete": 2895000, "launch": 10000, "compute": 2885000}}
            ]
        }

        analysis = {"m1024_n1024_k512_tf32": {"tiles": {"total": 64}, "flops": {"total": 2147483648}}}
        result = compare_results(measurements_data, predictions_result, analysis)

        self.assertEqual(result["statistics"]["num_problems"], 1)
        self.assertEqual(result["statistics"]["mean_error_pct"], 0.0)
        self.assertEqual(result["statistics"]["max_error_pct"], 0.0)
        self.assertEqual(result["statistics"]["within_10pct"], 1)
        self.assertEqual(result["statistics"]["pass_rate_10pct"], 100.0)

    def test_compare_results_with_error(self):
        """Test comparison with 5% prediction error."""
        measurements_data = {
            "results": {
                "m1024_n1024_k512_tf32": {
                    "M": 1024, "N": 1024, "K": 512, "batch": 1,
                    "precision": "tf32", "latency_us": 1000.0, "tflops": 2.0,
                }
            }
        }

        # Prediction is 5% higher than measurement
        predictions_result = {
            "core_mhz": 2895,
            "results": [
                {"case": "m1024_n1024_k512_tf32",
                 "cycles": {"complete": 3039750, "launch": 10000, "compute": 3029750}}
            ]
        }

        analysis = {}
        result = compare_results(measurements_data, predictions_result, analysis)

        self.assertEqual(result["statistics"]["num_problems"], 1)
        self.assertLess(abs(result["statistics"]["mean_error_pct"] - 5.0), 0.1)
        self.assertEqual(result["statistics"]["within_10pct"], 1)
        self.assertEqual(result["statistics"]["pass_rate_10pct"], 100.0)

    def test_compare_results_multiple_problems(self):
        """Test comparison with multiple problems."""
        measurements_data = {
            "results": {
                "m1024_n1024_k512_tf32": {
                    "M": 1024, "N": 1024, "K": 512, "batch": 1,
                    "precision": "tf32", "latency_us": 1000.0, "tflops": 2.0,
                },
                "m2048_n2048_k1024_fp16": {
                    "M": 2048, "N": 2048, "K": 1024, "batch": 1,
                    "precision": "fp16", "latency_us": 2000.0, "tflops": 4.0,
                },
                "m512_n512_k256_tf32": {
                    "M": 512, "N": 512, "K": 256, "batch": 1,
                    "precision": "tf32", "latency_us": 100.0, "tflops": 1.0,
                },
            }
        }

        predictions_result = {
            "core_mhz": 2895,
            "results": [
                {"case": "m1024_n1024_k512_tf32", "cycles": {"complete": 2895000}},
                {"case": "m2048_n2048_k1024_fp16", "cycles": {"complete": 6368250}},
                {"case": "m512_n512_k256_tf32", "cycles": {"complete": 275550}},
            ]
        }

        analysis = {}
        result = compare_results(measurements_data, predictions_result, analysis)

        stats = result["statistics"]
        self.assertEqual(stats["num_problems"], 3)
        self.assertEqual(stats["within_10pct"], 3)
        self.assertEqual(stats["pass_rate_10pct"], 100.0)
        self.assertGreater(stats["mean_error_pct"], 4.5)
        self.assertLess(stats["mean_error_pct"], 5.5)

    def test_compare_results_skip_errors(self):
        """Test that failed measurements are skipped."""
        measurements_data = {
            "results": {
                "m1024_n1024_k512_tf32": {
                    "M": 1024, "N": 1024, "K": 512, "batch": 1,
                    "precision": "tf32", "latency_us": 1000.0, "tflops": 2.0,
                },
                "m2048_n2048_k1024_fp16": {
                    "error": "GPU out of memory",
                    "M": 2048, "N": 2048, "K": 1024, "batch": 1,
                    "precision": "fp16",
                },
            }
        }

        predictions_result = {
            "core_mhz": 2895,
            "results": [
                {"case": "m1024_n1024_k512_tf32", "cycles": {"complete": 2895000}},
                {"case": "m2048_n2048_k1024_fp16", "cycles": {"complete": 5790000}},
            ]
        }

        analysis = {}
        result = compare_results(measurements_data, predictions_result, analysis)

        self.assertEqual(result["statistics"]["num_problems"], 1)
        self.assertIn("m1024_n1024_k512_tf32", result["comparisons"])
        self.assertNotIn("m2048_n2048_k1024_fp16", result["comparisons"])

    def test_generate_markdown_report(self):
        """Test markdown report generation."""
        validation_results = {
            "statistics": {
                "num_problems": 2, "mean_error_pct": 5.0, "max_error_pct": 8.0,
                "min_error_pct": 2.0, "within_10pct": 2, "within_20pct": 2,
                "pass_rate_10pct": 100.0, "pass_rate_20pct": 100.0,
            },
            "comparisons": {
                "m1024_n1024_k512_tf32": {
                    "measured_us": 1000.0, "predicted_us": 1080.0,
                    "error_pct": 8.0, "abs_error_pct": 8.0,
                    "measurement": {
                        "M": 1024, "N": 1024, "K": 512, "batch": 1,
                        "precision": "tf32", "tflops": 2.0,
                    },
                },
                "m512_n512_k256_fp16": {
                    "measured_us": 100.0, "predicted_us": 102.0,
                    "error_pct": 2.0, "abs_error_pct": 2.0,
                    "measurement": {
                        "M": 512, "N": 512, "K": 256, "batch": 1,
                        "precision": "fp16", "tflops": 1.5,
                    },
                },
            }
        }

        measurements_data = {"gpu_name": "NVIDIA GeForce RTX 5090"}
        predictions_result = {"core_mhz": 2895, "hardware": "rtx5090"}

        report = generate_markdown_report(validation_results, measurements_data, predictions_result)

        self.assertIn("# GEMM Validation Report", report)
        self.assertIn("RTX 5090", report)
        self.assertIn("2895", report)
        self.assertIn("**Mean absolute error**: 5.00%", report)
        self.assertIn("✅ **PASS**", report)
        self.assertIn("| Problem ID |", report)
        self.assertIn("m1024_n1024_k512_tf32", report)
        self.assertIn("m512_n512_k256_fp16", report)

    def test_generate_markdown_report_fail(self):
        """Test markdown report shows failure when error > 10%."""
        validation_results = {
            "statistics": {
                "num_problems": 1, "mean_error_pct": 15.0, "max_error_pct": 15.0,
                "min_error_pct": 15.0, "within_10pct": 0, "within_20pct": 1,
                "pass_rate_10pct": 0.0, "pass_rate_20pct": 100.0,
            },
            "comparisons": {
                "m1024_n1024_k512_tf32": {
                    "measured_us": 1000.0, "predicted_us": 1150.0,
                    "error_pct": 15.0, "abs_error_pct": 15.0,
                    "measurement": {
                        "M": 1024, "N": 1024, "K": 1024, "batch": 1,
                        "precision": "tf32", "tflops": 2.0,
                    },
                },
            }
        }

        measurements_data = {"gpu_name": "NVIDIA GeForce RTX 5090"}
        predictions_result = {"core_mhz": 2895, "hardware": "rtx5090"}

        report = generate_markdown_report(validation_results, measurements_data, predictions_result)

        self.assertIn("❌ **FAIL**", report)
        self.assertIn("**Mean absolute error**: 15.00%", report)


if __name__ == "__main__":
    unittest.main()
