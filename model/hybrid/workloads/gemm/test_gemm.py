"""Basic test suite for GEMM workload evaluator."""

import unittest

from ...core import Hardware, request, evaluate


class TestGEMMWorkload(unittest.TestCase):
    def setUp(self):
        """Set up hardware and calibration for all tests."""
        self.hardware = Hardware.load('rtx5090')
        self.calibration = {
            'kernel_launch_cycles': 50000,
            'graph_launch_cycles': 10000,
            'mma_efficiency': {
                'bf16_k16': 0.85,
                'tf32_k16': 0.85,
                'fp16_k16': 0.90,
                'fp8_k32': 0.88,
                'int8_k32': 0.87,
                'int4_k64': 0.80,
                'mxfp4_k64': 0.75,
                'nvfp4_k64': 0.75,
            },
            'dram_read_gbs': 800.0,
            'dram_write_gbs': 750.0,
            'dram_copy_gbs': 850.0,
            'dram_gather_gbs': 400.0,
            'dram_latency_cycles': 300,
            'l2_bw_gbs': 4000.0,
            'l2_gather_gbs': 2000.0,
            'l2_latency_cycles': 100,
            'sfu_cycles_per_op': 4.0,
            'alu_cycles_per_op': 1.0,
        }

    def test_small_tf32_gemm(self):
        """Test small TF32 GEMM problem."""
        inputs = {
            'problems': [
                {
                    'id': 'small_tf32',
                    'M': 128,
                    'N': 256,
                    'K': 64,
                    'batch': 1,
                    'precision': 'tf32',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, analysis = evaluate(job)

        self.assertEqual(len(result['results']), 1)
        self.assertEqual(result['results'][0]['case'], 'small_tf32')
        self.assertGreater(result['results'][0]['cycles']['complete'], 0)
        self.assertGreater(result['results'][0]['ms']['complete'], 0)

        # Check analysis structure
        self.assertIn('small_tf32', analysis)
        anal = analysis['small_tf32']
        self.assertIn('tiles', anal)
        self.assertIn('flops', anal)
        self.assertIn('memory', anal)
        self.assertIn('simulation', anal)

    def test_medium_fp16_gemm(self):
        """Test medium-sized FP16 GEMM problem."""
        inputs = {
            'problems': [
                {
                    'id': 'medium_fp16',
                    'M': 2048,
                    'N': 4096,
                    'K': 1024,
                    'batch': 1,
                    'precision': 'fp16',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, analysis = evaluate(job)

        self.assertEqual(len(result['results']), 1)
        self.assertEqual(result['results'][0]['case'], 'medium_fp16')
        self.assertGreater(result['results'][0]['cycles']['complete'], 0)

        # FP16 should be faster than TF32 for same work (higher efficiency)
        total_flops = 2 * 2048 * 4096 * 1024
        self.assertEqual(analysis['medium_fp16']['flops']['total'], total_flops)

    def test_batched_gemm(self):
        """Test batched GEMM problem."""
        inputs = {
            'problems': [
                {
                    'id': 'batched',
                    'M': 1024,
                    'N': 1024,
                    'K': 512,
                    'batch': 4,
                    'precision': 'fp16',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, analysis = evaluate(job)

        self.assertEqual(len(result['results']), 1)
        # Batched should have 4x the tiles
        tiles = analysis['batched']['tiles']
        self.assertEqual(tiles['total'], tiles['m'] * tiles['n'] * 4)

    def test_multiple_problems(self):
        """Test evaluating multiple GEMM problems in one request."""
        inputs = {
            'problems': [
                {
                    'id': 'problem_a',
                    'M': 256,
                    'N': 512,
                    'K': 256,
                    'batch': 1,
                    'precision': 'tf32',
                },
                {
                    'id': 'problem_b',
                    'M': 512,
                    'N': 512,
                    'K': 512,
                    'batch': 1,
                    'precision': 'fp16',
                },
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, analysis = evaluate(job)

        self.assertEqual(len(result['results']), 2)
        self.assertEqual(result['results'][0]['case'], 'problem_a')
        self.assertEqual(result['results'][1]['case'], 'problem_b')
        self.assertIn('problem_a', analysis)
        self.assertIn('problem_b', analysis)

    def test_unsupported_precision(self):
        """Test that unsupported precision raises error."""
        inputs = {
            'problems': [
                {
                    'id': 'bad_precision',
                    'M': 128,
                    'N': 128,
                    'K': 128,
                    'batch': 1,
                    'precision': 'unsupported_type',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        with self.assertRaises(ValueError):
            evaluate(job)

    def test_fp8_precision_no_crash(self):
        """fp8 precision evaluates without raising and returns a positive cycle count."""
        inputs = {
            'problems': [
                {
                    'id': 'fp8_test',
                    'M': 256,
                    'N': 256,
                    'K': 256,
                    'batch': 1,
                    'precision': 'fp8',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, _analysis = evaluate(job)
        self.assertEqual(len(result['results']), 1)
        self.assertGreater(result['results'][0]['cycles']['complete'], 0)

    def test_int8_precision_no_crash(self):
        """int8 precision evaluates without raising and returns a positive cycle count."""
        inputs = {
            'problems': [
                {
                    'id': 'int8_test',
                    'M': 256,
                    'N': 256,
                    'K': 256,
                    'batch': 1,
                    'precision': 'int8',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, _analysis = evaluate(job)
        self.assertEqual(len(result['results']), 1)
        self.assertGreater(result['results'][0]['cycles']['complete'], 0)

    def test_int4_precision_no_crash(self):
        """int4 precision evaluates without raising and returns a positive cycle count."""
        inputs = {
            'problems': [
                {
                    'id': 'int4_test',
                    'M': 256,
                    'N': 256,
                    'K': 256,
                    'batch': 1,
                    'precision': 'int4',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        result, _analysis = evaluate(job)
        self.assertEqual(len(result['results']), 1)
        self.assertGreater(result['results'][0]['cycles']['complete'], 0)

    def test_invalid_dimensions(self):
        """Test that invalid dimensions raise errors."""
        # Zero dimension
        inputs = {
            'problems': [
                {
                    'id': 'zero_m',
                    'M': 0,
                    'N': 128,
                    'K': 128,
                    'batch': 1,
                    'precision': 'tf32',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        with self.assertRaises(ValueError):
            evaluate(job)

        # Negative dimension
        inputs = {
            'problems': [
                {
                    'id': 'neg_k',
                    'M': 128,
                    'N': 128,
                    'K': -128,
                    'batch': 1,
                    'precision': 'tf32',
                }
            ]
        }
        job = request('gemm', self.hardware, self.calibration, inputs)
        with self.assertRaises(ValueError):
            evaluate(job)


if __name__ == '__main__':
    unittest.main()
