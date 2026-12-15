"""Check the shared MXFP4 oracle and Triton packer at exact BF16 scale cutoffs."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from batch import check_index_packing, pack_index


class PackingTest(unittest.TestCase):
    def test_scale_boundary(self):
        values = torch.tensor([0., .74609375, .75, .75390625, -1.5, 3., 6., -12.],
                              dtype=torch.bfloat16, device="cuda")
        groups = values[:, None].expand(-1, 32)
        rows = groups.contiguous().reshape(-1, 128)
        packed = torch.empty((2, 64), device="cuda", dtype=torch.uint8)
        scales = torch.empty((2, 4), device="cuda", dtype=torch.uint8)
        pack_index[(2,)](rows, packed, scales, 2, 2, 0)
        self.assertEqual(scales.flatten().tolist(), [1, 124, 124, 125, 125, 126, 127, 128])
        expected = [0x00, 0x77, 0x77, 0x55, 0xff, 0x77, 0x77, 0xff]
        self.assertEqual(packed.view(-1, 16).tolist(), [[b] * 16 for b in expected])
        check_index_packing(rows, packed, scales)

        bad = scales.clone()
        bad[0, 2] += 1
        with self.assertRaises(AssertionError):
            check_index_packing(rows, packed, bad)
        packed[0, 32] ^= 1
        with self.assertRaises(AssertionError):
            check_index_packing(rows, packed, scales)


if __name__ == "__main__":
    unittest.main()
