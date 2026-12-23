"""Small CPU checks for the untimed E5 score replay."""

from importlib.util import find_spec
import unittest

from replay_rng import _geometry, fixture_rng
from replay_scores import verify, winners
from extension import FIXTURES


class TestReplayScores(unittest.TestCase):
    def test_normal_draw_boundaries(self):
        self.assertEqual(_geometry(1), (1, 256, 4))
        self.assertEqual(_geometry(257), (2, 256, 4))
        limit = 170 * 1536
        self.assertEqual(_geometry(limit * 4), (1020, 256, 4))
        self.assertEqual(_geometry(limit * 4 + 1), (1020, 256, 8))

    def test_reject_changed_inputs(self):
        with self.assertRaisesRegex(ValueError, "inputs_sha256"):
            verify(dict(inputs_sha256="changed", hidden_sha256="same"),
                   dict(inputs_sha256="original", hidden_sha256="same"))

    @unittest.skipUnless(find_spec("torch"), "Requires the E5 environment")
    def test_scoped_draws(self):
        import torch

        native = torch.randn, torch.Tensor.normal_
        expected = torch.randn(32, generator=torch.Generator().manual_seed(1))
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with fixture_rng(torch):
                actual = torch.randn(32, generator=torch.Generator().manual_seed(1))
                self.assertTrue(torch.equal(actual, expected))
                raise RuntimeError("fixture")
        self.assertEqual(native, (torch.randn, torch.Tensor.normal_))

    @unittest.skipUnless(find_spec("torch"), "Requires the E5 environment")
    def test_ties_and_invisible_scores(self):
        import torch

        for f in FIXTURES.values():
            end = f.k + 32
            values = torch.zeros(8, end + 4)
            values[:, 0] = 1
            values[:, 1::2] = -0.
            expected = []
            for i, row in enumerate(values):
                visible = (end * f.ratio - 7 + i) // f.ratio
                row[visible:] = 2
                expected.append([0, *range(visible - f.k + 1, visible)])
            ids, scores = winners(torch, values, end, f)
            self.assertEqual(ids.tolist(), expected)
            self.assertEqual(ids.dtype, torch.int32)
            wanted = values.gather(1, torch.tensor(expected))
            self.assertTrue(torch.equal(scores.view(torch.int32), wanted.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
