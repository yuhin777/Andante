"""Check the physical transfer rule independently of the board archives."""

import math
import unittest

from grid_batch import Board, physical


class GridTransfer(unittest.TestCase):
    board = Board(170, 2730, 118, 1071, 136, 300, 852, 6000, 1500)

    def test_feasible(self):
        self.assertEqual(physical(self.board, 10, 4e7, 1e7), (4e7, 1e7))

    def test_external_violation_does_not_scale_l2(self):
        self.assertEqual(physical(self.board, 10, 4e7, 2e7), (4e7, 1.5e7))

    def test_l2_violation_does_not_scale_external(self):
        self.assertEqual(physical(self.board, 10, 7e7, 1e7), (6e7, 1e7))

    def test_invalid(self):
        for case in ((0, 4, 1), (math.nan, 1, 1), (2, math.inf, 1), (2, 1, 2), (1, 1, 0)):
            with self.assertRaises(ValueError):
                physical(self.board, *case)


if __name__ == "__main__":
    unittest.main()
