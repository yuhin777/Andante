"""Functional mapping checks for the matched prefill profiles."""

from dataclasses import replace
import unittest

from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, mapped_ids, visible
from sm120.model.heap import Config, replay
from sm120.model.prefill import Board


def winners(profile, scores):
    board = Board(170, 2730, 118, 1071, 136, 325, 852, 6241., 1669.)
    cfg = Config(profile.heads, profile.k)
    return replay(cfg, [len(scores)], board, lambda r, i: scores[i]).ids[0]


class TestPrefillMapping(unittest.TestCase):
    def test_group_expansion_and_tail(self):
        profile = CONTINUOUS_PROFILES["glm"]
        for n in (0, 3, 11, 12, 2051, 2052):
            with self.subTest(n=n):
                ids = winners(profile, [0] * (n // 4))
                selected, local = mapped_ids(profile, n, ids)
                self.assertEqual(selected, tuple(range(4 if n == 2052 else 0, n)))
                self.assertEqual(local, ())

    def test_compressed_entries_and_tokens_keep_separate_units(self):
        profile = CONTINUOUS_PROFILES["csa"]
        self.assertEqual(visible(profile, 131, 100), 32)
        self.assertEqual(visible(profile, 131, 2), 2)
        ids = (0, 1) + (-1,) * 510
        self.assertEqual(mapped_ids(profile, 131, ids, 2), ((0, 1), tuple(range(3, 131))))
        with self.assertRaises(ValueError):
            visible(profile, 131)
        with self.assertRaises(ValueError):
            mapped_ids(profile, 131, ids, 1)

    def test_remote_window_and_current_token(self):
        for n in (128, 129):
            profile = CONTINUOUS_PROFILES["ernie"]
            ids = winners(profile, [1] * (n - 128))
            remote, local = mapped_ids(profile, n, ids)
            self.assertEqual(remote, tuple(range(n - 128)))
            self.assertEqual(local, tuple(range(n - 128, n)))
        for name in ("kimi", "mistral", "ax", "dots_bf"):
            profile = CONTINUOUS_PROFILES[name]
            # The current token can lose or win under the same prefix.
            for last in (-1, 0):
                ids = winners(profile, [0] * 2048 + [last])
                first = int(last == 0)
                self.assertEqual(mapped_ids(profile, 2049, ids),
                                 (tuple(range(first, first + 2048)), ()))

    def test_invalid_ids_and_bounds(self):
        profile = CONTINUOUS_PROFILES["kimi"]
        for prefix in [(1, 0), (1, 1), (0, 2), (-1, 1), (False, 1), (0, 1, 2), (0, 1, -1.0)]:
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                mapped_ids(profile, 2, prefix + (-1,) * (profile.k - len(prefix)))
        with self.assertRaises(ValueError):
            mapped_ids(profile, 2, (0, 1))
        with self.assertRaises(ValueError):
            visible(profile, 3, 0)
        with self.assertRaises(ValueError):
            visible(replace(profile, heads=64), 3)


class TestShortlist(unittest.TestCase):
    def test_cutoff_ties_across_id_bit_19(self):
        p = CONTINUOUS_PROFILES["ax"]
        # Only three candidates tie the seed, on each side of the old
        # maximum and at the final legal ID. All three must survive export.
        high = (524287, 524288, 1048575)
        tied = set(high)
        board = Board(170, 2730, 118, 1071, 136, 325, 852, 6241., 1669.)
        result = replay(Config(p.heads, p.k), [1 << 20], board,
                        lambda r, i: 0 if i < p.k or i in tied else -1)
        self.assertEqual(result.accepted, p.k + 3)
        self.assertEqual(result.ids[0], tuple(range(3, p.k)) + high)

    def test_fp32_boundary_and_faults(self):
        profile = CONTINUOUS_PROFILES["csa"]
        k = profile.k
        self.assertEqual(winners(profile, [1, -1]), (0, 1) + (-1,) * (k - 2))
        # Tie at binary32 precision, then a distinct positive subnormal.
        self.assertEqual(winners(profile, [1 + 2**-24] + [1] * k), tuple(range(1, k + 1)))
        self.assertEqual(winners(profile, [2**-149] + [0] * k), (0,) + tuple(range(2, k + 1)))
        for score in (float("nan"), float("inf"), float("-inf"), 1e300, True):
            with self.subTest(score=score), self.assertRaises(ValueError):
                winners(profile, [score])
