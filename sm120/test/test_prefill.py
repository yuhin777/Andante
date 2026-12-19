"""Functional and service checks for the matched prefill profiles."""

from dataclasses import replace
import unittest

from sm120.model.frontend.prefill import CIM_PROFILES, GroupTrace, mapped_ids, service, shortlist, visible
from sm120.model.prefill import LENGTHS


class TestPrefillMapping(unittest.TestCase):
    def test_group_expansion_and_tail(self):
        profile = CIM_PROFILES["glm"]
        for n in (0, 3, 11, 12, 2051, 2052):
            with self.subTest(n=n):
                ids, _ = shortlist(profile, [0] * (n // 4))
                selected, local = mapped_ids(profile, n, ids)
                self.assertEqual(selected, tuple(range(4 if n == 2052 else 0, n)))
                self.assertEqual(local, ())

    def test_compressed_entries_and_tokens_keep_separate_units(self):
        profile = CIM_PROFILES["csa"]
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
            profile = CIM_PROFILES["ernie"]
            ids, _ = shortlist(profile, [1] * (n - 128))
            remote, local = mapped_ids(profile, n, ids)
            self.assertEqual(remote, tuple(range(n - 128)))
            self.assertEqual(local, tuple(range(n - 128, n)))
        for name in ("kimi", "mistral", "ax", "dots_bf"):
            profile = CIM_PROFILES[name]
            # The current token can lose or win under the same prefix.
            for last in (-1, 0):
                ids, _ = shortlist(profile, [0] * 2048 + [last])
                first = int(last == 0)
                self.assertEqual(mapped_ids(profile, 2049, ids),
                                 (tuple(range(first, first + 2048)), ()))

    def test_invalid_ids_and_bounds(self):
        profile = CIM_PROFILES["kimi"]
        for prefix in [(1, 0), (1, 1), (0, 2), (-1, 1), (False, 1), (0, 1, 2), (0, 1, -1.0)]:
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                mapped_ids(profile, 2, prefix + (-1,) * (profile.k - len(prefix)))
        with self.assertRaises(ValueError):
            mapped_ids(profile, 2, (0, 1))
        with self.assertRaises(ValueError):
            visible(profile, 3, 0)
        with self.assertRaises(ValueError):
            visible(replace(profile, heads=64), 3)
        for bounds in ([], [0] * 9, [1, -1], [True], [1.5], [1048577]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                service(profile, bounds, trace=GroupTrace(0, (), (0,) * len(bounds)))


class TestShortlist(unittest.TestCase):
    def test_cutoff_ties_across_id_bit_19(self):
        p = CIM_PROFILES["ax"]
        # Only three candidates tie the seed, on each side of the old
        # maximum and at the final legal ID. All three must survive export.
        high = (524287, 524288, 1048575)
        scores = (0 if i < p.k or i in high else -1 for i in range(1048576))
        ids, writes = shortlist(p, scores)
        self.assertEqual(writes, 3)
        self.assertEqual(ids, tuple(range(3, p.k)) + high)

    def test_fp32_boundary_and_faults(self):
        profile = CIM_PROFILES["csa"]
        k = profile.k
        self.assertEqual(shortlist(profile, [1, -1])[0], (0, 1) + (-1,) * (k - 2))
        # Tie at binary32 precision, then a distinct positive subnormal.
        self.assertEqual(shortlist(profile, [1 + 2**-24] + [1] * k)[0], tuple(range(1, k + 1)))
        self.assertEqual(shortlist(profile, [2**-149] + [0] * k)[0], (0,) + tuple(range(2, k + 1)))
        for score in (float("nan"), float("inf"), float("-inf"), 1e300, True):
            with self.subTest(score=score), self.assertRaises(ValueError):
                shortlist(profile, [score])


class TestTileService(unittest.TestCase):
    def test_empty_and_partial_tiles(self):
        profile = CIM_PROFILES["kimi"]
        for bound, groups in ((0, 0), (1, 1), (16, 1), (17, 2), (2048, 128)):
            work = service(profile, [0, bound], trace=GroupTrace(0, (), (0, 0)))
            self.assertEqual((work.groups, work.frame_cycles), (groups, 320))
            self.assertEqual(work.query_bytes, 2304 if bound else 0)
            self.assertEqual(work.output_bytes, 2 * 2048 * 4)
            self.assertEqual((work.regular_merges, work.final_merges, work.drain_cycles), (0, 0, 0))

    def test_all_profiles_and_frontiers(self):
        self.assertEqual(LENGTHS, (131072, 262144, 524288, 1048576))
        total = 0
        for p in CIM_PROFILES.values():
            trace = GroupTrace(0, (), (0,) * p.rows)
            for length in LENGTHS:
                for start in range(length - 1024 + 1, length + 1, p.rows):
                    tokens = range(start, start + p.rows)
                    prepared = length // 4 if p.name == "csa" else None
                    bounds = [visible(p, n, prepared) for n in tokens]
                    work = service(p, bounds, trace=trace)
                    self.assertEqual(work.groups, (bounds[-1] + 15) // 16)
                    self.assertEqual(work.frame_cycles, 16 * (4 + p.heads // 2))
                    self.assertEqual(work.query_bytes, p.rows * (p.heads // 16) * 1152)
                    self.assertEqual(work.output_bytes, p.rows * p.k * 4)
                    self.assertEqual(work.stall_cycles + work.drain_cycles, 0)
                    total += p.rows
        self.assertEqual(total, 7 * 4 * 1024)
