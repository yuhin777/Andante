"""Functional and service checks for the five matched prefill profiles."""

from dataclasses import replace
from random import Random
import unittest

from ..frontend.prefill import PROFILES, mapped_ids, select_ids, service, visible


class TestPrefillMapping(unittest.TestCase):
    def test_group_expansion_and_tail(self):
        profile = PROFILES["glm"]
        for n in (0, 3, 11, 12, 2051, 2052):
            with self.subTest(n=n):
                ids = select_ids(profile, [0] * (n // 4))
                selected, local = mapped_ids(profile, n, ids)
                self.assertEqual(selected, tuple(range(4 if n == 2052 else 0, n)))
                self.assertEqual(local, ())

    def test_compressed_entries_and_tokens_keep_separate_units(self):
        profile = PROFILES["csa"]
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
            profile = PROFILES["ernie"]
            ids = select_ids(profile, [1] * (n - 128))
            remote, local = mapped_ids(profile, n, ids)
            self.assertEqual(remote, tuple(range(n - 128)))
            self.assertEqual(local, tuple(range(n - 128, n)))
        for name in ("kimi", "mistral"):
            profile = PROFILES[name]
            # The current token can lose or win under the same prefix.
            for last in (-1, 0):
                ids = select_ids(profile, [0] * 2048 + [last])
                first = int(last == 0)
                self.assertEqual(mapped_ids(profile, 2049, ids),
                                 (tuple(range(first, first + 2048)), ()))

    def test_invalid_ids_and_bounds(self):
        profile = PROFILES["kimi"]
        for prefix in [(1, 0), (1, 1), (0, 2), (-1, 1), (False, 1), (0, 1, 2), (0, 1, -1.0)]:
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                mapped_ids(profile, 2, prefix + (-1,) * (profile.k - len(prefix)))
        with self.assertRaises(ValueError):
            mapped_ids(profile, 2, (0, 1))
        with self.assertRaises(ValueError):
            visible(profile, 3, 0)
        with self.assertRaises(ValueError):
            visible(replace(profile, heads=64), 3)
        for bounds in ([], [0] * 5, [1, -1], [True], [1.5], [524289]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                service(profile, bounds)


class TestFixedRunSelection(unittest.TestCase):
    def test_staggered_merges_against_global_sort(self):
        rng = Random(56)
        for profile in (PROFILES["glm"], PROFILES["kimi"]):
            for row in range(profile.rows):
                first = 768 - row * (768 // profile.rows)
                # Every stream crosses the first and second regular close.
                size = profile.k + first + 768 + 17
                for scores in ([rng.randint(-4, 3) for _ in range(size)],
                               list(range(size)), list(reversed(range(size))),
                               [0.0, -0.0] * (size // 2) + [0.0]):
                    with self.subTest(k=profile.k, row=row):
                        best = sorted(range(size), key=lambda i: (scores[i], i), reverse=True)
                        self.assertEqual(select_ids(profile, iter(scores), row),
                                         tuple(sorted(best[:profile.k])))

    def test_fp32_boundary_and_faults(self):
        profile = PROFILES["csa"]
        k = profile.k
        self.assertEqual(select_ids(profile, [1, -1]), (0, 1) + (-1,) * (k - 2))
        # Tie at binary32 precision, then a distinct positive subnormal.
        self.assertEqual(select_ids(profile, [1 + 2**-24] + [1] * k), tuple(range(1, k + 1)))
        self.assertEqual(select_ids(profile, [2**-149] + [0] * k), (0,) + tuple(range(2, k + 1)))
        for score in (float("nan"), float("inf"), float("-inf"), 1e300, True):
            with self.subTest(score=score), self.assertRaises(ValueError):
                select_ids(profile, [score])
        with self.assertRaises(ValueError):
            select_ids(profile, [], row=profile.rows)


class TestTileService(unittest.TestCase):
    def test_empty_and_partial_tiles(self):
        profile = PROFILES["kimi"]
        for bound, groups in ((0, 0), (1, 1), (16, 1), (17, 2), (2048, 128)):
            work = service(profile, [0, bound])
            self.assertEqual((work.groups, work.frame_cycles), (groups, 128))
            self.assertEqual(work.query_bytes, 2304 if bound else 0)
            self.assertEqual(work.output_bytes, 2 * 2048 * 4)
            self.assertEqual((work.regular_merges, work.final_merges, work.drain_cycles), (0, 0, 0))

    def test_full_final_and_spare_reuse(self):
        for p in PROFILES.values():
            active = {512: 780, 2048: 1452}[p.k]
            closes = []
            for row in range(p.rows):
                first_end = p.k + 768 - row * (768 // p.rows)
                for end in (first_end, first_end + 768):
                    closes.append((end // 16 - 1) * p.rows + row)
                    full = service(p, [0] * row + [end])
                    longer = service(p, [0] * row + [end + 1])
                    self.assertEqual(full.regular_merges, int(end != first_end))
                    self.assertEqual(longer.regular_merges, full.regular_merges + 1)
                    self.assertEqual(full.final_merges, 1)
                    if end != first_end:
                        self.assertEqual(full.drain_cycles, 2 * active)
            closes.sort()
            gap = min(b - a for a, b in zip(closes, closes[1:]))
            self.assertEqual(gap, 47)
            # A rank write freezes the merger. Reuse starts one edge after retirement.
            elapsed = progress = 0
            while progress < active:
                elapsed += 1
                progress += int(elapsed % p.heads != 0)
            self.assertLessEqual(elapsed + 1, gap * p.heads)

    def test_all_five_profiles_and_fifteen_frontiers(self):
        total = full = 0
        self.assertEqual(set(PROFILES), {"csa", "glm", "ernie", "kimi", "mistral"})
        for p in PROFILES.values():
            for length in (131072, 262144, 524288):
                for start in range(length - 1024 + 1, length + 1, p.rows):
                    tokens = range(start, start + p.rows)
                    prepared = length // 4 if p.name == "csa" else None
                    bounds = [visible(p, n, prepared) for n in tokens]
                    work = service(p, bounds)
                    self.assertEqual(work.groups, (bounds[-1] + 15) // 16)
                    self.assertEqual(work.frame_cycles, p.heads * p.rows)
                    self.assertEqual(p.slots, (49152 - work.query_bytes) // 1152)
                    self.assertEqual(work.final_merges, p.rows)
                    # Enumerate hypothetical full closes before each last rank.
                    regular = 0
                    expected = {512: 780, 2048: 1452}[p.k]  # One possible outstanding merge
                    for row, bound in enumerate(bounds):
                        first = p.k + 768 - row * (768 // p.rows)
                        ends = range(first, bound, 768)
                        regular += len(ends)
                        full += int((bound - first) % 768 == 0)
                        tail = bound - (ends[-1] if ends else p.k)
                        expected += 14 * ((p.k + tail + 31) // 32) + 220
                    self.assertEqual(work.regular_merges, regular)
                    self.assertEqual(work.drain_cycles, expected)
                    total += p.rows
        self.assertEqual((total, full), (15360, 18))
