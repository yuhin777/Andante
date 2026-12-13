"""Check the folded architecture formulas independently of the revision 1 RTL."""

import random
import struct
import unittest

import folded
import mxfp4_contract as ref


class Workload(unittest.TestCase):
    def test_matrix(self):
        cases = list(folded.matrix())
        self.assertEqual({(p, n) for p, n, *_ in cases},
                         {(p, n) for p in ref.PROFILES for n in (8192, 16384, 32768)})
        self.assertEqual(len(cases), 15)
        for profile, length, count, q, history, ids, clocks in cases:
            h, k = ref.PROFILES[profile]
            tiles = folded.request(profile, length)
            self.assertEqual(count, 8)
            self.assertTrue(all(min(t.bounds) > k for t in tiles))
            groups = length // 16
            if profile in ("glm", "csa"):
                groups //= 4
            elif profile == "ernie":
                groups -= 8
            self.assertEqual((q, history, ids), (18 * h, 8 * groups * 17, k))
            self.assertEqual(clocks, 4 * groups * 16 * (311 if h == 32 else 567))

    def test_irregular_tiles(self):
        self.assertEqual([t.groups for t in folded.request("kimi", 8193, 3)], [512, 513])
        self.assertEqual(folded.request("csa", 8193, 3, prepared=17)[1].bounds, (17,))
        self.assertEqual(folded.request("ernie", 129, 2)[0].lines(), (72, 17, 256))
        self.assertEqual(folded.request("ernie", 128, 1)[0].lines(), (0, 0, 128))

    def test_descriptor_extremes(self):
        q, history, ids = ref.DDR, ref.DDR + 2**24, ref.DDR + 2**27
        for profile in ref.PROFILES:
            tiles = folded.request(profile, 524288, 1024)
            self.assertEqual([len(tiles[c::2]) for c in range(2)], [256, 256])
            self.assertEqual(len(tiles), 512)
            for t, tile in enumerate(tiles):
                data = folded.descriptor(tile, t, q, history, ids, tiles[-1].groups)
                self.assertEqual(len(data), 128)
                self.assertEqual(struct.unpack_from("<QQQ", data),
                                 (q + 144 * tile.heads * t, history, ids + 8 * tile.k * t))
                self.assertEqual(folded.validate(data, 1024, t), tile)
            with self.assertRaises(ValueError):
                folded.validate(data, 1024, 512)
        empty = folded.Tile(32, 512, (0,))
        data = folded.descriptor(empty, 0, 0, 0, 2 * ref.DDR - 2048, 0)
        self.assertEqual(folded.validate(data, 1, 0), empty)

    def test_descriptor_rejections(self):
        tile = folded.Tile(64, 2048, (524288,))
        data = folded.descriptor(tile, 1, ref.DDR, ref.DDR + 65536, ref.DDR + 2**27, 32768)
        self.assertEqual(folded.validate(data, 3, 1), tile)
        for offset, field, value in ((0, "Q", ref.DDR + 64), (8, "Q", 2**64 - 64),
                                     (16, "Q", 2 * ref.DDR - 128), (24, "I", 32767),
                                     (28, "I", 11), (28, "I", 23), (32, "I", 524289),
                                     (36, "I", 1), (40, "B", 1), (127, "B", 1)):
            bad = bytearray(data)
            struct.pack_into("<" + field, bad, offset, value)
            with self.assertRaises(ValueError):
                folded.validate(bad, 3, 1)
        for rows, t in ((0, 0), (1025, 1), (3, 0), (3, 2)):
            with self.assertRaises(ValueError):
                folded.validate(data, rows, t)


class ScoreSchedule(unittest.TestCase):
    def test_program_and_issue(self):
        for heads in (32, 64):
            programmed = {}
            for r in range(2):
                for b in range(heads // 16):
                    for line in range(16):
                        z, j = divmod(line, 8)
                        for i in range(4):
                            h = 16 * b + 2 * j + i // 2
                            addr = 4 * (64 * r + h) + 2 * z + i % 2
                            self.assertNotIn(addr, programmed)
                            programmed[addr] = (r, b, 64 * line + 16 * i)
            for r, h, s in folded.slices(heads):
                addr = 256 * r + 4 * h + s
                self.assertEqual(programmed.pop(addr),
                                 (r, h // 16, 512 * (s // 2) + 32 * (h % 16) + 16 * (s % 2)))
            self.assertFalse(programmed)

    def test_dependencies_and_ports(self):
        for heads in (32, 64):
            ready = {}
            prev = None
            last_align = -2
            for edge, (r, h, s) in enumerate(folded.slices(heads), start=4):
                if s % 2:
                    self.assertEqual(prev, (r, h, s - 1))
                    align = edge + 4
                    self.assertGreaterEqual(align - last_align, 2)
                    last_align = align
                    if s == 3:
                        self.assertLessEqual(ready.pop((r, h, "low")), align)
                    ready[r, h, "low" if s == 1 else "dot"] = align + 8
                prev = r, h, s
            lanes = [[0] * 4 for _ in range(2)]
            issues = folded.fp_issues(heads)
            self.assertEqual(len(issues), len({edge for edge, *_ in issues}))
            for edge, r, op, p in issues:
                if op == "mul":
                    operands = [ready.pop((r, 2 * p + 1, "dot"))]
                elif op == "fma":
                    operands = [ready.pop((r, 2 * p, "dot")), ready.pop((r, p, "mul"))]
                elif op == "add":
                    operands = [ready.pop((r, p, "fma")), lanes[r][p % 4]]
                    lanes[r][p % 4] = edge + 8
                elif op in ("sum01", "sum23"):
                    operands = lanes[r][:2] if op == "sum01" else lanes[r][2:]
                elif op == "final":
                    operands = [ready.pop((r, None, name)) for name in ("sum01", "sum23")]
                else:
                    self.assertEqual(op, "rank")
                    operands = [ready.pop((r, None, "final"))]
                self.assertLessEqual(max(operands), edge)
                if op not in ("add", "rank"):
                    ready[r, p, op] = edge + 8
            self.assertFalse(ready)
            self.assertEqual(folded.key_clocks(heads), 4 + 8 * heads + 39 + 4 + 8)
        with self.assertRaises(ValueError):
            folded.fp_issues(32, align_latency=9)


class Selection(unittest.TestCase):
    def test_bank_capacity(self):
        for k in (512, 2048):
            used = {(i % 8, 272 * r + i // 8) for r in range(2) for i in range(k + 128)}
            self.assertEqual(len(used), 2 * (k + 128))
            self.assertLess(max(addr for _, addr in used), 544)
        record_bytes = len(used) * 51 // 8
        masks = 2 * 272 * 8 // 8
        self.assertEqual(512 * 16 + 128 * 8 + 2 * 1088 + record_bytes + masks, 39680)

    def test_stop_and_terminal_priority(self):
        for k, cost in ((512, 3968), (2048, 13184)):
            n = k + 128
            self.assertEqual(folded.merge_clocks(n), cost)
            tied = [-0.0, 0.0] * n
            ids, merges = folded.select(folded.Tile(32, k, (n + 1, k + 112)), [tied, tied])
            self.assertEqual(merges, [(n // 16 - 1, 0, n, False),
                                      (n // 16, 0, k + 1, True), (n // 16, 1, k + 112, True)])
            self.assertEqual(ids[0], list(range(129, n + 1)))
            self.assertEqual(ids[1], list(range(112, k + 112)))
            _, merges = folded.select(folded.Tile(32, k, (n,)), [tied])
            self.assertEqual(merges, [(n // 16 - 1, 0, n, True)])

    def test_first_nonfinal_merge_and_preserved_row(self):
        for k in (512, 2048):
            n = k + 144
            scores = [[0.0] * (k + x) + [-1.0] * (144 - x) for x in (113, 112)]
            ids, merges = folded.select(folded.Tile(64, k, (n, n)), scores)
            self.assertEqual(merges, [(n // 16 - 2, 0, k + 113, False),
                                      (n // 16 - 1, 1, k + 112, True)])
            self.assertEqual(ids, [list(range(x, k + x)) for x in (113, 112)])

    def test_full_sort_oracle(self):
        rng = random.Random(2026)
        for k in (512, 2048):
            for n in (0, 1, 15, 16, 17, k - 1, k, k + 1, k + 113, k + 513, 2 * k):
                bounds = (n, max(0, n - 7))
                scores = [[rng.randint(-8, 8) for _ in range(v)] + [float("nan")] for v in bounds]
                ids, _ = folded.select(folded.Tile(64, k, bounds), scores)
                for row, values, v in zip(ids, scores, bounds):
                    best = sorted(range(v), key=lambda i: (values[i], i), reverse=True)[:k]
                    self.assertEqual(row, sorted(best) + [-1] * (k - len(best)))
            descending = list(reversed(range(k + 513)))
            _, merges = folded.select(folded.Tile(32, k, (len(descending),)), [descending])
            self.assertEqual(merges, [])
        with self.assertRaises(ValueError):
            folded.select(folded.Tile(32, 512, (1,)), [[float("inf")]])
