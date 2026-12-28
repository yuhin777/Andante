"""Check the two-row interface and issue order independently of the RTL."""

import struct
import unittest

import folded
import mxfp4_contract as ref


class Workload(unittest.TestCase):
    def test_matrix(self):
        cases = list(folded.matrix())
        self.assertEqual({(p, n) for p, n, *_ in cases},
                         {(p, n) for p in ref.PROFILES for n in (8192, 16384, 32768)})
        self.assertEqual(len(cases), 21)
        for profile, length, count, q, history, ids, issues in cases:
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
            expected = []
            for c in range(2):
                active = (v for tile in tiles[c::2] for v in tile.bounds)
                expected.append(h * sum(v + v % 2 for v in active))
            self.assertEqual(issues, max(expected))

    def test_irregular_tiles(self):
        self.assertEqual([t.groups for t in folded.request("kimi", 8193, 3)], [512, 513])
        self.assertEqual(folded.request("csa", 8193, 3, prepared=17)[1].bounds, (17,))
        self.assertEqual(folded.request("ernie", 129, 2)[0].lines(), (72, 17, 256))
        self.assertEqual(folded.request("ernie", 128, 1)[0].lines(), (0, 0, 128))

    def test_descriptor_extremes(self):
        q, history, ids = ref.DDR, ref.DDR + 2**24, ref.DDR + 2**27
        for profile in ref.PROFILES:
            tiles = folded.request(profile, 1048576, 1024)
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
        tile = folded.Tile(64, 2048, (1048576,))
        data = folded.descriptor(tile, 1, ref.DDR, ref.DDR + 65536, ref.DDR + 2**27, 65536)
        self.assertEqual(folded.validate(data, 3, 1), tile)
        for offset, field, value in ((0, "Q", ref.DDR + 64), (8, "Q", 2**64 - 64),
                                     (16, "Q", 2 * ref.DDR - 128), (24, "I", 65535),
                                     (28, "I", 11), (28, "I", 23), (32, "I", 1048577),
                                     (36, "I", 1), (40, "B", 1), (127, "B", 1)):
            bad = bytearray(data)
            struct.pack_into("<" + field, bad, offset, value)
            with self.assertRaises(ValueError):
                folded.validate(bad, 3, 1)
        end = 2 * ref.DDR
        for k, limit in ((512, 262144), (2048, 1048576)):
            size = limit // 16 * 1088
            tile = folded.Tile(64, k, (limit,))
            edge = folded.descriptor(tile, 0, ref.DDR, end - size, ref.DDR + 8192, tile.groups)
            self.assertEqual(folded.validate(edge, 1, 0), tile)
            for offset, field, value in ((8, "Q", end - size + 64), (32, "I", limit+1),
                                         (32, "I", 0x80000000)):
                bad = bytearray(edge)
                struct.pack_into("<" + field, bad, offset, value)
                with self.assertRaises(ValueError):
                    folded.validate(bad, 1, 0)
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
                        for i in range(4):
                            loc = folded.q_word(r, b, line, i)
                            self.assertNotIn(loc, programmed)
                            programmed[loc] = (r, b, 64 * line + 16 * i)
            used = set()
            for edge, key, r, h in folded.q_issues(heads):
                self.assertNotIn(edge, used)
                used.add(edge)
                for s in range(4):
                    self.assertEqual(programmed[s, 64 * r + h],
                                     (r, h // 16, 512 * (s // 2) + 32 * (h % 16) + 16 * (s % 2)))
            interval = 2 * heads
            self.assertEqual(used, set(range(2, 2 + 16 * interval)))

    def test_query_pair_and_odd_tail(self):
        for heads in (32, 64):
            issues = list(folded.q_issues(heads))
            for length in range(17):
                reads = set()
                dots = set()
                for a, b in zip(issues[::2], issues[1::2], strict=True):
                    t, key, row, h = a
                    self.assertEqual(b, (t+1, key ^ 1, row, h))
                    # Only the first slot activates SRAM, even for odd-first visits.
                    first = min(key, key ^ 1)
                    if first < length:
                        reads.add((row, h, first))
                    for k in (key, key ^ 1):
                        if k < length:
                            self.assertIn((row, h, k & ~1), reads)
                            dots.add((row, h, k))
                self.assertEqual(len(reads), 2 * heads * ((length+1)//2))
                self.assertEqual(len(dots), 2 * heads * length)

    def test_group_dependencies_and_ports(self):
        for heads in (32, 64):
            # Epilogue input stays at E+20 including the high result delay.
            dots = {e + 20: (t, r, h) for e, t, r, h in folded.q_issues(heads)}
            occupied = set()
            due = {}
            lanes = [[None] * 4 for _ in range(2)]
            ranks = []
            for edge, key, row, op, pair in folded.fp_issues(heads):
                stream = key % 2
                port = "mul_fma" if op in ("mul", "fma") else "rank" if op == "rank" else "add"
                self.assertNotIn((edge, port), occupied)
                occupied.add((edge, port))
                if op in ("mul", "fma"):
                    self.assertEqual(dots.pop(edge), (key, row, 2 * pair + (op == "mul")))
                if op == "mul":
                    due[edge + 8, "mul"] = (key, row, pair)
                elif op == "fma":
                    self.assertEqual(due.pop((edge, "mul")), (key, row, pair))
                    due[edge + 8, "fma"] = (key, row, pair)
                elif op == "add":
                    self.assertEqual(due.pop((edge, "fma")), (key, row, pair))
                    lane = pair % 4
                    if pair >= 4:
                        self.assertEqual(lanes[stream][lane], (key, row, pair - 4, edge - 8))
                    lanes[stream][lane] = (key, row, pair, edge + 8)
                elif op in ("sum01", "sum23"):
                    start = 0 if op == "sum01" else 2
                    for j in (start, start + 1):
                        owner, r, p, usable = lanes[stream][j]
                        self.assertEqual((owner, r, p), (key, row, heads // 2 - 4 + j))
                        if j == start + 1:
                            self.assertEqual(usable, edge)  # Registered ADD result
                        else:
                            self.assertLess(usable, edge)  # Lane read after writeback
                    self.assertNotIn((stream, op), due)
                    due[stream, op] = (key, row, edge + 8)
                elif op == "final":
                    for part in ("sum01", "sum23"):
                        owner, r, usable = due.pop((stream, part))
                        self.assertEqual((owner, r), (key, row))
                        self.assertLessEqual(usable, edge)
                    due[edge + 8, "final"] = (key, row)
                else:
                    self.assertEqual(op, "rank")
                    self.assertEqual(due.pop((edge, "final")), (key, row))
                    ranks.append((edge, key, row))
            self.assertFalse(dots or due)
            interval = 2 * heads
            self.assertEqual(ranks, [((base + r + 1) * interval + 54 + k, base + k, r)
                                     for base in range(0, 16, 2) for r in range(2) for k in range(2)])
            self.assertEqual(ranks[-1][0] + 1, folded.group_clocks(heads))
        with self.assertRaises(ValueError):
            folded.group_clocks(16)


if __name__ == "__main__":
    unittest.main()
