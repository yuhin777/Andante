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
            self.assertEqual(clocks, 4 * groups * (1080 if h == 32 else 2104))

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

    def test_live_and_masked_slots(self):
        for heads in (32, 64):
            ranks = [(e, t, r) for e, t, r, op, _ in folded.fp_issues(heads) if op == "rank"]
            for bounds in ((17, 0), (17,), (15, 16), (1, 32)):
                live = []
                for g in range((max(bounds) + 15) // 16):
                    for edge, t, r in ranks:
                        if r < len(bounds) and 16 * g + t < bounds[r]:
                            live.append((16 * g + t, r))
                    self.assertEqual(edge + 1, folded.group_clocks(heads))
                scores = [[1.0] * n + [float("nan")] * (32 - n) for n in bounds]
                ids, merges = folded.select(folded.Tile(heads, 512, bounds), scores)
                self.assertFalse(merges)
                for r, n in enumerate(bounds):
                    self.assertEqual(ids[r], list(range(n)) + [-1] * (512 - n))
                self.assertEqual(live, [(i, r) for base in range(0, max(bounds), 2)
                                        for r, n in enumerate(bounds) for i in (base, base+1) if i < n])


class GroupService(unittest.TestCase):
    def test_masked_release_and_late_refill(self):
        for heads, limit in ((32, 63), (64, 123)):
            tile = folded.Tile(heads, 512, (33,))
            f = folded.group_clocks(heads)
            for latency in (1, limit, limit + 1):
                first, second, last = folded.group_service(tile, [], latency)
                self.assertEqual(first.start, 17 * latency)
                self.assertEqual(first.release, first.start + 14 * (2 * heads) + 7)
                self.assertEqual(second.start, first.start + max(f, 17 * latency))
                self.assertEqual(last.offer, max(first.release + 1, 34 * latency))
                self.assertEqual(last.end, last.start + f + 1)
            self.assertEqual(list(folded.group_service(folded.Tile(heads, 512, (0,)), [], 16)), [])

    def test_two_merges_and_one_terminal_check(self):
        tile = folded.Tile(32, 512, (1025, 1025))
        _, merges = folded.select(tile, [[0.0] * 1025] * 2)
        # At 68 clocks per line a refill normally exceeds score time by 76 clocks.
        before, after = list(folded.group_service(tile, merges, 68))[-2:]
        self.assertEqual(after.start, before.decision + 1 + 2 * 6272)
        self.assertEqual(after.end, after.decision + 1 + 2 * folded.merge_clocks(513))


class Selection(unittest.TestCase):
    def test_bank_capacity(self):
        used = {folded.record_location(r, i) for r in range(2) for i in range(2560)}
        self.assertEqual(used, {(bank, addr) for bank in range(8) for addr in range(640)})
        self.assertEqual(folded.record_location(1, 0), (0, 320))
        record_bytes = len(used) * 51 // 8
        masks = 2 * 320 * 8 // 8
        self.assertEqual(4 * 128 * 16 + 128 * 8 + 2 * 1088 + record_bytes + masks, 44672)

    def test_stop_and_terminal_priority(self):
        for k, cost in ((512, 6272), (2048, 15488)):
            n = k + 512
            self.assertEqual(folded.merge_clocks(n), cost)
            tied = [-0.0, 0.0] * n
            ids, merges = folded.select(folded.Tile(32, k, (n + 1, k + 496)), [tied, tied])
            self.assertEqual(merges, [(n // 16 - 1, 0, n, False),
                                      (n // 16, 0, k + 1, True), (n // 16, 1, k + 496, True)])
            self.assertEqual(ids[0], list(range(513, n + 1)))
            self.assertEqual(ids[1], list(range(496, k + 496)))
            _, merges = folded.select(folded.Tile(32, k, (n,)), [tied])
            self.assertEqual(merges, [(n // 16 - 1, 0, n, True)])

    def test_first_nonfinal_merge_and_preserved_row(self):
        for k in (512, 2048):
            n = k + 528
            scores = [[0.0] * (k + x) + [-1.0] * (528 - x) for x in (497, 496)]
            ids, merges = folded.select(folded.Tile(64, k, (n, n)), scores)
            self.assertEqual(merges, [(n // 16 - 2, 0, k + 497, False),
                                      (n // 16 - 1, 1, k + 496, True)])
            self.assertEqual(ids, [list(range(x, k + x)) for x in (497, 496)])

    def test_full_sort_oracle(self):
        rng = random.Random(2026)
        for k in (512, 2048):
            for n in (0, 1, 15, 16, 17, k - 1, k, k + 1, k + 497, k + 513, k + 1537, 2 * k):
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
