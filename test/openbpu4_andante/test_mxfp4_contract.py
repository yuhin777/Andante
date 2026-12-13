"""CPU checks for grouped MXFP4 scoring and the earlier row examples."""

import random
import struct
import unittest

import mxfp4_contract as ref


def block(query=False):
    return bytearray(1024) + bytearray([127] * 64) + bytearray(64 if query else 0)


class Contract(unittest.TestCase):
    def test_prefill(self):
        for length in (131072, 262144, 524288):
            for profile in ref.PROFILES:
                for r in range(1024):
                    n = length - 1023 + r
                    job = ref.row(profile, n, length // 4)
                    data = ref.descriptor(job, ref.DDR, ref.DDR + 8192)
                    self.assertEqual(ref.validate(data), job)
                    self.assertLessEqual((job.bound + 15) // 16, 32768)
                self.assertEqual(job.bound, {
                    "glm": length // 4, "ernie": length - 128,
                    "kimi": length, "mistral": length, "csa": length // 4,
                }[profile])

    def test_spans(self):
        job = ref.row("kimi", 524288)
        end = ref.DDR * 2
        k = end - 32768 * 1088
        valid = ref.descriptor(job, ref.DDR, k, 0xcafef00d)
        self.assertEqual(ref.validate(valid), job)
        self.assertEqual(len(valid), 128)
        self.assertEqual(struct.unpack_from("<4I", valid), (0x00010002, 524288, 0, 0xcafef00d))
        for address in (k + 64, k + 1, (1 << 64) - 64, 0):
            with self.assertRaises(ValueError):
                ref.validate(ref.descriptor(job, ref.DDR, address))
        for offset in (0, 3, 7, 8, 32, 127):
            bad = bytearray(valid)
            bad[offset] ^= 1
            with self.assertRaises(ValueError):
                ref.validate(bad)
        empty = ref.row("ernie", 128)
        self.assertEqual(ref.validate(ref.descriptor(empty, 0, 0)), empty)
        with self.assertRaises(ValueError):
            ref.validate(ref.descriptor(empty, ref.DDR, 0))

    def test_mapping(self):
        def mapped(name, n, prepared=131072):
            job = ref.row(name, n, prepared)
            ids = ref.select([0.0] * job.bound, job.k, 4)
            return list(ref.visits(name, n, ids))

        self.assertEqual(mapped("glm", 2051), [("token", i) for i in range(2051)])
        self.assertEqual(mapped("glm", 2052), [("token", i) for i in range(4, 2052)])
        self.assertEqual(mapped("ernie", 128), [("local", i) for i in range(128)])
        self.assertEqual(mapped("ernie", 129)[0], ("token", 0))
        self.assertEqual(len(mapped("ernie", 2300)), 2176)
        for name in ("kimi", "mistral"):
            self.assertEqual(mapped(name, 2049), [("token", i) for i in range(1, 2049)])
        self.assertEqual(mapped("csa", 4, 0), [("local", i) for i in range(4)])
        self.assertEqual(mapped("csa", 8, 1), [("local", i) for i in range(8)] +
                         [("compressed", 0)])
        self.assertEqual(len(mapped("csa", 2052)), 640)

    def test_half_planes_and_scale_cells(self):
        for query in (False, True):
            data = block(query)
            for i in range(16):
                for z in range(2):
                    start = i * 64 + 32 * z
                    data[start:start + 32] = bytes([2 * i + z] * 32)
                    struct.pack_into("<H", data, 1024 + i * 4 + z * 2, i * 2 + z)
            packed = ref.half_planes(data)
            self.assertEqual(packed[1024:], data[1024:])
            # Q words in the issue SRAM are grouped by eight heads. The
            # external block and native B operand are grouped by sixteen.
            words = [None] * 16
            for line in range(16):
                z, a = divmod(line, 8)
                dst = 4 * (a // 4) + 4 * z + a if query else line
                self.assertIsNone(words[dst])
                words[dst] = packed[64 * line:64 * (line + 1)]
            internal = b"".join(words)
            for i in range(16):
                for z in range(2):
                    a = i // 2
                    word = 8 * (a // 4) + 4 * z + a % 4 if query else 8 * z + a
                    off = 64 * word + 32 * (i % 2)
                    native = 512 * z + 32 * i
                    self.assertEqual(packed[native:native + 32], bytes([2 * i + z] * 32))
                    self.assertEqual(internal[off:off + 32], packed[native:native + 32])
                    scale = struct.unpack_from("<H", packed, 1024 + 4 * i + 2 * z)[0]
                    self.assertEqual(scale, 2 * i + z)

    def test_scan_partial_group(self):
        # All five cases expose 17 keys. Only key 16 uses the second block.
        last = block()
        last[64 * 1] = 2
        last[1024 + 4] = 255
        keys = [ref.half_planes(block()), ref.half_planes(last)]
        for profile, n in (("glm", 71), ("ernie", 145), ("kimi", 17),
                           ("mistral", 17), ("csa", 72)):
            job = ref.row(profile, n, prepared=17)
            self.assertEqual(job.bound, 17)
            queries = [ref.half_planes(block(True))] * (job.heads // 16)
            for width in (4, 8):
                self.assertEqual(ref.scan(job, queries, keys, width),
                                 list(range(17)) + [-1] * (job.k - 17))
                with self.assertRaises(ValueError):
                    ref.scan(job._replace(bound=18), queries, keys, width)
                self.assertEqual(ref.scan(job._replace(bound=0), None, None, width),
                                 [-1] * job.k)

    def test_cancellation(self):
        q, k = block(True), block()
        for i, code in enumerate((2, 3, 10, 0)):
            q[16 * i] = 2
            k[16 * i] = code
        k[1025] = 103
        q, k = map(ref.half_planes, (q, k))
        self.assertEqual(ref.dot_halves(q, 0, k, 0), (0x3f800000, 0))
        self.assertEqual(ref.dot_halves(q, 0, k, 0, legacy=True), (0x3f800000, 0))
        for budget in (512, 2048):
            self.assertEqual(ref.select([0] * (budget + 1), budget, 4),
                             list(range(1, budget + 1)))
            self.assertEqual(ref.select([2**-23] + [0] * budget, budget, 4),
                             [0] + list(range(2, budget + 1)))

    def test_cancelled_and_disjoint_blocks(self):
        q = block(True)
        q[0], q[16] = 0x22, 2
        struct.pack_into("<f", q, 1088, 1.0)
        q = ref.half_planes(q)
        for pair, expected in (((0xa2, 0), 0), ((0, 2), 0x27800000)):
            k = block()
            k[0], k[1] = pair
            k[16], k[1025] = 2, 79
            k = ref.half_planes(k)
            self.assertEqual(ref.dot_halves(q, 0, k, 0), (expected, expected))
            self.assertEqual(ref.dot_halves(q, 0, k, 0, legacy=True), (0x27800000,) * 2)
            score = ref.score([q, block(True)], k, 0)
            self.assertEqual(ref.bits(score), expected)
            for budget in (512, 2048):
                winners = ref.select([score] + [0] * budget, budget, 8)
                self.assertEqual(winners, [0 if expected else 1] + list(range(2, budget + 1)))

    def test_zero_scale_alignment_and_feedback(self):
        q, k = block(True), block()
        q[0] = q[32] = q[48] = k[32] = k[48] = 2
        k[0] = 10
        q[1026], k[1026], k[1027] = 0, 254, 92
        q, k = map(ref.half_planes, (q, k))
        self.assertEqual(ref.dot_halves(q, 0, k, 0), (0xbf800000, 0x2e000000))
        self.assertEqual(ref.dot_halves(q, 0, k, 0, legacy=True), (0xbf800000, 0))

    def test_separate_group_truncation(self):
        # An active cancellation sets E=0. Truncate the two 2^-36 terms
        # separately. Combining them first would produce one alignment unit.
        q, k = block(True), block()
        q[0], k[0] = 0x22, 0xa2
        q[16] = q[24] = k[16] = k[24] = 2
        k[1025] = 91
        q, k = map(ref.half_planes, (q, k))
        self.assertEqual(ref.dot_halves(q, 0, k, 0), (0, 0))

    def test_subnormal_floor_and_signed_underflow(self):
        q, k = block(True), block()
        q[0], k[0], q[1024], k[1024] = 2, 10, 0, 104
        # -2^-150 rounds toward zero, then the empty high dot adds +0.
        self.assertEqual(ref.dot_halves(ref.half_planes(q), 0, ref.half_planes(k), 0),
                         (0x80000000, 0))
        k[0], k[1024] = 2, 105
        # The zero C contributes E=-126. The second product at -2^-164
        # disappears before it can reduce the minimum subnormal.
        q[16], k[16], q[1025], k[1025] = 1, 9, 0, 92
        q, k = map(ref.half_planes, (q, k))
        self.assertEqual(ref.dot_halves(q, 0, k, 0), (1, 1))

    def test_nonfinite_low_or_high_before_relu(self):
        for z in range(2):
            q, k = block(True), block()
            q[32*z], k[32*z] = 2, 10
            q[1024 + 2*z] = k[1024 + 2*z] = 254
            with self.assertRaises(ValueError):
                ref.score([ref.half_planes(q), block(True)], ref.half_planes(k), 0)
            q[32*z] = k[32*z] = 0
            q[1024 + 2*z] = 255
            with self.assertRaises(ValueError):
                ref.dot_halves(ref.half_planes(q), 0, ref.half_planes(k), 0)

    def test_ordered_score_and_live_faults(self):
        q, k = block(True), block()
        # Head 0 sees 1.5 on both keys. Head 1 sees zero and one.
        q[0], q[64] = 3, 2 << 4
        k[0], k[64] = 2, 2 | (2 << 4)
        struct.pack_into("<ff", q, 1088, 1 + 2**-23, -(2**-100))
        k[1024 + 2 * 4] = 255  # Invalid scale on a zero, masked until key 2.
        k = ref.half_planes(k)
        for heads in (32, 64):
            queries = [ref.half_planes(q)] + [bytes(block(True))] * (heads // 16 - 1)
            good, lower = [ref.score(queries, k, t) for t in (0, 1)]
            self.assertEqual((ref.bits(good), ref.bits(lower)), (0x3fc00002, 0x3fc00001))
            self.assertEqual(ref.select([good] * 512 + [lower], 512, 4), list(range(512)))
            with self.assertRaises(ValueError):
                ref.score(queries, k, 2)
            last = block(True)
            struct.pack_into("<f", last, 1088 + 15 * 4, float("inf"))
            queries[-1] = last
            with self.assertRaises(ValueError):
                ref.score(queries, k, 0)

    def test_lane_order_and_last_head(self):
        # Each dot is +1. A flat sum would lose the separate lane-1 term.
        k = block()
        k[0] = 2
        for heads in (32, 64):
            weights = {0: 2**24, 2: 1, 8: 1, 16: -(2**24), heads - 1: 2}
            queries = []
            for base in range(0, heads, 16):
                q = block(True)
                for i in range(16):
                    q[64 * i] = 2
                    struct.pack_into("<f", q, 1088 + i * 4, weights.get(base + i, 0))
                queries.append(ref.half_planes(q))
            self.assertEqual(ref.score(queries, ref.half_planes(k), 0), 3.0)
        self.assertEqual(ref.rank(-0.0), ref.rank(0.0))

    def test_selection_against_total_sort(self):
        rng = random.Random(713)
        for k in (512, 2048):
            for n in (0, 1, 15, 16, 17, 31, 32, 33, k - 1, k, k + 1,
                      2047, 2048, 2049, 4095, 4096, 4097, 8193):
                values = [rng.choice((-3, -0.0, 0.0, 2**-149, 1, 2, 5)) for _ in range(n)]
                expected = sorted(range(n), key=lambda i: (values[i], i), reverse=True)[:k]
                for width in (4, 8):
                    self.assertEqual(ref.select(values, k, width),
                                     sorted(expected) + [-1] * max(0, k - n))
            self.assertEqual(ref.select([0] * 4096, k, 4), list(range(4096 - k, 4096)))
            self.assertEqual(ref.select([1] * k + [0] * (4096 - k), k, 4), list(range(k)))
        self.assertEqual(ref.select((0 for _ in range(524288)), 2048, 4),
                         list(range(522240, 524288)))
        with self.assertRaises(ValueError):
            ref.select([float("nan")], 512, 4)

    def test_storage_and_service(self):
        self.assertEqual(5 * 8192 + 24448 + 128, 65536)
        self.assertEqual((72 + 17 * 2) * 64, 6784)
        self.assertEqual((4096).bit_length(), 13)
        for h, p, f in ((32, 4, 392), (32, 2, 648), (64, 4, 648), (64, 2, 1160)):
            last_fire = 11 + 32 * (h // p) - 1
            self.assertEqual(last_fire + 5 + 1 + 119 + 1, f)
        for lines in (32, 53, 64):
            src = 64 + lines
            hist = 8 * (src * (4 + 32 + 2) + 16 + 4)
            pack = src * 32 + (src + 64 + 128) * 4 + src * 4 + 64 * 2 + 32
            total = hist + pack + 4 * lines
            self.assertEqual(total, 23104 + 348 * lines)
            self.assertEqual(total < lines * 2 * 392, lines >= 53)
        self.assertEqual(total, 45376)
        transactions = 8 * src + src + 64 + 128 + lines
        self.assertEqual(transactions, 1408)
        self.assertLess(total + 3 * transactions, 128 * 392)
        self.assertGreater(total + 4 * transactions, 128 * 392)


if __name__ == "__main__":
    unittest.main()
