"""Directed boundaries and independent finite references for prepared scoring."""

import random
import struct
import unittest

from sm120.model.frontend import mxfp4 as mx


def packed(codes, powers=(0, 0, 0, 0)):
    record = bytearray(64)
    for dimension, code in codes.items():
        record[dimension // 2] |= code << (4 * (dimension % 2))
    return bytes(record) + bytes(p + 127 for p in powers)


ZERO = packed({})
ONE = packed({0: 2})


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


class TestMXFP4(unittest.TestCase):
    def check_score(self, queries, weights, key, expected):
        for banked in (False, True):
            with self.subTest(banked=banked):
                actual = mx.score(queries, weights, key, banked=banked)
                self.assertEqual(bits(actual), bits(expected))

    def test_all_products_and_dimension_order(self):
        for a in range(16):
            for b in range(16):
                self.assertEqual(mx._cim(a, b), mx._BANKED[a][b])
        # Treat a literal byte as +1, -6. The odd dimension must hit -1.
        key = bytes([0xf2]) + ZERO[1:]
        self.check_score([packed({1: 10})] * 8, [1] * 8, key, 48)

    def test_dependent_truncation(self):
        q = packed({d: 2 for d in (0, 32, 64, 96)})
        key = packed({0: 2, 32: 3, 64: 10}, (0, -24, 0, 0))
        # 1 + 1.5 * 2**-24 rounds up under RN, but down at a K64 cut.
        for path in (mx._GATED, mx._BANKED):
            low = mx._k64(q, key, 0, 0, path)
            self.assertEqual(bits(low * 2**-149), 0x3f800000)
            self.assertEqual(mx._k64(q, key, 64, low, path), 0)
        self.check_score([q] * 8, [1] * 8, key, 0.0)

    def test_activity_and_partial_truncation(self):
        q = packed({0: 2, 1: 2, 32: 1, 48: 1})
        # In block 1 the two partials contribute half a fixed-point unit
        # each. They must truncate separately when block 0 is active.
        cancelled = packed({0: 2, 1: 10, 32: 1, 48: 1}, (0, -34, 0, 0))
        disjoint = packed({2: 2, 32: 1, 48: 1}, (0, -34, 0, 0))
        w = [1] + [0] * 7
        self.check_score([q] * 8, w, cancelled, 0)
        self.check_score([q] * 8, w, disjoint, 2**-35)
        # A large shift on a negative term must truncate to zero.
        negative = packed({0: 2, 32: 9}, (0, -127, 0, 0))
        self.check_score([q] * 8, w, negative, 1)

    def test_odd_mul_then_even_fma(self):
        x = 1 + 2**-12
        query = packed({0: 2, 32: 2}, (0, -12, 0, 0))
        key = packed({0: 2, 32: 2})
        # x*x lies exactly halfway between two FP32 values. The odd term
        # tips the tie up even though adding it in binary64 would lose it.
        self.check_score([query, ONE] + [ZERO] * 6, [x, 2**-80] + [0] * 6,
                         key, 1 + 2**-11 + 2**-23)
        # On the odd side x*x must round before adding the even product.
        self.check_score([ONE, query] + [ZERO] * 6, [-(1 + 2**-11), x] + [0] * 6,
                         key, 0)

    def test_lanes_and_final_tree(self):
        big = 2**25
        weights = [0] * 16
        weights[0], weights[2], weights[8] = big, 1, -big
        self.check_score([ONE] * 16, weights, ONE, 1)
        weights = [big, 0, 1, 0, -big, 0, 1, 0]
        self.check_score([ONE] * 8, weights, ONE, 0)
        weights = [0] * 32
        weights[0], weights[8], weights[16] = big, 1, -big
        self.check_score([ONE] * 32, weights, ONE, 0)

    def test_relu_signed_zero_and_extremes(self):
        neg = packed({0: 10})
        self.check_score([neg, ONE] * 4, [-2, -1] * 4, ONE, -4)
        self.check_score([packed({0: 8})] * 8, [-0.0] * 8, ONE, 0.0)
        tiny = packed({0: 2}, (-127, 0, 0, 0))
        key = packed({0: 2}, (-22, 0, 0, 0))
        self.check_score([tiny] * 8, [1] + [0] * 7, key, 2**-149)
        self.check_score([tiny] * 8, [0.5] + [0] * 7, key, 0.0)
        self.check_score([tiny] * 8, [-1.5] + [0] * 7, key, -(2**-148))
        extreme = bytes([0x77] * 64 + [254] * 4)
        largest = (2 - 2**-23) * 2**127
        self.check_score([extreme] * 8, [1] + [0] * 7, extreme, largest)
        with self.assertRaises(ValueError):
            mx.score([ONE] * 8, [largest] * 8, ONE)

    def test_random_exact_range_and_padding(self):
        rng = random.Random(120)
        levels = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
        signed = levels + tuple(-x for x in levels)

        def operand(powers):
            codes = [rng.randrange(16) for _ in range(128)]
            reference = [signed[c] * 2**powers[i // 32] for i, c in enumerate(codes)]
            return packed(dict(enumerate(codes)), powers), reference

        # Multiples of 1/8 with the total absolute weighted sum < 2**21.
        # Every product and sum here is exact even in binary32.
        for heads in (8, 16, 32, 64):
            for _ in range(6):
                key, k = operand((-1, 1, 0, -1))
                weights = [rng.randint(-3, 3) for _ in range(heads)]
                queries = []
                expected = 0
                for weight in weights:
                    q, values = operand((0, 0, 0, 0))
                    queries.append(q)
                    expected += weight * max(0, sum(a*b for a, b in zip(k, values)))
                self.check_score(queries, weights, key, expected)
                if heads < 32:
                    self.check_score(queries + [ZERO] * (32 - heads),
                                     weights + [0] * (32 - heads), key, expected)

    def test_invalid_operands(self):
        q, w = [ONE] * 8, [1] * 8
        reserved = ONE[:-1] + b"\xff"
        for args in ((q[:-1], w[:-1], ONE), (q, w[:-1], ONE), (q, w, ONE[:-1]),
                     (q, w, reserved), ([reserved] + q[1:], w, ONE)):
            with self.assertRaises(ValueError):
                mx.score(*args)
        for bad in (float("inf"), float("-inf"), float("nan"), 1e300, True):
            with self.assertRaises(ValueError):
                mx.score(q, [bad] + w[1:], ONE)


if __name__ == "__main__":
    unittest.main()
