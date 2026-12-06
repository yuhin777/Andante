#!/usr/bin/env python3
"""Check the A-WS score path on exact dyadic fixtures, without emulating MMA timing or rounding."""

import random
import struct

from aws_storage import FIRST, select

MAG = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
TOPK = 512


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def unpack(vector):
    """Baseline layout from shared-baseline/reference.py, low nibble first."""
    data, scales = vector
    result = []
    for i in range(128):
        code = (data[i // 2] >> (4 * (i % 2))) & 15
        value = MAG[code & 7] * (-1 if code >= 8 else 1)
        result.append(value * 2.0 ** (scales[i // 32] - 127))
    return result


def reference(query, key, weights):
    """Full K128 dot followed by the baseline lane-major ordered_head_scores."""
    dots = [sum(x * y for x, y in zip(head, key)) for head in query]
    lanes = []
    for lane in range(4):
        acc = 0.0
        for h in range(2 * lane, 64, 8):
            odd = f32(max(0.0, dots[h + 1]) * weights[h + 1])
            pair = f32(max(0.0, dots[h]) * weights[h] + odd)
            acc = f32(acc + pair)
        lanes.append(acc)
    a, b, c, d = lanes
    return dots, f32(f32(a + b) + f32(c + d))


def halves(vector):
    """Route two 16-byte value blocks and their two scale bytes per K64."""
    data, scales = vector
    out = [[], []]
    for block, scale in enumerate(scales):
        for byte in data[16 * block:16 * (block + 1)]:
            for code in (byte & 15, byte >> 4):
                sign = -1 if code & 8 else 1
                out[block // 2].append(sign * MAG[code % 8] * 2.0 ** (scale - 127))
    assert out[0] + out[1] == unpack(vector)
    return out


def tile(query, keys, weights):
    """Map per-partition K64 phases, then consume one pair of Keys per beat."""
    assert len(keys) == 16
    dots = [[0.0] * 64 for _ in keys]
    for p in range(4):
        for phase in range(4):
            half, side = divmod(phase, 2)
            group = p + 4 * side
            for k, key in enumerate(keys):
                for h in range(8 * group, 8 * group + 8):
                    dot = sum(x * y for x, y in zip(query[h][half], key[half]))
                    dots[k][h] = f32(dots[k][h] + dot)

    partial = [[0.0] * 4 for _ in keys]
    for group in range(8):
        for pair in range(8):
            for k in (2 * pair, 2 * pair + 1):
                start = 8 * group
                products = [max(0.0, dots[k][h]) * weights[h] for h in range(start, start + 8)]
                for lane in range(4):
                    even, odd = products[2 * lane:2 * lane + 2]
                    term = f32(even + f32(odd))
                    partial[k][lane] = f32(partial[k][lane] + term)
    return dots, [f32(f32(a + b) + f32(c + d)) for a, b, c, d in partial]


def check(query, keys, weights, absolute_q):
    visible = min(len(keys), max(0, (absolute_q + 1) // 4))
    full, split = list(map(unpack, query)), list(map(halves, query))
    scores, expected = [], []
    for start in range(0, len(keys), 16):
        batch = keys[start:start + 16]
        dots, values = tile(split, list(map(halves, batch)), weights)
        for k, key in enumerate(batch):
            ref_dots, score = reference(full, unpack(key), weights)
            assert dots[k] == ref_dots and values[k] == score
            if start + k < visible:
                scores.append(values[k])
            expected.append(score)
    order = sorted(range(visible), key=lambda i: (expected[i], i), reverse=True)
    winners = sorted(order[:TOPK])
    for first in FIRST:
        count, ids = select(scores, TOPK, first)
        assert count == len(winners) and ids == winners + [-1] * (TOPK - count)
    return scores, ids


def main():
    rng = random.Random(5090)

    def packed():
        # Disjoint scale ranges across halves. Each product is a multiple of
        # 1/16 with magnitude <= 576, so even the full dot is exact in FP32.
        scales = rng.sample([126, 127], 2) + rng.sample([128, 129], 2)
        return rng.randbytes(64), scales

    query = [packed() for _ in range(64)]
    keys = [packed() for _ in range(32)]
    weights = [f32(rng.uniform(-4, 4)) for _ in query]
    scores, ids = check(query, keys, weights, 70)
    assert len(scores) == 17 and ids[:18] == list(range(17)) + [-1]

    # One nonzero dot per head for Key 0. The prescribed shuffle loses
    # the unit addend, tying all 513 visible Keys at the cutoff.
    unit = (b"\x02" + bytes(63), [127, 126, 128, 129])
    zero = (bytes(64), unit[1])
    a, b, c, d = 2.0**24, 1.0, -(2.0**24), 0.0
    weights = [a, 0, b, 0, c, 0, d, 0] + [0] * 56
    scores, ids = check([unit] * 64, [unit] + [zero] * 527, weights, 2051)
    assert scores == [0.0] * 513 and ids == list(range(1, 513))
    scores[0] = f32(f32(a + c) + f32(b + d))
    assert select(scores, TOPK, FIRST[0])[1] == [0] + list(range(2, 513))
    print("A-WS K64 mapping, ordered FP32 scores and causal Top-512 checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    main()
