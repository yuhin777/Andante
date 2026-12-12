#!/usr/bin/env python3
"""Check Q-stationary issue, ordered FP32 scores and pacer timing on the CPU.

Use exact dyadic fixtures and injected dots. Native SM120 K64 low and final
bits still need a device comparison. Python calls the system libm for fmaf.
"""

from collections import Counter
from ctypes import CDLL, c_float
from math import inf, isfinite, nan
from random import Random
from struct import pack, unpack, unpack_from


fma = CDLL(None).fmaf
fma.argtypes = [c_float] * 3
fma.restype = c_float
E2M1 = (0, .5, 1, 1.5, 2, 3, 4, 6)


def fp32(x):
    return c_float(x).value


def twice(code):
    e, m = (code >> 1) & 3, code & 1
    mag = (2 + m) << (e - 1) if e else m
    return -mag if code & 8 else mag


def operand(data, base, j):
    pos = base + 64 * j
    x = [twice(n) for byte in data[pos:pos + 64] for n in (byte & 15, byte >> 4)]
    return x, unpack_from("4B", data, base + 1024 + 4 * j)


def dot(q, k):
    (x, qs), (y, ks) = q, k
    total = 0.
    for b, (a, c) in enumerate(zip(qs, ks)):
        if 255 in (a, c):
            return nan
        part = sum(x[d] * y[d] for d in range(32 * b, 32 * b + 32))
        assert -4608 <= part <= 4608
        total += part * 2. ** (a + c - 256)
        assert fp32(total) == total  # Fixture scales 126..128 keep every partial exact.
    return total


def fixture(rng, blocks, query):
    """Keep an unpacked reference independent of the byte offsets and integer decode."""
    data, vectors, weights = bytearray(), [], []
    for _ in range(blocks):
        scales = bytearray()
        for _ in range(16):
            codes = rng.randbytes(64)
            scale = rng.choices((126, 127, 128), k=4)
            data.extend(codes)
            scales.extend(scale)
            values = [E2M1[n % 8] * (-1 if n >= 8 else 1)
                      for byte in codes for n in (byte % 16, byte // 16)]
            vectors.append([x * 2. ** (scale[d // 32] - 127) for d, x in enumerate(values)])
        data.extend(scales)
        if query:
            w = [fp32(rng.uniform(-1, 1) * 2. ** rng.randrange(-20, 21)) for _ in range(16)]
            data.extend(pack("<16f", *w))
            weights.extend(w)
    return data, vectors, weights


def pairs(dots, w, live=True):
    if not live:
        return None
    if not all(map(isfinite, dots)) or not all(map(isfinite, w)):
        raise ArithmeticError("Invalid dot or weight before ReLU")
    z = [max(0., x) for x in dots]
    return [fma(z[j], w[j], fp32(z[j + 1] * w[j + 1])) for j in range(0, 16, 2)]


def step(lanes, p):
    # A or a four-clock initialization delay, then B with forwarded A results.
    a = [fp32(x + y) for x, y in zip(lanes, p)] if lanes else [x or 0. for x in p[:4]]
    return [fp32(x + y) for x, y in zip(a, p[4:])]


def finish(lanes):
    a, b, c, d = lanes
    score = fp32(fp32(a + b) + fp32(c + d))
    if not isfinite(score):
        raise ArithmeticError("Invalid final score")
    return score or 0.


def reference(q, k, weights):
    """One key in the original eight-head traversal."""
    z = [max(0., sum(x * y for x, y in zip(head, k))) for head in q]
    lanes = [0.] * 4
    for h in range(0, len(q), 8):
        for l in range(4):
            j = h + 2 * l
            odd = fp32(z[j + 1] * weights[j + 1])
            lanes[l] = fp32(lanes[l] + fma(z[j], weights[j], odd))
    return fp32(fp32(lanes[0] + lanes[1]) + fp32(lanes[2] + lanes[3]))


def check_arithmetic():
    values = [v * s for s in (1, -1) for v in E2M1]
    for i, x in enumerate(values):
        assert twice(i) == 2 * x
        for j, y in enumerate(values):
            p = twice(i) * twice(j)
            assert p == 4 * x * y and abs(p) <= 144 < 2**8
            assert abs(32 * p) <= 4608 < 2**13
    for sign in (-1, 1):
        assert dot(([12] * 128, [127] * 4), ([12 * sign] * 128, [127] * 4)) == sign * 4608

    u = 2. ** -23
    z = [1 + u, 1., 1., 1 + u, -1., 1., 2. ** -149, 0.] * 2
    w = [1 + u, -1 - 2 * u, -1 - 2 * u, 1 + u, 10., -3., 1., 0.] * 2
    assert pairs(z, w) == [u * u, 0., -3., 2. ** -149] * 2
    # Rounding after each lane update and preserving the final tree both matter.
    big = 2. ** 24
    first = step(None, [big] + [0.] * 7)
    assert finish(step(first, [1., 0., 0., 0., -big, 0., 0., 0.])) == 0.
    assert finish([big, 1., -big, -1.]) == 0.
    assert pack("<f", finish([-0.] * 4)) == bytes(4)

    zero = ([0] * 128, [127] * 4)
    bad = ([0] * 128, [127, 255, 127, 127])
    for x, y in [(dot(bad, zero), 0.), (dot(zero, bad), 0.), (-inf, 0.),
                 (0., nan), (2. ** 127, 2.)]:
        assert pairs([x] * 16, [y] * 16, live=False) is None
        try:
            finish(step(None, pairs([x] * 16, [y] * 16)))
        except ArithmeticError:
            continue
        raise AssertionError((x, y))


def check_tile(rows, heads, mapped):
    rng = Random(120)
    pace, frame = heads // 16, rows * heads
    valid_rows = rows - int(mapped)
    bounds = [37, 0] + [17] * (valid_rows - 3) + [32]
    pool = (1, 0, 1) if mapped else (0, 1, 2)
    q, raw_q, w = fixture(rng, valid_rows * pace, True)
    k, raw_k, _ = fixture(rng, max(pool) + 1, False)
    a, b, issues, partials = Counter(), Counter(), Counter(), Counter()
    last_read, last_emit = [-1] * 16, -1
    got = {}
    for g, slot in enumerate((0, 1, 3)):  # One idle frame, then retry and drain.
        keys = [operand(k, 1088 * pool[g], i) for i in range(16)]
        for r in range(rows):
            start = slot * frame + r * heads
            n = start + heads
            lanes, ready = [None] * 16, [-1] * 16
            for block in range(pace):
                base = 1152 * (r * pace + block)
                if r < valid_rows and bounds[r]:
                    qs = [operand(q, base, j) for j in range(16)]
                    weights = unpack_from("<16f", q, base + 1088)
                for i in range(16):
                    # Suppress invalid payloads while reserving every issue slot.
                    t = start + 16 * block + i  # Common issue-to-pair delay omitted.
                    issues[t] += 1
                    if block:
                        assert ready[i] < t
                        a[t] += 4
                    else:
                        assert last_read[i] < t + 8
                    second_half = t + 4  # Forward A (or delayed P0) alongside delayed P1.
                    b[second_half] += 4
                    ready[i] = second_half + 4
                    live = r < valid_rows and 16 * g + i < bounds[r]
                    dots = [dot(x, keys[i]) for x in qs] if live else [nan] * 16
                    p = pairs(dots, weights if live else [inf] * 16, live)
                    if p is not None:
                        lanes[i] = step(lanes[i], p)

            assert last_emit < n + 15
            for i in range(16):
                first, second = n + 1 + i // 2, n + 11 + i // 4
                emit = n + 16 + i * pace
                assert ready[i] < first and first + 4 < second and second + 4 < emit
                assert emit - last_emit >= pace and (not i or emit - last_emit == pace)
                a[first] += 2
                a[second] += 1
                for edge in range(first + 4, second):
                    partials[edge] += 2
                last_read[i], last_emit = first, emit
                if lanes[i] is not None:
                    got[r, 16 * g + i] = finish(lanes[i])

    # Each issue uses 16 ReLUs, eight odd multiplies and eight even FMAs at fixed offsets.
    assert issues == Counter(t for t in range(4 * frame) if t // frame != 2)
    assert max(a.values()) == 4 and b == Counter({t + 4: 4 for t in issues})
    assert max(partials.values()) == 24
    assert set(got) == {(r, i) for r, v in enumerate(bounds) for i in range(v)}
    for (r, i), score in got.items():
        sl = slice(r * heads, (r + 1) * heads)
        key = raw_k[16 * pool[i // 16] + i % 16]
        expected = reference(raw_q[sl], key, w[sl])
        assert pack("<f", score) == pack("<f", expected), (rows, heads, r, i)
    if mapped:
        # Aliased physical keys tie. Larger logical ID wins.
        assert got[0, 0] == got[0, 32]
        assert max((got[0, i], i) for i in (0, 32))[1] == 32


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    check_arithmetic()
    for rows in (4, 8):
        for heads in (32, 64):
            for mapped in (False, True):
                check_tile(rows, heads, mapped)
            print(f"R={rows} H={heads} passed")
