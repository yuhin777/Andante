"""Generate ordered vector arithmetic checks without host floating-point operations."""

import argparse
import itertools
import random
from pathlib import Path


SIGN, INF, QNAN = 1 << 31, 0x7F800000, 0x7FC00000
ONE, A, B = 0x3F800000, 0x3F800001, 0x3F7FFFFE
NV, OF, UF, NX = 16, 4, 2, 1
MULMAX, PACK, UPDATE = 2, 3, 4


def absbits(x):
    return x & (SIGN - 1)


def snan(x):
    return absbits(x) > INF and not (x & 0x400000)


def units(x):
    """Finite binary32 value in exact units of 2**-149."""
    e = absbits(x) >> 23
    assert e < 255
    n = (x & 0x7FFFFF) + (int(e != 0) << 23)
    return (-n if x & SIGN else n) << max(0, e - 1)


def rne(n, count):
    if count <= 0:
        return n << -count, False
    a, b = divmod(n, 1 << count)
    mid = 1 << (count - 1)
    return a + int(b > mid or (b == mid and a % 2 == 1)), b != 0


def round_binary(n, exponent, precision, bias):
    """RNE magnitude n * 2**exponent with tininess after rounding."""
    if not n:
        return 0, 0
    e = n.bit_length() - 1 + exponent
    shift = e - precision + 1
    wide, _ = rne(n, shift - exponent)
    tiny = wide.bit_length() - 1 + shift < 1 - bias
    e = max(e, 1 - bias)
    m, inexact = rne(n, e - precision + 1 - exponent)
    if m == 1 << precision:
        e += 1
        m >>= 1
    if e > bias and bias == 127:
        return (bias * 2 + 1) << (precision - 1), OF | NX
    return ((e + bias - 1) << (precision - 1)) + m, (NX | (UF if tiny else 0)) if inexact else 0


def fp(a, b, c=None):
    """One rounded binary32 multiply or fused multiply-add."""
    operands = (a, b) if c is None else (a, b, c)
    invalid = any(snan(x) for x in operands) or {absbits(a), absbits(b)} == {INF, 0}
    if invalid or any(absbits(x) > INF for x in operands):
        return QNAN, NV if invalid else 0
    sign = (a ^ b) & SIGN
    if INF in (absbits(a), absbits(b)):
        if c == (INF | sign) ^ SIGN:
            return QNAN, NV
        return INF | sign, 0
    n = units(a) * units(b)
    if c is not None:
        if absbits(c) == INF:
            return c, 0
        n += units(c) << 149
        if not n:
            return sign & c if not absbits(c) else 0, 0
    bits, flags = round_binary(abs(n), -298, 24, 127)
    return bits | ((SIGN if n < 0 else 0) if n else sign), flags


def fmax(a, b):
    flags = NV if snan(a) or snan(b) else 0
    if absbits(a) > INF:
        return (QNAN if absbits(b) > INF else b), flags
    if absbits(b) > INF:
        return a, flags
    return max((a, b), key=lambda x: ~x if x & SIGN else x), flags


def narrow(x, bf16):
    if absbits(x) > INF:
        return (0x7FC0 if bf16 else 0x7F), NV if snan(x) else 0
    sign = (x >> 31) << (15 if bf16 else 7)
    if not bf16 and (absbits(x) == INF or abs(units(x)) > 448 << 149):
        return sign | 0x7E, OF | NX
    if absbits(x) == INF:
        return sign | 0x7F80, 0
    args = (8, 127) if bf16 else (4, 7)
    bits, flags = round_binary(abs(units(x)), -149, *args)
    return sign | bits, flags


def scale(code):
    if code == 255:
        return QNAN
    return round_binary(1, code - 127, 24, 127)[0]


def evaluate(op, mode, x, y, coeff, floor, sigma):
    maxima = [floor] * 8
    paired = op == UPDATE and not mode
    prior = [None] * 128
    for step in range(128 if paired else 64):
        j = (step // 32) * 16 + step % 16 if paired else step
        result, flags = [], []
        for r in range(8):
            i = 8 * j + r
            p = i % len(prior)
            if op == MULMAX:
                val, f = fp(x[i], scale(coeff[j]))
                maxima[r], extra = fmax(maxima[r], val)
                f |= extra
            elif op == PACK:
                rounded, f = (x[i], 0) if mode else fp(x[i], coeff[8 + r])
                val, extra = narrow(rounded, mode)
                f |= extra
            elif paired and step & 16:
                val, f = fp(y[i], sigma[r], prior[p])
            else:
                val, f = fp(x[i], coeff[r])
                prior[p] = val
            result.append(val)
            flags.append(f)
        yield result + flags + maxima


def directed():
    for x in [0, 1, 3, 0x00400000, 0x007F8000, 0x007FC000, 0x00800000, ONE, A, B,
              0x3C780000, 0x43E00000, 0x7F7FFFFF, INF, INF + 1, QNAN]:
        for sign in (0, SIGN):
            yield sign | x
    # Every finite E4M3 code and neighbors of each midpoint, both signs.
    def decode(k):
        return ((((0 if k < 8 else 8) + k % 8) << max(0, k // 8 - 1)))
    for k in range(126):
        bits = round_binary(decode(k) + decode(k + 1), -10, 24, 127)[0]
        for d in (-1, 0, 1):
            yield bits + d
            yield SIGN | (bits + d)


def generate(out):
    rng = random.Random(0xB452)
    sigma = [None] * 2
    case = 0
    special = list(directed())
    ones = [ONE] * 8

    def words(n):
        return [rng.getrandbits(32) for _ in range(n)]

    def emit(op, mode, slot, stall, coeff, x, y=None, floor=0):
        nonlocal case
        if op == PACK and not mode:
            assert sigma[slot] is None
            sigma[slot] = coeff[:8]
        if op == UPDATE and not mode:
            assert sigma[slot] is not None
        # Exercise both placements and the last legal SMEM subline.
        group = case % 4
        xref = group * 512 + 448
        yref = 0 if op == UPDATE and mode else (group ^ 1) * 512 + (480 if op == PACK else 448)
        zref = (group ^ 2) * 512 + 508 if op == MULMAX else 0
        smem = {MULMAX: 0xFE00, PACK: 0 if mode else 0xFF80 + 64 * (case % 2),
                UPDATE: 0xFF80 + 32 * (case % 4)}[op]
        idx = case % 7 if op == MULMAX else 0
        wid = 2 + slot if not mode else 6

        def line(data):
            print(*(format(v, 'x') for v in data), file=out)
        line([case, op, mode, slot, wid, xref, yref, zref, smem, idx, floor, stall])
        line(coeff)
        line(x)
        if y is not None:
            line(y)
        for step in evaluate(op, mode, x, y, coeff, floor, sigma[slot]):
            line(step)
        if op == UPDATE and not mode:
            sigma[slot] = None
        case += 1

    for chunk in range(4):
        emit(MULMAX, 0, 0, chunk % 3, list(range(64 * chunk, 64 * (chunk + 1))),
             list(itertools.islice(itertools.cycle(special), 512)), floor=[SIGN, INF + 1, QNAN, ONE][chunk])
    for floor in (SIGN, QNAN, INF + 1):
        emit(MULMAX, 0, 0, 2, [127] * 64, [0, SIGN, QNAN, INF + 1, ONE, INF, SIGN | INF, 1] * 64, floor=floor)

    # Sample every BF16 exponent at, below and above halfway.
    ties = [sign | e << 23 | mant << 16 | tail for e in range(256)
            for sign in (0, SIGN) for mant in (0, 1, 0x7F) for tail in (0x7FFF, 0x8000, 0x8001)]
    for j in range(0, len(ties), 512):
        emit(PACK, 1, 0, j // 512 % 3, [], ties[j:j+512])
    emit(PACK, 1, 0, 1, [], special[:512])
    emit(UPDATE, 1, 0, 0, ones, special[:512])
    for slot in range(2):
        emit(PACK, 0, slot, slot, [ONE, B] + ones[2:] + ones,
             (special + words(512))[512*slot:512*(slot+1)])
    for slot in range(2):
        x, y = words(512), words(512)
        x[:2], y[:2] = [A, SIGN | ONE], [SIGN | ONE, A]
        emit(UPDATE, 0, slot, slot, [B] + ones[1:], x, y)

    for i in range(24):
        emit(MULMAX, 0, 0, 2, [rng.randrange(256) for _ in range(64)], words(512), floor=rng.getrandbits(32))
        emit(PACK, 0, 0, 2, words(16), words(512))
        emit(PACK, 0, 1, 2, words(16), words(512))
        emit(UPDATE, 1, 0, 2, words(8), words(512))
        for slot in (i % 2, 1 - i % 2):
            emit(UPDATE, 0, slot, 2, words(8), words(512), words(512))
    assert sigma == [None, None]
    return case


def selftest():
    assert fp(A, B) == (ONE, NX)
    assert fp(SIGN | ONE, ONE, fp(A, B)[0]) == (0, 0)
    assert fp(A, B, SIGN | ONE) == (SIGN | (81 << 23), 0)
    assert fp(INF, 0, QNAN) == (QNAN, NV)
    assert fp(1, 0x3F000000) == (0, NX | UF)
    assert scale(0) == 0x00400000 and scale(255) == QNAN
    assert narrow(0x007FC000, True) == (0x80, NX)
    assert narrow(0x007FBFFF, True) == (0x80, NX | UF)
    assert narrow(0x3C780000, False) == (8, NX)
    assert narrow(0x3C77FFFF, False) == (8, NX | UF)
    assert narrow(0x43E00000, False) == (126, 0)
    assert narrow(0x43E00001, False) == (126, NX | OF)
    assert fmax(SIGN, 0) == (0, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    selftest()
    if args.output:
        with args.output.open("w") as target:
            n = generate(target)
        print(f"Generated {n} vector commands")
    else:
        print("PASS integer vector oracle witnesses")
