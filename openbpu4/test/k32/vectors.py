"""Emit two-position inputs and exact expected bits in little-endian K order."""
import argparse
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dot"))
from reference import Vector


def dot(a, b, c=0):
    return Vector(2, 3, 3, a, b, c).value()


def cases():
    # Cancellation across the K16 boundary retains 2^-9 only at K32.
    a = 0x187e | (0xfe << 128)
    b = 0x107e | (0x7e << 128)
    assert dot(a, b) == 0x3b000000
    assert dot(a >> 128, b >> 128, dot(a & 0xffff, b & 0xffff)) == 0
    yield a, 0x38, b, 0, 0
    for c in (0, 0x80000000, 1, 0x807fffff, 0x800000, 0x7f7fffff, 0xff7fffff,
              0x7f800000, 0xff800000, 0x7f800001, 0xffc00000, 0xbf800000,
              0x33000000, 0x32800000, 0x33800000, 0xb3800000):
        for x, y in ((0, 0x7e), (0x38, 0x38), (0x7f, 0), (1, 1), (0x38b8, 0x3838)):
            yield x, x ^ 0x80, y, c, c
    for y in range(256):
        for x in range(0, 256, 2):
            yield x, x+1, y, 0, 0
    rng = Random(0x4b3332)
    for i in range(4096):
        a, a1, b = (rng.getrandbits(256) for _ in range(3))
        if i % 2 == 0:
            c, c1 = rng.getrandbits(32), rng.getrandbits(32)
        yield a, a1, b, c, c1
        c, c1 = dot(a, b, c), dot(a1, b, c1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    count = 0
    out = args.output.open("w") if args.output else None
    for x, y, b, u, v in cases():
        p, q = dot(x, b, u), dot(y, b, v)
        if out:
            print(f"{y:064x}{x:064x} {b:064x} {v:08x}{u:08x} {q:08x}{p:08x}", file=out)
        count += 1
    if out:
        out.close()
    print(f"Generated {count} paired K32 transactions")


if __name__ == "__main__":
    main()
