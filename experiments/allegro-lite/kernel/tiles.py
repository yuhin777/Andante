"""Generate BF16 inputs or compare both FESVR snapshots with a scalar oracle."""

import argparse
from pathlib import Path
import re
import struct

DIM = 16
SIZE = DIM * DIM
CANARIES = (0xABCDDCBA, 0x1BADC0DE)


def generate(output):
    # Mixed signs, exponents and low mantissa bits. Every value is exactly
    # representable in BF16 and every partial sum is exact in binary32.
    state = 20261130
    payload = bytearray()
    for index in range(4 * SIZE):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        value = (((state >> 8) % 511) - 255) / 128
        bits, = struct.unpack("<I", struct.pack("<f", value))
        assert bits & 0xFFFF == 0
        word = bits >> 16
        tile, pos = divmod(index, SIZE)
        row, col = divmod(pos, DIM)
        # One outer product pairs large finite BF16 values (NaNs if decoded
        # as FP16) with tiny powers of two. The products stay near one.
        if tile == 0 and col == 0:
            word = ((row % 2) << 15) | (0x7C01 + row)
        elif tile == 1 and row == 0:
            word = ((col % 2) << 15) | 0x0300
        payload += struct.pack("<H", word)
    output.write_bytes(payload)


def compare(inputs, signature):
    halfwords = struct.unpack(f"<{4 * SIZE}H", inputs.read_bytes())
    expanded = [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in halfwords]
    lines = signature.read_text().splitlines()
    if len(lines) != 2 * (SIZE + 2) or any(not re.fullmatch(r"[\da-fA-F]{8}", s) for s in lines):
        raise ValueError(f"Expected {2 * (SIZE + 2)} eight-digit FP32 signature words")
    observed = [int(word, 16) for word in lines]
    for stage in range(2):
        start = stage * (SIZE + 2)
        guards = observed[start], observed[start + SIZE + 1]
        if guards != CANARIES:
            raise ValueError(f"K={DIM * (stage + 1)} guard mismatch: {guards!r}")
        for m in range(DIM):
            for n in range(DIM):
                value = sum(expanded[(2 * s) * SIZE + m * DIM + k] *
                            expanded[(2 * s + 1) * SIZE + k * DIM + n]
                            for s in range(stage + 1) for k in range(DIM))
                expected, = struct.unpack("<I", struct.pack("<f", value))
                actual = observed[start + 1 + m * DIM + n]
                if actual != expected:
                    raise ValueError(f"K={DIM * (stage + 1)} D[{m},{n}] = 0x{actual:08x}, "
                                     f"expected 0x{expected:08x}")
        print(f"K={DIM * (stage + 1)}: {SIZE}/{SIZE} FP32 words and both D guards match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operands", type=Path)
    parser.add_argument("--compare", metavar="SIGNATURE", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.operands, args.compare)
    else:
        generate(args.operands)


if __name__ == "__main__":
    main()
