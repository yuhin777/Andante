"""Generate the smoke fixture or compare a complete post-execution DDR dump."""

import argparse
from pathlib import Path
import struct

REJECT = (1 << 32) - 1
MASK64 = (1 << 64) - 1
BOX = REJECT << 32
DDR_BYTES = 16 << 20
SEED = 0x1000000FF


def bits(value, fmt="f"):
    return int.from_bytes(struct.pack("<" + fmt, value), "little")


def panel(core):
    # Distinct rows and columns with exact BF16 inputs and exact FP32 sums.
    a = [[1 + (core + row + 3 * k) % 11 for k in range(16)] for row in range(8)]
    b = [[1 + (2 * col + 5 * k) % 13 for k in range(16)] for col in range(8)]
    return a, b


def fixture():
    image = bytearray(b"\xa5") * DDR_BYTES
    for core in range(4):
        a, b = panel(core)
        halfwords = [bits(x) >> 16 for vector in a + b for x in vector]
        struct.pack_into("<256H", image, core * 512, *halfwords)
        struct.pack_into("<Q", image, ((core + 1) << 16) + 0x5800, SEED)
    return image


def apply_results(image, core):
    base = (core + 1) << 16
    a, b = panel(core)
    struct.pack_into("<Q", image, base + 0x5800, SEED + sum(range(1, 9)))

    def lines(offset, lane, words):
        # None is an unwritten guard, including inactive lanes.
        for field, word in enumerate(words):
            if word is not None:
                struct.pack_into("<Q", image, base + offset + 64 * field + 8 * lane,
                                 word & MASK64)

    for i in range(8):
        for warp in range(8):
            tid_base = 8 * warp
            word = -2048 + tid_base
            src = [REJECT & (word + j) for j in range(8)]
            active = 0x5B & (1 << i)
            other = i ^ 1
            masked = src[other] if 0x5B & (1 << other) else src[i]
            lines(warp * 2048, i, [
                255, core, i, tid_base,
                src[i - 1 if i % 4 else i], src[i + 1 if i % 4 != 3 else i],
                src[7 - i], src[7 - i], word + i if active else None,
                masked if active else -1, REJECT, REJECT,
                -(101 // (i + 1)), None, i + 1, bits((i + 1) / 2, "d"),
                BOX | bits(2 * (i + 1) + 2), REJECT, REJECT,
                0 if warp == 0 else None, 0, 1,
            ])

        pair = (bits(a[i][0]) >> 16) | bits(a[i][1])
        staged = [a[i][1], a[i][0], *a[i][2:]]
        row = [bits(sum(x * y for x, y in zip(staged, col))) for col in b]
        lines(0x4000, i, [
            SEED + i * (i + 1) // 2, 0, 0, 0, 0, 0, 1, 0, pair, 0, 0, 0, 1, 0,
            *row,
        ])
        lines(0x4800, i, [*(BOX | x for x in row), *([MASK64] * 8), 0, 0, *row])
        lines(0x5000, i, [255, 0, REJECT, REJECT, REJECT, 0, 0, 1])

        # Each result is followed by its isolated fflags value.
        nx, uf, of, nv = 1, 2, 4, 16
        comparisons = [
            0, 0,   # FEQ with qNaN
            0, nv,  # FLT with qNaN
            0, nv,  # FLE with qNaN
            0, nv,  # FEQ with sNaN
        ]
        lines(0x6000, i, [
            BOX | bits(3), 0,
            BOX | 0x7F800000, of | nx,
            BOX, uf | nx,
            BOX | 0x00200000, 0,
            *comparisons,
        ])
        lines(0x6400, i, [
            bits(3, "d"), 0,
            0x7FF0000000000000, of | nx,
            0, uf | nx,
            0x0004000000000000, 0,
            *comparisons,
        ])


def compare(expected, actual):
    if len(actual) != DDR_BYTES:
        raise SystemExit(f"DDR dump has {len(actual)} bytes, expected {DDR_BYTES}")
    if actual == expected:
        return
    errors = []
    for offset in range(0, DDR_BYTES, 8):
        if actual[offset:offset + 8] == expected[offset:offset + 8]:
            continue
        want, = struct.unpack_from("<Q", expected, offset)
        got, = struct.unpack_from("<Q", actual, offset)
        core, local = divmod(offset, 65536)
        block, pos = divmod(local, 2048)
        field, lane = divmod(pos // 8, 8)
        area = {8: "tensor", 9: "window", 10: "second CTA", 11: "atomic", 12: "FP"}.get(
            block, f"warp {block}" if block < 8 else "guard")
        if block == 12:
            precision, field = divmod(field, 16)
            area = ("FP32", "FP64")[precision]
        location = f"core {core - 1} {area} field {field} lane {lane}" if 1 <= core <= 4 else "input/guard"
        errors.append(f"DDR+0x{offset:06x} ({location}) expected 0x{want:016x}, got 0x{got:016x}")
        if len(errors) == 12:
            break
    raise SystemExit("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("dump", nargs="?", type=Path)
    parser.add_argument("--cores", type=int, choices=(1, 2, 4))
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    path = args.directory / "ddr.bin"
    expected = fixture()
    if args.init:
        if args.dump is not None or args.cores is not None:
            parser.error("--init only takes the output directory")
        path.write_bytes(expected)
        return
    if args.dump is None or args.cores is None:
        parser.error("checking requires a dump and --cores")
    if path.read_bytes() != expected:
        raise SystemExit("ddr.bin does not match the smoke fixture")
    for core in range(args.cores):
        apply_results(expected, core)
    compare(expected, args.dump.read_bytes())
    print(f"PASS smoke DDR ({args.cores} cores, 2 CTAs per core)")


if __name__ == "__main__":
    main()
