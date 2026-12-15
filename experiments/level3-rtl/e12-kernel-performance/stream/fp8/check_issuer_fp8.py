"""Check all linked issuer commands, counts and phase parities before simulation."""
import json
import sys
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "openbpu4/test/kernel"))
from check_issuer import commands, mma
from kernel_contract import BASE, MAIN, scan


def expected(tiles, glm):
    for tile in range(tiles):
        yield (1, 4, 8, tile % 2)
        for t in range(0, 64, 16):
            first = 0x2400 + 640*t
            for d in range(0, 512, 16):
                yield mma(1, d*16, first + d, 128 + (d//128)*64 + t,
                          accum=d % 128 != 0, footer=0xc900 // 128)
            if not glm:
                for d in range(0, 64, 16):
                    yield mma(2, 8192 + d*16, first + 512 + 2*d, 384 + t, accum=d != 0)
        yield (0, 1, 9, 0)
        for g in range(8):
            yield (1, 4, 11, g % 2)
            for k in (0, 32):
                for col in (0, 32):
                    yield mma(5, 3*512 + 128 + k//4, 0x2400 + 640*k + g*64 + col,
                              2*512 + col, accum=k != 0)
            yield (0, 1, 3, 0)


def audit(root, glm, heads):
    records = {}
    checked = set()
    main = (root / "nativeA/main.bin").read_bytes()
    for file in sorted(root.glob("*/code.bin")):
        image = file.parent
        name = image.name
        label = name[:-1]
        code = file.read_bytes()
        records[name] = scan(label, code, dict(mixed=3, native=3, scan=1, attend=2)[label])[0]
        if label == "scan":
            continue
        if not main or code[MAIN:] != main.ljust(32768-MAIN, b"\0"):
            raise ValueError(f"mismatched linked Main in {name}")
        symbols = {s[2]: int(s[0], 16) for line in (image / "kernel.nm").read_text().splitlines()
                   if len(s := line.split()) == 3 and s[1] == "T"}
        tiles = (34 if glm else 32) * (heads // 8) * (1 if label == "native" else 2)
        start = symbols["v2_issuer_entry"] - BASE
        key = (start, code[start:start+8], tiles)
        if key in checked:
            continue
        for i, (actual, want) in enumerate(zip_longest(commands(image,tiles), expected(tiles,glm))):
            if actual is None or actual[1] != want:
                raise ValueError(f"{name} command {i}, got {actual}, expected {want}")
        checked.add(key)
        print(f"PASS {name} issuer for {tiles} tiles")
    (root/"audit.json").write_text(json.dumps(records, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2] == "glm", int(sys.argv[3]))
