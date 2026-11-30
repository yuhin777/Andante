"""Emit two K slices and their FP32 D tiles using the repository dot oracle."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dot"))
from reference import Vector


def pack(elements):
    return sum(value << (16 * index) for index, value in enumerate(elements))


def write_hex(name, words):
    with open(name, "w") as file:
        for word in words:
            print(f"{word:08x}", file=file)


def main():
    rng = random.Random(0xBF16)
    prior = [0] * 256
    for step in range(2):
        # Distinct signed BF16 values on both axes expose indexing and packing errors.
        def operand():
            return (rng.randrange(2) << 15 | rng.randrange(122, 133) << 7
                    | rng.randrange(128))

        a = [operand() for _ in range(256)]
        b = [operand() for _ in range(256)]
        if step:
            a[0:4] = [0x7fc1, 0x7f80, 0x0001, 0x8000]
            b[5] = 0xff80
        expected = [
            Vector(0, 1, 1, pack(a[m*16:m*16+16]), pack(b[n::16]), c=prior[m*16+n]).value()
            for m in range(16) for n in range(16)
        ]
        for label, tile in (("a", a), ("b", b)):
            write_hex(f"{label}{step}.hex",
                      (pack(tile[i:i+2]) for i in range(0, 256, 2)))
        write_hex(f"d{step}.hex", expected)
        prior = expected


if __name__ == "__main__":
    main()
