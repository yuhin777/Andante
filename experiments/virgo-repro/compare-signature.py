"""Compare an FESVR hex signature to the corresponding artifact reference."""

import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("kind", choices=("gemm", "flash-pv"))
parser.add_argument("signature", type=Path)
parser.add_argument("reference", type=Path)
args = parser.parse_args()
width, count = (2, 128**2) if args.kind == "gemm" else (4, 64**2)
lines = args.signature.read_text().splitlines()
if len(lines) != count or any(len(line) != 2 * width for line in lines):
    parser.error(f"expected {count} hex words of {2 * width} characters")
bits = np.dtype(f"<u{width}")
floats = np.dtype(f"<f{width}")
actual = np.array([int(line, 16) for line in lines], dtype=bits)
reference = np.fromfile(args.reference, dtype=bits)
if reference.size != count:
    parser.error("unexpected reference size")
a = actual.view(floats).astype(np.float64)
b = reference.view(floats).astype(np.float64)
if not np.isfinite(a).all() or not np.isfinite(b).all():
    parser.error("nonfinite output or reference")
error = np.abs(a - b)
index = int(error.argmax())
print(f"{int((actual == reference).sum())}/{count} bitwise equal")
print(f"max absolute error {error[index]:.9g} at {index}: RTL {a[index]:.9g}, reference {b[index]:.9g}")
print(f"RMSE {np.sqrt(np.mean(error**2)):.9g}")

if args.kind == "gemm":
    # The published generator uses positive binary16 inputs in [0, 1].
    # Scaling by 2^24 makes every operand an exact integer; the largest
    # possible 128-term dot is 128 * 2^48, which fits in int64.
    operands = []
    for letter in ("a", "b"):
        x = np.fromfile(args.reference.with_name(f"input.{letter}.bin"), dtype="<f2")
        if x.size != 128**2 or not np.all((0 <= x) & (x <= 1)):
            parser.error("expected the artifact's 128 x 128 inputs in [0, 1]")
        operands.append((x.reshape(128, 128).astype(np.float64) * 2**24).astype(np.int64))
    dots = (operands[0] @ operands[1]).ravel()
    # Compare each exact dot to the midpoints around the measured binary16.
    if not np.all((a > 0) & (a < 128)):
        parser.error("unexpected GEMM output range")
    def scaled(words):
        return (words.view("<f2").astype(np.float64) * 2**48).astype(np.int64)
    even = (actual & 1) == 0
    lower = scaled(actual - 1) + scaled(actual)
    upper = scaled(actual) + scaled(actual + 1)
    correct = ((2*dots > lower) | ((2*dots == lower) & even)) & (
        (2*dots < upper) | ((2*dots == upper) & even))
    print(f"{int(correct.sum())}/{count} correctly rounded exact dot products")
    if not correct.all():
        raise SystemExit(1)
else:
    # Absolute-error screen used for the first PV tile in this reproduction.
    mismatches = np.flatnonzero(error > 1e-5)
    if mismatches.size:
        first = int(mismatches[0])
        row, col = divmod(first, 64)
        print(f"{mismatches.size} exceed 1e-5; first at [{row},{col}]: RTL {a[first]:.9g}, reference {b[first]:.9g}")
        raise SystemExit(1)
