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
