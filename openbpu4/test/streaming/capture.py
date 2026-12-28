"""Emit a two-row packed suffix for Vtb_stream. Requires NumPy."""

import argparse
from random import Random

import numpy as np

from .model import Config, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", help="NPZ with q, weights, k and visible")
    parser.add_argument("ranks", help="Little-endian uint32 ranks for eight reference rows")
    parser.add_argument("k", type=int, choices=(512, 2048))
    parser.add_argument("--first-row", type=int, default=0, help="NPZ row matching reference row zero")
    args = parser.parse_args()

    if args.first_row < 0:
        parser.error("Expected a nonnegative first row")
    pair = slice(args.first_row, args.first_row + 2)
    with np.load(args.packed, allow_pickle=False) as source:
        q = source["q"][pair]
        weights = source["weights"][pair]
        keys = source["k"]
        visible = source["visible"][pair]
    n = args.k + 16
    if (weights.ndim != 2 or weights.shape[0] != 2 or q.shape != (*weights.shape, 68) or
            q.dtype != np.uint8 or keys.dtype != np.uint8 or
            keys.shape[1:] != (68,) or visible.shape != (2,) or
            not n <= min(visible) <= max(visible) <= len(keys)):
        parser.error("Expected two packed D128 rows with at least K+16 shared keys")
    ranks = np.fromfile(args.ranks, "<u4").reshape(8, len(keys))
    # Use a common suffix of the shared visible prefix. IDs are local to
    # this slice. The order of equal-score IDs is preserved.
    stop = int(min(visible))
    suffix = slice(stop - n, stop)
    schedule(Config(q.shape[1], args.k), (n, n),
             [[x.tobytes() for x in row] for row in q], weights.tolist(),
             [x.tobytes() for x in keys[suffix]], Random(42), reference=ranks[:2, suffix])
    print("done")


if __name__ == "__main__":
    main()
