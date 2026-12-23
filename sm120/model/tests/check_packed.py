"""Read-only numeric checks against the archived prepared D128 operands.

From the checkout root, with NumPy available, run
python -B -m sm120.model.tests.check_packed /path/to/Andante/experiments [--heap]

A.X-K2 and Lite use the eight log-prompt queries. Kimi and CSA use rows
512:520 of the code-prompt capture, matching the separate locked rank files.
The optional suffix replay renumbers keys locally and recomputes winners.
"""

import argparse
from pathlib import Path
import struct

import numpy as np

from sm120.model.frontend.mxfp4 import score


def _check(q, weights, key, expected, location):
    for banked in (False, True):
        value = score(q, weights, key, banked=banked)
        bits, = struct.unpack("<I", struct.pack("<f", value or 0.0))
        rank = bits ^ (0xffffffff if bits >> 31 else 0x80000000)
        if rank != expected:
            raise AssertionError(f"{location} {banked=} got {rank:#010x}, expected {expected:#010x}")


def _suffix(name, q, weights, keys, ranks, k):
    from sm120.model.frontend.heap import Config
    from sm120.model.heap import replay_packed
    from sm120.model.prefill import Board

    # Exercise replacements and final ordering. No timing claims use this board.
    board = Board(128, 1000, 118, 1071, 136, 325, 852, 1024, 1024)
    config = Config(len(q), k)
    n = k + 16
    packed = [x.tobytes() for x in keys[-n:]]
    tail = ranks[-n:]
    for i, key in enumerate(packed):
        _check(q, weights, key, int(tail[i]), (name, "suffix", i))
    # Stable ascending order puts larger tied IDs in the last K positions.
    expected = tuple(sorted(np.argsort(tail, kind="stable")[-k:].tolist()))
    for banked in (False, True):
        result = replay_packed(config, [n], board, [q], [weights], packed, banked=banked)
        if result.ids != (expected,):
            raise AssertionError(f"{name} {banked=} mismatched suffix winners")
    print(f"{name} row 0 suffix passed both paths for {n} ranks and {k} ordered IDs")


def check(archive: Path, *, heap: bool = False) -> dict[str, int]:
    """Verify each unique sampled key once per row on both arithmetic paths."""
    scores = archive / "level2-sm120/e05-operator/results/20261223-exact-index"
    inputs = archive / "level1-rtx5090/e2-selection/results/20261216-p0-real"
    counts = {}
    for name in ("ax-log", "lite-log", "kimi", "csa"):
        if name in ("kimi", "csa"):
            source = inputs / f"{name}-a/artifacts/out/{name}-code/replay.npz"
            base = scores / "lockbox" / f"locked-{name}"
            rows = slice(512, 520)
        else:
            base = scores / "contiguous" / name
            source = base.with_suffix(".npz")
            rows = slice(None)
        with np.load(source, allow_pickle=False) as data:
            queries, weights = data["q"][rows], data["weights"][rows]
            keys, bounds = data["k"], data["visible"][rows]
        k = 512 if name == "csa" else 2048
        ids = np.fromfile(base.with_suffix(".ids"), "<i4").reshape(8, k)
        ranks = np.fromfile(base.with_suffix(".ranks"), "<u4").reshape(8, len(keys))
        np.testing.assert_array_equal(bounds, np.fromfile(base.with_suffix(".valid"), "<u4"))
        counts[name] = 0
        for row, bound in enumerate(bounds):
            n = int(bound)
            chosen = {0, 15, 16, 31, 32, 63, 64, n // 2, n - 2, n - 1,
                      int(ids[row, 0]), int(ids[row, -1])}
            rng = np.random.default_rng(20261223 + row)
            chosen.update(rng.integers(0, n, 12).tolist())
            if not 0 <= min(chosen) <= max(chosen) < n <= len(keys):
                raise ValueError(f"Invalid sample for {name} row {row}")
            q = [head.tobytes() for head in queries[row]]
            w = weights[row].tolist()
            for i in sorted(chosen):
                _check(q, w, keys[i].tobytes(), int(ranks[row, i]), (name, row, i))
            counts[name] += len(chosen)
            if heap and row == 0 and name in ("lite-log", "csa"):
                _suffix(name, q, w, keys[:n], ranks[row, :n], k)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Main checkout's experiments directory")
    parser.add_argument("--heap", action="store_true", help="Also replay two packed suffixes")
    args = parser.parse_args()
    checked = check(args.archive, heap=args.heap)
    print(f"Both paths passed {sum(checked.values())} sampled ranks {checked}")
