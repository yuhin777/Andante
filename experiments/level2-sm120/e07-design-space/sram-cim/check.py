#!/usr/bin/env python3
"""Check SM120 selector geometry and service. Optionally audit a full replay log."""

import argparse
import math
from pathlib import Path


PROFILES = {
    "GLM": (32, 512, lambda n: n // 4),
    "ERNIE": (64, 2048, lambda n: max(0, n - 128)),
    "Kimi": (32, 2048, lambda n: n),
    "Mistral": (32, 2048, lambda n: n),
    "DeepSeek": (64, 512, lambda n: n // 4),  # Fully prepared prefix.
}
RUN = 768


def check_schedule(k, heads):
    rows = 8 if k == 512 else 4
    assert rows * k // 32 <= 256
    assert (rows * k + (rows + 1) * RUN) // 32 <= 384
    # One regular close per row in each period. Include the wrap to the next.
    slots = sorted(((turn * RUN + RUN - r * (RUN // rows)) // 16 - 1) * rows + r
                   for turn in range(2) for r in range(rows))
    assert min(b - a for a, b in zip(slots, slots[1:])) == 47
    for b in range(1, RUN + 1):
        n = (k + b + 31) // 32
        locations = [((j >> 1) & 3, 2 * (j >> 3) + (j & 1)) for j in range(n)]
        assert n <= 88 and len(set(locations)) == n
        assert all(row < 24 for bank, row in locations)
        assert all(locations[j][0] != locations[j - 4][0] for j in range(4, n))
        active = 8 * (n + 24) + 6 * n + 28
        finish = active + (active - 1) // (heads - 1)
        assert finish - finish // heads == active
        assert finish - 1 - (finish - 1) // heads == active - 1
        assert finish + 1 <= 47 * heads
    print(f"H={heads} k={k} full_merge={active} reuse={finish+1} drain={(rows+1)*active}")


def geometry(k, v):
    """Final tile row, including its short first run and possible final partial line."""
    remaining = max(0, v - k)
    capacity = RUN // (8 if k == 512 else 4)
    merges = lines = packs = 0
    while remaining:
        b = min(remaining, capacity)
        n = (k + b + 31) // 32
        merges += 1
        lines += n
        packs += (n + 3) // 4
        remaining -= b
        capacity = RUN
    return merges, lines, packs


def check_replay(path, args):
    # All energies in units of one 16 B plane read. The residual energy of
    # gates, histogram, clocks, bitmap, wires and leakage is excluded.
    events = path.read_text().splitlines()
    if not events or not events[-1].startswith("PASS "):
        raise ValueError("expected a completed RTL run")
    expected = {(name, n) for name in PROFILES for n in (131072, 262144, 524288)}
    print("profile n cam_pair_limit_vs_flat vs_planes vs_gated vs_ordinary")
    for event in events:
        if not event.startswith("replay "):
            continue
        record = dict(item.split("=") for item in event.split()[1:])
        name, n = record["profile"], int(record["n"])
        if (name, n) not in expected:
            raise ValueError(f"unexpected or duplicate case {name} {n}")
        expected.remove((name, n))
        heads, k, prefix = PROFILES[name]
        assert (heads, k, prefix(n)) == tuple(int(record[s]) for s in ("H", "k", "V"))
        merges, lines, packs = geometry(k, prefix(n))
        assert (merges, lines, packs) == tuple(int(record[s]) for s in ("merges", "N", "P"))
        reads, pairs = int(record["D"]), int(record["C"])
        # L0 = N, L1..7 are nonincreasing and each contains the cutoff.
        assert lines + 6 * merges <= pairs <= 7 * lines
        assert merges <= reads - pairs <= lines
        assert 6 * (reads - pairs) <= pairs - lines
        masks = 6 * packs * args.mask_pair
        budgets = (8 * lines * args.flat, 15 * lines + masks, 2 * reads - lines + masks)
        limits = [(total - reads) / pairs for total in budgets]
        print(name, n, *(f"{v:.4f}" for v in limits), f"{args.ram_pair:.4f}")
    if expected:
        raise ValueError(f"missing replay cases {sorted(expected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="cam.log or sram.log with score replay")
    parser.add_argument("--flat", type=float, default=8., help="128 B rank read in plane-read units")
    parser.add_argument("--mask-pair", type=float, default=2., help="packed mask read plus write")
    parser.add_argument("--ram-pair", type=float, default=2.5, help="ordinary 160-bit read plus write")
    args = parser.parse_args()
    costs = (args.flat, args.mask_pair, args.ram_pair)
    if not __debug__ or any(not math.isfinite(v) or v < 0 for v in costs):
        parser.error("enable assertions and supply finite nonnegative costs")
    for heads, k in sorted({profile[:2] for profile in PROFILES.values()}):
        check_schedule(k, heads)
    if args.log:
        check_replay(args.log, args)


if __name__ == "__main__":
    main()
