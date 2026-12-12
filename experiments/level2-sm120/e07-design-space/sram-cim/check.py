#!/usr/bin/env python3
"""Check SM120 selector geometry and service. Optionally audit a full replay log."""

import argparse
import math
import random
from pathlib import Path


# Independently specify H, k, grouping and excluded local window.
PROFILES = {
    "GLM": (32, 512, 4, 0), "DeepSeek": (64, 512, 4, 0),
    "ERNIE": (64, 2048, 1, 128), "Kimi": (32, 2048, 1, 0), "Mistral": (32, 2048, 1, 0),
}
RUN = 1280
ROWS = 8


def check_schedule(heads, k):
    d = 5 if heads == 32 else 3
    assert (ROWS * heads // 16 + d) * 1152 <= 40 * 1024
    ranks = (ROWS * 2048 + (ROWS + 1) * RUN) * 4
    ids = ROWS * 2048 * 19 // 8
    assert 40 * 1024 + ranks + ids + 104 * 160 // 8 == 193568
    # A stagger across all eight rows, including the wrap to the next run.
    slots = sorted(((turn * RUN + RUN - r * (RUN // ROWS)) // 16 - 1) * ROWS + r
                   for turn in range(2) for r in range(ROWS))
    gap = min(b - a for a, b in zip(slots, slots[1:]))
    assert gap == 79
    for b in range(1, RUN + 1):
        n = (k + b + 31) // 32
        assert n <= 104
        active = 8 * (2 * n + 26) + 5 * n + 28
        finish = active + (active - 1) // (heads - 1)
        assert finish - finish // heads == active
        assert finish - 1 - (finish - 1) // heads == active - 1
        assert finish + 1 <= gap * heads
    print(f"H={heads} k={k} full_merge={active} reuse={finish+1} gap={gap*heads} drain={9*active}")


def check_ownership(heads, k, bounds):
    """Stream a complete tile with staggered closes and one physical spare."""
    cursors = [0] * ROWS
    limits = [RUN - r * (RUN // ROWS) for r in range(ROWS)]
    runs = list(range(ROWS))
    spare, release = ROWS, 0
    pending = None
    for frame in range((max(bounds) - k + 15) // 16):
        for r, v in enumerate(bounds):
            edge = (frame * ROWS + r) * heads
            if pending is not None and edge >= release:
                assert spare is None
                spare, pending = pending, None
            more = v - k - frame * 16
            if more <= 0:
                continue
            assert runs[r] != pending and runs[r] != spare
            cursors[r] += min(16, more)
            assert cursors[r] <= limits[r]
            if more > 16 and cursors[r] == limits[r]:
                assert spare is not None and pending is None
                pending, runs[r], spare = runs[r], spare, None
                assert len(set(runs + [pending])) == ROWS + 1
                active = 21 * ((k + limits[r]) // 32) + 236
                release = edge + active + (active - 1) // (heads - 1) + 1
                cursors[r], limits[r] = 0, RUN
    assert all((n > 0) == (v > k) for n, v in zip(cursors, bounds))


def check_packer(k, b, keep):
    """Exercise the five-phase in-place calendar with a known survivor mask."""
    n = k // 32 + (b + 31) // 32
    memory = list(range(k + b)) + [None] * (32 * n - k - b)
    assert len(keep) == k and all(0 <= i < k + b for i in keep)
    pipeline = {}
    ring = []
    written = 0
    for edge in range(5 * n + 20):
        j, phase = divmod(edge, 5)
        if j < n and phase == 0:
            # Capture the response next step, after the last beat of j-1.
            pending = memory[32*j:32*j+32]
        if j < n and phase == 1:
            source = pending
        line, beat = divmod(edge - 2, 5)
        if 0 <= line < n and beat < 4:
            data = source[8*beat:8*beat+8]
            pipeline[edge + 8] = [x for x in data if x in keep]
        ring.extend(pipeline.pop(edge, []))
        assert len(ring) < 64
        if phase == 4 and len(ring) >= 32:
            assert written // 32 <= j and written < k
            memory[written:written+32] = ring[:32]
            del ring[:32]
            written += 32
            assert edge <= 5 * n + 9
    assert written == k and not pipeline and not ring
    assert memory[:k] == sorted(keep)


def geometry(k, v):
    """Final tile row, including its short first run and possible final partial line."""
    remaining = max(0, v - k)
    capacity = RUN // ROWS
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
        heads, k, pool, window = PROFILES[name]
        v = (n - window) // pool
        assert (heads, k, v) == tuple(int(record[s]) for s in ("H", "k", "V"))
        merges, lines, packs = geometry(k, v)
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
    for heads, k in sorted({value[:2] for value in PROFILES.values()}):
        check_schedule(heads, k)
        check_ownership(heads, k, [524288] * ROWS)
        check_ownership(heads, k, [0, k, k + 1, k + RUN, 5*k, 7*k, 9*k, 524287])
    rng = random.Random(512)
    for k in (512, 2048):
        for b in range(1, RUN + 1):
            check_packer(k, b, set(range(k)))
            check_packer(k, b, set(range(b, b + k)))
            check_packer(k, b, set(rng.sample(range(k + b), k)))
    if args.log:
        check_replay(args.log, args)


if __name__ == "__main__":
    main()
