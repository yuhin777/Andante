#!/usr/bin/env python3
"""Check the compact A-WS storage option, including reuse and refill deadlines."""

import argparse
import random
from math import ceil
from pathlib import Path

import aws_schedule as sched
import check_aws as oracle

K = 512
FIRST = (128, 256, 384, 512)
JOB = 5 * (2 * K // 4) + 4 * 32 + 128 + K // 4
EXPORT = 4 * K // 4
RTX5090_DIE_MM2 = 750
GB202_L2_MIB = 128  # Physical capacity in the two photographed L2 regions.


def compact(winners, ranks, base, k):
    """Model one rank slice. Reconstruct the contiguous IDs when reading it."""
    incoming = [(key, base + i) for i, key in enumerate(ranks)]
    if len(winners) + len(incoming) <= k:
        winners.extend(incoming)
        return
    prefix, drop = oracle.cutoff(winners, incoming, k)
    staged = []
    consumed = written = 0
    for beat in oracle.beats(winners, incoming):
        # Latch the whole read beat before overwriting any of its locations.
        consumed += len(beat)
        for key, index in beat:
            if key == prefix and drop:
                drop -= 1
            elif key >= prefix:
                staged.append((key, index))
        assert len(staged) <= 7
        if len(staged) >= 4:
            assert written + 4 <= min(consumed, k)
            winners[written:written + 4] = staged[:4]
            written += 4
            del staged[:4]
    assert not staged and not drop and written == len(winners) == k


def select(scores, k, first):
    winners = []
    for start in [0, *range(first, len(scores), k)]:
        block = scores[start:start + (first if start == 0 else k)]
        compact(winners, [oracle.rank(value) for value in block], start, k)
    ids = [index for _, index in winners]
    return len(ids), ids + [-1] * (k - len(ids))


def check_selection():
    rng = random.Random(5090)
    cases = 0
    for k, phases in ((K, FIRST), (2048, (2048,))):
        for first in phases:
            for n in (0, 1, first - 1, first, first + 1, k, first + k - 1,
                      first + k, first + k + 1, 5 * k + 3):
                for data in ([0.0, -0.0] * ((n + 1) // 2), list(range(n)),
                             list(range(n, 0, -1)), [rng.randrange(-7, 8) for _ in range(n)]):
                    scores = data[:n]
                    count, ids = select(scores, k, first)
                    expected = sorted(range(n), key=lambda i: (scores[i], i), reverse=True)
                    assert count == min(n, k)
                    assert ids == sorted(expected[:k]) + [-1] * (k - count)
                    cases += 1
    # Both ends of the 17-bit range are legal, and larger IDs must survive too.
    assert select([1] * 131073, K, 128)[1] == list(range(131073 - K, 131073))
    print("Compact selection comparisons", cases + 1)


def export_end(ready, last_ack, last_write):
    """Start after the older reader releases the sole physical ID bank."""
    return max(ready, max(last_ack, last_write) + 1) + EXPORT


def check_closures(width, mixed):
    ready = [[] for _ in range(width)]
    clock = sched.check_wave(width, mixed, ready)
    first = FIRST if width == 4 else (K,)
    # First available edge after a full beat. A short final beat can wait.
    events = sorted((ready[row][n // 8 - 1], row, n)
                    for row in range(width)
                    for n in range(first[row], sched.GROUPS * 8, K))
    gap = min(b[0] - a[0] for a, b in zip(events, events[1:]))
    assert gap >= JOB
    worst = 0
    starts = range(sched.HISTORY - sched.QUERIES, sched.HISTORY - width + 1)
    for start in starts:
        counts = [(start + r + 1) // 4 for r in range(width)]
        # One spare replaces a sealed slice. Final blocks never need a spare.
        free = 0
        for edge, row, n in events:
            if n < counts[row]:
                assert free <= edge
                free = edge + JOB
        last = max(ready[r][ceil(n / 8) - 1] for r, n in enumerate(counts))
        # Gate final export on retirement of the old consumer at the boundary.
        finish = export_end(max(last, free) + width * JOB, clock, clock) + 512
        worst = max(worst, finish - clock)
    assert worst <= sched.DRAIN
    print("Rows, mixed, starts, minimum close gap, drain bound", width, mixed,
          len(starts), gap, worst)


def array_area(array_bytes_per_sm, l2_fraction):
    """Estimate only the five array payloads at the photographed L2 region density."""
    if not 0 < l2_fraction < 1:
        raise ValueError("expected a positive L2 die fraction below one")
    array_mib = array_bytes_per_sm * sched.SMS / 2**20
    return RTX5090_DIE_MM2 * l2_fraction * array_mib / GB202_L2_MIB


def check_storage(l2_fraction=None):
    arrays = 4 * 64 * 72 + 4 * sched.SMALL_CHUNK + 5 * K * 4 + 4 * K * 8 + 4 * K * 4
    other = 4 * 2048 + 10 * 544 + 4 * 256 * 2 + 16 * 8 + 8 * 8 + 4 * 32 * 16 * 4
    assert (arrays, arrays + other) == (69 * 1024, 94720)
    assert JOB == 1664 and 5 * JOB + EXPORT + 512 < sched.DRAIN
    assert export_end(50, 75, 100) == export_end(50, 100, 75) == 101 + EXPORT
    assert export_end(100, 100, 100) == 101 + EXPORT
    assert export_end(101, 80, 90) == 101 + EXPORT
    ref_arrays = 4 * 64 * 72 + 3 * sched.CHUNK + 4 * 4 * K * 8 + 2 * 4 * K * 4
    ref_total = ref_arrays + other - 8 * 8  # No in-place compaction buffer.
    assert (sched.SMS, ref_arrays, ref_total) == (170, 126464, 150464)
    print("RTX 5090 copies, original die mm^2", sched.SMS, RTX5090_DIE_MM2)
    for name, bulk, total in (("Reference", ref_arrays, ref_total),
                              ("Compact", arrays, arrays + other)):
        print(name, "KiB/SM, total MiB, array MiB", total / 1024,
              total * sched.SMS / 2**20, bulk * sched.SMS / 2**20)
        if l2_fraction is not None:
            area = array_area(bulk, l2_fraction)
            print(name, "L2-equivalent arrays only, mm^2 and % of original die",
                  f"{area:.2f}", f"{100 * area / RTX5090_DIE_MM2:.2f}")
    smaller = sched.split_service(43 * sched.SMALL_CHUNK, sched.KEY_SECTORS - 1)
    assert smaller - sched.RESPONSE > 1024
    for streams, period in ((43, 1024), (32, 896)):
        ready = sched.key_ready(streams, period)
        print("Streams, refill, slack with four and three banks",
              streams, ready, 3 * period - ready, 2 * period - ready)


def report(base):
    limit = (base.full / sched.TARGET - base.prep) * sched.MHZ * 1000
    print("eta BW cycles tail_ms full_ms full_ratio")
    for eta, bw in [(1, .8), (.995, .8), (.99, .8), (.98, .8), (.95, .8), (1, .7)]:
        cycles = sched.elapsed(base, eta, bandwidth=bw, compact=True)
        tail = cycles / sched.MHZ / 1000
        full = base.prep + tail
        print(eta, bw, cycles, f"{tail:.6f}", f"{full:.6f}", f"{base.full/full:.6f}")
    for bp in range(10000, 0, -1):
        if sched.elapsed(base, bp / 10000, compact=True) >= limit:
            print("First passing efficiency at 80% BW",
                  "none" if bp == 10000 else f"{(bp + 1) / 100:.2f}%")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-data", type=Path, help="local E3 JSON and trace directory")
    parser.add_argument("--l2-fraction", type=float,
                        help="fraction of the GB202 die occupied by all physical L2 regions")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the static checks")
    if args.l2_fraction is not None and not 0 < args.l2_fraction < 1:
        parser.error("--l2-fraction must be between zero and one, exclusive")
    check_storage(args.l2_fraction)
    check_selection()
    for shape in ((4, False), (4, True), (1, True)):
        check_closures(*shape)
    if args.e3_data:
        report(sched.load_e3(args.e3_data))
