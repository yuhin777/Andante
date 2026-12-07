#!/usr/bin/env python3
"""Check exact, in-place A-WS selection with one 128-byte selector grant per four cycles."""

import random

import check_aws as oracle

K = 512
# Closing order 0, 2, 4, 6, 7, 5, 3, 1 avoids a short wraparound gap.
FIRST = (64, 512, 128, 448, 192, 384, 256, 320)
LINE = 128 // 8  # Winner tuples. A rank-only read selects one half of a line.
SLOT = LINE // 4  # Four lanes consume a group in four cycles.
WALK = 256 // 8  # Visit and clear eight bins per lane per cycle.
STAGING = 4 * 256 * 2 + (2 + 3) * 128  # Histograms, input latches, packed lines.
JOB = 1664


def job_cycles(reads, stores):
    """Bound a job from any phase of the selector grant schedule, including the last store."""
    # Clear once, align to phase 3, then allow one extra slot per histogram
    # scan for the last lanes to finish before the walk and realignment.
    scan = reads * SLOT
    radix = 4 * (scan + SLOT + WALK)
    return WALK + (SLOT - 1) + radix + scan + (stores + 1) * SLOT


def groups(winners, old, ranks, base):
    """Issue one aligned read per group, masking each source's tail separately."""
    for i in range(0, old, LINE):
        yield winners[i:min(i + LINE, old)]
    for i in range(0, len(ranks), LINE):
        yield [(key, base + i + j) for j, key in enumerate(ranks[i:i + LINE])]


def cutoff(winners, old, ranks, base):
    """Find the Kth rank and the number of its earliest ties to skip."""
    prefix, need = 0, len(winners)
    hist = [[0] * 256 for _ in range(4)]
    for shift in (24, 16, 8, 0):
        for group in groups(winners, old, ranks, base):
            for i, (key, _) in enumerate(group):
                if key >> (shift + 8) == prefix:
                    hist[i % 4][(key >> shift) & 255] += 1
        # Continue clearing after the cutoff, including on a flat distribution.
        found = False
        for digit in range(255, -1, -1):
            count = sum(lane[digit] for lane in hist)
            for lane in hist:
                lane[digit] = 0
            if not found:
                if need <= count:
                    prefix = (prefix << 8) | digit
                    drop = count - need
                    found = True
                else:
                    need -= count
        assert found
    return prefix, drop


def compact(winners, old, ranks, base):
    """Merge one sealed rank slice into the valid prefix of a reusable winner slice."""
    k = len(winners)
    assert 0 <= old <= k and 0 < len(ranks) <= k and 0 <= base <= 2**32 - len(ranks)
    total = old + len(ranks)
    threshold, drop = cutoff(winners, old, ranks, base) if total > k else (0, 0)
    source = groups(winners, old, ranks, base)
    reads = (old + LINE - 1) // LINE + (len(ranks) + LINE - 1) // LINE
    unread = reads
    pending, packed = [], []
    slots = consumed = written = 0
    while unread or pending or packed:
        # Read at e, latch at e+1, consume at e+2..e+5. At grant e only
        # groups read through e-8 have finished. The e-4 group is still live.
        slots += 1
        fetch = []
        store = len(packed) >= LINE or (not unread and not pending)
        if store:
            assert min(written + LINE, old) <= consumed
        elif unread:
            fetch = next(source)
            unread -= 1

        # Even if every in-flight tuple survives, at most 15 + 2*16 are live.
        assert len(packed) + len(pending) + len(fetch) < 3 * LINE
        # Finish the previous read independently of this grant. Count the
        # outgoing line until the end, so no write needs same-edge reuse.
        consumed += len(pending)
        for key, index in pending:
            if key == threshold and drop:
                drop -= 1
            elif key >= threshold:
                packed.append((key, index))
        if store:
            n = min(LINE, len(packed))
            winners[written:written + n] = packed[:n]
            written += n
            del packed[:n]
        pending = fetch

    assert consumed == total and not drop and written == min(total, k)
    stores = (written + LINE - 1) // LINE
    assert slots <= reads + stores + 1  # One possible wait for the last read.
    if k == K:
        assert reads <= 2 * K // LINE and stores <= K // LINE
    return written


def select_into(scores, winners, first):
    """Reset only the count. Invalid positions may still contain an older row."""
    k, count = len(winners), 0
    assert 0 < first <= k
    start = 0
    while start < len(scores):
        block = scores[start:start + (first if start == 0 else k)]
        count = compact(winners, count, [oracle.rank(s) for s in block], start)
        start += len(block)
    return count, [index for _, index in winners[:count]] + [-1] * (k - count)


def select(scores, k, first):
    return select_into(scores, [None] * k, first)


def check_selection():
    assert job_cycles(2 * K // LINE, K // LINE) <= JOB
    rng = random.Random(5090)
    for k, phases in ((K, FIRST), (2048, (2048,))):
        winners = [None] * k

        def check(scores):
            expected = oracle.select(scores, k)
            oracle.check("banked reference", scores, k, expected)
            for first in phases:
                assert select_into(scores, winners, first) == expected[:2], (k, first, len(scores))

        check([rng.randrange(-7, 8) for _ in range(131072)])
        # Exercise every partial line at the source boundary. Discarding
        # just the first old tuple leaves 15 survivors before two full reads.
        for tail in range(1, LINE):
            first = k - LINE + tail
            scores = [-1] + [1] * k
            assert select_into(scores, winners, first) == (k, list(range(1, k + 1)))
        for n in (0, 1, 15, 16, 17, k - 1, k, k + 1, 2 * k - 1, 2 * k, 2 * k + 1):
            check(list(range(n)))
            check(list(range(n, 0, -1)))
        for first in phases:
            for delta in (-1, 0, 1):
                check([rng.random() for _ in range(first + k + delta)])
        check([0.0, -0.0] * (k + 1))
        check([1 + 2**-24] * k + [1.0] * k)
        check([2**-149, -2**-149, -0.0, 0.0] * (k - 1))
        for score in (float("inf"), -float("inf"), float("nan")):
            try:
                select([0] * k + [score], k, k)
            except ValueError:
                continue
            raise AssertionError("accepted a nonfinite score")

        # Retain a full-width ID even when all old ranks tie with the new one.
        key = oracle.rank(1.0)
        winners[:] = [(key, i) for i in range(k)]
        assert compact(winners, k, [key], 2**32 - 1) == k
        assert winners == [(key, i) for i in range(1, k)] + [(key, 2**32 - 1)]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    check_selection()
    print("A-WS in-place selection passed for K=512 and K=2048. Timing checked for K=512 only.")
