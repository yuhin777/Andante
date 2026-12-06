#!/usr/bin/env python3
"""Static A-WS port and lifetime checks. All times are SM clock edges."""

from collections import Counter, defaultdict
from random import Random

from aws_storage import FIRST, JOB, K, STAGING, job_cycles

ROWS, KEYS, UNITS, II, LATENCY = 8, 16, 4, 16, 25
ROW = 4 * II
PERIOD = ROWS * ROW
RING = 8
RANK_WRITE = 144
KEY_BEATS = 9
Q_READS = ((1, 2), (9, 10), (4, 5), (12, 13))
QUERY_COUNT, HISTORY = 1024, 512 * 1024
REDUCE = 64
DRAIN = 128 + (ROWS + 1) * JOB


def visibility(start):
    """Eight adjacent query rows in one request, absolute zero-based positions."""
    return [(start + r + 1) // 4 for r in range(ROWS)]


def capacity():
    # 32 Q records, each with eight value lines and one scale/weight line.
    shared = {
        "Q": ROWS * 4 * 9 * 128, "Key": RING * KEY_BEATS * 128,
        "ranks": (ROWS + 1) * K * 4, "winners": ROWS * K * 8, "descriptors": ROWS * 128,
    }
    local = {
        "accumulators": UNITS * 2 * 512, "selector": STAGING,
        "Q": UNITS * 272, "Key": 2 * KEYS * 68, "weights": 2 * 64 * 4,
        "partial sums": KEYS * 4 * 4, "rank pack": KEYS * 4, "transfer": 2 * 128,
    }
    assert sum(shared.values()) == 96 * 1024 <= 101376
    assert sum(local.values()) == 11136
    print("Borrowed SMEM bytes", shared, sum(shared.values()))
    print("Dedicated data bytes", local, sum(local.values()))


def refill_trace(groups, delays):
    """Reserve one response per beat index per frame, oldest group first.

    A delay is counted in missed return opportunities. The response source
    needs backpressure and separate progress for the oldest requested beat.
    """
    returns, frames, outstanding = {}, [], {}
    for f in range(groups + sum(delays.values()) + 2):
        # A group must be complete before the preceding frame stages it.
        g = len(frames)
        if g < RING or all(returns.get((g, b), f * PERIOD) < (f - 1) * PERIOD
                           for b in range(KEY_BEATS)):
            frames.append(f)
            if g + RING < groups:
                assert not any(j % RING == g % RING for j, _ in outstanding)
                for b in range(KEY_BEATS):
                    tag = (g + RING, b)
                    outstanding[tag] = f + RING - 2 + delays.get(tag, 0)
        if len(frames) == groups:
            assert not outstanding
            return frames, returns
        for b in range(KEY_BEATS):
            candidates = [tag for tag in outstanding if tag[1] == b]
            if candidates and outstanding[min(candidates)] <= f:
                tag = min(candidates)
                returns[tag] = f * PERIOD + 8 + b * II
                del outstanding[tag]
    raise AssertionError("refill failed to make progress")


def check_stream(frames, latency=LATENCY, returns=None):
    """Trace tagged reads, grants, results and writes through wrap and refill gaps.

    A frame is a physical 512-cycle reservation. Missing frames delay new work.
    Previously accepted rows finish on the original wall clock.
    """
    port, grants, reads = {}, set(), Counter()
    lifetime = defaultdict(list)
    key_inputs = defaultdict(set)

    def access(edge, kind, tag):
        assert edge % 4 != 3  # Every fourth line belongs to the selector.
        if edge in port:
            # One metadata read supplies several scales and the next two weights.
            assert kind == "metadata" and port[edge] == (kind, tag)
        port[edge] = (kind, tag)

    def reserve(name, first, last):
        assert first <= last
        lifetime[name].append((first, last))

    for group, frame in enumerate(frames):
        t = frame * PERIOD
        # Preloaded groups already reside in the ring. Later groups return on
        # phase 8 two frames ahead. The same ring slot serves every eighth group.
        fill = t - 2 * PERIOD + 8
        stage = t - PERIOD + 22
        fills = []
        for beat in range(KEY_BEATS):
            if group >= RING:
                tag = (group, beat)
                edge = returns[tag] if returns is not None else fill + beat * II
                access(edge, "fill", tag)
                fills.append(edge)
            access(stage + beat * II, "stage", (group, beat))
        assert not fills or max(fills) < stage
        reserve(("Key SMEM", group % RING), min(fills, default=fill), stage + (KEY_BEATS - 1) * II)
        reserve(("Key latch", group % 2), stage, t + PERIOD + 8)
        for r in range(ROWS):
            s = t + r * ROW
            for phase in range(4):
                # Weight pairs packed with the four staggered Q scale fragments.
                record = 4 * r + phase
                access(s + phase * II - 2, "metadata", record)
                reserve(("weights", r % 2, phase), s + phase * II - 2, s + REDUCE + 15 + phase * 16)
            for p, taps in enumerate(Q_READS):
                base = s + 8 * p
                for phase in range(4):
                    issue = base + phase * II
                    slot = issue // II * II - II
                    # Units 2 and 3 use the previous phase in this record.
                    record = (4 * r + phase + p // 2) % (4 * ROWS)
                    for half, tap in enumerate(taps):
                        access(slot + tap, "Q", (record, p, half))
                    access(slot + 14, "metadata", record)
                    assert slot + 14 < issue
                    reserve(("Q", p), slot + taps[0], issue)
                    assert (p, issue) not in grants and (issue - 8 * p) % II == 0
                    grants.add((p, issue))
                    assert stage + (KEY_BEATS - 1) * II < issue
                    key_inputs[issue].add((group, phase // 2))

                for side in range(2):
                    start = base + side * II
                    partial, feedback = start + latency, start + 32
                    final = feedback + latency
                    # Each 512 B entry has its own local feedback and read mux.
                    first = s + REDUCE + 8 * (p + 4 * side)
                    assert partial < feedback < final < first
                    reserve(("acc", p, side), partial, first + 7)
                    for pair in range(8):
                        reads[first + pair] += 16
            # Eight pairs of complete scores follow the final head group.
            reserve("rank pack", s + REDUCE + 56 + 16, s + RANK_WRITE)
            assert s + REDUCE + 63 + 16 < s + RANK_WRITE
            access(s + RANK_WRITE, "rank", (group, r))

    for name, times in lifetime.items():
        times.sort()
        for (_, last), (start, _) in zip(times, times[1:]):
            assert last < start, (name, last, start)
    assert max(map(len, key_inputs.values())) == 2
    assert len(grants) == len(frames) * ROWS * 4 * UNITS
    assert len(reads) == len(frames) * PERIOD and set(reads.values()) == {16}
    if len(frames) >= RING + 4 and frames == list(range(len(frames))) and returns is None:
        # Include all input and rank traffic in an interior frame after startup.
        assert len(frames) >= RING + 4
        active = Counter(k for e, (k, _) in port.items() if 8 * PERIOD <= e < 9 * PERIOD)
        assert active == {"Q": 256, "metadata": 32, "stage": 9, "fill": 9, "rank": 8}
        assert sum(active.values()) + PERIOD // 4 == 442
        for p in range(UNITS):
            edges = sorted(e for unit, e in grants if unit == p)
            assert all(b - a == II for a, b in zip(edges, edges[1:]))
        print("SMEM beats per frame", active, "selector", PERIOD // 4)


def close_edge(row, count):
    return (count - 1) // KEYS * PERIOD + row * ROW + RANK_WRITE


def check_closures():
    """Check every causal tile, one spare rank slice, and the bounded drain."""
    assert len(FIRST) == ROWS and all(n % KEYS == 0 for n in FIRST)
    assert job_cycles(64, 32) <= JOB
    gaps = set()
    worst = 0
    for pos in range(HISTORY - QUERY_COUNT, HISTORY, ROWS):
        counts = visibility(pos)
        ends = [close_edge(r, n) for r, n in enumerate(counts)]
        normal = sorted(close_edge(r, n) for r, end in enumerate(counts)
                        for n in range(FIRST[r], end, K))
        gaps.update(b - a for a, b in zip(normal, normal[1:]))
        # Finals keep their own slices. Wait for the sole regular job, if any.
        finish = max(max(ends) + 1, normal[-1] + 1 + JOB) + ROWS * JOB
        span = ((max(counts) + KEYS - 1) // KEYS) * PERIOD
        worst = max(worst, finish - span)
    assert min(gaps) > JOB and worst <= DRAIN
    print("Regular close gaps, merge budget, worst final drain", sorted(gaps), JOB, worst)


def check():
    capacity()
    # Without the 8p skew, partition 3 would still be reading its high
    # entry when the following row overwrites it. One entry also fails.
    assert 16 + LATENCY < REDUCE + 7
    assert ROW + 16 + LATENCY <= REDUCE + 63 < ROW + 16 + LATENCY + 3 * 8
    assert 23 + ROW + II == REDUCE + 63 - 3 * 8  # Same-edge high overwrite.
    assert LATENCY < 32 and LATENCY + 32 < REDUCE
    check_stream(list(range(24)))
    for latency in (24, 31):
        check_stream([0, 1, 2, 4, 5, 6], latency=latency)
    for latency in (23, 32):
        try:
            check_stream([0, 1], latency=latency)
        except AssertionError:
            continue
        raise AssertionError(f"unsafe fixed latency accepted: {latency}")
    frames, returns = refill_trace(48, {(8, 0): 1, (16, 8): 2})
    assert frames[8] == 9 and returns[9, 0] == returns[8, 0] + PERIOD
    check_stream(frames, returns=returns)
    rng = Random(5090)
    for _ in range(8):
        delays = {(rng.randrange(RING, 64), rng.randrange(KEY_BEATS)): rng.randrange(1, 5)
                  for _ in range(12)}
        frames, returns = refill_trace(64, delays)
        check_stream(frames, returns=returns)
    check_closures()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    check()
    print("A-WS staggered grants, slot ownership and ordered drain passed")
