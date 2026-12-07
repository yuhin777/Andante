#!/usr/bin/env python3
"""Static A-WS port and lifetime checks. All times are SM clock edges."""

from collections import Counter, defaultdict
from random import Random

from aws_storage import FIRST, JOB, K, STAGING, job_cycles

ROWS, KEYS, UNITS, II, LATENCY = 8, 16, 4, 16, 25
ROW = 4 * II
PERIOD = ROWS * ROW
RING = 6
REFILL = RING - 2  # One frame to deposit the group and one to stage it.
RANK_WRITE = 144
KEY_BEATS = 9
Q_READS = ((1, 2), (9, 10), (4, 5), (12, 13))
QUERY_COUNT, HISTORY = 1024, 512 * 1024
REDUCE = 64
DRAIN = 128 + (ROWS + 1) * JOB


def visibility(start):
    """Eight adjacent query rows in one request, absolute zero-based positions."""
    return [(start + r + 1) // 4 for r in range(ROWS)]


def align(size, boundary):
    return (size + boundary - 1) // boundary * boundary


def capacity():
    # 32 Q records, each with eight value lines and one scale/weight line.
    dedicated = {
        "Q": ROWS * 4 * 9 * 128, "Key": RING * KEY_BEATS * 128,
        "ranks": (ROWS + 1) * K * 4,
    }
    panel = 67208
    winners = align(panel, 128)
    descriptors = winners + ROWS * K * 8
    allocated = align(descriptors + ROWS * 128, 256)
    assert (winners, descriptors, allocated) == (67328, 100096, 101120)
    assert allocated <= 99 * 1024
    local = {
        "accumulators": UNITS * 2 * 512, "selector": STAGING,
        "Q": UNITS * 272, "Key": 2 * KEYS * 68, "weights": 2 * 64 * 4,
        "partial sums": KEYS * 4 * 4, "rank pack": KEYS * 4, "transfer": 2 * 128,
    }
    assert sum(dedicated.values()) == 62208
    assert sum(local.values()) == 11136
    print("CTA panel, winner offset, descriptor offset, allocated bytes",
          panel, winners, descriptors, allocated)
    print("Dedicated SRAM bytes", dedicated, sum(dedicated.values()))
    print("Local data bytes", local, sum(local.values()))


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
                    outstanding[tag] = f + REFILL + delays.get(tag, 0)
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


def attention_slot(edge):
    """Guaranteed CTA service even when a winner operation takes every selector slot."""
    return edge % 4 != 3


def check_ports(index, start):
    """Exercise both possible destinations of every selector grant in a busy frame."""
    active = Counter(kind for e, (kind, _) in index.items() if start <= e < start + PERIOD)
    assert active == {"Q": 256, "metadata": 32, "stage": 9, "fill": 9, "rank": 8}
    for source in ("ranks", "winners"):
        dedicated = {e for e in index if start <= e < start + PERIOD}
        cta = {e for e in range(start, start + PERIOD) if attention_slot(e)}
        assert len(cta) == 384
        for edge in range(start + 3, start + PERIOD, 4):
            # A single selector can use only one of the two 128 B ports.
            port = dedicated if source == "ranks" else cta
            assert edge not in port
            port.add(edge)
        expected = (442, 384) if source == "ranks" else (314, 512)
        assert (len(dedicated), len(cta)) == expected
    print("Dedicated beats per frame", active, "selector slots", PERIOD // 4,
          "guaranteed CTA beats", 384)


def check_stream(frames, latency=LATENCY, returns=None, requests=None):
    """Trace tagged reads, grants, results and writes through wrap and refill gaps.

    A frame is a physical 512-cycle reservation. Missing frames delay new work.
    Previously accepted rows finish on the original wall clock.
    """
    assert all(a < b for a, b in zip(frames, frames[1:]))
    if requests is not None:
        assert len(requests) == max(0, len(frames) - RING)
        assert all(a < b for a, b in zip(requests, requests[1:]))
    if returns is not None:
        assert len(returns) == max(0, len(frames) - RING) * KEY_BEATS
    index, grants, reads = {}, set(), Counter()
    lifetime = defaultdict(list)
    key_inputs = defaultdict(set)
    last_return = {}

    def access(edge, kind, tag):
        assert edge % 4 != 3  # Keep every selector slot available for ranks.
        if edge in index:
            # One metadata read supplies several scales and the next two weights.
            assert kind == "metadata" and index[edge] == (kind, tag)
        index[edge] = (kind, tag)

    def reserve(name, first, last):
        assert first <= last
        lifetime[name].append((first, last))

    for group, frame in enumerate(frames):
        t = frame * PERIOD
        # All six primed slots are live before the first staging frame.
        # Own each later slot from request, even while no beats have arrived.
        request = -PERIOD - 1 if group < RING else frames[group - RING] * PERIOD
        if requests is not None and group >= RING:
            actual = requests[group - RING] * PERIOD
            assert actual >= request
            request = actual
        barrier = t - PERIOD
        stage = barrier + 22
        for beat in range(KEY_BEATS):
            if group >= RING:
                tag = (group, beat)
                due = request + REFILL * PERIOD + 8 + beat * II
                edge = returns[tag] if returns is not None else due
                assert edge >= due and (edge - due) % PERIOD == 0
                assert beat not in last_return or last_return[beat] < edge
                last_return[beat] = edge
                assert edge < barrier, (tag, edge, barrier)
                access(edge, "fill", tag)
            access(stage + beat * II, "stage", (group, beat))
        reserve(("Key SRAM", group % RING), request, stage + (KEY_BEATS - 1) * II)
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
    if len(frames) >= RING + 4 and frames == list(range(len(frames))):
        # Include all input and rank traffic in an interior frame after startup.
        check_ports(index, RING * PERIOD)
        for p in range(UNITS):
            edges = sorted(e for unit, e in grants if unit == p)
            assert all(b - a == II for a, b in zip(edges, edges[1:]))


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


def check_refills():
    assert refill_trace(6, {}) == (list(range(6)), {})
    frames, returns = refill_trace(24, {})
    assert frames == list(range(24))
    assert all(edge == (frames[group - 6] + 4) * PERIOD + 8 + beat * II
               for (group, beat), edge in returns.items())
    check_stream(frames, returns=returns)

    # Even a beat at +8, before the first stage read at +22, missed
    # the whole-group decision on edge zero of the staging frame.
    frames, returns = refill_trace(7, {(6, 0): 1})
    assert frames == [0, 1, 2, 3, 4, 5, 7] and returns[6, 0] == 5 * PERIOD + 8
    check_stream(frames, returns=returns)
    try:
        check_stream(list(range(7)), returns=returns)
    except AssertionError as error:
        assert error.args == (((6, 0), 5 * PERIOD + 8, 5 * PERIOD),)
    else:
        raise AssertionError("accepted an incomplete group at the staging boundary")

    # Two head beats stall independently. Request group 12 at group 6's
    # actual compute frame, after three empty frames.
    frames, returns = refill_trace(48, {(6, 0): 1, (6, 8): 3, (8, 8): 1, (12, 4): 2})
    assert frames[6:8] == [9, 10] and frames[12] == 17
    for beat in (0, 8):
        assert returns[7, beat] == returns[6, beat] + PERIOD
    assert returns[7, 1] < returns[6, 8]
    assert returns[12, 0] == (frames[6] + 4) * PERIOD + 8
    check_stream(frames, returns=returns)
    rng = Random(5090)
    for _ in range(8):
        delays = {(rng.randrange(RING, 64), rng.randrange(KEY_BEATS)): rng.randrange(1, 5)
                  for _ in range(12)}
        frames, returns = refill_trace(64, delays)
        check_stream(frames, returns=returns)


def check():
    capacity()
    # Without the 8p skew, partition 3 would still be reading its high
    # entry when the following row overwrites it. One entry also fails.
    assert 16 + LATENCY < REDUCE + 7
    assert ROW + 16 + LATENCY <= REDUCE + 63 < ROW + 16 + LATENCY + 3 * 8
    assert 23 + ROW + II == REDUCE + 63 - 3 * 8  # Same-edge high overwrite.
    assert LATENCY < 32 and LATENCY + 32 < REDUCE
    check_refills()
    for latency in (24, 31):
        check_stream([0, 1, 2, 4, 5, 6], latency=latency)
    for latency in (23, 32):
        try:
            check_stream([0, 1], latency=latency)
        except AssertionError:
            continue
        raise AssertionError(f"unsafe fixed latency accepted: {latency}")
    check_closures()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    check()
    print("A-WS staggered grants, slot ownership and ordered drain passed")
