#!/usr/bin/env python3
"""Static A-WS port and lifetime checks. All times are SM clock edges."""

from collections import Counter, defaultdict
from math import gcd
from random import Random

from aws_storage import FIRST, JOB, K, STAGING, job_cycles

ROWS, KEYS, UNITS, II, LATENCY = 8, 16, 4, 16, 25
ROW = 4 * II
PERIOD = ROWS * ROW
RING = 6
RANK_WRITE = 144
KEY_BEATS = 9
Q_READS = ((1, 2), (9, 10), (4, 5), (12, 13))
QUERY_COUNT, HISTORY = 1024, 512 * 1024
REDUCE = 64


def check_config(rows, slots):
    """Validate active contexts in the fixed eight-row, six-slot SM."""
    if (
        type(rows) is not int or type(slots) is not int
        or not (4 <= rows <= ROWS and 4 <= slots <= RING)
        or (slots - 2) * ROW * rows < 1024
    ):
        raise ValueError(f"unsupported A-WS configuration R={rows}, D={slots}")


def drain_cycles(rows):
    return 128 + (rows + 1) * JOB


def visibility(start, rows=ROWS):
    """Adjacent query rows in one request, absolute zero-based positions."""
    return [(start + r + 1) // 4 for r in range(rows)]


def align(size, boundary):
    return (size + boundary - 1) // boundary * boundary


def capacity():
    """Physical data allocation, independent of the selected row count and depth."""
    # Segments never move when fewer rows or Key slots are enabled.
    dedicated = {
        "Q": ROWS * 4 * 9 * 128, "Key": RING * KEY_BEATS * 128,
        "ranks": (ROWS + 1) * K * 4, "winners": ROWS * K * 8,
    }
    offset = 0
    for name, start in zip(dedicated, (0, 36864, 43776, 62208)):
        assert start == offset and start % 128 == 0
        offset += dedicated[name]
    assert offset == 94976
    cta = {}
    for panels, payload, expected in ((1, 67208, 68352), (2, 97936, 99072)):
        descriptors = align(payload, 128)
        allocated = align(descriptors + ROWS * 128, 256)
        assert allocated == expected <= 99 * 1024
        cta[panels] = allocated
    local = {
        "accumulators": UNITS * 2 * 512, "selector": STAGING,
        "Q": UNITS * 272, "Key": 2 * KEYS * 68, "weights": 2 * 64 * 4,
        "partial sums": KEYS * 4 * 4, "rank pack": KEYS * 4, "transfer": 2 * 128,
    }
    assert sum(local.values()) == 11136
    assert sum(dedicated.values()) + sum(local.values()) == 106112
    return dict(max_rows=ROWS, physical_key_slots=RING, private_bank_bytes=dedicated,
                local_bytes=local, total_bytes=offset + sum(local.values()), cta_bytes_by_panels=cta)


def refill_trace(groups, delays, *, rows=ROWS, slots=RING):
    """Reserve one response per beat index per frame, oldest group first.

    A delay is counted in missed return opportunities. The response source
    needs backpressure and separate progress for the oldest requested beat.
    """
    check_config(rows, slots)
    period = rows * ROW
    returns, frames, outstanding = {}, [], {}
    for f in range(groups + sum(delays.values()) + 2):
        # A group must be complete before the preceding frame stages it.
        g = len(frames)
        if g < slots or all(returns.get((g, b), f * period) < (f - 1) * period
                           for b in range(KEY_BEATS)):
            frames.append(f)
            if g + slots < groups:
                assert not any(j % slots == g % slots for j, _ in outstanding)
                for b in range(KEY_BEATS):
                    tag = (g + slots, b)
                    outstanding[tag] = f + (slots - 2) + delays.get(tag, 0)
        if len(frames) == groups:
            assert not outstanding
            return frames, returns
        for b in range(KEY_BEATS):
            candidates = [tag for tag in outstanding if tag[1] == b]
            if candidates and outstanding[min(candidates)] <= f:
                tag = min(candidates)
                returns[tag] = f * period + 8 + b * II
                del outstanding[tag]
    raise AssertionError("refill failed to make progress")


def check_ports(index, start, rows=ROWS, slots=RING):
    """Every rank read and winner access uses the same private selector slot."""
    period = rows * ROW
    active = Counter(kind for e, (kind, _) in index.items() if start <= e < start + period)
    assert active == {"Q": 32 * rows, "metadata": 4 * rows, "stage": KEY_BEATS,
                      "fill": KEY_BEATS, "rank": rows}
    selector = range(start + 3, start + period, 4)
    assert all(edge not in index for edge in selector)
    peak = sum(active.values()) + len(selector)
    assert peak == 53 * rows + 18 <= period
    print("Rows, slots, private beats including selector, CTA beats available",
          rows, slots, peak, period)


def check_stream(frames, latency=LATENCY, returns=None, requests=None, *, rows=ROWS, slots=RING):
    """Trace tagged reads, grants, results and writes through wrap and refill gaps.

    Each frame reserves 64 cycles per configured row, including padded rows.
    Missing frames delay new work. Accepted rows finish on the original clock.
    """
    check_config(rows, slots)
    period = rows * ROW
    assert all(a < b for a, b in zip(frames, frames[1:]))
    if requests is not None:
        assert len(requests) == max(0, len(frames) - slots)
        assert all(a < b for a, b in zip(requests, requests[1:]))
    if returns is not None:
        assert len(returns) == max(0, len(frames) - slots) * KEY_BEATS
    index, grants, reads = {}, set(), Counter()
    lifetime = defaultdict(list)
    key_inputs = defaultdict(set)
    last_return = {}

    def access(edge, kind, tag):
        assert edge % 4 != 3  # Keep every selector slot available for ranks or winners.
        if edge in index:
            # One metadata read supplies several scales and the next two weights.
            assert kind == "metadata" and index[edge] == (kind, tag)
        index[edge] = (kind, tag)

    def reserve(name, first, last):
        assert first <= last
        lifetime[name].append((first, last))

    for group, frame in enumerate(frames):
        t = frame * period
        # All primed slots are live before the first staging frame.
        # Own each later slot from request, even while no beats have arrived.
        request = -period - 1 if group < slots else frames[group - slots] * period
        if requests is not None and group >= slots:
            actual = requests[group - slots] * period
            assert actual >= request
            request = actual
        barrier = t - period
        stage = barrier + 22
        for beat in range(KEY_BEATS):
            if group >= slots:
                tag = (group, beat)
                due = request + (slots - 2) * period + 8 + beat * II
                edge = returns[tag] if returns is not None else due
                assert edge >= due and (edge - due) % period == 0
                assert beat not in last_return or last_return[beat] < edge
                last_return[beat] = edge
                assert edge < barrier, (tag, edge, barrier)
                access(edge, "fill", tag)
            access(stage + beat * II, "stage", (group, beat))
        reserve(("Key SRAM", group % slots), request, stage + (KEY_BEATS - 1) * II)
        reserve(("Key latch", group % 2), stage, t + period + 8)
        for r in range(rows):
            s = t + r * ROW
            for phase in range(4):
                # Weight pairs packed with the four staggered Q scale fragments.
                record = 4 * r + phase
                access(s + phase * II - 2, "metadata", record)
                # Odd row counts flip the buffer at each group boundary.
                reserve(("weights", (group * rows + r) % 2, phase),
                        s + phase * II - 2, s + REDUCE + 15 + phase * II)
            for p, taps in enumerate(Q_READS):
                base = s + 8 * p
                for phase in range(4):
                    issue = base + phase * II
                    slot = issue // II * II - II
                    # Units 2 and 3 use the previous phase in this record.
                    record = (4 * r + phase + p // 2) % (4 * rows)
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
    assert len(grants) == len(frames) * rows * 4 * UNITS
    assert len(reads) == len(frames) * period and set(reads.values()) == {16}
    if len(frames) >= slots + 4 and frames == list(range(len(frames))):
        # Include all input and rank traffic in an interior frame after startup.
        check_ports(index, slots * period, rows, slots)
        for p in range(UNITS):
            edges = sorted(e for unit, e in grants if unit == p)
            assert all(b - a == II for a, b in zip(edges, edges[1:]))


def first_blocks(rows):
    """Spread regular closes over 32 groups, retaining the original R8 phases."""
    check_config(rows, RING)
    if rows == ROWS:
        return FIRST
    groups = K // KEYS
    cycle = rows // gcd(rows, groups)
    first = [0] * rows
    for i in range(rows):
        # Advance one extra row whenever the sequence of row residues repeats.
        group, row = divmod(groups * i + i // cycle, rows)
        assert first[row] == 0 and group < groups
        first[row] = KEYS * (group + 1)
    return tuple(first)


def close_edge(row, count, rows=ROWS):
    return (count - 1) // KEYS * rows * ROW + row * ROW + RANK_WRITE


def check_closures(rows=ROWS):
    """Check causal tiles including a short final tile, one spare slice and drain."""
    first = first_blocks(rows)
    assert len(first) == rows and all(0 < n <= K and n % KEYS == 0 for n in first)
    assert job_cycles(64, 32) <= JOB
    tight, worst = K * rows * ROW, 0
    for history in (128 * 1024, 256 * 1024, HISTORY):
        visible = 0
        for pos in range(history - QUERY_COUNT, history, rows):
            counts = visibility(pos, min(rows, history - pos))
            visible += sum(counts)
            ends = [close_edge(r, n, rows) for r, n in enumerate(counts)]
            normal = sorted(close_edge(r, n, rows) for r, end in enumerate(counts)
                            for n in range(first[r], end, K))
            tight = min(tight, min(b - a for a, b in zip(normal, normal[1:])))
            # Finals retain their own slices. Only valid rows need a final job.
            finish = max(max(ends) + 1, normal[-1] + 1 + JOB) + len(counts) * JOB
            span = ((max(counts) + KEYS - 1) // KEYS) * rows * ROW
            worst = max(worst, finish - span)
        assert visible == sum((q + 1) // 4 for q in range(history - QUERY_COUNT, history))
    assert tight > JOB and worst <= drain_cycles(rows)
    print("Rows, first blocks, minimum close gap, worst final drain", rows, first, tight, worst)


def check_refills(rows=ROWS, slots=RING):
    mode = dict(rows=rows, slots=slots)
    period = rows * ROW
    assert refill_trace(slots, {}, **mode) == (list(range(slots)), {})
    frames, returns = refill_trace(24, {}, **mode)
    assert frames == list(range(24))
    assert all(edge == (frames[group - slots] + slots - 2) * period + 8 + beat * II
               for (group, beat), edge in returns.items())
    check_stream(frames, returns=returns, **mode)

    # Even a beat at +8, before the first stage read at +22, missed
    # the whole-group decision on edge zero of the staging frame.
    frames, returns = refill_trace(slots + 1, {(slots, 0): 1}, **mode)
    boundary = (slots - 1) * period
    assert frames == list(range(slots)) + [slots + 1] and returns[slots, 0] == boundary + 8
    check_stream(frames, returns=returns, **mode)
    try:
        check_stream(list(range(slots + 1)), returns=returns, **mode)
    except AssertionError as error:
        assert error.args == (((slots, 0), boundary + 8, boundary),)
    else:
        raise AssertionError("accepted an incomplete group at the staging boundary")

    # Two beats stall independently. Start the next wrap at the delayed
    # compute frame, after three empty frames, and miss two more deposits.
    delays = {(slots, 0): 1, (slots, 8): 3, (slots + 2, 8): 1, (2 * slots, 4): 2}
    frames, returns = refill_trace(48, delays, **mode)
    assert frames[slots:slots + 2] == [slots + 3, slots + 4] and frames[2 * slots] == 2 * slots + 5
    for beat in (0, 8):
        assert returns[slots + 1, beat] == returns[slots, beat] + period
    assert returns[slots + 1, 1] < returns[slots, 8]
    assert returns[2 * slots, 0] == (frames[slots] + slots - 2) * period + 8
    check_stream(frames, returns=returns, **mode)
    rng = Random(5090)
    for _ in range(8):
        delays = {(rng.randrange(slots, 64), rng.randrange(KEY_BEATS)): rng.randrange(1, 5)
                  for _ in range(12)}
        frames, returns = refill_trace(64, delays, **mode)
        check_stream(frames, returns=returns, **mode)


def check():
    print("V1 installed data and CTA allocations", capacity())
    # Without the 8p skew, partition 3 would still be reading its high
    # entry when the following row overwrites it. One entry also fails.
    assert 16 + LATENCY < REDUCE + 7
    assert ROW + 16 + LATENCY <= REDUCE + 63 < ROW + 16 + LATENCY + 3 * 8
    assert 23 + ROW + II == REDUCE + 63 - 3 * 8  # Same-edge high overwrite.
    assert LATENCY < 32 and LATENCY + 32 < REDUCE
    invalid = [(3, RING), (9, RING), (ROWS, RING + 1)]
    for rows, minimum in ((4, 6), (5, 6), (6, 5), (7, 5), (8, 4)):
        check_closures(rows)
        for slots in range(minimum, RING + 1):
            check_refills(rows, slots)
        invalid.extend((rows, d) for d in range(3, minimum))
    for mode in invalid:
        try:
            check_config(*mode)
        except ValueError:
            continue
        raise AssertionError(f"invalid configuration accepted: {mode}")
    for latency in (24, 31):
        check_stream([0, 1, 2, 4, 5, 6], latency=latency)
    for latency in (23, 32):
        try:
            check_stream([0, 1], latency=latency)
        except AssertionError:
            continue
        raise AssertionError(f"unsafe fixed latency accepted: {latency}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    check()
    print("A-WS staggered grants, slot ownership and ordered drain passed")
