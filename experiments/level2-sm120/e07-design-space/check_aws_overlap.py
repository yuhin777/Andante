#!/usr/bin/env python3
"""Cross-check the pair controller, SRAM reservations and operator accounting."""

from aws_evidence import Anchor, check_repeats
from aws_pair import LIMIT, scan
from aws_schedule import II, KEY_BEATS, PERIOD, ROW, ROWS, RING, check_stream, first_blocks
from aws_storage import K, select
from aws_sweep import (DEFAULT_GBS, GROUPS, LAUNCH, SCAN, WAVES, Service, Wave,
                       panel_comparison, project, refill_peaks, schedule, waves)
from check_aws import select as reference


def checked_pair(rows, slots, length, stalls=(range(0), range(0))):
    # Frame zero is the first staging frame. New requests are legal one
    # boundary after staging. Delay responses from their actual issue edges.
    trace = [dict(compute=[], requests=[]) for _ in range(2)]
    held = scan((length, length), starts=(0, 32), stalls=stalls, delay=2, trace=trace, slots=slots)
    period = rows * ROW
    for reader in trace:
        frames, issues = reader["compute"], reader["requests"]
        assert len(frames) == length
        returns = {(g, b): (request + slots - 2) * period + 8 + II * b
                   for g, request in enumerate(issues, start=slots) for b in range(KEY_BEATS)}
        check_stream(frames, returns=returns, requests=issues, rows=rows, slots=slots)
    return held


class Panel:
    """Logical lifetime of one CTA slot. Epochs disambiguate repeated parity."""

    def __init__(self, slot, count):
        self.tile, self.count = slot - count, count
        self.free = 0
        self.phase = 1

    def acquire(self, tile, edge):
        if self.free is None or self.free > edge or tile != self.tile + self.count:
            return False
        self.tile, self.free = tile, None
        self.phase ^= 1
        self.fp8, self.bf16 = set(), set()
        self.published = False
        return True

    def publish(self):
        # The math barrier must retire every FP8 reader before the 8 KiB alias.
        self.published = len(self.fp8) == 8
        return self.published

    def release(self, tile, warp, edge):
        if tile != self.tile or not self.published or warp in self.bf16:
            return False
        self.bf16.add(warp)
        if len(self.bf16) == 8:
            self.free = edge + 1
        return True


def check_panels(count):
    # Use one tile counter across both cache sections and through the second
    # pass. Each pass has ten tiles. Deliberately delay warp 7.
    slots = [Panel(i, count) for i in range(count)]
    assert slots[0].acquire(0, 0)
    for i in range(20):
        edge = 4 * i
        if i == 10:
            # The epilogue has finished. Persistent slot phases survive the pass.
            assert all(p.free <= edge for p in slots)
            assert slots[0].acquire(i, edge)
        panel = slots[i % count]
        if count == 2 and (i + 1) % 10:
            assert slots[(i + 1) % count].acquire(i + 1, edge)
        assert panel.tile == i and panel.phase == (i // count) % 2
        panel.fp8.update(range(7))
        assert not panel.publish() and not panel.release(i, 0, edge)
        panel.fp8.add(7)
        assert panel.publish()
        if i >= 10:
            assert not panel.release(i - 10, 7, edge + 1)
        if i >= 2 * count:
            assert not panel.release(i - 2 * count, 7, edge + 1)
        for warp in range(7):
            assert panel.release(i, warp, edge + 1)
        assert not panel.release(i, 6, edge + 1)
        assert not panel.acquire(i + count, edge + 2)
        assert panel.release(i, 7, edge + 2)
        assert not panel.acquire(i + count, edge + 2)
        if count == 1 and (i + 1) % 10:
            assert panel.acquire(i + 1, edge + 3)
    # No epilogue alias until both reader sets and the last release retire.
    ready = max(p.free for p in slots)
    assert ready == edge + 3 and all(len(p.bf16) == 8 for p in slots)


def check_modes(ref, samples):
    assert waves() == (Wave(170, 170, 1360, 8),) * 24 + (Wave(16, 16, 128, 8),)
    assert waves(6)[-1] == Wave(32, 0, 128, 4)
    scores = [float(i % 5 - 2) for i in range(2 * K + 13)]
    expected = reference(scores, K)[:2]
    for rows, minimum in ((4, 6), (5, 6), (6, 5), (7, 5), (8, 4)):
        assert schedule(rows) == 4290764800
        for first in first_blocks(rows):
            assert select(scores, K, first) == expected
        for slots in range(minimum, RING + 1):
            assert checked_pair(rows, slots, 64) == (0, 0)
            assert checked_pair(rows, slots, 250, (range(18, 280), range(0)))[1] > 0
            costs = project(ref, samples, rows=rows, slots=slots)["cycles"]
            paired = sum(w.paired > 0 for w in waves(rows))
            assert costs["start_delay"] == 32 * ROW * rows * paired
    assert checked_pair(ROWS, RING, 384, (range(0), range(32, 32 + LIMIT + 80)))[0] > 0
    assert refill_peaks() == (14, 94)


def check():
    check_panels(1)
    check_panels(2)
    # Synthetic replay. Independent lower bounds must overlap, including the
    # last 16-SM scan that still has 170 preceding consumers.
    ref = Anchor(100, 20, 25, 2500)
    samples = Service(SCAN, SCAN + PERIOD, SCAN + 2 * PERIOD)
    check_modes(ref, samples)
    base = project(ref, samples)
    times = base["cycles"]
    assert times["mixed"] == (len(WAVES) - 1) * samples.joint
    assert times["first_scan"] == SCAN and times["launch"] == LAUNCH
    assert times["final_consumer"] == 2593995
    assert times["start_delay"] == 32 * PERIOD * len(WAVES)
    assert base["operator_ms"] == ref.fixed_ms + sum(times.values()) / (1000 * ref.mhz)
    assert base["speedup"] == ref.native_ms / base["operator_ms"]
    assert project(ref, Service(SCAN, samples.joint, SCAN)) == base
    assert base["steady_cycles"] == samples.joint
    assert base["standalone_consumer_cycles"] == times["final_consumer"]
    assert project(ref, samples, contention=2)["steady_cycles"] == 2 * times["final_consumer"]
    held = project(ref, samples, hold=1)
    assert sum(held["cycles"].values()) - sum(times.values()) == len(WAVES) * PERIOD
    cold = project(ref, samples, DEFAULT_GBS, disjoint=True)
    assert cold["operator_ms"] > base["operator_ms"] and cold["required_key_saving"] == 0
    assert 0 < base["required_key_saving"] < 1
    assert GROUPS * PERIOD == 4194304
    # Only the final drain changes when both consumers fit under the same proxy.
    faster = Anchor(100, 20, 20, 2500)
    panels = panel_comparison(ref, faster, samples, DEFAULT_GBS, ROWS, RING, 0.35)
    double = panels["double"]["cycles"]
    assert double["mixed"] == times["mixed"]
    saving = times["final_consumer"] - double["final_consumer"]
    assert panels["break_even_cycles_per_mixed_wave"] == saving / (len(WAVES) - 1)
    assert panels["break_even_mixed_fraction"] == saving / double["mixed"]
    assert panels["double_by_mixed_slowdown"]["0.02"]["cycles"]["mixed"] > times["mixed"]
    assert project(ref, samples, key_saving=0)["operator_ms"] == cold["operator_ms"]
    check_repeats({0: [(1, 8), (0, 10)], 32: [(0, 7), (1, 9)]})
    for other in ([(0, 9)], [(1, 7), (1, 9)]):
        try:
            check_repeats({0: [(1, 8), (0, 10)], 32: other})
        except AssertionError:
            continue
        raise AssertionError("accepted an incomplete or duplicated set of trials")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    check()
    print("A-WS gated issue, tagged returns, panel lifetime, wave overlap and tail checks passed")
