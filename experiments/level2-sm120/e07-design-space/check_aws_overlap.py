#!/usr/bin/env python3
"""Cross-check the pair controller, SRAM reservations and operator accounting."""

from aws_evidence import Anchor, check_repeats
from aws_pair import LIMIT, scan
from aws_schedule import II, KEY_BEATS, PERIOD, REFILL, check_stream
from aws_sweep import DEFAULT_GBS, GROUPS, LAUNCH, SCAN, WAVES, Service, project, refill_peaks, schedule


def checked_pair(stalls):
    # Frame zero is the first staging frame. New requests are legal one
    # boundary after staging. Delay responses from their actual issue edges.
    trace = [dict(compute=[], requests=[]) for _ in range(2)]
    held = scan((384, 384), starts=(0, 32), stalls=stalls, delay=2, trace=trace)
    for reader in trace:
        frames, issues = reader["compute"], reader["requests"]
        assert len(frames) == 384
        returns = {(g, b): (request + REFILL) * PERIOD + 8 + II * b
                   for g, request in enumerate(issues, start=6) for b in range(KEY_BEATS)}
        check_stream(frames, returns=returns, requests=issues)
    return held


def check():
    assert checked_pair((range(0), range(0))) == (0, 0)
    assert checked_pair((range(0), range(32, 32 + LIMIT + 80)))[0] > 0
    assert schedule() == 4290764800
    assert refill_peaks() == (14, 94)
    # Synthetic replay. Independent lower bounds must overlap, including the
    # last 16-SM scan that still has 170 preceding consumers.
    ref = Anchor(100, 20, 25, 2500)
    samples = Service(SCAN, SCAN + PERIOD, SCAN + 2 * PERIOD)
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
    print("A-WS gated issue, tagged returns, wave overlap and tail checks passed")
