"""Static checks and an optional E3-based timing screen for the RTX 5090 proposal."""

import argparse
import csv
import heapq
import json
import math
import random
import struct
from pathlib import Path
from statistics import median

ENGINES = 17
MHZ = 2895
LAUNCH = 5500
TILE_OVERHEAD = 12288


def rank(value):
    """Ascending integer key for a finite FP32 score, with one zero rank."""
    bits, = struct.unpack(">I", struct.pack(">f", value or 0.0))
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("nonfinite score")
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)


def compact(pairs, k):
    """Select a score cutoff by six digits, then keep the last required ties."""
    if len(pairs) <= k:
        return pairs
    prefix, remaining = 0, k
    for shift in (30, 24, 18, 12, 6, 0):
        counts = [0] * 64
        for key, _ in pairs:
            if key >> (shift + 6) == prefix:
                counts[(key >> shift) & 63] += 1
        for digit in reversed(range(64)):
            if remaining <= counts[digit]:
                break
            remaining -= counts[digit]
        prefix = (prefix << 6) | digit
    skip = counts[digit] - remaining
    winners = []
    for pair in pairs:
        if pair[0] == prefix and skip:
            skip -= 1
        elif pair[0] >= prefix:
            winners.append(pair)
    assert len(winners) == k
    return winners


def select(scores, k):
    winners = []
    for start in range(0, len(scores), k):
        block = [(rank(x), start + i) for i, x in enumerate(scores[start:start + k])]
        winners = compact(winners + block, k)
    return [i for _, i in winners] + [-1] * (k - len(winners))


def reduction_cycles(k):
    # Six digit scans, six complete bin walks, one stable compaction.
    return 7 * (2 * k // 4 + 16) + 6 * 64


def pop_cycle(j, burst, period):
    """First burst starts at zero, then one vector per cycle within each burst."""
    return (j // burst) * period + j % burst


def screen(length, batch, group, foreground, efficiency, burst=5, slots=4,
           serial_groups=False, overhead=TILE_OVERHEAD):
    """Return sparse-path cycles, with ready input planes and one ordered consumer."""
    if group not in (128, 512) or len(foreground) * group != batch * 1024:
        raise ValueError("expected the 1,024-row E3 fixture and one cost per group")
    free = [0] * ENGINES
    finish = []
    next_dispatch = ready = 0
    for g, cost in enumerate(foreground):
        gate = finish[g - slots] + 1 if g >= slots else 0
        if serial_groups and g:
            gate = max(gate, ready + 1)
        first = length - 1024 + (g * group) % 1024
        ready = 0
        for end in range(16, group + 1, 16):
            visible = (first + end) // 4
            issue = 32 * math.ceil(visible / burst)
            start = max(next_dispatch, gate, heapq.heappop(free))
            next_dispatch = start + 1
            done = start + math.ceil(issue / efficiency) + overhead
            heapq.heappush(free, done + 1)
            ready = max(ready, done)
        finish.append(max(ready + 1, finish[-1] + 1 if finish else 0) + cost)
    return finish[-1]


def checks():
    rng = random.Random(5090)
    cases = 0
    for k in (1, 2, 7, 512, 2048):
        for n in (0, k - 1, k, k + 1, 2*k - 1, 2*k, 2*k + 1, 5*k + 3):
            patterns = [
                [0.0] * n, list(range(n)), list(reversed(range(n))),
                [rng.choice((-0.0, 0.0, 1.0, -1.0)) for _ in range(n)],
                [rng.randrange(2048, 32768) / 1024 for _ in range(n)],
                [rng.randrange(-100000, 100000) / 1024 for _ in range(n)],
            ]
            for xs in patterns:
                ref = sorted(range(n), key=lambda i: (xs[i], i), reverse=True)[:k]
                assert select(xs, k) == sorted(ref) + [-1] * (k - len(ref))
                cases += 1
    # Full long-prefix ties force every incoming block through the same bins.
    for k in (512, 2048):
        assert select([1.0] * 131072, k) == list(range(131072 - k, 131072))
        cases += 1
    for x in (math.nan, math.inf, -math.inf):
        try:
            select([x], 512)
        except ValueError:
            continue
        raise AssertionError("nonfinite score accepted")

    for k, burst, period, lines, expected, interval in (
        (512, 5, 32, 17, 2288, 3266), (2048, 4, 16, 33, 7664, 8192)
    ):
        gaps = [pop_cycle(j + k, burst, period) - pop_cycle(j, burst, period)
                for j in range(burst)]
        assert reduction_cycles(k) == expected < min(gaps) == interval
        # Credits reserved at final issue, last pop at +32+burst, reusable next edge.
        assert burst * math.ceil((32 + burst + 1) / period) <= 16
        assert 7 * lines <= 256
        assert 2 * lines + 640 + 8 <= 6 * 32 * period // burst
    payload = 16*64*72 + 8*32*132 + 3*8192*8 + 16*4*64*2 + 16*16*4
    assert payload * ENGINES == 5202 * 1024
    assert 97936 + 2*16*584 > 101376
    assert 4*512*(4 + 4*512) == 4*1024**2 + 8192
    assert 4 * 128 < 2048 == 4 * 512 == 16 * 128
    assert 2048 * (4 + 4 * 2048) == 16 * 1024**2 + 8192
    scan_share = 16 * 32 * 13801 // 4 * 3 // 12  # MB/s
    assert scan_share == 441632
    assert 68 * 5 / 32 * ENGINES * MHZ * 0.82 < scan_share < 68 * 5 / 32 * ENGINES * MHZ
    assert 1152 + 3*640 + 238 + 640 + 8 + 2*reduction_cycles(512) + 2100 + 640 + 48 <= TILE_OVERHEAD
    # One slot serializes all consumers and scans, even with idle engines.
    slow = [1000000] * 8
    serial = screen(131072, 1, 128, slow, 1, slots=1)
    pooled = screen(131072, 1, 128, slow, 1)
    first_group = 7 + 32 * math.ceil((131072 - 1024 + 128) / 4 / 5) + TILE_OVERHEAD
    assert pooled == first_group + len(slow) + sum(slow) < serial
    # Four group slots admit more tiles than the old serial producer.
    for size in (128, 512):
        fg = [0] * (1024 // size)
        for length in (131072, 524288):
            fast = screen(length, 1, size, fg, 1.0)
            assert fast < screen(length, 1, size, fg, 1.0, burst=4, slots=2,
                                 serial_groups=True, overhead=0)
            assert fast < screen(length, 1, size, fg, 0.8)
    return cases


def required_percent(ratio, target):
    """Least whole percent meeting the target at unchanged foreground cost."""
    if ratio(1) < target:
        return "unreachable"
    low, high = 1, 100
    while low < high:
        mid = (low + high) // 2
        if ratio(mid / 100) >= target:
            high = mid
        else:
            low = mid + 1
    return f"{high}%"


def compare(data):
    """Use measured whole-graph medians and serial kernel spans only as inputs."""
    print("batch context_k group whole_ms old_ideal_x pooled128_x revised_x at80_x stress_x issue_for_1.7x")
    for batch in (1, 32):
        for context in (128, 512):
            name = f"b{batch}-h{context}k-q1024"
            point = json.loads((data / (name + ".json")).read_text())
            fixture = (point["batch"], point["length"], point["rows_per_request"])
            if fixture != (batch, context * 1024, 1024):
                raise ValueError(f"fixture mismatch: {name}")
            whole = [r["whole"] for r in point["rounds"]]
            base = median(x["full_us"] for x in whole)
            prep = median(x["full_us"] - x["tail_us"] for x in whole)
            with (data / (name + "-trace.csv")).open(newline="") as f:
                trace = list(csv.DictReader(f))
            for group in (128, 512):
                rows = [v for v in trace if v["mode"] == f"serial{group}"]
                if [int(v["first_row"]) for v in rows] != list(range(0, batch*1024, group)):
                    raise ValueError(f"incomplete trace: {name}, group {group}")
                durations = []
                for row in rows:
                    mapping = int(row["map_end_ns"]) - int(row["map_start_ns"])
                    attention = int(row["output_ready_ns"]) - int(row["attention_start_ns"])
                    if min(mapping, attention) <= 0:
                        raise ValueError(f"invalid consumer timing: {name}, group {group}")
                    durations.append(mapping + attention)

                def ratio(eff, slowdown=1.0, **options):
                    fg = [2*LAUNCH + math.ceil(ns * MHZ * slowdown / 1000) for ns in durations]
                    tail = screen(context*1024, batch, group, fg, eff, **options)
                    return base / (prep + (LAUNCH + tail) / MHZ)

                old = ratio(1, burst=4, slots=2, serial_groups=True, overhead=0)
                values = [old, ratio(1, burst=4), ratio(1), ratio(.8), ratio(.8, 1.2)]
                print(batch, context, group, f"{base/1000:.3f}", *(f"{v:.3f}" for v in values),
                      required_percent(ratio, 1.7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-data", type=Path, help="local E3 data directory with timing JSON and trace CSV")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with Python assertions enabled")
    print(f"Passed {checks()} finite selector cases, nonfinite rejection and static budget checks.")
    if args.e3_data:
        compare(args.e3_data)
