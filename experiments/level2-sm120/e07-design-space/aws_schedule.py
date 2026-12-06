#!/usr/bin/env python3
"""Static resource and timing checks for the four-row CSA schedule in PR 31."""

import argparse
import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path
from statistics import median

SMS, MHZ = 170, 2895
BATCH, QUERIES, HISTORY = 32, 1024, 512 * 1024
ROWS = BATCH * QUERIES
GROUPS = HISTORY // 4 // 8  # Upper envelope, mask individual causal ends.
WAVES, LAST = divmod(ROWS, 4 * SMS)
PANEL = ("K16",) * 128 + ("K32",) * 56 + ("K16",) * 16
PANELS = 2 * 10  # Two 32-head passes, ten 64-entry panels per pass.
INTERVAL = {"K64": 16, "K16": 32, "K32": 16}
ATTN = sum(INTERVAL[op] for op in PANEL) * PANELS
SETUP, DRAIN, LAUNCH = 12288, 13312, 5500
KEY_BYTES = 68
CHUNK = 128 * KEY_BYTES
SMALL_CHUNK = 64 * KEY_BYTES
KEY_SECTORS = 47  # Useful 32-byte sectors per eight core cycles in the compact design.
RESPONSE = 1024  # Additional service allowance at a transfer deadline.
PEAK_GBS = 16 * 32 * 13.801 / 4  # Useful 32-byte sectors at the staged clock.
TARGET = 1.7


def reservations():
    """A 32-head pass spends 2,040 rounds on ten panels."""
    for _ in range(8):
        yield from [()] * 360
        for panel in range(10):
            for i in range(0, 128, 2):
                yield PANEL[i:i + 2]
            yield from [()] * 32
            for i in range(128, 200, 2):
                yield PANEL[i:i + 2]
            yield from [()] * (20 if panel < 9 else 180)
    yield from [()] * (GROUPS - 8 * 2040)


def check_wave(width, mixed, ready_times=None):
    """Check one physical unit's grants and the shared epilogue and selector.

    The four units have identical calendars, each covering 16 distinct heads.
    Half-open intervals include the last read. Reuse follows on the next edge.
    """
    clock = next_issue = next_k32 = epilogue = selector = 0
    banks = [0] * 4
    partial_ready = [0] * 4
    collect = [[0, 0] for _ in range(width)]
    counts = dict.fromkeys(INTERVAL, 0)

    def issue(t, op):
        nonlocal next_issue, next_k32
        assert t >= next_issue
        if op == "K32":
            assert t >= next_k32
            next_k32 = t + 32
        next_issue = t + INTERVAL[op]
        counts[op] += 1

    for group, slots in enumerate(reservations()):
        if not mixed:
            slots = ()
        for row in range(0, width, 2):
            pair = min(2, width - row)
            for step in (0, 1):
                for lane in range(pair):
                    edge = clock + 32 * step + 16 * lane
                    index = row + lane
                    if step == 0:
                        assert edge >= banks[index]
                        partial_ready[index] = edge + 25
                    else:
                        assert edge >= partial_ready[index]
                        read = max(edge + 26, epilogue)
                        epilogue = banks[index] = read + 32
                        # One row hands off eight scores in order. Include pipeline
                        # drain and a four-cycle, two-tuple-per-cycle write burst.
                        block, offset = divmod(group, 64)
                        ready = epilogue + 16
                        if ready_times is not None:
                            ready_times[index].append(ready + 4)
                        if offset == 0:
                            assert ready >= collect[index][block % 2]
                        if offset == 63:
                            selector = max(selector, ready + 4) + 1536
                            collect[index][block % 2] = selector
                    issue(edge, "K64")
            if width == 4:
                clock += 64
                if slots:
                    op = slots[row // 2]
                    issue(clock, op)
                    clock += INTERVAL[op]
            else:
                for i, op in enumerate(slots):
                    issue(clock + 48 + 32 * i, op)
                clock += 112
    assert counts["K64"] == 2 * GROUPS * width
    for op in ("K16", "K32"):
        assert counts[op] == (4 * PANELS * PANEL.count(op) if mixed else 0)
    assert next_issue <= clock and selector + width * 128 <= clock + DRAIN
    return clock


def check_resources():
    assert (WAVES, LAST, GROUPS) == (48, 128, 16384)
    assert (PANEL.count("K16"), PANEL.count("K32"), ATTN) == (144, 56, 110080)
    assert 4 * (5 * 256 + 4 * 32 + 128) < 64 * 128
    assert 2 * 4 * 1536 + 512 + 512 <= DRAIN
    assert 384 * 168 <= 65536 < 512 * 168
    assert 2 * 64 * 584 <= 97936 <= 101376 < 2 * 64 * 584 + 32768
    assert 32 * 512 * (2 + 4) // (8 * 32 * 4) == 96
    assert 4 * 16 * 8 * 4 == 2048  # One accumulator bank.
    assert ceil(544 / 64) <= 16  # Next Q half and entire broadcast group on separate ports.
    assert 64 * (576 // 32 + 1 + 1) * 32 == 40 * 1024  # One page lookup per entry.
    assert 96 * 32 / RESPONSE >= 41 * 1024 / (152 * 112)
    assert 3 * CHUNK == 26112
    assert 360 + 9 * 152 + 132 + 180 == 2040
    assert 74 + 9 * 41 + 4 + 33 == 480
    assert all(streams_for(w, 4) == 43 for w in range(WAVES))
    assert streams_for(WAVES, 4) == 32
    assert check_wave(4, False) == GROUPS * 128
    assert check_wave(4, True) == GROUPS * 128 + 4 * ATTN
    assert check_wave(1, True) == GROUPS * 112


def check_control(root):
    """Optional cross-check from one archived two-CTA, one-query E4 control."""
    lines = (root / "attention_sim.3.sm_120a.ptx").read_text().splitlines()
    totals = {"k16": 0, "k32": 0}
    assert json.loads((root / "score.json").read_text())["ctas"] == 2
    for record in (root / "gpgpu_inst_stats.txt").read_text().splitlines():
        fields = record.split()
        if fields[:1] != ["attention_sim.3.sm_120a.ptx"]:
            continue
        inst = lines[int(fields[1]) - 1]
        if "mma.sync." in inst:
            op = next(k for k in totals if "m16n8" + k + "." in inst)
            totals[op] += int(fields[3])
    for op, lanes in totals.items():
        assert lanes == 32 * 4 * PANELS * PANEL.count(op.upper())
    print("Control warp MMAs per row", {k: n // 32 for k, n in totals.items()})


@dataclass(frozen=True)
class Baseline:
    full: float
    tail: float
    prep: float
    attention: float


def load_e3(root):
    stem = "b32-h512k-q1024"
    case = json.loads((root / (stem + ".json")).read_text())
    assert (case["batch"], case["length"], case["rows_per_request"]) == (BATCH, HISTORY, QUERIES)
    env = case["environment"]
    assert env["sms"] == SMS and "5090" in env["gpu"] and env["sm"] == [12, 0]
    assert "whole" in case["checked_modes"]
    rows = [r["whole"] for r in case["rounds"]]
    assert len(rows) == 21 and all(r["full_us"] > r["tail_us"] > 0 for r in rows)
    with (root / (stem + "-trace.csv")).open() as f:
        whole, = [r for r in csv.DictReader(f) if r["mode"] == "whole"]
    attention = (int(whole["output_ready_ns"]) - int(whole["attention_start_ns"])) / 1e6
    assert 0 < attention < median(r["tail_us"] for r in rows) / 1000
    return Baseline(median(r["full_us"] for r in rows) / 1000,
                    median(r["tail_us"] for r in rows) / 1000,
                    median(r["full_us"] - r["tail_us"] for r in rows) / 1000,
                    attention)


@lru_cache(None)
def streams_for(wave, fanout):
    """Count aligned multicast groups. A new request starts a new group."""
    width, active = (1, LAST) if wave == WAVES else (4, SMS)
    groups = set()
    for i in range(active):
        request, pos = divmod(wave * 4 * SMS + i * width, QUERIES)
        assert pos + width <= QUERIES
        groups.add((request, pos // (width * fanout)))
    return len(groups)


def split_service(size, sectors):
    """Allow seven cycles to align to the next eight-cycle service window."""
    if sectors <= 0:
        raise ValueError("no bandwidth left in the service window")
    return 7 + 8 * ceil(size / (32 * sectors)) + RESPONSE


def key_ready(streams, period):
    """Check service at steady state and lead from the last read to staging."""
    refill = split_service(streams * SMALL_CHUNK, KEY_SECTORS)
    # Pipelined responses. One edge for release and nine cycles for staging.
    ready = 1 + refill + 9
    if refill - RESPONSE > period or ready > 3 * period:
        raise ValueError("compact Key refill misses the reuse deadline")
    return ready


def pass_cycles(width, streams, consumers, rate, compact=False):
    """Enforce per-pass deadlines for Q + first panel, lookahead and output."""
    def stage(rounds, kib, grants):
        tensor = rounds * (128 if width == 4 else 112)
        if width == 4 and grants:
            tensor += ATTN // PANELS
        foreground = consumers * kib * 1024
        if compact:
            # Key refills have a fixed reservation and separate deadlines.
            sectors = int(rate / 4) - (KEY_SECTORS if streams else 0)
            return max(tensor, split_service(foreground, sectors))
        traffic = streams * rounds * 8 * KEY_BYTES + foreground
        return max(tensor, ceil(traffic / rate) + RESPONSE)

    return (stage(360, 74, False) + 9 * stage(152, 41, True)
            + stage(132, 4, True) + stage(180, 33, False))


def elapsed(base, efficiency=1.0, fanout=4, bandwidth=0.8, attention_scale=1.0,
            overlap_setup=True, *, compact=False):
    """Charge each phase separately. Never discount preparation or omit the drain."""
    if not (0 < efficiency <= 1 and 0 < bandwidth <= 1 and 1 <= fanout <= 8
            and attention_scale > 0):
        raise ValueError("invalid service assumption")
    rate = PEAK_GBS * bandwidth * 1000 / MHZ  # bytes per core cycle
    if compact and fanout != 4:
        raise ValueError("compact Key reservation requires four-way multicast")
    row_floor = ceil(base.attention * 1000 * MHZ * SMS / ROWS * attention_scale)
    total = LAUNCH
    for wave in range(WAVES + 1):
        end = wave == WAVES
        width, active = (1, LAST) if end else (4, SMS)
        streams = streams_for(wave, fanout)
        if compact:
            key_ready(streams, 8 * (112 if end else 128))
            setup_bytes = active * width * (4608 + 128) + streams * 4 * SMALL_CHUNK
            setup = max(SETUP, split_service(setup_bytes, int(rate / 4)))
        else:
            setup_bytes = active * width * (4608 + 128) + streams * 3 * CHUNK
            setup = max(SETUP, ceil(setup_bytes / rate) + RESPONSE)
        # Once operands retire, the next tile can fill Q/Key banks while
        # the preceding selector drains. The first fill and last drain are exposed.
        if wave and overlap_setup:
            total += max(DRAIN, 128 + setup)
        else:
            total += setup + (DRAIN if wave else 0)

        previous = 4 if wave else 0
        calendar = GROUPS * 112 if end else GROUPS * 128 + previous * ATTN
        # Reserve continuous Key service even for chunks prefetched at setup.
        if previous:
            extra = max(64 * (112 if end else 128), ceil(streams * 64 * 8 * KEY_BYTES / rate))
            service = 8 * pass_cycles(width, streams, SMS, rate, compact) + extra
        else:
            service = ceil(streams * GROUPS * 8 * KEY_BYTES / rate)
        total += max(calendar, previous * row_floor, service)
        # Unhidden bubbles are distinct from bandwidth and attention floors.
        total += ceil(calendar * (1 / efficiency - 1))

    total += DRAIN
    total += max(2 * pass_cycles(1, 0, LAST, rate, compact), row_floor)
    return total


def report(base):
    groups = sum(((HISTORY - QUERIES + i + 1) // 4 + 7) // 8 for i in range(QUERIES))
    pool = (32 * groups * BATCH + ROWS * ATTN) / SMS
    limit = (base.full / TARGET - base.prep) * MHZ * 1000
    print("Whole E3 medians and trace in ms", base)
    print(f"Tail budget {limit:.2f} cycles, pooled tensor floor {pool:.2f} before launch")
    print(f"Shared-service ceiling {base.full / (base.prep + (pool + LAUNCH) / MHZ / 1000):.5f}x")
    print("efficiency fanout BW_fraction attention_scale cycles tail_ms full_ms tail_ratio full_ratio")
    for args in [(1, 4, .8, 1), (.995, 4, .8, 1), (.99, 4, .8, 1), (.9899, 4, .8, 1),
                 (.98, 4, .8, 1),
                 (.95, 4, .8, 1), (.9, 4, .8, 1), (1, 2, .8, 1), (1, 1, .8, 1),
                 (1, 4, .7, 1), (1, 4, .8, 1.3), (.95, 2, .7, 1.3)]:
        cycles = elapsed(base, *args)
        tail = cycles / MHZ / 1000
        full = base.prep + tail
        print(*args, cycles, f"{tail:.6f} {full:.6f} {base.tail/tail:.5f} {base.full/full:.5f}")
    serial = elapsed(base, overlap_setup=False)
    print(f"Serialized setup {serial} cycles, {base.full / (base.prep + serial / MHZ / 1000):.5f}x")
    for fanout in (1, 2, 3, 4, 8):
        if elapsed(base, 1, fanout) >= limit:
            print(f"fanout {fanout} fails even at 100%")
            continue
        lo, hi = 0, 10000
        while hi - lo > 1:
            bp = (lo + hi) // 2
            if elapsed(base, bp / 10000, fanout) < limit:
                hi = bp
            else:
                lo = bp
        print(f"fanout {fanout} first passing efficiency {hi/100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-data", type=Path, help="E3 data directory with whole-batch JSON and trace CSV")
    parser.add_argument("--control", type=Path, help="optional archived one-query E4 control directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the static checks")
    check_resources()
    print("A-WS grant, bank and selector checks passed")
    if args.control:
        check_control(args.control)
    if args.e3_data:
        report(load_e3(args.e3_data))
