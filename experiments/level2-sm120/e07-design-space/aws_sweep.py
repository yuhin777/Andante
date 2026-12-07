#!/usr/bin/env python3
"""Project one cached B32 CSA operator from independent unicast controls."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from pathlib import Path

from aws_evidence import BATCH, GROUPS, QUERIES, SMS, anchors, backlog, joint_cycles, load, long_cycles
from aws_pair import LIMIT, SLOTS
from aws_schedule import DRAIN, HISTORY, II, KEY_BEATS, KEYS, PERIOD, QUERY_COUNT, RING, ROWS, visibility
from aws_storage import K

LAUNCH, RESPONSE = 5500, 1024
DEFAULT_GBS = 0.8 * 1766.528
TILES = QUERIES // ROWS
WAVES = tuple(min(SMS, TILES - i) for i in range(0, TILES, SMS))
SCAN = GROUPS * PERIOD
KEY_BYTES = KEYS * 68
# Two passes over the retained-RoPE panel plus Q, O, LSE, ID and mapping traffic.
ATTN_BYTES = 2 * 640 * (576 + 32) + 2 * 64 * 512 * 2 + 64 * 4 + 13440
# K16 occupies 32 cycles. K32 dispatch costs 16, with 32 between K32 grants.
ATTN_MMA = max(11520 * 32 + 4480 * 16, 4480 * 32) // 4
# Two passes of ten panels per query. Charge 25% expansion for local service.
ATTN_LINES = ceil((256 + 20 * (224 + 84 + 126 + 36 + 16)) * 1024 * 1.25 / 128)


@dataclass(frozen=True)
class Service:
    solo: float
    long_mixed: float
    joint: float


def schedule():
    """Round-robin over requests, then advance by a pair of disjoint row tiles."""
    assert SMS % 2 == 0 and RING == SLOTS and QUERY_COUNT % (2 * ROWS) == 0
    assigned = set()
    visible = 0
    for pair in range(TILES // 2):
        request, tile = pair % BATCH, pair // BATCH
        for rank in (0, 1):
            start = (2 * tile + rank) * ROWS
            counts = visibility(HISTORY - QUERY_COUNT + start)
            assert 0 < max(counts) <= GROUPS * KEYS
            visible += sum(counts)
            for offset in range(ROWS):
                row = request, start + offset
                assert row not in assigned and row[1] < QUERY_COUNT
                assigned.add(row)
    assert len(assigned) == QUERIES
    assert visible == BATCH * sum((q + 1) // 4 for q in range(HISTORY - QUERY_COUNT, HISTORY))
    assert WAVES == (170,) * 24 + (16,)
    return visible


def refill_peaks():
    """Peak Key sectors at the SM endpoints. Whole-frame stalls retain phase."""
    demand = [0] * PERIOD
    for sm in range(SMS):
        for beat in range(KEY_BEATS):
            edge = (3 * sm + 8 + II * beat) % PERIOD
            demand[edge] += 4 if beat < KEY_BEATS - 1 else 2
    assert sum(demand) * 32 == SMS * KEY_BYTES
    doubled = demand * 2
    return max(demand), max(sum(doubled[t:t + 8]) for t in range(PERIOD))


def overhead(active, gbs, mhz):
    """No overlap credit for setup, response allowance, selector drain or publication."""
    lines = int(gbs * 1000 / (128 * mhz))
    if not lines:
        raise ValueError("setup needs at least one 128-byte line per cycle")
    visit = max(16, ceil(active / lines))
    setup = ROWS * 37 + RING * KEY_BEATS
    export = ROWS * K * 4 // 128 + 1
    return 2 * RESPONSE + (setup + export) * visit + PERIOD + (PERIOD - 1) + DRAIN


def project(ref, service, gbs=DEFAULT_GBS, start=32, hold=0, contention=1.0, disjoint=False):
    """Use competing bounds once per wave. Only exposed gate bubbles are additive."""
    assert 0 <= start <= LIMIT - RING and hold >= 0 and contention >= 1
    assert all(isfinite(x) and x > 0 for x in (gbs, ref.mhz, service.solo, service.long_mixed))
    freq = ref.mhz * 1000  # cycles/ms
    # A partial wave reduces aggregate bytes but leaves eight rows on its busiest SM.
    consumer = max(ceil(ref.consumer_ms * freq * SMS / TILES), ROWS * ATTN_MMA)
    winner_limited = ceil(ROWS * ATTN_LINES * 4 / 3)
    first = mixed = overhead_cycles = 0
    steady = None
    previous = 0
    for active in WAVES:
        overhead_cycles += overhead(active, gbs, ref.mhz)
        key = active * GROUPS * KEY_BYTES
        attn = previous * ROWS * ATTN_BYTES
        bounds = [SCAN, service.long_mixed if previous else service.solo]
        if previous:
            # The joint proxy already includes mapping, stalls, software priming
            # and segmented CTA tails. Never multiply it by a retry factor.
            bounds.extend((service.joint, consumer * contention, winner_limited))
        # With natural reuse, report the required savings rather than invent a hit
        # rate. Charge all Attention bytes to the source. The disjoint control
        # explicitly charges every Key as well.
        bounds.append((attn + (key if disjoint else 0)) * ref.mhz / (1000 * gbs))
        body = ceil(max(bounds))
        if active == previous == SMS:
            steady = body
        if previous:
            mixed += body
        else:
            first = body
        previous = active
    tail = max(consumer, ROWS * ATTN_LINES, ceil(previous * ROWS * ATTN_BYTES * ref.mhz / (1000 * gbs)))
    parts = {"launch": LAUNCH, "setup_drain_export": overhead_cycles, "first_scan": first,
             "mixed": mixed, "start_delay": len(WAVES) * start * PERIOD,
             "extra_gate_wait": len(WAVES) * hold * PERIOD, "final_consumer": tail}
    cycles = sum(parts.values())
    total = ref.fixed_ms + cycles / freq
    # Full grid of padded requests, independently delivered to all SMs.
    key = SMS * GROUPS * KEY_BYTES
    attn = SMS * ROWS * ATTN_BYTES
    assert steady is not None
    return dict(cycles=parts, operator_ms=total, speedup=ref.native_ms / total,
                standalone_consumer_cycles=consumer, steady_cycles=steady,
                delivered_GBs=(key + attn) * ref.mhz / (1000 * steady),
                required_key_saving=max(0.0, (key + attn - gbs * 1000 * steady / ref.mhz) / key))


def compare(ref, joint, long, gbs):
    def at(g):
        return Service(long[g, 0], long[g, 1], joint[g])

    # The nominal follower starts at group zero after a timed delay. Probe gaps
    # are circular offsets, so also test the entire measured operating interval.
    point = at(32)
    gaps = sorted(g for g in joint if 0 <= g <= LIMIT and (g, 1) in long and (g, 0) in long)
    assert {0, 32, 128, LIMIT} <= set(gaps)
    envelope = Service(max(long[g, 0] for g in gaps), max(long[g, 1] for g in gaps),
                       max(joint[g] for g in gaps))
    cases = {
        "nominal": project(ref, point, gbs),
        "aligned": project(ref, at(0), gbs, start=0),
        "delayed_128": project(ref, at(128), gbs, start=128),
        "through_limit": project(ref, envelope, gbs),
        "extra_64_frames": project(ref, envelope, gbs, hold=64),
        "consumer_port_stress": project(ref, envelope, gbs, contention=4 / 3),
        "disjoint": project(ref, Service(long[-1, 0], long[-1, 1], 0), gbs, disjoint=True),
    }
    # Converting an entire already-populated cache is optional. This is a
    # read-plus-write service estimate, not a timed pack kernel.
    conversion = LAUNCH / (ref.mhz * 1000) + 2 * BATCH * GROUPS * KEY_BYTES / (gbs * 1e6)
    return dict(reference=asdict(ref), nominal_cycles=asdict(point), envelope_cycles=asdict(envelope),
                gaps=gaps, cases=cases, repack_ms=conversion,
                speedup_with_repack=ref.native_ms / (cases["nominal"]["operator_ms"] + conversion))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("e1", "panel", "joint", "ready"):
        cli.add_argument("--" + name, type=Path, help="local " + name + " input")
    cli.add_argument("--fixed", nargs="+", type=Path, help="fixed-clock CSVs for the backlog check")
    cli.add_argument("--e3-data", type=Path, help="optional E3 replays and trace directory")
    cli.add_argument("--useful-gbs", type=float, default=DEFAULT_GBS, help="assumed useful source GB/s")
    args = cli.parse_args()
    if not __debug__ or not isfinite(args.useful_gbs) or args.useful_gbs <= 0:
        cli.error("enable assertions and provide positive finite source service")
    result = dict(visible_pairs=schedule(), waves=WAVES, useful_GBs=args.useful_gbs,
                  ideal_scan_cycles=SCAN, attention_mma_cycles=ROWS * ATTN_MMA,
                  key_sectors_peak_1_and_8_cycles=refill_peaks(),
                  key_bytes_per_sm=GROUPS * KEY_BYTES, attention_bytes_per_sm=ATTN_BYTES * ROWS)
    if args.fixed:
        grid = backlog(args.fixed)
        result["passed_all_layouts"] = [g for g, checks in grid.items() if all(checks)]
        result["failed_any_layout"] = [g for g, checks in grid.items() if not all(checks)]
    inputs = (args.e1, args.panel, args.joint, args.ready)
    if any(inputs) or args.e3_data:
        if not all(inputs):
            cli.error("calibration requires --e1, --panel, --joint and --ready together")
        joint = load(args.joint)
        refs = anchors(load(args.e1), load(args.panel), joint, args.e3_data)
        short, long = joint_cycles(joint), long_cycles(args.ready)
        for label, ref in refs.items():
            result[label] = compare(ref, short, long, args.useful_gbs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
