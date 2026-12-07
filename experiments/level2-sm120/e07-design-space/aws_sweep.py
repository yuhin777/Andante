#!/usr/bin/env python3
"""Project a cached B32 CSA operator using a single-panel unicast service proxy."""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil, isfinite
from pathlib import Path

from aws_evidence import (BATCH, GROUPS, PANEL_CONTROLS, QUERIES, SMS, anchors, backlog,
                          joint_cycles, load, long_cycles)
from aws_pair import LIMIT
from aws_schedule import (HISTORY, II, KEY_BEATS, KEYS, PERIOD, QUERY_COUNT, RING, ROW, ROWS,
                          capacity, check_config, drain_cycles, visibility)
from aws_storage import K

LAUNCH, RESPONSE = 5500, 1024
DEFAULT_GBS = 0.8 * 1766.528
DEFAULT_SAVING = 0.35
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
    """Measured R8/D6 cycle proxies. Only the joint term includes paced Attention."""

    solo: float
    long_mixed: float
    joint: float


@dataclass(frozen=True)
class Wave:
    active: int   # Readers with work
    paired: int   # Readers with a live peer
    valid: int    # Total queries consumed by the following wave or drain
    busiest: int  # Queries on the busiest consumer SM


@lru_cache(None)
def waves(rows=ROWS):
    """Assign adjacent tiles of each request to a pair, reserving even empty peers."""
    check_config(rows, RING)
    assert SMS % 2 == 0
    pairs = []
    for start in range(0, QUERY_COUNT, 2 * rows):
        for _ in range(BATCH):
            left = min(rows, QUERY_COUNT - start)
            right = min(rows, max(0, QUERY_COUNT - start - rows))
            pairs.append((left, right))
    grid = []
    for i in range(0, len(pairs), SMS // 2):
        wave = pairs[i:i + SMS // 2]
        tiles = [n for pair in wave for n in pair if n]
        grid.append(Wave(len(tiles), 2 * sum(b > 0 for _, b in wave), sum(tiles), max(tiles)))
    assert sum(w.valid for w in grid) == QUERIES
    assert sum(w.active for w in grid) == BATCH * ceil(QUERY_COUNT / rows)
    return tuple(grid)


WAVES = tuple(w.active for w in waves())


def schedule(rows=ROWS):
    """Check the causal work and all valid row assignments, including a short peer."""
    assigned = set()
    visible = 0
    for start in range(0, QUERY_COUNT, 2 * rows):
        for request in range(BATCH):
            for tile in (start, start + rows):
                count = min(rows, QUERY_COUNT - tile)
                if count <= 0:
                    continue
                counts = visibility(HISTORY - QUERY_COUNT + tile, count)
                assert 0 < max(counts) <= GROUPS * KEYS
                visible += sum(counts)
                for offset in range(count):
                    row = request, tile + offset
                    assert row not in assigned and row[1] < QUERY_COUNT
                    assigned.add(row)
    assert len(assigned) == QUERIES == sum(w.valid for w in waves(rows))
    assert visible == BATCH * sum((q + 1) // 4 for q in range(HISTORY - QUERY_COUNT, HISTORY))
    return visible


def refill_peaks(rows=ROWS):
    """Peak Key sectors at the SM endpoints. Whole-frame stalls retain phase."""
    period = ROW * rows
    demand = [0] * period
    for sm in range(SMS):
        for beat in range(KEY_BEATS):
            edge = (3 * sm + 8 + II * beat) % period
            demand[edge] += 4 if beat < KEY_BEATS - 1 else 2
    assert sum(demand) * 32 == SMS * KEY_BYTES
    doubled = demand * 2
    return max(demand), max(sum(doubled[t:t + 8]) for t in range(period))


def overhead(active, gbs, mhz, rows=ROWS, slots=RING):
    """No overlap credit for setup, response allowance, selector drain or publication."""
    lines = int(gbs * 1000 / (128 * mhz))
    if not lines:
        raise ValueError("setup needs at least one 128-byte line per cycle")
    visit = max(16, ceil(active / lines))
    setup = rows * 37 + slots * KEY_BEATS
    export = rows * K * 4 // 128 + 1
    period = ROW * rows
    return 2 * RESPONSE + (setup + export) * visit + period + (period - 1) + drain_cycles(rows)


def project(ref, service, gbs=DEFAULT_GBS, start=32, hold=0, contention=1.0, disjoint=False,
            *, rows=ROWS, slots=RING, key_saving=DEFAULT_SAVING, mixed_slowdown=0):
    """Use one maximum per wave. The caller supplies the selected panel's anchor."""
    check_config(rows, slots)
    assert start in (0, 32, 128) and hold >= 0 and contention >= 1
    assert 0 <= key_saving <= 0.5 and isfinite(mixed_slowdown) and mixed_slowdown >= 0
    assert all(isfinite(x) and x > 0 for x in (gbs, ref.mhz, service.solo, service.long_mixed))
    assert isfinite(service.joint) and service.joint >= 0
    freq = ref.mhz * 1000  # cycles/ms
    period = rows * ROW
    # Transfer the R8 service per row. Shorter refill windows have no measured
    # stall correction. A slowdown affects only the paced single-panel proxy.
    solo = max(SCAN, service.solo) * rows / ROWS
    mixed_proxy = max(SCAN, service.long_mixed, service.joint * (1 + mixed_slowdown)) * rows / ROWS

    def consumer(valid):
        # Both ranks and winners use the private bank. The CTA gets every slot.
        standalone = ceil(ref.consumer_ms * freq * SMS * valid / QUERIES)
        return max(standalone, valid * ATTN_MMA, valid * ATTN_LINES)

    def source(nbytes):
        return nbytes * ref.mhz / (1000 * gbs)

    grid = waves(rows)
    first = mixed = overhead_cycles = paired_waves = 0
    steady = None
    previous = None
    for wave in grid:
        overhead_cycles += overhead(wave.active, gbs, ref.mhz, rows, slots)
        paired_waves += int(wave.paired > 0)
        # Only readers with a peer can avoid source bytes in this sensitivity.
        # All readers receive the full independent payload at the SM endpoint.
        saving = 0 if disjoint else wave.paired * key_saving
        key = (wave.active - saving) * GROUPS * KEY_BYTES
        if previous is None:
            first = ceil(max(solo, source(key)))
        else:
            # The proxy includes mapping, retries, priming and segmented CTA tails.
            body = ceil(max(mixed_proxy, consumer(previous.busiest) * contention,
                            source(key + previous.valid * ATTN_BYTES)))
            mixed += body
            if wave.paired == SMS and previous.valid == SMS * rows:
                steady = body
        previous = wave
    tail = max(consumer(previous.busiest), ceil(source(previous.valid * ATTN_BYTES)))
    parts = {"launch": LAUNCH, "setup_drain_export": overhead_cycles, "first_scan": first,
             "mixed": mixed, "start_delay": paired_waves * start * period,
             "extra_gate_wait": paired_waves * hold * period, "final_consumer": tail}
    total = ref.fixed_ms + sum(parts.values()) / freq
    key = SMS * GROUPS * KEY_BYTES
    attn = SMS * rows * ATTN_BYTES
    assert steady is not None
    return dict(cycles=parts, operator_ms=total, speedup=ref.native_ms / total,
                standalone_consumer_cycles=consumer(rows), steady_cycles=steady,
                delivered_GBs=(key + attn) * ref.mhz / (1000 * steady),
                required_key_saving=max(0.0, (key + attn - gbs * 1000 * steady / ref.mhz) / key))


def panel_comparison(single, double, point, gbs, rows, slots, key_saving):
    """Hold the mixed proxy fixed first, then stress its transfer to two panels."""
    def at(ref, slowdown=0):
        return project(ref, point, gbs, rows=rows, slots=slots, key_saving=key_saving,
                       mixed_slowdown=slowdown)

    one, two = at(single), at(double)
    gain = sum(one["cycles"].values()) - sum(two["cycles"].values())
    return dict(single=one, double=two, break_even_cycles_per_mixed_wave=gain / (len(waves(rows)) - 1),
                break_even_mixed_fraction=gain / two["cycles"]["mixed"],
                double_by_mixed_slowdown={str(f): at(double, f) for f in (0.01, 0.02, 0.05, 0.10)})


def compare(ref, joint, long, gbs, *, rows=ROWS, slots=RING, key_saving=DEFAULT_SAVING,
            mixed_slowdown=0):
    def at(g):
        return Service(long[g, 0], long[g, 1], joint[g])

    def price(service, **options):
        return project(ref, service, gbs, rows=rows, slots=slots, key_saving=key_saving,
                       mixed_slowdown=mixed_slowdown, **options)

    # Timed starts are distinct from the circular offsets in the replay.
    point = at(32)
    gaps = sorted(g for g in joint if 0 <= g <= LIMIT and (g, 1) in long and (g, 0) in long)
    assert {0, 32, 128, LIMIT} <= set(gaps)
    envelope = Service(max(long[g, 0] for g in gaps), max(long[g, 1] for g in gaps),
                       max(joint[g] for g in gaps))
    cases = {
        "nominal": price(point),
        "aligned": price(at(0), start=0),
        "delayed_128": price(at(128), start=128),
        "through_limit": price(envelope),
        "extra_64_frames": price(envelope, hold=64),
        "consumer_stress": price(envelope, contention=4 / 3),
        "disjoint": price(Service(long[-1, 0], long[-1, 1], 0), disjoint=True),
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
    cli.add_argument("--rows", type=int, default=ROWS, help="active rows per full tile (4 to 8, default 8)")
    cli.add_argument("--slots", type=int, default=RING, help="active Key slots (4 to 6 subject to row cadence, default 6)")
    cli.add_argument("--panels", type=int, default=2, choices=PANEL_CONTROLS,
                     help="CTA KV panels (default 2). All winner slices stay private")
    cli.add_argument("--key-saving", type=float, default=DEFAULT_SAVING,
                     help="assumed fraction of paired Key bytes avoided at the source (0 to 0.5)")
    cli.add_argument("--mixed-slowdown", type=float, default=0,
                     help="fractional increase of the paced joint bound before taking the maximum")
    args = cli.parse_args()
    if not __debug__ or not isfinite(args.useful_gbs) or args.useful_gbs <= 0:
        cli.error("enable assertions and provide positive finite source service")
    if not 0 <= args.key_saving <= 0.5 or not isfinite(args.mixed_slowdown) or args.mixed_slowdown < 0:
        cli.error("require a Key saving in [0, 0.5] and a nonnegative finite mixed slowdown")
    rows, slots = args.rows, args.slots
    try:
        check_config(rows, slots)
    except ValueError as error:
        cli.error(str(error))
    period = ROW * rows
    grid = waves(rows)
    result = dict(hardware_per_sm=capacity(), rows=rows, slots=slots, panels=args.panels,
                  key_saving=args.key_saving,
                  mixed_slowdown=args.mixed_slowdown, visible_pairs=schedule(rows),
                  waves=[w.active for w in grid], wave_layout=[asdict(w) for w in grid],
                  useful_GBs=args.useful_gbs, ideal_scan_cycles=GROUPS * period,
                  first_deposit_cycles=(slots - 2) * period + 8, stage_deadline_cycles=(slots - 1) * period,
                  attention_mma_cycles=rows * ATTN_MMA, key_sectors_peak_1_and_8_cycles=refill_peaks(rows),
                  key_bytes_per_sm=GROUPS * KEY_BYTES, attention_bytes_per_sm=ATTN_BYTES * rows,
                  panel_control=PANEL_CONTROLS[args.panels][0],
                  joint_proxy="R8/D6 single-panel circular-offset unicast replay",
                  transfer_only=(rows, slots, args.panels) != (ROWS, RING, 1))
    if args.fixed:
        grid = backlog(args.fixed)
        result["passed_all_layouts"] = [g for g, checks in grid.items() if all(checks)]
        result["failed_any_layout"] = [g for g, checks in grid.items() if not all(checks)]
    inputs = (args.e1, args.panel, args.joint, args.ready)
    if any(inputs) or args.e3_data:
        if not all(inputs):
            cli.error("calibration requires --e1, --panel, --joint and --ready together")
        e1, panel, joint = map(load, (args.e1, args.panel, args.joint))
        refs = {p: anchors(e1, panel, joint, args.e3_data, panels=p) for p in PANEL_CONTROLS}
        short, long = joint_cycles(joint), long_cycles(args.ready)
        for label, ref in refs[args.panels].items():
            report = compare(ref, short, long, args.useful_gbs, rows=rows, slots=slots,
                             key_saving=args.key_saving, mixed_slowdown=args.mixed_slowdown)
            point = Service(**report["nominal_cycles"])
            report["panel_comparison"] = panel_comparison(refs[1][label], refs[2][label], point,
                                                          args.useful_gbs, rows, slots, args.key_saving)
            result[label] = report
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
