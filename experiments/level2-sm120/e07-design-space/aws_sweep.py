#!/usr/bin/env python3
"""Size a conditional RTX 5090 scan schedule and separate its service ceilings."""

import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from aws_schedule import DRAIN, HISTORY, KEYS, PERIOD, QUERY_COUNT, RING, ROWS, visibility
from aws_storage import JOB, K

SMS, BATCH, LAUNCH = 170, 32, 5500
RESPONSE = 1024
DEFAULT_GBS = 0.8 * 1766.528
GROUPS = HISTORY // 4 // KEYS


def refill(sms, period=PERIOD):
    """No cache discount. Each unicast response carries eight value lines and scales."""
    demand = [0] * period
    for sm in range(sms):
        for beat in range(9):
            demand[(3 * sm + 8 + 16 * beat) % period] += 4 if beat < 8 else 2
    assert sum(demand) == 34 * sms
    doubled = demand * 2
    return max(demand), max(sum(doubled[t:t+8]) for t in range(period))


def wave(active, sectors):
    """Return a conservative synchronous wave with separate setup and export."""
    peak, _ = refill(active)
    if sectors < peak:
        raise ValueError(f"Key calendar requires {peak} sectors/cycle, offered {sectors}")
    # Each SM takes one 128 B line per visit. The 16-cycle minimum spacing
    # allows split-plane packing at setup or two winner reads at export.
    visit = max(16, ceil(active / (sectors // 4)))
    setup_lines = ROWS * (36 + 1) + RING * 9
    export_lines = ROWS * K * 4 // 128 + 1
    setup = RESPONSE + setup_lines * visit + PERIOD
    export = export_lines * visit + RESPONSE
    return setup + 3 * (active - 1) + GROUPS * PERIOD + DRAIN + export


def batch(sectors, lost_frames=0):
    """Charge lost physical issue windows explicitly, once per wave."""
    tiles = BATCH * QUERY_COUNT // ROWS
    waves = [min(SMS, tiles - t) for t in range(0, tiles, SMS)]
    assert waves == [170] * 24 + [16]
    assert (RING - 2) * PERIOD >= RESPONSE
    cycles = LAUNCH + sum(wave(n, sectors) + lost_frames * PERIOD for n in waves)
    useful = 0
    for tile in range(tiles):
        start = HISTORY - QUERY_COUNT + (tile * ROWS) % QUERY_COUNT
        counts = visibility(start)
        assert max(counts) <= GROUPS * KEYS
        useful += sum(counts)
    # Include masked lanes, inactive SMs, and fixed costs in the denominator.
    active = tiles * GROUPS * PERIOD
    assert useful == sum((q + 1) // 4 for q in range(HISTORY - QUERY_COUNT, HISTORY)) * BATCH
    return cycles, active / (cycles * SMS), 4 * useful / (cycles * SMS)


def e3_proxy(root, scan_ms):
    """Preserve native preparation and the post-index part of a separate replay."""
    stem = "b32-h512k-q1024"
    case = json.loads((root / (stem + ".json")).read_text())
    assert (case["batch"], case["length"], case["rows_per_request"]) == (BATCH, HISTORY, QUERY_COUNT)
    assert case["environment"]["sms"] == SMS and "5090" in case["environment"]["gpu"]
    assert "whole" in case["checked_modes"]
    samples = [r["whole"] for r in case["rounds"]]
    assert len(samples) == 21 and all(s["full_us"] > s["tail_us"] > 0 for s in samples)
    full = median(s["full_us"] for s in samples) / 1000
    prep = median(s["full_us"] - s["tail_us"] for s in samples) / 1000
    with (root / (stem + "-trace.csv")).open() as f:
        trace, = [r for r in csv.DictReader(f) if r["mode"] == "whole"]
    assert int(trace["attention_start_ns"]) >= int(trace["ids_ready_ns"])
    post = (int(trace["output_ready_ns"]) - int(trace["ids_ready_ns"])) / 1e6
    assert 0 < post < full - prep
    trial = prep + scan_ms + post
    print("E3 proxy only, full baseline, prep, modeled scan, traced remainder, sum (ms), ratio")
    print(full, prep, scan_ms, post, trial, full / trial)


def report(mhz, gbs, data):
    peak, window = refill(SMS)
    assert (peak, window) == (14, 94)
    four_row_peak, four_row_window = refill(SMS, PERIOD // 2)
    sectors = int(gbs * 1000 / (32 * mhz))
    print("Key delivery, SM MHz, offered GB/s, whole sectors/cycle", mhz, gbs, sectors)
    print("Eight-row peak sectors in one/eight cycles", peak, window)
    print("Four-row peak sectors under the same SM phasing", four_row_peak, four_row_window)
    print("Steady-state bounds in scores per SM-cycle, ignoring other bottlenecks")
    for rows in (2, 4, 8):
        required = SMS * mhz / 1000 * 68 / (4 * rows)
        print("Rows, Key GB/s at peak, bandwidth ceiling", rows, required, 0.25 * gbs / required)
    for width in (8, 12, 16, 24):
        print("FP32 head values per cycle, reduction ceiling", width, width / 64)
    print("Selector ceiling", K / JOB)
    try:
        cycles, _, _ = batch(sectors)
    except ValueError as exc:
        print("Fixed calendar unavailable.", exc)
        return
    print("Lost frames per wave, scan cycles, ms, reserved fraction, useful fraction")
    for lost in (0, GROUPS // 64, GROUPS // 16, GROUPS // 4):
        elapsed, reserved, useful = batch(sectors, lost)
        assert 0 < useful < reserved < 1
        print(lost, elapsed, elapsed / (1000 * mhz), reserved, useful)
    if data:
        e3_proxy(data, cycles / (1000 * mhz))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mhz", type=float, default=2895, help="assumed sustained clock")
    cli.add_argument("--useful-gbs", type=float, default=DEFAULT_GBS, help="guaranteed useful service")
    cli.add_argument("--e3-data", type=Path, help="optional archived E3 data directory")
    args = cli.parse_args()
    if not __debug__ or not all(isfinite(v) and v > 0 for v in (args.mhz, args.useful_gbs)):
        cli.error("enable assertions and provide positive finite service parameters")
    report(args.mhz, args.useful_gbs, args.e3_data)
