"""Compare the selected 512 Ki Andante-SM120 projections with RTX 5090 at B=8."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

from ceiling import (
    DISPATCH_US, OFFSETS, collect, group_counts, point, preparation_bytes, study, traffic_shares,
    validate, write_schedule,
)
from model.sm120.frontend.prefill import CIM_PROFILES
from model.sm120.prefill import Board, ROWS, compare_throughput

PROFILES = ("csa", "ernie", "kimi")
LENGTH = 524288
BATCH = 8
KEYS = [(name, offset) for name in PROFILES for offset in OFFSETS]


def replay(inputs, directory):
    """Only the nine nominal cells need scheduling. All 45 clocks still contribute."""
    samples = group_counts(directory / "scores.bin", profiles=PROFILES, lengths=(LENGTH,))
    yield from study(inputs, samples, profiles=PROFILES, lengths=(LENGTH,), cases=("nominal",))


def check_schedule(board, service, row, speedup):
    """Check the paired inputs and resource limits even when reading an archived CSV."""
    key = service["name"], service["offset"]
    profile = CIM_PROFILES[service["name"]]
    key_share, kv_share = traffic_shares(profile, "nominal")
    setup = service["prepare"] + service["convert"]
    prep = preparation_bytes(board, setup)
    external = float(row["scan_ext"]) + float(row["gather_ext"]) + prep
    local = (1 - key_share) * float(row["key_bytes"]) + (1 - kv_share) * float(row["kv_bytes"])
    dram = external / (board.dram_gbps * 1000)
    l2 = (external + local) / (board.l2_gbps * 1000)
    expected = dict(batch=service["batch"], rows=profile.rows, producers=board.sms, mhz=board.mhz,
                    join_cycles=board.dram_cycles + 1, key_share=key_share, kv_share=kv_share,
                    prep_us=setup, consumer_us=service["attention"], prep_bytes=prep,
                    dram_us=dram, l2_us=l2, memory_us=max(dram, l2),
                    native_us=ROWS * 1e6 / service["native_rows_s"], speedup=speedup)
    for field, value in expected.items():
        if not isfinite(value) or not isclose(float(row[field]), value, rel_tol=1e-9):
            raise ValueError(f"Schedule mismatch for {key} in {field}")
    engine = float(row["engine_us"])
    minimum = DISPATCH_US + max(setup + service["attention"], engine, dram, l2)
    if not isfinite(engine) or engine <= 0 or float(row["estimated_us"]) + 1e-8 < minimum:
        raise ValueError(f"Invalid resource or dispatch time for {key}")


def compare_cell(board, service, row):
    """Pair native stages and the projected interval at one input offset."""
    key = service["name"], service["length"], service["offset"]
    if (row["profile"], int(row["length"]), int(row["offset"])) != key or row["scenario"] != "nominal":
        raise ValueError(f"Wrong nominal schedule for {key}")
    stages = dict(prepare_us=service["prepare"], index_us=service["index"],
                  consumer_us=service["attention"], native_rows_s=service["native_rows_s"],
                  estimated_us=float(row["estimated_us"]))
    rates = compare_throughput(**stages)
    check_schedule(board, service, row, rates["speedup"])
    return dict(profile=key[0], length=key[1], offset=key[2], batch=service["batch"],
                sm_mhz=board.mhz, conversion_us=service["convert"], **stages, **rates)


def compare(inputs, schedule, *, save_schedule=None):
    records = inputs["records"]
    board = point(Board(**inputs["board"]), validate(records), "nominal")
    if board.sms != 170:
        raise ValueError("Expected the 170-SM reference board")
    services = {(r["name"], r["offset"]): r for r in records
                if r["length"] == LENGTH and r["name"] in PROFILES}
    for key, r in services.items():
        if "index" not in r or "steady_policy" not in r:
            raise ValueError("Regenerate services with --collect to include index and steady_policy")
        if r["batch"] != BATCH or r["steady_policy"] != "pipeline":
            raise ValueError(f"Expected the B=8 pipeline for {key}")

    matched = {}
    for row in schedule:
        key = row["profile"], int(row["offset"])
        if key not in services or int(row["length"]) != LENGTH or row["scenario"] != "nominal":
            continue
        if key in matched:
            raise ValueError(f"Duplicate nominal schedule for {key}")
        matched[key] = row
    if missing := services.keys() - matched.keys():
        raise ValueError(f"Missing nominal schedules for {sorted(missing)}")

    results = []
    for key in KEYS:
        rates = compare_cell(board, services[key], matched[key])
        if not .95 <= rates["estimate_rows_s"] / rates["native_rows_s"] <= 1.05:
            raise ValueError(f"Native error exceeds 5% for {key} ({rates['error_pct']:+.3f}%)")
        results.append(rates)
    if save_schedule:
        write_schedule(save_schedule, [matched[key] for key in KEYS])
    return results


def report(rows):
    print(f"Selected 512 Ki projections at B=8 and {rows[0]['sm_mhz']} MHz. "
          "Rates in thousands of completed rows/s.\n")
    print("| Profile | 5090 measured | 5090 estimate | Max abs. error | Andante projected | Speedup |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in PROFILES:
        group = [r for r in rows if r["profile"] == name]
        measured, estimate, projected, ratio = (
            median(r[k] for r in group)
            for k in ("native_rows_s", "estimate_rows_s", "andante_rows_s", "speedup"))
        worst = max(r["absolute_error_pct"] for r in group)
        print(f"| {name} | {measured/1000:.2f} | {estimate/1000:.2f} | {worst:.3f}% "
              f"| {projected/1000:.2f} | {ratio:.4f}× |")
    errors = [r["absolute_error_pct"] for r in rows]
    print(f"\nRTX 5090 baseline over {len(rows)} cases. MAPE {mean(errors):.3f}%, "
          f"maximum absolute error {max(errors):.3f}%.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--e5", type=Path, help="Audited E5 confirmation directory")
    source.add_argument("--inputs", type=Path, help="Services staged by ceiling.py --collect")
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--replay", type=Path, help="Simulate from a directory containing scores.bin")
    run.add_argument("--schedule", type=Path, help="Reuse nominal rows from an E7 schedule CSV")
    parser.add_argument("--save-schedule", type=Path, help="Save the nine checked E7 rows in a new CSV")
    parser.add_argument("--csv", action="store_true", help="Print individual offsets with rates in rows/s")
    args = parser.parse_args()
    try:
        inputs = collect(args.e5) if args.e5 else json.loads(args.inputs.read_text())
        if args.schedule:
            with args.schedule.open(newline="") as stream:
                rows = compare(inputs, csv.DictReader(stream), save_schedule=args.save_schedule)
        else:
            rows = compare(inputs, replay(inputs, args.replay), save_schedule=args.save_schedule)
    except (ValueError, KeyError, OSError, EOFError) as exc:
        parser.error(str(exc))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        report(rows)


if __name__ == "__main__":
    main()
