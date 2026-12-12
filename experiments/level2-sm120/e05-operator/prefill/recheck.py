"""Rebuild the eight pressure cases from one audited operator pilot and its paired address files."""

import argparse
import csv
import json
from pathlib import Path
import sys

from memory_budget import CASES, study
from model.sm120.frontend.prefill import PROFILES
from model.sm120.prefill import Board, Demand
from model.sm120.predict import ensure_engine_binary
from offline import make_curves, digest

sys.path.insert(0, str(Path(__file__).resolve().parent / "native"))
from audit_pressure import audit
from evaluate import read, require
from suite import validate


def inputs(root, pilot, pressure):
    """Use the observed consumer grid and prepared boundary for request zero."""
    require(pressure["bundle_sha256"] == pilot["bundle_sha256"] and
            pressure["check"] == pilot["check"] and pressure["uuid"] == pilot["uuid"],
            "Mixed campaign")
    for m, sizes in CASES.items():
        for n in sizes:
            label = f"{m}-{n}-q1024"
            observed = pressure["cells"][label]
            data = read(root / "pressure" / label / "result.json")
            visits = (2048 + 128*(m == "ernie"))*4
            demands = [Demand(x, visits) for x in data["kv_group_distinct"]]
            require(len(demands) == 256 and data["kv_visits"] == 256*visits and
                    data["support_sha256"] == observed["support_sha256"], label)
            service = None
            if not pilot["check"]:
                require(pilot["eligible"] is True and pilot["phase"] == "pilot", "Missing pilot")
                one = pilot["records"][f"0/{n}"][m]["cells"]["1"]["serial"]
                service = dict(index_us=one["index_us"], rest_us=one["map_attention_us"],
                               total_us=one["index_to_output_us"])
            yield m, n, demands, service, observed["counters"]


def screened(row, counter, board):
    """Account for observed stock-consumer bytes once as a traffic scenario."""
    if counter["status"] != "collected":
        return dict(counter_status=counter["status"])
    native = counter["traffic"]["consumer"]
    joint = counter["traffic"]["joint_banded"]
    solo = native["dram_read_B"] + native["dram_write_B"]
    total = joint["dram_read_B"] + joint["dram_write_B"]
    scan = row["scan_bytes"]
    nonkey = row["nonkey_bytes"]
    room = row["total_us"] * board.dram_gbps * 1000 - nonkey - solo
    return dict(counter_status="collected", stock_consumer_external_B=solo,
                stock_joint_external_B=total,
                conditional_key_share_at_stock_solo=room / (scan - nonkey))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "bundle", "calibration", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = cli.parse_args()
    pilot = read(args.pilot)
    pressure = audit(args.root, args.bundle, pilot)
    cases = list(inputs(args.root, pilot, pressure))
    checked = pilot["check"]
    pins = dict(pilot=digest(args.pilot), bundle=validate(args.bundle),
                calibration=digest(args.calibration))
    if not checked:
        board = Board(**read(args.calibration)["board"])
        binary = ensure_engine_binary()
        pins["engine"] = digest(binary)
        curves = make_curves(board, args.workers)
    rows = []
    for m, n, demands, service, counter in cases:
        if checked:
            require(service is None, "Check pilot includes service")
            continue
        grid = study(PROFILES[m], n, board, service, demands, curves, binary)
        extra = screened(grid[0], counter, board)
        rows.extend({**row, **extra} for row in grid)
    if rows:
        require(digest(binary) == pins["engine"], "Engine changed")
    args.out.mkdir(parents=True)
    if rows:
        with (args.out / "grid.csv").open("x", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    with (args.out / "pressure.json").open("x") as f:
        json.dump(pressure, f, indent=2, allow_nan=False)
    with (args.out / "record.json").open("x") as f:
        json.dump(dict(hashes=pins, check=checked, matches=len(cases), pairs=len(rows),
                       scope="serial marked index entry through output, virtual B8 and B32"),
                  f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
