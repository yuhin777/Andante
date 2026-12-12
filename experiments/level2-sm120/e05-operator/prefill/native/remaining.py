"""Estimate confirmation wall time from the selected board's completed pilot."""

import argparse
import json
from pathlib import Path

from benchmark import PROTOCOL
from evaluate import locked_pilot, read, require
from suite import LENGTHS, MODELS, OFFSETS, digest


def scale(tier):
    reps, warm, _, long = PROTOCOL[tier]
    return reps * (2 + warm + long + 1)


def estimate(root, pilot):
    require(pilot["phase"] == "pilot" and pilot["eligible"] and not pilot["check"],
            "Need a measured and accepted pilot")
    stamp = read(root / "pilot.json")
    require(stamp["bundle_sha256"] == pilot["bundle_sha256"] and stamp["uuid"] == pilot["uuid"],
            "Mismatched pilot")
    result = {}
    ratio = scale("confirm") / scale("pilot")
    for n in LENGTHS:
        b = pilot["chosen"][str(n)]["batch"]
        setup = checks = replays = 0
        for m in MODELS:
            path = root / "pilot" / str(n) / m / "run.json"
            require(digest(path) == pilot["records"][f"0/{n}"][m]["file_sha256"], "Pilot changed")
            record = read(path)
            require(record["tier"] == "pilot" and len(record["requests"]) > b, "Insufficient pilot")
            setup += sum(x["setup_wall_s"] for x in record["requests"][:b+1])
            cases = {x["batch"]: x for x in record["cases"]}
            for count in {1, b}:
                case = cases[count]
                require(case["steady"] and 0 < case["timing_loop_wall_s"] < case["wall_s"],
                        "Missing wall samples")
                checks += case["wall_s"] - case["timing_loop_wall_s"]
                replays += ratio * case["timing_loop_wall_s"]
        result[n] = dict(batch=b, seconds_per_offset=setup + checks + replays,
                         setup=setup, checks=checks, replays=replays)
    total = len(OFFSETS) * sum(x["seconds_per_offset"] for x in result.values())
    return dict(board=pilot["uuid"], by_length=result, raw_minutes=total / 60,
                suggested_minutes=total*1.25/60+15,
                allowance="25 percent plus 15 minutes for process startup, JIT, capture and retrieval")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    args = cli.parse_args()
    uuid = read(args.root / "pilot.json")["uuid"]
    report, _ = locked_pilot(args.root, Path(__file__).resolve().parent, args.pilot, uuid, False)
    print(json.dumps(estimate(args.root, report), indent=2, allow_nan=False))
