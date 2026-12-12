"""Separate scanner delay, scan spill and gather reuse after the initial stress sweep."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

from offline import (Board, Demand, LENGTHS, PROFILES, ROWS, SCENARIOS, curve_key, digest,
                     ensure_engine_binary, interpolate, make_curves, simulate, tiles)


def evaluate(board, engine, profile, length, demands, curves, native):
    cases = SCENARIOS[:2]
    arms = {}
    for case in cases:
        arms[case.cold], _ = tiles(profile, length, demands, board, case,
                                   curves[curve_key(board, profile, case)])
    results = []
    for slow, spill, reread in product((False, True), repeat=3):
        # Time and scan bytes come from one service trace, payload from the other.
        work = [(*scan[:3], gather[3]) for scan, gather in zip(arms[slow], arms[reread], strict=True)]
        scan_bytes, consumer_bytes = (sum(t[i] for t in work) for i in (2, 3))
        # Necessary external-bandwidth condition for beating the serial proxy.
        # This can exceed one or be negative. Leave those cases visible.
        limit = (native["total_us"] * board.dram_gbps * 1000 - consumer_bytes) / scan_bytes
        for b in ((32, 64) if slow == spill == reread else (32,)):
            row = dict(model=profile.name, length=length, slow=slow, spill=spill,
                       reread=reread, batch=b, max_spill_at_serial_rate=limit)
            for arm in ("P2", "P3"):
                result = simulate(engine, board, cases[int(spill)], profile, work,
                                  native["rest_us"], batch=b, overlap=arm == "P3", warm=4, epochs=12)
                row[arm] = result["rows_per_s"]
            row["p3_over_serial_estimate"] = row["P3"] * native["total_us"] / (ROWS * 1e6)
            results.append(row)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--footprints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = parser.parse_args()
    engine = ensure_engine_binary()
    paths = dict(engine=engine, calibration=args.calibration, footprints=args.footprints)
    hashes = {k: digest(v) for k, v in paths.items()}
    data = json.loads(args.calibration.read_bytes())
    footprints = json.loads(args.footprints.read_bytes())
    board = Board(**data["board"])
    curves = make_curves(board, args.workers)
    results = []
    for name, profile in PROFILES.items():
        for length in LENGTHS:
            demands = [Demand(**x) for x in footprints[name][str(length)]["tiles"]]
            native = interpolate(data["anchors"][name], length)
            results.extend(evaluate(board, engine, profile, length, demands, curves, native))
    if hashes != {k: digest(v) for k, v in paths.items()}:
        raise ValueError("Inputs or engine changed during prediction")
    with args.out.open("x") as f:
        json.dump(dict(hashes=hashes, cases=results), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
