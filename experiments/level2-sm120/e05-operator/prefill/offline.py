"""Predict prepared cases from endpoint service and untimed footprints only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from model.sm120.frontend.prefill import PROFILES
from model.sm120.predict import ensure_engine_binary
from model.sm120.prefill import (
    Board, Demand, LENGTHS, ROWS, Scenario, frame_ends, interpolate, simulate, tiles,
)

# The two extreme cases are deliberately coupled stress scenarios. The rest
# are one-factor changes at the largest B. Credit pressure uses stream latency.
SCENARIOS = (
    Scenario("reuse"), Scenario("stream", cold=True),
    Scenario("stream_half_credits", cold=True, credit_divisor=2),
    Scenario("slower_consumer", consumer_scale=1.2),
    Scenario("long_visibility", visibility_scale=2),
    Scenario("design_clock", mhz=2407),
)
BATCHES = (1, 2, 4, 8, 16, 32)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def curve_key(board, profile, case):
    latency = board.dram_cycles if case.cold else board.l2_cycles
    return (profile.heads, profile.rows, profile.slots, latency, board.credits // case.credit_divisor)


def curve(job):
    key, profile, groups = job
    return key, frame_ends(profile, groups, key[-2], key[-1])


def make_curves(board, workers):
    jobs = {}
    for profile in PROFILES.values():
        maximum = max(LENGTHS) // (64 if profile.name in ("csa", "glm") else 16)
        for case in SCENARIOS:
            key = curve_key(board, profile, case)
            jobs[key] = key, profile, maximum
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(curve, jobs.values()))


def windows(case):
    if case.name in ("reuse", "stream"):
        yield 1, 0, 1
        for b in BATCHES:
            yield b, 2, 4
            if b >= 8:
                yield b, 4, 12
    else:
        yield BATCHES[-1], 4, 12


def predict(calibration, footprints, engine, workers):
    if set(calibration["anchors"]) != set(PROFILES) or set(footprints) != set(PROFILES):
        raise ValueError("Incomplete workload set")
    board = Board(**calibration["board"])
    curves = make_curves(board, workers)
    results, services, counts = [], {}, []
    for name, profile in PROFILES.items():
        services[name] = {}
        for length in LENGTHS:
            print(name, length, flush=True)
            key = str(length)
            observed = footprints[name][key]
            demands = [Demand(**x) for x in observed["tiles"]]
            native = interpolate(calibration["anchors"][name], length)
            services[name][key] = native
            for case in SCENARIOS:
                ends = curves[curve_key(board, profile, case)]
                work, totals = tiles(profile, length, demands, board, case, ends)
                tags = dict(model=name, length=length, scenario=case.name)
                counts.append(dict(**tags, **totals, distinct=sum(d.distinct for d in demands),
                                   visits=sum(d.visits for d in demands)))
                for batch, warm, epochs in windows(case):
                    pair = {arm: simulate(engine, board, case, profile, work, native["rest_us"],
                                          batch=batch, overlap=arm == "P3", warm=warm, epochs=epochs)
                            for arm in ("P2", "P3")}
                    p3 = pair["P3"]["rows_per_s"]
                    results.append(dict(**tags, batch=batch, warm=warm, epochs=epochs, **pair,
                                        p3_over_p2=p3 / pair["P2"]["rows_per_s"],
                                        p3_over_serial_estimate=p3 * native["total_us"] / (ROWS * 1e6)))
    return dict(scope="prepared development, synthetic request replication",
                board=vars(board), scenarios=[vars(c) for c in SCENARIOS],
                native=services, counts=counts, schedules=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--footprints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int, choices=range(1, 17))
    args = parser.parse_args()
    engine = ensure_engine_binary()
    paths = dict(engine=engine, calibration=args.calibration, footprints=args.footprints)
    hashes = {k: digest(v) for k, v in paths.items()}
    result = predict(json.loads(args.calibration.read_bytes()), json.loads(args.footprints.read_bytes()),
                     engine, args.workers)
    if hashes != {k: digest(v) for k, v in paths.items()}:
        raise ValueError("Inputs or engine changed during prediction")
    with args.out.open("x") as f:
        json.dump(dict(**result, hashes=hashes), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
